"""板判据掩码（board_mask.occlusion_mask）的 GPU 版：逐像素的重活放到 Metal 上，结果与 CPU 版逐像素比较过（见 README 与
notes/workflow_lab/2026-09-24_gpu_boardmask/REPORT.md）。

为什么要它：CPU 版每个选中视角全分辨率约 2 s、求桨高的帧约 3 s，几乎都花在 numpy 的逐像素运算上（颜色差、分区膨胀、
中位数、暗区分档），边拍边算要快约 7 倍。

分工：
- Python（这里）：改正场（最小二乘）、按位姿渲染应有画面（BoardScene.label_image，与 CPU 版同一函数）、裁剪或缩小
  （写进共享内存）、检出标记的多边形填充；
  标量逻辑（中位数由直方图求、噪声阈值、暗区分档亮度的插值、各色的均值）；桌面颜色判据（只在没有 Vision 掩码时用，
  即 tabletop._saturation_split / _chroma_split，与 CPU 版同一函数）。
- GPU（tools/gpu/board_mask_server.swift + kernels_boardmask.metal）：uint8 高斯模糊（OpenCV 的定点算法，GPU_BLUR）、
  两个距离变换（分区、暗区分档；逐位复现 OpenCV 的 3×3、5×5 倒角距离，GPU_DT = False 时改回在这里用 OpenCV 算）、
  分区膨胀、各类内部腐蚀、颜色与暗区直方图、
  颜色差 D、图案判据的盒式滤波与判断、门限膨胀、拼接、闭开运算。
小程序常驻：每个 Python 进程启动一次，之后每个视角发四条请求（A、A2、B、C），图和掩码经共享内存传，不经管道。
逐像素一致：2026-09-24 用正面会话 50 帧的 165 次真实调用（三种用法）和 60 次变体调用核对，掩码、"不知道"区域、
颜色差 D、分区、暗区分档、记录字段全部逐位相同。

环境变量 PROPSCAN_BOARD_MASK_GPU=1 时 board_mask.BoardMasker 走这里（见 board_mask.py），否则完全不用。
GPU 不可用（不是 macOS、没有 Metal、编译失败）时 occlusion_mask_gpu_or_cpu 退回 CPU 版并在标准错误说明一次。
"""
from __future__ import annotations

import atexit
import json
import mmap
import os
import platform
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from . import board_mask as BM
from .board_mask import (ADJACENT, BEZEL, BLACK, CLASS_NAMES, SCREEN_BG, SCREEN_CORNER, WHITE, _table_split)

_PIPE = Path(__file__).resolve().parent.parent
_SRC = _PIPE / "tools" / "gpu" / "board_mask_server.swift"
_METAL = _PIPE / "tools" / "gpu" / "kernels_boardmask.metal"
_BIN = _PIPE / ".build" / "board_mask_server"

CI = {BEZEL: 0, SCREEN_BG: 1, WHITE: 2, BLACK: 3}            # 颜色模型四类在 GPU 端的编号（与 members 的顺序相同）
MEMBERS_ORDER = (BEZEL, SCREEN_BG, WHITE, BLACK)
HIST_COLOUR, HIST_PROFILE, HIST_NOISE = 3072, 18432, 8008
NOISE_CAP = 2001
DEFAULT_CAP = 3840 * 2160
# 共享内存里各块的大小（以像素数为单位的倍数）
SLOTS = (("f", 3), ("lab", 1), ("zone", 1), ("dbright", 4), ("roi", 1), ("troi", 1), ("ext", 1), ("clean", 1), ("tobj", 1),
         ("region", 1), ("m", 1), ("unk", 1), ("D", 4), ("raw", 3))
PAGE = 16384

# 最近一次调用的分项用时（毫秒），给计时脚本用
LAST_TIMING: dict = {}
# True 时小程序逐个内核单独提交并报各内核在 GPU 上的时间（LAST_TIMING["kern_ms"]）；只供计时用，总用时会变长
PROFILE_KERNELS = False
# True 时两个距离变换（分区、暗区分档）在 GPU 上算（逐位复现 OpenCV 的 3×3、5×5 倒角距离）；False 时在这里用 OpenCV 算
GPU_DT = True


def _fix16(x):
    """OpenCV 的 CV_FLT_TO_FIX(x, 16)：cvRound(float(x) * 65536)。"""
    return int(np.rint(np.float32(x) * np.float32(65536.0)))


# True 时 uint8 高斯模糊在 GPU 上算（OpenCV 的定点算法：5 抽头整数核、和为 256、最后一次舍入）；第一次用时与 cv2 核对，
# 不同（例如换了 OpenCV 版本）就改回在这里用 cv2.GaussianBlur
GPU_BLUR = True
GAUSS_K = (2, 53, 146)                                       # sigma 0.7、5 抽头：2 53 146 53 2（2026-09-24 按 OpenCV 4.11 的结果反求，唯一解）
_BLUR_CHECKED = None


def _fixed_blur(img, k=GAUSS_K):
    """numpy 版的同一算法（核对用）。"""
    kk = np.array([k[0], k[1], k[2], k[1], k[0]], np.int64)
    src = img.astype(np.int64)
    p = np.pad(src, ((0, 0), (2, 2), (0, 0)), mode="reflect")
    hs = sum(kk[i] * p[:, i:i + src.shape[1]] for i in range(5))
    p2 = np.pad(hs, ((2, 2), (0, 0), (0, 0)), mode="reflect")
    vs = sum(kk[i] * p2[i:i + src.shape[0]] for i in range(5))
    return ((vs + (1 << 15)) >> 16).astype(np.uint8)


def _gpu_blur_ok():
    """GAUSS_K 是否与本机 cv2.GaussianBlur(…, 0.7) 逐位相同（随机图核对一次）。"""
    global _BLUR_CHECKED
    if _BLUR_CHECKED is None:
        img = np.random.default_rng(7).integers(0, 256, (61, 83, 3)).astype(np.uint8)
        _BLUR_CHECKED = bool(np.array_equal(_fixed_blur(img), cv2.GaussianBlur(img, (0, 0), 0.7)))
    return _BLUR_CHECKED


DT3 = (_fix16(0.955), _fix16(1.3693))                        # getDistanceTransformMask(DIST_L2, 3)
DT5 = (_fix16(1.0), _fix16(1.4), _fix16(2.1969))             # getDistanceTransformMask(DIST_L2, 5)


class GPUUnavailable(RuntimeError):
    pass


def build_server(log=None):
    """返回可执行文件路径；不能用时抛 GPUUnavailable。着色器源码不编进程序，运行时读入，所以只看 .swift 的修改时间。"""
    if platform.system() != "Darwin":
        raise GPUUnavailable("not_macos")
    if _BIN.exists() and _BIN.stat().st_mtime >= _SRC.stat().st_mtime:
        return _BIN
    if shutil.which("xcrun") is None:
        raise GPUUnavailable("no_xcrun")
    _BIN.parent.mkdir(exist_ok=True)
    r = subprocess.run(["xcrun", "swiftc", "-O", str(_SRC), "-o", str(_BIN)], capture_output=True, text=True)
    if r.returncode != 0 or not _BIN.exists():
        raise GPUUnavailable("swiftc_failed: " + (r.stderr.strip().splitlines() or ["no output"])[-1])
    return _BIN


class _Server:
    def __init__(self, cap):
        import _posixshmem
        self.cap = int(cap)
        self.off = {}
        o = 0
        for name, k in SLOTS:
            self.off[name] = o
            o += (k * self.cap + PAGE - 1) // PAGE * PAGE
        self.off["hist"] = o
        o += ((HIST_COLOUR + HIST_PROFILE + HIST_NOISE + 16) * 4 + PAGE - 1) // PAGE * PAGE
        self.size = o
        exe = build_server()
        name = f"/psbm{os.getpid() % 100000}{secrets.token_hex(4)}"
        self.fd = _posixshmem.shm_open(name, os.O_CREAT | os.O_EXCL | os.O_RDWR, mode=0o600)
        _posixshmem.shm_unlink(name)                   # 名字建好就删，只靠 fd：进程退出后不留下共享内存
        os.ftruncate(self.fd, self.size)
        self.mm = mmap.mmap(self.fd, self.size)
        self.proc = subprocess.Popen([str(exe), str(_METAL), str(self.fd), str(self.size)], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, text=True, bufsize=1, pass_fds=(self.fd,))
        first = self._read()
        if not first.get("ok"):
            self.close()
            raise GPUUnavailable(first.get("error", "server_failed"))
        self.device = first.get("device")
        self.compile_ms = first.get("compile_ms")
        self.call({"op": "init", "cap": self.cap, "slots": {k: v for k, v in self.off.items()}})

    def _read(self):
        line = self.proc.stdout.readline()
        if not line:
            raise GPUUnavailable(f"server_exited (code {self.proc.poll()})")
        return json.loads(line)

    def call(self, msg):
        if PROFILE_KERNELS:
            msg = dict(msg, prof=1)
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()
        r = self._read()
        if not r.get("ok"):
            raise RuntimeError(f"board_mask_server {msg.get('op')}: {r.get('error')}")
        return r

    def view(self, name, dtype, shape):
        n = int(np.prod(shape))
        return np.frombuffer(self.mm, dtype=dtype, count=n, offset=self.off[name]).reshape(shape)

    def close(self):
        try:
            if self.proc.poll() is None:
                self.proc.stdin.write(json.dumps({"op": "quit"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()
        try:
            self.mm.close()
        except BufferError:
            pass                                          # 还有 numpy 视图引用它：进程退出时一起释放
        try:
            os.close(self.fd)
        except OSError:
            pass


_SERVER = None
_WARNED = False


def _server(n_px):
    global _SERVER
    if _SERVER is not None and _SERVER.cap < n_px:
        _SERVER.close()
        _SERVER = None
    if _SERVER is None:
        _SERVER = _Server(max(DEFAULT_CAP, n_px))
    return _SERVER


@atexit.register
def _shutdown():
    global _SERVER
    if _SERVER is not None:
        _SERVER.close()
        _SERVER = None


# ------------------------------------------------------------------ 结构元与中位数
def _se(kernels):
    """椭圆结构元 → {"r": [...], "off": [...], "tab": [逐行半宽]}。结构元须上下左右对称（OpenCV 的椭圆是）。"""
    r, off, tab = [], [], []
    for k in kernels:
        kh, kw = k.shape
        assert kh == kw and kh % 2 == 1
        rr = kh // 2
        r.append(rr)
        off.append(len(tab))
        for j in range(kh):
            nz = np.flatnonzero(k[j])
            if len(nz) == 0:
                tab.append(-1)
                continue
            hw = rr - int(nz[0])
            assert int(nz[-1]) == rr + hw and len(nz) == 2 * hw + 1, "structuring element not symmetric/convex"
            tab.append(hw)
    return {"r": r, "off": off, "tab": tab}


def _ellipse(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _hist_median(h, n):
    """直方图（整数值 0..255 的个数）的中位数，与 np.median 对 float32 数组的结果相同。"""
    cs = np.cumsum(h)
    if n % 2:
        return np.float32(np.searchsorted(cs, n // 2 + 1))
    a = np.float32(np.searchsorted(cs, n // 2))
    b = np.float32(np.searchsorted(cs, n // 2 + 1))
    return np.mean(np.array([a, b], np.float32))


def _noise_median(h, n):
    """各像素到中位色距离的中位数（float，与 CPU 版相同）；落在截断格返回 1e9（此时阈值必为 60，见内核说明）。"""
    cs = np.cumsum(h)

    def val(pos):
        q = int(np.searchsorted(cs, pos + 1))
        return None if q >= NOISE_CAP else np.sqrt(np.float32(q) / np.float32(4))
    if n % 2:
        a = val(n // 2)
        return 1e9 if a is None else float(a)
    a, b = val(n // 2 - 1), val(n // 2)
    if a is None or b is None:
        return 1e9
    return float(np.mean(np.array([a, b], np.float32)))


# ------------------------------------------------------------------ 主函数
def occlusion_mask_gpu(img, scene, T_cb, K, scale=1.0, detect=None, inset_mm=0.0, reach_px=(3.0, 6.0, 10.0),
                       thr=None, thr_dark=35.0, roi=None, rect=None, table_roi=None, outside_mask=None, return_debug=False,
                       pattern="gate"):
    """与 board_mask.occlusion_mask 同签名、同返回值。"""
    tm = {}
    t_start = t = time.perf_counter()

    def lap(name):
        nonlocal t
        now = time.perf_counter()
        tm[name] = tm.get(name, 0.0) + 1000 * (now - t)
        t = now
    h0, w0 = img.shape[:2]
    W, H = int(round(w0 * scale)), int(round(h0 * scale))
    x0, y0, x1, y1 = rect if rect is not None else (0, 0, W, H)
    corr = None
    if detect is not None and len(detect[1]) < 8:
        detect = None
    if detect is not None:
        corr = scene.correction(detect[0], detect[1], T_cb, K, inset_mm)
    lab = scene.label_image(T_cb, K, (w0, h0), scale=scale, corr=corr, rect=(x0, y0, x1, y1))
    h, w = lab.shape
    n = h * w
    lap("py_render")
    srv = _server(n)
    lap("server_start")
    if scale == 1.0:
        sub = img[y0:y1, x0:x1]
    else:
        X0, Y0 = int(np.floor(x0 / scale)), int(np.floor(y0 / scale))
        X1, Y1 = min(w0, int(np.ceil(x1 / scale))), min(h0, int(np.ceil(y1 / scale)))
        sub = cv2.resize(img[Y0:Y1, X0:X1], (w, h), interpolation=cv2.INTER_AREA)
    if sub.shape[:2] != (h, w):
        raise ValueError(f"crop {sub.shape[:2]} does not match label image {(h, w)} (rect outside the image?)")
    use_gpu_blur = GPU_BLUR and _gpu_blur_ok()
    if use_gpu_blur:
        np.copyto(srv.view("raw", np.uint8, (h, w, 3)), sub)
    else:
        cv2.GaussianBlur(sub, (0, 0), 0.7, dst=srv.view("f", np.uint8, (h, w, 3)))
    lap("py_blur")
    info = {"correction": None if corr is None else {k: v for k, v in corr.items() if k != "coef"}}
    zv = srv.view("zone", np.uint8, (h, w))
    if GPU_DT:
        pass                                          # 分区在 GPU 上算（见第 A 步）
    elif detect is not None and len(detect[1]):
        near = np.ones((h, w), np.uint8)
        for c in detect[0]:
            q = np.round((c + 0.5) * scale - 0.5 - [x0, y0]).astype(np.int32)
            cv2.fillConvexPoly(near, q, 0)
        dist = cv2.distanceTransform(near, cv2.DIST_L2, 3) / scale
        np.greater(dist, 150, out=zv, casting="unsafe")
        zv += dist > 500
    else:
        zv[:] = 2
    lap("py_zone_dt")
    grow = max(1.0, (corr["rms_after_px"] / 1.5) if corr is not None else 2.0)
    info["reach_px"] = [round(rp * grow, 1) for rp in reach_px]
    kers = [_ellipse(r) for r in (max(1, int(round(rp * grow * scale))) for rp in reach_px)]
    er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * kers[0].shape[0] + 1,) * 2)
    lut = np.ones(256, np.uint8)
    lut[[WHITE, SCREEN_BG, SCREEN_CORNER]] = 0
    lv = srv.view("lab", np.uint8, (h, w))
    lv[:] = lab
    if not GPU_DT:
        dv = srv.view("dbright", np.float32, (h, w))
        cv2.distanceTransform(cv2.LUT(lab, lut), cv2.DIST_L2, 5, dst=dv)
        if scale != 1.0:
            np.divide(dv, scale, out=dv)
    lap("py_dark_dt")
    has_clean = detect is not None and len(detect[1]) > 0
    if has_clean:
        cl = srv.view("clean", np.uint8, (h, w))
        cl[:] = 0
        for c in detect[0]:
            cv2.fillConvexPoly(cl, np.round((c + 0.5) * scale - 0.5 - [x0, y0]).astype(np.int32), 1)
    if roi is not None:
        np.greater(roi, 0, out=srv.view("roi", np.uint8, (h, w)), casting="unsafe")
    if table_roi is not None:
        np.greater(table_roi, 0, out=srv.view("troi", np.uint8, (h, w)), casting="unsafe")
    if outside_mask is not None:
        np.greater(outside_mask, 0, out=srv.view("ext", np.uint8, (h, w)), casting="unsafe")
    lap("py_write_inputs")
    msgA = {"op": "A", "w": w, "h": h, "useroi": int(roi is not None), "hasclean": int(has_clean),
            "zk": _se(kers), "er": _se([er]), "k0": _se([kers[0]])}
    if use_gpu_blur:
        msgA.update(gpu_blur=1, gk=list(GAUSS_K))
    if GPU_DT:
        sc = float(np.float32(scale))
        lim3 = int(np.ceil((500.0 * scale + 2.0) * 65536.0))          # 超过它的一定 > 500（分区 2）
        lim5 = int(np.ceil((60.0 * scale + 2.0) * 65536.0))           # 超过它的一定 ≥ 60（最后一档）
        msgA.update(gpu_dt=1, hasdetect=int(has_clean), dt_int=[DT3[0], DT3[1], lim3, DT5[0], DT5[1], DT5[2], lim5], dt_f=[sc, 150.0, 500.0])
    rA = srv.call(msgA)
    lap("rt_A")
    hist = srv.view("hist", np.uint32, (HIST_COLOUR + HIST_PROFILE + HIST_NOISE,))
    hc = hist[:HIST_COLOUR].reshape(4, 3, 256)
    hp = hist[HIST_COLOUR:HIST_COLOUR + HIST_PROFILE].reshape(2, 3, 12, 256)
    colours, expected, noise, cnt = {}, {}, [], {}
    for c in MEMBERS_ORDER:
        k = int(hc[CI[c], 0].sum())
        cnt[c] = k
        if k >= 200:
            colours[c] = np.array([_hist_median(hc[CI[c], j], k) for j in range(3)], np.float32)
    lap("py_logic")
    rA2 = {"gpu_ms": 0.0, "wall_ms": 0.0}
    if colours:
        med2 = np.zeros((4, 3), np.int64)
        present = 0
        for c, col in colours.items():
            med2[CI[c]] = np.round(2 * col.astype(np.float64)).astype(np.int64)
            present |= 1 << CI[c]
        rA2 = srv.call({"op": "A2", "med2": med2.ravel().tolist(), "present": present})
        lap("rt_A2")
        hn = hist[HIST_COLOUR + HIST_PROFILE:].reshape(4, NOISE_CAP + 1)
    bins = np.array([0, 2, 4, 6, 8, 11, 14, 18, 23, 30, 40, 60, 1e9])
    for c in MEMBERS_ORDER:                     # 与 CPU 版相同的顺序：noise 按 members 的顺序追加
        if c in colours:
            noise.append(_noise_median(hn[CI[c]], cnt[c]))
        if c in (BLACK, BEZEL) and c in colours:
            kk = 0 if c == BLACK else 1
            prof = np.full((len(bins) - 1, 3), np.nan, np.float32)
            for b in range(len(bins) - 1):
                nb = int(hp[kk, 0, b].sum())
                if nb >= 30:
                    prof[b] = [_hist_median(hp[kk, j, b], nb) for j in range(3)]
            ok = np.isfinite(prof[:, 0])
            if ok.sum() >= 2:
                for j in range(3):
                    prof[:, j] = np.interp(np.arange(len(prof)), np.flatnonzero(ok), prof[ok, j])
                expected[c] = prof
    info["colours_bgr"] = {CLASS_NAMES[c]: [round(float(x), 1) for x in v] for c, v in colours.items()}
    info["dark_profile_gray"] = {CLASS_NAMES[c]: [round(float(x), 1) for x in v.mean(axis=1)] for c, v in expected.items()}
    if SCREEN_BG not in colours and WHITE in colours and BLACK in colours:
        a = scene.background_gray / 255.0
        colours[SCREEN_BG] = colours[BLACK] + a * (colours[WHITE] - colours[BLACK])
        info["screen_background_from_setting"] = scene.background_gray
    if thr is None:
        thr = float(np.clip(6.0 * (min(noise) if noise else 6.0), 30.0, 60.0))
    info["threshold"] = thr
    info["threshold_dark_gray"] = thr_dark
    # 颜色差的参数（float32，与 CPU 版的 numpy 运算相同）
    F = np.zeros(106, np.float32)
    present = hasprof = 0
    for c, col in colours.items():
        ci = CI[c]
        present |= 1 << ci
        F[ci * 3:ci * 3 + 3] = col
        if c in (BLACK, BEZEL):
            if c in expected:
                hasprof |= 1 << ci
                F[12 + ci * 12:12 + ci * 12 + 12] = expected[c][np.arange(12).reshape(1, 12)].mean(axis=2)[0]
            else:
                F[60 + ci] = np.float32(float(np.mean(col)))
    F[64] = np.float32(thr)
    F[65] = np.float32(thr_dark)
    segA, segB = [0] * 5, [0] * 5
    nseg = 0
    for a_, b_ in ADJACENT:
        if a_ in colours and b_ in colours:
            ab = (np.asarray(colours[b_]) - np.asarray(colours[a_])).astype(np.float32)
            L = float(ab @ ab)
            base = 66 + nseg * 8
            F[base:base + 3] = colours[a_]
            F[base + 3:base + 6] = ab
            F[base + 6] = np.float32(L)
            F[base + 7] = 1.0 if L < 1e-6 else 0.0
            segA[nseg], segB[nseg] = CI[a_], CI[b_]
            nseg += 1
    P = [0, present, hasprof, nseg] + segA + segB + [int(roi is not None)]
    lap("py_logic")
    rB = srv.call({"op": "B", "P": P, "F": [float(x) for x in F], "debug": int(bool(return_debug))})
    lap("rt_B")
    # 桌面判据
    tmode, unknown_all = 0, 0
    if outside_mask is not None:
        tmode = 1
        info["table"] = {"method": "external_mask"}
    elif rB["region"] >= 2000:
        region = srv.view("region", np.uint8, (h, w)).view(bool)
        tmask, tinfo = _table_split(sub, region)
        info["table"] = {k: v for k, v in tinfo.items() if k in ("skipped", "method", "s_table", "s_obj", "threshold", "table_rg", "saturation_failed")}
        if tmask is not None:
            np.greater(tmask, 0, out=srv.view("tobj", np.uint8, (h, w)), casting="unsafe")
            tmode = 2
        elif tinfo.get("skipped") not in ("no_object_by_chroma",):
            unknown_all = 1
            info["table"]["unknown"] = True
    else:
        info["table"] = {"skipped": "too_few_table_pixels"}
    lap("py_table_split")
    pmode = {"off": 0, "only": 1}.get(pattern, 2)
    msg = {"op": "C", "pmode": pmode, "tmode": tmode, "usetroi": int(table_roi is not None), "extmode": int(outside_mask is not None),
           "unknown_all": unknown_all, "half_win": 0, "lnF": [0.0, 1.0], "cF": [0.0, 0.0],
           "gate": _se([_ellipse(1)]), "close": _se([_ellipse(max(2, int(round(2 * reach_px[0] * scale))))]), "open": _se([_ellipse(1)])}
    if pattern != "off":
        k_bits = next(iter(scene.bits.values())).shape[0] if scene.bits else 6
        cell_mm = scene.marker_mm / k_bits
        z_board = float((T_cb @ np.array([0.0, 0.0, 0.0, 1.0]))[2])
        cell_px = cell_mm * K[0] * scale / max(z_board, 1.0)
        win = max(3, int(round(1.5 * cell_px)) | 1)
        if WHITE in colours and BLACK in colours:
            lw, lb = float(np.mean(colours[WHITE])), float(np.mean(colours[BLACK]))
        else:
            lw, lb = 220.0, 20.0
        c_ = 1.0 / (win * win)
        c_hi = np.float32(c_)
        msg.update(half_win=win // 2, lnF=[float(np.float32(lb)), float(np.float32(max(lw - lb, 40.0)))],
                   cF=[float(c_hi), float(np.float32(c_ - float(c_hi)))])
        if pattern != "only":
            msg["gate"] = _se([_ellipse(max(1, int(round(1.5 * cell_px))))])
    lap("py_logic")
    rC = srv.call(msg)
    lap("rt_C")
    if pattern != "off":
        info["pattern"] = {"mode": pattern, "cell_px": round(float(cell_px), 2), "window_px": int(win),
                           "n_hidden": int(rC["n_hidden"]), "n_colour": int(rC["n_colour"])}
    m = srv.view("m", np.uint8, (h, w)).copy()
    unk = srv.view("unk", np.uint8, (h, w)).copy()
    D = srv.view("D", np.float32, (h, w)).copy() if return_debug else None
    lap("py_read_outputs")
    server_wall = sum(r.get("wall_ms", 0.0) for r in (rA, rA2, rB, rC))
    gpu = sum(r.get("gpu_ms", 0.0) for r in (rA, rA2, rB, rC))
    rt = sum(tm.get(k, 0.0) for k in ("rt_A", "rt_A2", "rt_B", "rt_C"))
    LAST_TIMING.clear()
    LAST_TIMING.update(tm)
    LAST_TIMING.update(gpu_ms=gpu, gpu_ms_A=rA.get("gpu_ms", 0.0), gpu_ms_A2=rA2.get("gpu_ms", 0.0), gpu_ms_B=rB.get("gpu_ms", 0.0),
                       gpu_ms_C=rC.get("gpu_ms", 0.0), server_wall_ms=server_wall, pipe_overhead_ms=rt - server_wall,
                       server_encode_ms=sum(r.get("enc_ms", 0.0) for r in (rA, rA2, rB, rC)),
                       server_wait_ms=sum(r.get("wait_ms", 0.0) for r in (rA, rA2, rB, rC)),
                       total_ms=1000 * (time.perf_counter() - t_start), n_px=n)
    if PROFILE_KERNELS:
        kern = {}
        for r in (rA, rA2, rB, rC):
            for k, v in (r.get("kern_ms") or {}).items():
                kern[k] = kern.get(k, 0.0) + v
        LAST_TIMING["kern_ms"] = kern
    if return_debug:
        return m, unk, info, (lab, D)
    return m, unk, info


def occlusion_mask_gpu_or_cpu(*args, **kwargs):
    """GPU 版；GPU 不可用时退回 CPU 版（只在第一次说明原因）。"""
    global _WARNED
    try:
        out = occlusion_mask_gpu(*args, **kwargs)
        out[2]["backend"] = "metal"
        return out
    except GPUUnavailable as e:
        if not _WARNED:
            print(f"[board_mask_gpu] GPU 不可用（{e}），板判据掩码改用 CPU 版", file=sys.stderr)
            _WARNED = True
        out = BM.occlusion_mask(*args, **kwargs)
        out[2]["backend"] = "cpu_fallback"
        return out


class BoardMaskerGPU(BM.BoardMasker):
    """与 board_mask.BoardMasker 相同，只是一直走 GPU 版（不看环境变量）。"""

    def __init__(self, scene, inset_mm=0.0):
        super().__init__(scene, inset_mm)
        self.mask_fn = occlusion_mask_gpu_or_cpu
