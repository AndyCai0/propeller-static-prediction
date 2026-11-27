"""桌面板模式重解的 GPU 取样（2026-09-24，试验）：Python 这一端，服务端是 tools/gpu/gpu_server.swift。

做什么：重解叶尖与截面时，由缓存位图建各视角的带符号距离图、粗外形与截面雕刻的"所有视角里第 k 小"、逐帧边界线的取样，
这几样都在 Metal 上算。视角的位图只上传一次，存在服务端；之后每次重建距离图只传位姿、内参和支撑物区域，
每次雕刻、取样只传点和收结果。

与 CPU 路径的关系：CPU 路径不变，也是默认。silhouette.GPU 设成本模块的 GpuSampler 之后，
silhouette.carve_slice、_sample_view、chord_ends_by_median 与 tabletop.coarse_hull、apply_support_mask、recentre_support
遇到"距离图在 GPU 上"的视角（v["sdf"] 是 GpuSdf）就改走这里；其余视角照旧。
数值约定（与 CPU 逐位相同的依据）见 tools/gpu/kernels_sampling.metal 开头。

服务端第一次用时由 swiftc 编译到 pipeline/.build/gpu_server（源文件比程序新时重编）；着色器源码由服务端运行时读入编译。
"""
from __future__ import annotations

import json
import struct
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

_PIPE = Path(__file__).resolve().parent.parent
_SRC = _PIPE / "tools" / "gpu" / "gpu_server.swift"
_METAL = _PIPE / "tools" / "gpu" / "kernels_sampling.metal"
_BIN = _PIPE / ".build" / "gpu_server"


class GpuError(RuntimeError):
    pass


def build_server(log=print):
    """需要时编译服务端。返回程序路径。"""
    if _BIN.exists() and _BIN.stat().st_mtime >= _SRC.stat().st_mtime:
        return _BIN
    _BIN.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    r = subprocess.run(["xcrun", "swiftc", "-O", str(_SRC), "-o", str(_BIN)], capture_output=True, text=True)
    if r.returncode != 0:
        raise GpuError(f"gpu_server 编译失败：{r.stderr[-2000:]}")
    log(f"  编译 gpu_server 用时 {time.time() - t:.1f} s")
    return _BIN


# ---------------------------------------------------------------- 区域（支撑物圆柱在画面里占的地方）
class Region:
    """一个凸多边形填出的像素再用椭圆结构元膨胀，与 tabletop.support_silhouette 的结果逐像素相同，但不生成整幅图。

    y0、nrows：多边形占的画面行（已裁到画面内）；rowstart (nrows+1)、runs (M,2)：每行的若干段 [xl, xr]（逻辑画面坐标）；
    k、hw：结构元半径与每行的半宽。
    """

    def __init__(self, y0, nrows, rowstart, runs, k, hw):
        self.y0, self.nrows, self.k = int(y0), int(nrows), int(k)
        self.rowstart = np.asarray(rowstart, np.int32)
        self.runs = np.asarray(runs, np.int32).reshape(-1, 2)
        self.hw = np.asarray(hw, np.int32)

    def pack(self):
        xmin = int(self.runs[:, 0].min()) if len(self.runs) else 0
        xmax = int(self.runs[:, 1].max()) if len(self.runs) else -1
        head = np.array([self.y0, self.nrows, xmin, xmax, self.k], np.int32)
        return np.concatenate([head, self.hw, self.rowstart, self.runs.reshape(-1)]).astype(np.int32)

    def to_mask(self, size):
        """整幅 0/1 图（只供核对）。"""
        w, h = size
        m = np.zeros((h, w), np.uint8)
        for r in range(self.nrows):
            for xl, xr in self.runs[self.rowstart[r]:self.rowstart[r + 1]]:
                m[self.y0 + r, xl:xr + 1] = 1
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * self.k + 1, 2 * self.k + 1))
        return cv2.dilate(m, se)


_SE_HW = {}


def _se_halfwidths(k):
    """cv2.getStructuringElement(MORPH_ELLIPSE, (2k+1, 2k+1)) 每行的半宽；要求每行左右对称、连续。"""
    if k not in _SE_HW:
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        hw = []
        for rr in se:
            nz = np.flatnonzero(rr)
            a, b = int(nz.min()) - k, int(nz.max()) - k
            if a != -b or len(nz) != b - a + 1:
                raise GpuError("椭圆结构元某一行不对称或不连续")
            hw.append(b)
        _SE_HW[k] = np.array(hw, np.int32)
    return _SE_HW[k]


def support_region(T_cw, K, size, T_wt, support):
    """tabletop.support_silhouette 的同一计算，返回 Region；算不出时（有点 z <= 10）返回 None。"""
    from . import tabletop as TT
    w, h = size
    th = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    r = support["radius_mm"]
    ring = [np.stack([r * np.cos(th), r * np.sin(th), np.full_like(th, z)], axis=1)
            for z in (support["z_top_mm"], support["z_bottom_mm"])]
    P = np.concatenate(ring) @ T_wt[:3, :3].T + T_wt[:3, 3]
    uv, z = TT._project(P, T_cw, K)
    if (z <= 10).any():
        return None
    hull = cv2.convexHull(np.round(uv).astype(np.int32))
    k = int(np.clip(round(2.0 * K[0] / float(np.median(z))), 3, 25))
    pts = hull.reshape(-1, 2).astype(np.int64)
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    # 只看多边形外接矩形与画面相交的部分
    cx0, cy0, cx1, cy1 = max(0, int(x0)), max(0, int(y0)), min(w - 1, int(x1)), min(h - 1, int(y1))
    if cx0 > cx1 or cy0 > cy1:
        return Region(0, 0, [0], np.zeros((0, 2), np.int32), k, _se_halfwidths(k))
    # 画布从画面左上角 (0, 0) 起、只到 (cy1, cx1)，fillConvexPoly 的裁剪与在整幅画面上画相同：左、上边界本来就相同；
    # 右、下边界在多边形伸出画面时正好是画面边界，否则整个多边形在画布里。与 support_silhouette 逐像素相同已核对（REPORT 第 2 节）
    m = np.zeros((cy1 + 1, cx1 + 1), np.uint8)
    cv2.fillConvexPoly(m, hull, 1)
    sub = m[cy0:, cx0:]
    nr, nc = sub.shape
    first = sub.argmax(axis=1)
    last = nc - 1 - sub[:, ::-1].argmax(axis=1)
    cnt = sub.sum(axis=1, dtype=np.int64)
    filled = cnt > 0
    if np.array_equal(cnt[filled], (last - first + 1)[filled]):
        # 每行一段（凸多边形的常见情形）
        runs = np.stack([first[filled] + cx0, last[filled] + cx0], axis=1)
        rowstart = np.concatenate([[0], np.cumsum(filled.astype(np.int64))])
        return Region(cy0, nr, rowstart, runs, k, _se_halfwidths(k))
    pad = np.zeros((sub.shape[0], sub.shape[1] + 2), np.int8)
    pad[:, 1:-1] = sub
    d = np.diff(pad, axis=1)
    rs, cs = np.nonzero(d == 1)          # 段的起点（按行、再按列排好）
    re_, ce = np.nonzero(d == -1)        # 段的终点后一格
    runs = np.stack([cs + cx0, ce - 1 + cx0], axis=1)
    rowstart = np.concatenate([[0], np.cumsum(np.bincount(rs, minlength=sub.shape[0]))])
    return Region(cy0, sub.shape[0], rowstart, runs, k, _se_halfwidths(k))


# ---------------------------------------------------------------- 服务端连接
class _Server:
    def __init__(self, log=print):
        self.log = log
        exe = build_server(log)
        self.proc = subprocess.Popen([str(exe), str(_METAL)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        self.stats = defaultdict(lambda: defaultdict(float))
        self.hello = self.call("hello")[0]

    def call(self, op, header=None, blobs=None):
        """发一次请求，等回复。blobs：名字 → numpy 数组（按 C 顺序原样发）。返回 (头部, {名字: 只读的 numpy uint8 视图})。"""
        h = dict(header or {})
        h["op"] = op
        arrs = []
        table = {}
        off = 0
        for name, a in (blobs or {}).items():
            a = np.ascontiguousarray(a)
            table[name] = [off, a.nbytes]
            off += a.nbytes
            arrs.append(a)
        h["blobs"] = table
        h["nbytes"] = off
        hb = json.dumps(h).encode()
        t0 = time.perf_counter()
        w = self.proc.stdin
        w.write(struct.pack("<I", len(hb)))
        w.write(hb)
        for a in arrs:
            if a.nbytes:
                w.write(memoryview(a).cast("B"))
        r = self.proc.stdout
        raw = self._read(4)
        (hl,) = struct.unpack("<I", raw)
        rh = json.loads(self._read(hl))
        n = int(rh.get("nbytes", 0))
        payload = bytearray(n)
        if n:
            mv = memoryview(payload)
            got = 0
            while got < n:
                k = r.readinto(mv[got:])
                if not k:
                    raise GpuError("gpu_server 意外退出")
                got += k
        wall = time.perf_counter() - t0
        st = self.stats[op]
        st["calls"] += 1
        st["wall_s"] += wall
        st["server_s"] += 1e-3 * float(rh.get("server_ms", 0.0))
        st["gpu_s"] += 1e-3 * float(rh.get("gpu_ms", 0.0))
        st["bytes_sent"] += off + len(hb) + 4
        st["bytes_recv"] += n + hl + 4
        for key in ("gpu_ms_prep", "gpu_ms_chamfer", "gpu_ms_finish"):
            if key in rh:
                st[key.replace("_ms", "_s")] += 1e-3 * float(rh[key])
        if not rh.get("ok"):
            raise GpuError(f"gpu_server {op}：{rh.get('error')}")
        out = {}
        for name, (o, ln) in (rh.get("blobs") or {}).items():
            out[name] = np.frombuffer(payload, np.uint8, count=ln, offset=o)
        return rh, out

    def _read(self, n):
        buf = bytearray(n)
        mv = memoryview(buf)
        got = 0
        while got < n:
            k = self.proc.stdout.readinto(mv[got:])
            if not k:
                raise GpuError("gpu_server 意外退出")
            got += k
        return bytes(buf)

    def close(self):
        try:
            self.call("quit")
        except Exception:
            pass
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


# ---------------------------------------------------------------- 视角的距离图（在 GPU 上）
class GpuSdf:
    """代替视角里的 float32 距离图数组。只支持两样：整数下标取值 sdf[rows, cols]（filter_views_by_span 用）与 nbytes。
    逻辑形状与 CPU 路径相同：左上角对齐时是 (Y0+H, X0+W)，rect 以外为 NaN。"""

    def __init__(self, gpu, vid, size, rect):
        self.gpu, self.vid = gpu, int(vid)
        self.size, self.rect = tuple(int(x) for x in size), tuple(int(x) for x in rect)
        self.shape = (self.size[1], self.size[0])
        self.dtype = np.dtype(np.float32)
        self.nbytes = 4 * self.rect[2] * self.rect[3]

    def __getitem__(self, idx):
        if isinstance(idx, tuple) and len(idx) == 2:
            rows, cols = (np.asarray(i) for i in idx)
            if rows.dtype.kind in "iu" and cols.dtype.kind in "iu" and rows.shape == cols.shape:
                return self.gpu.lookup(self.vid, cols.ravel(), rows.ravel()).reshape(rows.shape)
        raise TypeError("GPU 距离图只支持 sdf[整数行数组, 整数列数组] 取值")

    def __setitem__(self, idx, val):
        raise TypeError("GPU 距离图不能在 Python 里改；用 GpuSampler 的 apply_support_mask / recentre_support")

    def to_numpy(self):
        """整幅逻辑数组（只供核对）。"""
        out = np.full(self.shape, np.nan, np.float32)
        X0, Y0, W, H = self.rect
        out[Y0:Y0 + H, X0:X0 + W] = self.gpu.get_sdf(self.vid)
        return out


def _f64(a):
    return np.ascontiguousarray(np.asarray(a, np.float64))


class GpuSampler:
    """silhouette.GPU 用的对象。"""

    def __init__(self, log=print):
        self.log = log
        self.srv = _Server(log)
        self.put_objs = {}       # vid → 已上传的位图对象（留着引用；换了对象才重新上传）

    # ------------------------------------------------------------ 基本操作
    @property
    def stats(self):
        return {k: dict(v) for k, v in self.srv.stats.items()}

    def server_stats(self):
        return self.srv.call("stats")[0]

    def close(self):
        self.srv.close()

    def put(self, vid, rect, mask_bits, unk_bits):
        self.srv.call("put", {"vid": int(vid), "rect": [int(x) for x in rect]},
                      {"mask": np.asarray(mask_bits, np.uint8), "unk": np.asarray(unk_bits, np.uint8)})
        self.put_objs[int(vid)] = (mask_bits, unk_bits)

    def remove(self, vid):
        self.srv.call("remove", {"vid": int(vid)})
        self.put_objs.pop(int(vid), None)

    def ensure_put(self, vid, rect, mask_bits, unk_bits):
        old = self.put_objs.get(int(vid))
        if old is None or old[0] is not mask_bits or old[1] is not unk_bits:
            self.put(vid, rect, mask_bits, unk_bits)
            return True
        return False

    def build(self, items):
        """items：[{vid, size, K, T, cut: Region|None, nan: Region|None}]。一次重建这些视角的距离图，返回各视角的掩码像素数。"""
        specs, offs = [], 0
        hitems, params = [], []
        for it in items:
            h = {"vid": int(it["vid"]), "size": [int(x) for x in it["size"]], "cut": -1, "nan": -1}
            for key in ("cut", "nan"):
                reg = it.get(key)
                if reg is not None:
                    p = reg.pack()
                    h[key] = offs
                    specs.append(p)
                    offs += len(p)
            hitems.append(h)
            params.append(np.concatenate([np.asarray(it["K"], np.float64).ravel(), np.asarray(it["T"], np.float64).ravel()]))
        blobs = {"params": np.concatenate(params)}
        if specs:
            blobs["spec"] = np.concatenate(specs).astype(np.int32)
        rh, _ = self.srv.call("build", {"items": hitems}, blobs)
        return rh["areas"]

    def nan_regions(self, items):
        """items：[(vid, Region)]。"""
        specs, offs, hitems = [], 0, []
        for vid, reg in items:
            p = reg.pack()
            hitems.append({"vid": int(vid), "nan": offs})
            specs.append(p)
            offs += len(p)
        if hitems:
            self.srv.call("nan", {"items": hitems}, {"spec": np.concatenate(specs).astype(np.int32)})

    def carve_grid(self, vids, k, em, tpre, xs, ys, zs):
        """网格点 (xs[ix], ys[iy], zs[iz]) 经 tpre 变到板系，返回每点第 k 小的值（float32，看到的视角不超过 k 个时为 inf）
        与看到的视角数（int64），顺序为 (iz, ix, iy)。"""
        rh, out = self.srv.call("carve", {"vids": [int(v) for v in vids], "k": int(k), "em": int(em)},
                                {"tpre": _f64(tpre).reshape(16), "xs": _f64(xs), "ys": _f64(ys), "zs": _f64(zs)})
        kth = out["kth"].view(np.float32).copy()
        seen = out["seen"].view(np.int32).astype(np.int64)
        return kth, seen

    def carve_points(self, vids, k, em, pts):
        rh, out = self.srv.call("carve", {"vids": [int(v) for v in vids], "k": int(k), "em": int(em)}, {"pts": _f64(pts).reshape(-1)})
        return out["kth"].view(np.float32).copy(), out["seen"].view(np.int32).astype(np.int64)

    def sample(self, vids, pts, em=3):
        """板系点 pts (N,3) 在各视角的带符号距离（看不到为 NaN）与 mm/像素：两个 (len(vids), N) float32 数组。"""
        pts = _f64(pts).reshape(-1, 3)
        rh, out = self.srv.call("sample", {"vids": [int(v) for v in vids], "em": int(em)}, {"pts": pts.reshape(-1)})
        V, N = len(vids), len(pts)
        return out["val"].view(np.float32).reshape(V, N), out["mm"].view(np.float32).reshape(V, N)

    def lookup(self, vid, xs, ys):
        xy = np.stack([np.asarray(xs, np.int32), np.asarray(ys, np.int32)], axis=1)
        rh, out = self.srv.call("lookup", {"vid": int(vid)}, {"xy": xy})
        return out["val"].view(np.float32).copy()

    def get_sdf(self, vid):
        rh, out = self.srv.call("get", {"vid": int(vid)})
        X0, Y0, W, H = rh["rect"]
        return out["sdf"].view(np.float32).reshape(H, W).copy()

    # ------------------------------------------------------------ 流水线接口
    @staticmethod
    def handles(views):
        return len(views) > 0 and all(isinstance(v.get("sdf"), GpuSdf) for v in views)

    def carve_slice(self, views, T_board_from_prop, z_prop, x_rng, y_rng, step, outliers, tol_px, edge_margin_px, min_seen_frac,
                    trusted=None, trusted_spare_from=4):
        """silhouette.carve_slice 的同一结果（含可信帧规则，见 silhouette._combine_trust）。"""
        from . import silhouette as SIL
        xs, ys = SIL._slice_grid(x_rng, y_rng, step)
        kth = min(outliers, max(len(views) - 1, 0))
        if trusted is None:
            raw, n_seen = self.carve_grid([v["sdf"].vid for v in views], kth, edge_margin_px, T_board_from_prop, xs, ys, [z_prop])
        else:
            tr = np.asarray(trusted, dtype=bool)
            vu = [v["sdf"].vid for v, t in zip(views, tr) if not t]
            vt = [v["sdf"].vid for v, t in zip(views, tr) if t]
            n = len(xs) * len(ys)
            if vu:
                raw, n_seen = self.carve_grid(vu, min(outliers, len(vu) - 1), edge_margin_px, T_board_from_prop, xs, ys, [z_prop])
            else:
                raw, n_seen = np.full(n, np.inf, np.float32), np.zeros(n, np.int64)
            rt, st = self.carve_grid(vt, len(vt) // trusted_spare_from, edge_margin_px, T_board_from_prop, xs, ys, [z_prop])
            raw = np.minimum(raw, rt)
            n_seen = n_seen + st
        part = raw + np.float32(tol_px)
        part[n_seen <= max(kth, int(min_seen_frac * len(views)))] = -1.0
        part[~np.isfinite(part)] = -1.0
        shape = (len(xs), len(ys))
        return part.reshape(shape), xs, ys, n_seen.reshape(shape)

    def sample_view(self, v, Pb, edge_margin_px=3):
        val, mm = self.sample([v["sdf"].vid], Pb, edge_margin_px)
        return val[0].copy(), mm[0].copy()

    def sample_views(self, views, Pb, edge_margin_px=3):
        return self.sample([v["sdf"].vid for v in views], Pb, edge_margin_px)

    def coarse_hull_vals(self, views, T_wt, xs, ys, zs, kth):
        raw, seen = self.carve_grid([v["sdf"].vid for v in views], kth, 3, T_wt, xs, ys, zs)
        n = len(xs) * len(ys)
        return raw.reshape(len(zs), n), seen.reshape(len(zs), n)

    def apply_support_mask(self, views):
        """tabletop.apply_support_mask 的 GPU 版：各视角支撑物区域置 NaN。返回改了的视角数。"""
        items = []
        for v in views:
            reg = v.pop("support_bits", None)
            if reg is None:
                continue
            items.append((v["sdf"].vid, reg))
        self.nan_regions(items)
        return len(items)

    def recentre_support(self, views, T_wt_new, support):
        """tabletop.recentre_support 的 GPU 版（循环里的部分）：用服务端存着的切掉圆柱之前的掩码重建距离图，
        范围外与新圆柱所在的区域记为"不知道"。返回改了的视角数。"""
        items = []
        for v in views:
            rs = v.pop("support_restore", None)
            if rs is None:
                continue
            reg = support_region(v["T"], v["K"], v["size"], T_wt_new, support)
            if reg is None:
                continue
            g = v["sdf"]
            self.ensure_put(g.vid, g.rect, rs["mask"], rs["unknown"])
            items.append({"vid": g.vid, "size": v["size"], "K": v["K"], "T": v["T"], "cut": None, "nan": reg})
        if items:
            self.build(items)
        return len(items)
