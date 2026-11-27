#!/usr/bin/env python3
"""桌面板模式重建的逐帧增量原型（2026-09-24，只供试验，不接进 Mac App）。

reconstruct_tabletop.py 是等全部帧到齐后一次性算的。这里把同一套算法改成帧按时间顺序到达、边收边算：

1. 每来一帧（ingest）：读帧头、查 ARKit 追踪状态、量这一帧深度图的中位数；追踪正常的帧读灰度图检测 ArUco 标记，
   按当前的标记向内偏差解板位姿（BoardPoseEstimator.detect + solve，与 estimate 相同），另解一次不补偿的位姿作核对。
   这些逐帧记录很小（角点、位姿、残差、几个数），全程保留；画面本身不留。
2. 每隔一段采集时间（默认 10 s，--every-sec；或每 N 帧，--every-frames）输出一次当前估计（output）：
   按 reconstruct_tabletop.py 的同一套规则，在"到目前为止的帧"上重算全局量：标记向内偏差、板位姿门槛与补帧、运动模糊、
   关注点、找桨、桨高、按视角选帧、支撑物半径。需要图像的逐帧处理（找桨取点、求桨高的板判据掩码、Vision 分割、
   逐帧掩码）只对被这些规则选中、而且还没有算过的帧做一次，结果按帧缓存；已经算过的帧不再读画面。
   然后用缓存的掩码重建各视角的带符号距离图，重解叶尖、桨坐标系（步骤 5）和各站位前后缘点（步骤 6），
   写出与 compare.json 同结构的结果。
3. 缓存的图像处理结果记着算它时的几何条件（找桨用的中心、桨坐标系在画面里的位置、这一帧的位姿、标记向内偏差）。
   条件变化超过容差（--tol-mm 等）时重算这一帧；容差内沿用。
4. 结束后另做一次"严格收尾"（--no-strict 可跳过）：条件与最终值不完全相同的缓存全部重算，再解一次。
   这一次每个函数的输入都与事后一次性算相同，用来核对"算法相同、只有调用顺序不同"。

算法全部调用 propscan/ 里的原函数。本文件只做三件事：按时间顺序喂帧、缓存逐帧结果、按 reconstruct_tabletop.main
的顺序调用各步。与 reconstruct_tabletop.main 重复的只有调用顺序（本文件里标了"与 reconstruct_tabletop.py 第 N 行相同"）。

只读会话目录，不往里写任何东西；Vision 工具照旧把裁剪图写到系统临时目录。

--gpu（2026-09-24 晚加）：重解步骤 5、6 的距离图、粗外形、截面雕刻与逐帧边界线改在 Metal GPU 上算（propscan/gpu.py），
结果与 CPU 路径逐位相同；不加时与原来完全一样。

用法：
  incremental_reconstruct.py <session_dir> --out <dir> --prop-model APC 11x5 Sport [--every-sec 10] [--max-frames N] [--gpu]
板几何默认按 meta.json 生成（与 reconstruct.py 的 write_board_from_meta 相同，写到 <out>/board_from_meta.json），
也可以用 --board 指定。参数默认值与 reconstruct_tabletop.py 相同。
"""
from __future__ import annotations

import argparse
import bisect
import copy
import json
import math
import os
import resource
import sys
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

# 2026-09-24 定：这台机器上同时有别的重活，OpenCV 最多 3 个线程。这台 Mac 上的 OpenCV 用 GCD 做并行，
# GCD 后端不理会大于 0 的线程数（setNumThreads(3) 之后 getNumThreads 仍是 10），只认 0（单线程）。
# 所以设 3 不起作用时改成单线程；环境变量 PROPSCAN_CV_THREADS=default 可保留 OpenCV 的默认并行（只在机器空闲时量用时用）。
CV_THREADS_NOTE = "default"
if os.environ.get("PROPSCAN_CV_THREADS", "") != "default":
    cv2.setNumThreads(3)
    CV_THREADS_NOTE = "3"
    if cv2.getNumThreads() > 3:
        cv2.setNumThreads(0)
        CV_THREADS_NOTE = "1 (GCD 后端不支持 3，改为单线程)"

HERE = Path(__file__).resolve().parent
PIPE = HERE.parent
sys.path.insert(0, str(PIPE))
from propscan import __version__  # noqa: E402
from propscan.session import Session  # noqa: E402
from propscan import tabletop as TT  # noqa: E402
from propscan import tabletop_board as TB  # noqa: E402
from propscan import board_mask as BM  # noqa: E402
from propscan import silhouette as SIL  # noqa: E402
from propscan import visionmask as VM  # noqa: E402
from propscan import gpu as GPU  # noqa: E402
from propscan import refs as RF  # noqa: E402
from propscan import report as RP  # noqa: E402
from propscan.phone_coverage import load_phone_coverage  # noqa: E402  # 10-10 起调用但没有导入（10-25 补）
from propscan.board import BoardPoseEstimator  # noqa: E402
import reconstruct_tabletop as RTT  # noqa: E402
import reconstruct as RC  # noqa: E402

PLANE_BELOW = 15.0            # 与 reconstruct_tabletop.py 第 232 行相同（那里是函数内的局部常数）
INSET_FRAMES, INSET_MIN_MARKERS = 40, 16     # 与 tabletop_board.solve_board_poses 的默认值相同


def quiet(*a, **k):
    pass


# ---------------------------------------------------------------- 计时
class Timers:
    """按名字记每次调用的用时（秒）和这次处理了几项（帧、视角、裁剪图）。"""

    def __init__(self):
        self.rec = defaultdict(list)
        self.phase = "other"

    def add(self, name, dt, n=1):
        self.rec[name].append((float(dt), int(n)))

    @contextmanager
    def time(self, name, n=1):
        t = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, time.perf_counter() - t, n)

    @contextmanager
    def in_phase(self, phase):
        old, self.phase = self.phase, phase
        try:
            yield
        finally:
            self.phase = old

    def summary(self):
        out = {}
        for k, v in sorted(self.rec.items()):
            dts = np.array([a for a, _ in v])
            ns = np.array([b for _, b in v])
            per = dts / np.maximum(ns, 1)
            items = int(ns.sum())
            out[k] = {"calls": len(v), "items": items, "total_s": float(dts.sum()),
                      "mean_per_item_ms": 1000.0 * float(dts.sum() / max(items, 1)),
                      "median_per_call_item_ms": 1000.0 * float(np.median(per)),
                      "p95_per_call_item_ms": 1000.0 * float(np.percentile(per, 95)),
                      "max_per_call_item_ms": 1000.0 * float(per.max()),
                      "max_call_ms": 1000.0 * float(dts.max())}
        return out


TM = Timers()


def _timed(name, fn, count=None):
    """包一层计时，名字前加当前阶段。count(args, kwargs) 给出这次处理了几项。"""
    def w(*a, **k):
        t = time.perf_counter()
        r = fn(*a, **k)
        TM.add(f"{TM.phase}:{name}", time.perf_counter() - t, count(a, k) if count else 1)
        return r
    w.__wrapped__ = fn
    return w


class TimedMasker:
    """TT.BOARD_MASKER 的计时外壳：接口与 board_mask.BoardMasker 相同。"""

    def __init__(self, inner):
        self.inner = inner
        self.scene = inner.scene
        self.inset_mm = inner.inset_mm

    def __call__(self, ctx, roi_s):
        t = time.perf_counter()
        r = self.inner(ctx, roi_s)
        TM.add(f"{TM.phase}:board_masker", time.perf_counter() - t)
        return r


# 读图、Vision 小程序、带符号距离、截面雕刻与逐帧边界线：换成带计时的同一函数（模块属性替换，源文件不改）
TT.read_bgr = _timed("read_bgr_4k", TT.read_bgr)
VM.segment = _timed("vision_subprocess", VM.segment, count=lambda a, k: len(a[0]) if a else len(k.get("crops", {})))
SIL.signed_distance_px = _timed("signed_distance", SIL.signed_distance_px)
SIL.carve_slice = _timed("carve_slice", SIL.carve_slice)
SIL.chord_ends_by_median = _timed("boundary_lines", SIL.chord_ends_by_median, count=lambda a, k: len(a[0]))
_ORIG = {"prop_picks": TT.prop_picks, "_vision_masks": TT._vision_masks, "_board_masks": TT._board_masks}


# ---------------------------------------------------------------- 按时间到达的会话
class LiveSession:
    """接口与 propscan.session.Session 相同，但 frames 只含已经到达的帧（下标与完整会话相同）。
    copy_frames=True 时每帧存一份浅拷贝：板位姿替换 pose_arkit 以后，这一份仍是原始 ARKit 位姿（运动模糊、追踪状态用）。"""

    def __init__(self, sess, copy_frames=False):
        self.dir, self.meta = sess.dir, sess.meta
        self._src = sess.frames
        self._copy = copy_frames
        self.frames = []

    @property
    def route(self):
        return self.meta.get("route", "rear")

    def arrive(self, k):
        assert k == len(self.frames)
        fr = self._src[k]
        self.frames.append(copy.copy(fr) if self._copy else fr)


# ---------------------------------------------------------------- 缓存条件的比较
def pose_ctx(fr):
    T = TT.cam_from_world(fr)
    return {"cam_c": -T[:3, :3].T @ T[:3, 3], "cam_R": T[:3, :3].copy()}


def ctx_equal(a, b, tol, strict):
    """两份条件是否在容差内相同。tol: 键 → 容差（最大绝对差）；strict 时一律要求逐位相同。"""
    if a is None or b is None or set(a) != set(b):
        return False
    for key in a:
        x, y = a[key], b[key]
        if isinstance(x, (str, int, bool, tuple)) or x is None:
            if x != y:
                return False
            continue
        x, y = np.asarray(x, float), np.asarray(y, float)
        if x.shape != y.shape:
            return False
        t = 0.0 if strict else tol.get(key, 0.0)
        if t == 0.0:
            if not np.array_equal(x, y):
                return False
        elif float(np.max(np.abs(x - y))) > t:
            return False
    return True


def ctx_diff(a, b):
    """条件各项的最大绝对差，写进记录用。"""
    out = {}
    for key in a:
        if key not in b:
            continue
        x, y = a[key], b[key]
        if isinstance(x, (str, int, bool, tuple)) or x is None:
            out[key] = 0.0 if x == y else None
            continue
        x, y = np.asarray(x, float), np.asarray(y, float)
        out[key] = float(np.max(np.abs(x - y))) if x.shape == y.shape else None
    return out


def jdefault(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


def nbytes(obj):
    """缓存条目里 numpy 数组的字节数（不含 Python 对象本身的开销）。"""
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if isinstance(obj, dict):
        return sum(nbytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(nbytes(v) for v in obj)
    return 0


# ---------------------------------------------------------------- 主体
class Incremental:
    def __init__(self, args, out, log):
        self.args, self.out, self.log = args, out, log
        self.strict = False
        with TM.time("session:read_headers"):
            self.sess = Session(args.session_dir)      # 帧头（位姿、内参、时间）；实时情形下随每帧到达
        self.n_total = len(self.sess.frames)
        self.live = LiveSession(self.sess)
        self.arkit = LiveSession(self.sess, copy_frames=True)
        self.raw_info = TT.load_raw_info(self.sess)    # 追踪状态、曝光时间；实时情形下随每帧到达
        model = " ".join(args.prop_model).strip("\"' ") if args.prop_model else str(self.sess.meta.get("prop_model", ""))
        self.model = model
        self.dia_in = args.diameter_in or RTT.guess_diameter_in(model)
        self.R_nom = self.dia_in * 25.4 / 2 if self.dia_in else None
        if args.board:
            board = json.loads(Path(args.board).read_text())
            self.board_path = args.board
        else:
            self.board_path = RC.write_board_from_meta(self.sess.meta.get("board"), out, log)
            board = json.loads(Path(self.board_path).read_text())
        self.board = board
        self.estimator = BoardPoseEstimator(board, min_markers=args.board_min_markers)
        self.scene = BM.BoardScene(board, background_gray=args.board_background_gray)
        TT.BOARD_MASKER = None
        TT.SPLIT_METHOD = "auto"
        # 逐帧记录
        self.depth_med = {}        # k → 这一帧深度中位数（mm），运动模糊的距离用
        self.det = {}              # k → (角点, 编号)
        self.pnp = {}              # k → (T_cam_from_board mm, rms)，按 self.pose_inset 解
        self.rms0 = {}             # k → 不补偿向内偏差时的 rms（只作核对）
        self.inset_val = {}        # k → 这一帧的向内偏差估计（mm）
        self.pose_inset = None
        # 缓存
        self.pick_cache, self.hmask_cache, self.vis_cache, self.view_cache = {}, {}, {}, {}
        self.vis_seq = 0
        self.counts = defaultdict(int)
        self.timeline = []
        self.last = None
        # 手机端 coverage.json：板模式下手机定的桨高，定下的时刻之后才用（实时情形下这时手机才有这个值）
        self.h_phone, self.h_phone_at = None, None
        cov_data = load_phone_coverage(self.sess.dir)            # coverage.json，或手机文件夹里的，或 coverage_mac.json（2026-10-10）
        if cov_data:
            try:
                pb = cov_data.get("board") or {}
                if pb.get("prop_above_board_used_m") is not None:
                    self.h_phone = 1000.0 * float(pb["prop_above_board_used_m"])
                    self.h_phone_at = float(pb.get("settled_at_s") or 0.0)
            except Exception as e:
                log(f"  手机端 coverage.json 的板模式高度读不了：{e}")
        gp, gu = RF.guess_reference_files(model, RF.PE0_ROOT, RF.UIUC_ROOT)
        self.pe0_path = args.ref_pe0 or (str(gp) if gp else None)
        self.uiuc_path = args.ref_uiuc or (str(gu) if gu else None)
        self.pe0 = RF.load_pe0(self.pe0_path) if self.pe0_path else None
        self.uiuc = RF.load_uiuc(self.uiuc_path) if self.uiuc_path else None
        self.tol = {"cam_c": args.tol_pose_mm, "cam_R": args.tol_pose_rot, "inset": args.tol_inset_mm,
                    "centre": args.tol_centre_mm, "ring": args.tol_mm, "hub": args.tol_mm, "core": args.tol_mm}
        self.tol_probe = dict(self.tol, ring=args.tol_probe_mm, hub=args.tol_probe_mm)
        # 稳定后保持：逐次输出的估计和正在用的值
        self.hold_hist = {"inset": [], "place": []}
        self.held = {"inset": None, "place": None}

    # ------------------------------------------------------------ 每来一帧
    def ingest(self, k):
        with TM.time("frame:header"):
            self.live.arrive(k)
            self.arkit.arrive(k)
        fr, fa = self.live.frames[k], self.arkit.frames[k]
        with TM.time("frame:depth_median"):
            d = fr.read_depth()
            self.depth_med[k] = float(np.median(d[d > 0])) * 1000.0 if (d > 0).any() else None
        tr = (self.raw_info.get(fr.index) or {}).get("tracking")
        if fa.pose_arkit is None or np.allclose(fa.pose_arkit[:3, 3], 0.0) or (tr is not None and tr != "追踪正常"):
            return
        with TM.time("frame:read_gray_4k"):
            gray = fr.read_gray()
        with TM.time("frame:aruco_detect"):
            corners, ids = self.estimator.detect(gray)
        self.det[k] = (corners, ids)
        if ids:
            fr.board_detection = (corners, list(ids))
        if len(ids) >= self.estimator.min_markers:
            with TM.time("frame:pnp"):
                if self.pose_inset is not None:
                    self.pnp[k] = self.estimator.solve(corners, ids, *fr.intrinsics)
                if self.pose_inset != 0.0:
                    _, self.rms0[k] = self.estimator.solve(corners, ids, *fr.intrinsics, inset_mm=0.0)

    # ------------------------------------------------------------ 板位姿（tabletop_board.solve_board_poses 的规则，用逐帧记录重算）
    def update_poses(self, ok):
        vals = []
        for k in TB._spread_order(ok, 3 * INSET_FRAMES):          # estimate_marker_inset 的取帧顺序
            corners, ids = self.det.get(k, ([], []))
            if len(ids) < INSET_MIN_MARKERS:
                continue
            if k not in self.inset_val:
                self.inset_val[k] = self.estimator.marker_inset(corners, ids)
            s = self.inset_val[k]
            if s is not None and np.isfinite(s):
                vals.append(s)
            if len(vals) >= INSET_FRAMES:
                break
        inset = float(np.median(vals)) if len(vals) >= 5 else 0.0
        inset_raw = inset
        inset = self.hold_inset(inset_raw, len(vals))
        if inset != self.pose_inset:
            with TM.time("output:pnp_resolve_all"):
                self.estimator.set_inset(inset)
                for k, (corners, ids) in self.det.items():
                    if len(ids) >= self.estimator.min_markers:
                        self.pnp[k] = self.estimator.solve(corners, ids, *self.live.frames[k].intrinsics)
                self.counts["inset_changes"] += 1
            self.pose_inset = inset
            TT.BOARD_MASKER = TimedMasker(BM.BoardMasker(self.scene, inset_mm=inset))
        solved, rms_all = {}, []
        for k in ok:
            T, rms = self.pnp.get(k, (None, None))
            if rms is not None:
                rms_all.append(rms)
            if T is None or not np.isfinite(T).all() or rms is None or not np.isfinite(rms):
                continue
            W = np.linalg.inv(T)
            if W[2, 3] <= 0:
                continue
            W[:3, 3] /= 1000.0
            solved[k] = W
        rms_all = np.array(rms_all)
        if len(rms_all):
            med_a = float(np.median(rms_all))
            mad_a = float(1.4826 * np.median(np.abs(rms_all - med_a)))
            thr = float(min(4.0, max(2.0, med_a + 3 * mad_a)))
        else:
            thr = 2.0
        for k in list(solved):
            if self.pnp[k][1] > thr:
                del solved[k]
        info = {"inset_mm": inset, "inset_raw_mm": inset_raw, "n_inset_frames": len(vals), "max_rms_px": thr, "n_board": len(solved),
                "n_candidates": len(ok), "rms_all": rms_all}
        if not solved:
            return None, info
        anchors = sorted(solved, key=lambda a: (self.live.frames[a].t_sec, a))
        ta = [self.live.frames[a].t_sec for a in anchors]
        first = anchors[0]
        orig = lambda k: self.arkit.frames[k].pose_arkit            # noqa: E731
        board_from_arkit = solved[first] @ np.linalg.inv(orig(first))
        n_bridged = 0
        for k in ok:
            fr = self.live.frames[k]
            if k in solved:
                W = solved[k]
            else:
                i = bisect.bisect_left(ta, fr.t_sec)
                cand = [anchors[j] for j in (i - 1, i) if 0 <= j < len(anchors)]
                near = min(cand, key=lambda a: (abs(self.live.frames[a].t_sec - fr.t_sec), a))
                W = TB.bridge_pose(solved[near], orig(near), orig(k))
                n_bridged += 1
            fr.pose_arkit = W
        info.update(n_arkit_bridged=n_bridged, board_from_arkit=board_from_arkit, first_anchor=first)
        return solved, info

    # ------------------------------------------------------------ 稳定后保持（见 --hold-* 参数的说明）
    def hold_inset(self, raw, n_vals):
        """向内偏差：最近 K 次输出的估计取中位数，与正在用的值相差超过 --hold-inset-mm 才换。
        严格收尾、--no-hold、估计用的帧还不满 INSET_FRAMES 帧时直接用这次的估计。"""
        a = self.args
        if self.strict or a.no_hold:
            return raw
        hist = self.hold_hist["inset"]
        hist.append(raw)
        if len(hist) < a.hold_outputs or n_vals < INSET_FRAMES:
            self.held["inset"] = raw
            return raw
        cand = float(np.median(hist[-a.hold_outputs:]))
        if self.held["inset"] is None or abs(cand - self.held["inset"]) > a.hold_inset_mm:
            self.held["inset"] = cand
            self.counts["hold_inset_changes"] += 1
        return self.held["inset"]

    def hold_place(self, loc, h_sup, have_mask):
        """桨的位置（高度、桨心水平位置、展向）：最近 K 次输出的估计取中位数，与正在用的相比，高度差超过 --hold-height-mm、
        桨心沿展向超过 --hold-centre-mm、横向超过 --hold-lateral-mm 或展向夹角超过 --hold-dir-deg 时换成这个中位数，否则沿用。
        找桨给的半径 R_est（只定范围长圆形的大小）随位置一起换、一起保持。
        严格收尾、--no-hold、这次没有按掩码求出高度时直接用这次的估计。返回 (loc, 高度, 记录)。"""
        a = self.args
        c, d = np.asarray(loc["centre_world"], float), np.asarray(loc["span_dir_world"], float)
        rec = {"h_raw": h_sup, "centre_raw": c.tolist(), "held": False}
        if self.strict or a.no_hold or not have_mask:
            return loc, h_sup, rec
        hist = self.hold_hist["place"]
        r_est = float(loc["R_est_mm"])
        hist.append((h_sup, c, d, r_est))
        last = hist[-a.hold_outputs:]
        cur = self.held["place"]
        if len(last) < a.hold_outputs or cur is None:
            self.held["place"] = (h_sup, c, d, r_est)
            return loc, h_sup, rec
        hs = float(np.median([x[0] for x in last]))
        cs = np.median(np.array([x[1] for x in last]), axis=0)
        ds = np.sum([x[2] if x[2] @ cur[2] >= 0 else -x[2] for x in last], axis=0)
        ds = ds - (ds @ np.array([0.0, 0.0, 1.0])) * np.array([0.0, 0.0, 1.0])
        ds /= np.linalg.norm(ds)
        dh = abs(hs - cur[0])
        dxy = (cs - cur[1])[:2]
        dc = abs(float(dxy @ cur[2][:2]))                                   # 沿展向
        dl = abs(float(dxy @ np.array([-cur[2][1], cur[2][0]])))           # 横向
        da = math.degrees(math.acos(min(1.0, abs(float(ds @ cur[2])))))
        rec.update(median_diff={"h_mm": dh, "along_mm": dc, "lateral_mm": dl, "dir_deg": da})
        if dh > a.hold_height_mm or dc > a.hold_centre_mm or dl > a.hold_lateral_mm or da > a.hold_dir_deg:
            # 找桨给的半径 R_est 只用来定范围长圆形的大小（reconstruct_tabletop.py 第 309–311 行），与位置一起换、一起保持，
            # 自己不触发换值：逐次输出散布约 ±2 mm，单独跟着变时范围挪出 2 mm 容差，全部视角重算（2026-09-25 第一次运行里 5 次）
            self.held["place"] = (hs, cs, ds, float(np.median([x[3] for x in last])))
            self.counts["hold_place_changes"] += 1
            rec["changed"] = True
        h_u, c_u, d_u, r_u = self.held["place"]
        rec.update(held=True, h_used=h_u, centre_used=c_u.tolist(), R_est_raw=r_est, R_est_used=r_u)
        return dict(loc, centre_world=c_u, span_dir_world=d_u, height_above_table_mm=h_u, R_est_mm=r_u), h_u, rec

    # ------------------------------------------------------------ 带缓存的逐帧图像处理（原函数逐帧调用）
    def cached_prop_picks(self, session, idx, n, p0, centre_guess, search_radius_mm=400.0):
        out = []
        for k in idx:
            fr = session.frames[k]
            ctx = {"method": TT.SPLIT_METHOD, "centre": np.asarray(centre_guess, float), "search_mm": float(search_radius_mm),
                   "inset": self.pose_inset, **pose_ctx(fr)}
            e = self.pick_cache.get(k)
            if e is None or not ctx_equal(e["ctx"], ctx, self.tol, self.strict):
                if e is not None:
                    self.counts["picks_recomputed"] += 1
                with TM.in_phase("picks"), TM.time("picks:prop_picks_frame"):
                    r = _ORIG["prop_picks"](session, [k], n, p0, centre_guess, search_radius_mm)
                e = {"ctx": ctx, "pick": (r[0][1], r[0][2]) if r else None}
                self.pick_cache[k] = e
                self.counts["picks_computed"] += 1
            if e["pick"] is not None:
                out.append((fr, e["pick"][0], e["pick"][1]))
        return out

    def cached_board_masks(self, session, idx, ring_w, hub_w, margin=40, log=print):
        out, failed = {}, {}
        for k in idx:
            fr = session.frames[k]
            ctx = {"ring": np.asarray(ring_w, float), "hub": np.asarray(hub_w, float), "margin": int(margin),
                   "inset": self.pose_inset, **pose_ctx(fr)}
            e = self.hmask_cache.get(k)
            if e is None or not ctx_equal(e["ctx"], ctx, self.tol_probe, self.strict):
                if e is not None:
                    self.counts["height_masks_recomputed"] += 1
                with TM.in_phase("height_masks"), TM.time("height_masks:board_masks_frame"):
                    o, f = _ORIG["_board_masks"](session, [k], ring_w, hub_w, margin=margin, log=quiet)
                e = {"ctx": ctx, "entry": o.get(k), "fail": f.get(k)}
                self.hmask_cache[k] = e
                self.counts["height_masks_computed"] += 1
            if e["entry"] is not None:
                out[k] = e["entry"]
            elif e["fail"] is not None:
                failed[k] = e["fail"]
        log(f"  板判据掩码 {len(out)}/{len(idx)} 帧")
        return out, failed

    def cached_vision_masks(self, session, idx, ring_w, hub_w, margin=60, chunk=24, log=print, kind="band"):
        """与 tabletop._vision_masks 相同的返回值；缺的帧一次交给原函数（它按 chunk 张一批调 Vision 小程序）。
        kind："band" 是分桨用的裁剪带（colour_views 里调用），"tall" 是量支撑物用的高带子；两者点数相同、位置不同，分开缓存。"""
        out, failed, need, ctxs = {}, {}, [], {}
        for k in idx:
            fr = session.frames[k]
            ctx = {"ring": np.asarray(ring_w, float), "hub": np.asarray(hub_w, float), "margin": int(margin), **pose_ctx(fr)}
            ctxs[k] = ctx
            e = self.vis_cache.get((k, kind))
            if e is None or not ctx_equal(e["ctx"], ctx, self.tol, self.strict):
                need.append(k)
                if e is not None:
                    self.counts["vision_recomputed"] += 1
        if need:
            with TM.in_phase("vision"), TM.time("vision:_vision_masks_call", n=len(need)):
                o, f = _ORIG["_vision_masks"](session, need, ring_w, hub_w, margin=margin, chunk=chunk, log=quiet)
            if o is None:
                return None, {}
            for k in need:
                self.vis_seq += 1
                self.vis_cache[(k, kind)] = {"ctx": ctxs[k], "entry": o.get(k), "fail": f.get(k), "id": self.vis_seq}
                self.counts["vision_computed"] += 1
        for k in idx:
            e = self.vis_cache[(k, kind)]
            if e["entry"] is not None:
                out[k] = e["entry"]
            elif e["fail"] is not None:
                failed[k] = e["fail"]
        return out, failed

    # ------------------------------------------------------------ 逐帧掩码的缓存条目与重建
    def entry_from_view(self, v, info, ctx):
        """colour_views 给出的视角（整幅 4K 的带符号距离图）→ 缓存条目：范围外接矩形加 4 像素里的掩码与"不知道"区域，按位压缩。
        掩码是切掉支撑物圆柱之前的（support_restore），所以换了支撑物半径或位置也能重建。"""
        w, h = v["size"]
        sdf = v["sdf"]
        fin = np.isfinite(sdf)
        ys, xs = np.nonzero(fin)
        pad = 4
        X0, Y0 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
        X1, Y1 = min(w, int(xs.max()) + 1 + pad), min(h, int(ys.max()) + 1 + pad)
        if "support_restore" in v:
            restore = np.unpackbits(v["support_restore"]["mask"], count=w * h).reshape(h, w)[Y0:Y1, X0:X1]
            unknown = np.unpackbits(v["support_restore"]["unknown"], count=w * h).reshape(h, w)[Y0:Y1, X0:X1]
        else:
            restore = (sdf[Y0:Y1, X0:X1] > 0).astype(np.uint8)
            unknown = (~fin[Y0:Y1, X0:X1]).astype(np.uint8)
        return {"k": v["k"], "rect": (X0, Y0, X1 - X0, Y1 - Y0), "mask": np.packbits(restore), "unk": np.packbits(unknown),
                "info": dict(info), "had_sup": "support_restore" in v, "ctx": ctx}

    def build_view(self, e, T_tw, support):
        """缓存条目 → 与 colour_views 输出同格式的视角。支撑物圆柱按当前的半径与位置切掉；
        与 colour_views 第 1195–1249 行相同：切掉的部分当作不是物体，范围外当作不知道。

        --crop anchored（默认）：数组从画面左上角 (0, 0) 起、只在右边和下边裁掉，内参不变。取样坐标与整幅图逐位相同，
          结果与事后一次性算逐位相同；代价是数组比紧贴的裁剪大（桨在画面右下时接近整幅）。
        --crop tight：数组只取范围外接矩形加 4 像素，主点减去裁剪左上角。数学上相同，但交给 cv2.remap 的 float32 取样坐标
          舍入不同（坐标数值小了，末位不同），2026-09-24 正面数据上粗外形因此差 1 个体素（15012 对 15013），后面的结果随之小幅变化。"""
        k = e["k"]
        fr = self.live.frames[k]
        X0, Y0, W, H = e["rect"]
        fx, fy, cx, cy = fr.intrinsics
        restore = np.unpackbits(e["mask"], count=W * H).reshape(H, W)
        unknown = np.unpackbits(e["unk"], count=W * H).reshape(H, W)
        if self.args.crop == "anchored":
            r2 = np.zeros((Y0 + H, X0 + W), np.uint8)
            u2 = np.ones((Y0 + H, X0 + W), np.uint8)
            r2[Y0:, X0:] = restore
            u2[Y0:, X0:] = unknown
            restore, unknown = r2, u2
            W, H = X0 + W, Y0 + H
            K = (fx, fy, cx, cy)
        else:
            K = (fx, fy, cx - X0, cy - Y0)
        T_cw = TT.cam_from_world(fr)
        info = dict(e["info"])
        mask, sup = restore, None
        if support is not None:
            sup = TT.support_silhouette(T_cw, K, (W, H), np.linalg.inv(T_tw), support)
            info["support_masked"] = sup is not None
        if sup is not None:
            mask = restore & (1 - sup)
            info["area_px"] = int(mask.sum())
            info["touches_roi"] = False
        elif e["had_sup"]:
            info["area_px"] = int(mask.sum())
        sdf = SIL.signed_distance_px(mask)
        sdf[unknown > 0] = np.nan
        view = {"k": k, "T": T_cw, "K": K, "size": (W, H), "sdf": sdf, "info": info}
        if sup is not None:
            view["support_bits"] = np.packbits(sup)
            view["support_restore"] = ({"mask": e["mask"], "unknown": e["unk"]} if self.args.crop == "tight"
                                       else {"mask": np.packbits(restore), "unknown": np.packbits(unknown)})
        return view

    def build_views_gpu(self, entries, T_tw, support):
        """build_view 的 GPU 版（--gpu）：位图每个缓存条目只上传一次，距离图在服务端建，一次调用建完这次的全部视角。
        视角里的 "sdf" 是 gpu.GpuSdf；支撑物区域不生成整幅图，只传多边形各行的段与结构元（gpu.support_region）。
        服务端上不在这次视角里的旧视角删掉，免得占着显存。结果与 build_view 逐位相同（tools/gpu/check_gpu_sampling.py）。"""
        G = SIL.GPU
        T_wt = np.linalg.inv(T_tw)
        items, views = [], []
        n_put = 0
        for e in entries:
            k = e["k"]
            fr = self.live.frames[k]
            X0, Y0, W, H = e["rect"]
            fx, fy, cx, cy = fr.intrinsics
            if self.args.crop == "anchored":
                size, K, rect = (X0 + W, Y0 + H), (fx, fy, cx, cy), (X0, Y0, W, H)
            else:
                size, K, rect = (W, H), (fx, fy, cx - X0, cy - Y0), (0, 0, W, H)
            n_put += G.ensure_put(k, rect, e["mask"], e["unk"])
            T_cw = TT.cam_from_world(fr)
            info = dict(e["info"])
            reg = None
            if support is not None:
                reg = GPU.support_region(T_cw, K, size, T_wt, support)
                info["support_masked"] = reg is not None
            items.append({"vid": k, "size": size, "K": K, "T": T_cw, "cut": reg, "nan": None})
            view = {"k": k, "T": T_cw, "K": K, "size": size, "sdf": GPU.GpuSdf(G, k, size, rect), "info": info}
            if reg is not None:
                view["support_bits"] = reg
                view["support_restore"] = {"mask": e["mask"], "unknown": e["unk"]}
            views.append(view)
        areas = G.build(items) if items else []
        for view, it, area, e in zip(views, items, areas, entries):
            if it["cut"] is not None:
                view["info"]["area_px"] = int(area)
                view["info"]["touches_roi"] = False
            elif e["had_sup"]:
                view["info"]["area_px"] = int(area)
        keep = {e["k"] for e in entries}
        for vid in [v for v in G.put_objs if v not in keep]:
            G.remove(vid)
        self.counts["gpu_views_put"] += n_put
        if self.args.self_check:
            for e, view in list(zip(entries, views))[:3]:
                self._gpu_self_check(e, view, T_tw, support)
        return views

    def _gpu_vs_cpu(self, entries, T_tw2, R_cov, z_mid, half_len, half_wid, h_hull, support0, res_gpu, rec):
        """--gpu-check-cpu：同一批缓存条目在 CPU 上再建一次视角、再解一次步骤 5、6，与 GPU 的结果逐项比较，并在同样的负载下量 CPU 用时。
        CPU 这一遍的计时单独记（不混进 resolve:* 计时）。"""
        g = SIL.GPU
        saved = TM.rec
        TM.rec = defaultdict(list)
        SIL.GPU = None
        t0 = time.perf_counter()
        try:
            with TM.in_phase("resolve"), TM.time("resolve:build_views"):
                views = [self.build_view(e, T_tw2, support0) for e in entries]
            rec_c = {"views": {}}
            res_c = self.solve_5_to_8(views, T_tw2, R_cov, z_mid, half_len, half_wid, h_hull, support0, quiet, rec_c)
            cpu_timers = TM.summary()
        finally:
            TM.rec = saved
            SIL.GPU = g
        out = {"cpu_resolve_s": time.perf_counter() - t0, "cpu_timers": cpu_timers, "rec_cpu": rec_c,
               "both_none": res_gpu is None and res_c is None}
        if res_gpu is not None and res_c is not None:
            diffs = []
            for i, (rg, rc) in enumerate(zip(res_gpu[1], res_c[1])):
                for key in sorted(set(rg) | set(rc)):
                    x, y = rg.get(key, "<缺>"), rc.get(key, "<缺>")
                    same = (x == y) or (isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y))
                    if not same:
                        diffs.append({"row": i, "r_R": rg.get("r_R"), "key": key, "gpu": x, "cpu": y})
            fr_g, fr_c = rec.get("frame", {}), rec_c.get("frame", {})
            out.update(n_rows=[len(res_gpu[1]), len(res_c[1])], n_field_diffs=len(diffs), field_diffs=diffs[:50],
                       frame_same=json.dumps(fr_g, default=jdefault, sort_keys=True) == json.dumps(fr_c, default=jdefault, sort_keys=True),
                       summary_same=json.dumps(res_gpu[0]["summary"], default=jdefault, sort_keys=True)
                       == json.dumps(res_c[0]["summary"], default=jdefault, sort_keys=True))
        self.counts["gpu_vs_cpu_final"] = out
        del views
        self.log(f"  GPU 与 CPU 同一批视角再解一次：各站位字段不同 {out.get('n_field_diffs')} 处，桨坐标系与直径相同 {out.get('frame_same')}，"
                 f"验收汇总相同 {out.get('summary_same')}；CPU 这一遍用时 {out['cpu_resolve_s']:.1f} s")

    def _gpu_self_check(self, e, view, T_tw, support):
        """核对：GPU 建的距离图与 CPU build_view 在 rect 里逐位相同，rect 外 CPU 全是 NaN。"""
        vb = self.build_view(e, T_tw, support)
        X0, Y0, W, H = view["sdf"].rect
        ref = vb["sdf"][Y0:Y0 + H, X0:X0 + W]
        g = SIL.GPU.get_sdf(view["k"])
        same_nan = bool(np.array_equal(np.isnan(ref), np.isnan(g)))
        fin = np.isfinite(ref) & np.isfinite(g)
        dmax = float(np.max(np.abs(ref[fin] - g[fin]))) if fin.any() else 0.0
        outside = int(np.isfinite(vb["sdf"]).sum() - np.isfinite(ref).sum())
        self.counts.setdefault("gpu_self_checks", [])
        self.counts["gpu_self_checks"].append({"k": e["k"], "nan_pattern_same": same_nan, "max_abs_diff_px": dmax,
                                               "finite_outside_rect": outside,
                                               "area_same": vb["info"].get("area_px") == view["info"].get("area_px")})
        self.log(f"  GPU 核对帧 {e['k']}：GPU 距离图与 CPU build_view 在 rect 里 NaN 位置相同 {same_nan}，最大差 {dmax:.3g} 像素，"
                 f"rect 外的有限值 {outside} 个，掩码面积相同 {vb['info'].get('area_px') == view['info'].get('area_px')}")

    # ------------------------------------------------------------ 一次输出
    def output(self, t_cap, final=False, tag=None):
        a = self.args
        L = []                                        # 这次输出的日志
        lg = L.append
        t_out = time.perf_counter()
        rec = {"t_capture_s": round(t_cap, 3), "n_frames": len(self.live.frames), "final": final, "strict": self.strict}
        counts0 = dict(self.counts)
        self._tm0 = {k: len(v) for k, v in TM.rec.items()}
        self._gpu0 = SIL.GPU.stats if SIL.GPU is not None else None
        with TM.in_phase("global"), TM.time("output:global_rules"):
            ok = TT.tracked_frames(self.arkit, self.raw_info)
            rec["n_tracked"] = len(ok)
            if self.strict:
                self.log("    严格收尾：重算全局量")
            if len(ok) < 12:
                rec["stage"] = "too_few_tracked"
                return self._finish(rec, L, t_out, counts0)
            solved, pinfo = self.update_poses(ok)
            rec.update(inset_mm=pinfo["inset_mm"], max_rms_px=pinfo["max_rms_px"], n_board=pinfo["n_board"],
                       n_arkit_bridged=pinfo.get("n_arkit_bridged"))
            if solved is None:
                rec["stage"] = "no_board_pose"
                return self._finish(rec, L, t_out, counts0)
            n, p0 = np.array([0.0, 0.0, 1.0]), np.zeros(3)
            # 运动模糊：与 reconstruct_tabletop.py 第 130–136 行相同（深度中位数在帧到达时已量好）
            dm = [self.depth_med[i] for i in range(0, len(self.live.frames), max(1, len(self.live.frames) // 20))
                  if self.depth_med.get(i) is not None]
            dist = float(np.median(dm)) if dm else 250.0
            blur = TT.estimate_blur_px(self.arkit, self.raw_info, dist)
            centre = TT.attention_point(self.live, ok, n, p0)
            rec["blur_distance_mm"] = dist
            # 步骤 3：与 reconstruct_tabletop.py 第 186–224 行相同，prop_picks 换成带缓存的同一函数
            sharp_all = sorted(ok, key=lambda k: blur[k])[:max(60, len(ok) // 3)]
            sharp_first = sharp_all
            h_phone = self.h_phone if (self.h_phone is not None and t_cap >= self.h_phone_at) else None
            # 仰角按桨的高度算（2026-10-10，Andy 定，与 reconstruct_tabletop.py 相同）：手机端定下的桨高已有时用它，否则按板面
            origin = centre + h_phone * n if (h_phone is not None and not a.on_table and h_phone >= 20.0) else centre
            ang0 = TT.view_angles(self.live, sharp_all, TT.table_frame(n, origin))
            high = [k for k, an in zip(sharp_all, ang0) if an[1] >= 30.0]
            if len(high) >= 20:
                sharp_first = high
            rec["h_phone_mm"] = h_phone
            loc_idx = sorted(sharp_first)[::max(1, len(sharp_first) // 40)]
            TT.prop_picks = self.cached_prop_picks
            try:
                with TM.time("output:locate"):
                    loc = TT.locate_prop(self.live, loc_idx, n, p0, centre, R_nominal_mm=self.R_nom, search_height=not a.on_table,
                                         methods=("board",), fixed_height_mm=h_phone if not a.on_table else None, log=lg)
                    if loc is None:
                        lg("  板判据没有找到桨，改用颜色判据再找")
                        loc = TT.locate_prop(self.live, loc_idx, n, p0, centre, R_nominal_mm=self.R_nom,
                                             search_height=not a.on_table, log=lg)
            except ValueError as e:
                loc = None
                lg(f"  找桨失败：{e}")
            finally:
                TT.prop_picks = _ORIG["prop_picks"]
            if loc is None:
                rec["stage"] = "no_prop"
                return self._finish(rec, L, t_out, counts0)
            R_est = loc["R_est_mm"]
            rec["locate"] = {"n_frames": loc["n_frames"], "R_est_mm": R_est, "centre_world": loc["centre_world"].tolist(),
                             "n_loc_idx": len(loc_idx)}
            # 桨高：与 reconstruct_tabletop.py 第 233–257 行相同，_board_masks 换成带缓存的同一函数
            h_cons = float(loc.get("height_above_table_mm", 0.0))
            h_sup = h_cons
            with TM.time("output:hub_height_from_depth"):
                h_top, n_depth = TT.hub_height_from_depth(self.live, ok[::max(1, len(ok) // 200)], n, p0, loc["centre_world"], log=lg)
            h_mask, mask_info = None, {}
            # 没有手机桨高时按掩码定高在 0 到 300 mm 分窗粗搜、不管搜得多少都做（2026-10-11，与 reconstruct_tabletop.py 相同）
            full_range = h_phone is None and not a.on_table
            if full_range or h_cons > 0 or (h_top is not None and h_top >= 25.0):
                T_probe = TT.table_frame(n, loc["centre_world"], x_hint=loc["span_dir_world"])
                idx_h, _ = TT.select_frames(self.live, ok, blur, T_probe, max_frames=60, max_blur_px=a.max_blur_px, log=quiet)
                idx_h = [k for k in idx_h if TT.view_angles(self.live, [k], T_probe)[0][1] >= 15.0]
                with TM.time("output:height_by_masks"):
                    h_mask, c_mask, d_mask, mask_info = TT.height_by_masks(self.live, idx_h, loc, n, p0, self.R_nom,
                                                                           max(h_cons, (h_top or 0.0)), mask_fn=self.cached_board_masks,
                                                                           h_range=(0.0, 300.0) if full_range else None, log=lg)
                mask_info["mask_source"] = "board"
                if h_mask is not None:
                    h_sup = h_mask if h_mask >= 20.0 else 0.0
                    loc = dict(loc, centre_world=c_mask, span_dir_world=d_mask, height_above_table_mm=h_sup)
            loc, h_sup, rec["hold"] = self.hold_place(loc, h_sup, h_mask is not None and h_sup > 0)
            rec["hold"]["inset_raw_mm"] = pinfo.get("inset_raw_mm")
            R_est = loc["R_est_mm"]
            if a.prop_height_mm is not None:
                h_sup = float(a.prop_height_mm)
                c_fix = loc["centre_world"] - (loc["centre_world"] @ n - p0 @ n - h_sup) * n
                loc = dict(loc, centre_world=c_fix, height_above_table_mm=h_sup)
            rec["height"] = {"h_mask": h_mask, "h_cons": h_cons, "h_top": h_top, "n_depth": n_depth, "used": h_sup,
                             "best_cover": mask_info.get("best_cover"), "n_masks": mask_info.get("n_masks")}
            support, h_hull = None, 30.0
            origin = loc["centre_world"]
            if h_sup > 0:
                origin = loc["centre_world"] - PLANE_BELOW * n
                support = {"radius_mm": a.support_radius_mm, "z_top_mm": PLANE_BELOW, "z_bottom_mm": -(h_sup - PLANE_BELOW),
                           "forced": a.support_radius_mm is not None}
                h_hull = 30.0 + PLANE_BELOW
            T_tw2 = TT.table_frame(n, origin, x_hint=loc["span_dir_world"])
            ok2 = ok
            if a.min_elevation is not None and a.min_elevation > -90:
                ok2 = [k for k, an in zip(ok, TT.view_angles(self.live, ok, T_tw2)) if an[1] >= a.min_elevation]
            sel_log = []
            idx, select_info = TT.select_frames(self.live, ok2, blur, T_tw2, max_frames=a.max_frames, max_blur_px=a.max_blur_px,
                                                az_bin=a.view_bin_deg[0], el_bin=a.view_bin_deg[1], log=sel_log.append)
            L.extend(sel_log)
            R_cov = self.R_nom or R_est
            coverage = {"as_selected": TT.coverage_report(self.live, ok2, blur, T_tw2, R_cov, max_blur_px=select_info["blur_limit_px"],
                                                          raised=h_sup > 0)}
            rec["selection"] = {"n_selected": len(idx), "blur_limit_px": select_info["blur_limit_px"],
                                "azimuth_coverage_deg": select_info["azimuth_coverage_deg"],
                                "covered_deg": {b["name"]: b["covered_deg"] for b in coverage["as_selected"]["bands"]}}
            rec["T_tw2"] = T_tw2.tolist()
        if len(idx) < 12:
            rec["stage"] = "too_few_views_selected"
            return self._finish(rec, L, t_out, counts0)

        # 步骤 4：范围与 Vision 裁剪带，与 reconstruct_tabletop.py 相同。长度（2026-10-10 任务 I 后）按找位置得的半径与标称半径中
        # 较大的加 45 mm：10-10 00:34 找位置只得 90 到 100 mm（标称 139.7），范围比桨短，B 叶尖在范围外（reconstruct_tabletop.py --roi-radius）
        R_roi = max(R_est, self.R_nom) if self.R_nom else R_est
        if R_roi != R_est:
            L.append(f"  分割范围与粗外形范围按标称半径 {R_roi:.1f} mm 加 45 mm（找位置得的半径 {R_est:.0f} mm 比它小）")
        half_len = R_roi + 45.0
        half_wid = 0.18 * R_est + 55.0
        roi_poly = TT.capsule_polygon(half_len, half_wid)
        z_mid = PLANE_BELOW if support is not None else 6.0
        vision_crop = (TT.capsule_polygon(R_cov + 20.0, 0.16 * R_cov + 20.0), z_mid - 20.0, z_mid + 20.0, 20)
        T_wt = np.linalg.inv(T_tw2)
        vpoly, zlo, zhi, vmargin = vision_crop
        vring_w = np.concatenate([np.concatenate([vpoly, np.full((len(vpoly), 1), z)], axis=1) for z in (zlo, zhi)]) @ T_wt[:3, :3].T + T_wt[:3, 3]
        hub_w = np.array([[0.0, 0.0, 0.5 * (zlo + zhi)]]) @ T_wt[:3, :3].T + T_wt[:3, 3]
        ring = np.concatenate([np.concatenate([roi_poly, np.full((len(roi_poly), 1), z)], axis=1) for z in (0.0, h_hull)])
        ring_w = ring @ T_wt[:3, :3].T + T_wt[:3, 3]
        th = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        core_z = 4.0 if support is None else support["z_top_mm"] + 6.0
        core_w = np.stack([10.0 * np.cos(th), 10.0 * np.sin(th), np.full_like(th, core_z)], axis=1) @ T_wt[:3, :3].T + T_wt[:3, 3]
        # Vision：先把选中的帧都分好（缺的一次交给 Vision 小程序），与 colour_views 第 1070–1080 行相同的裁剪带
        vision, vision_failed = self.cached_vision_masks(self.live, idx, vring_w, hub_w, margin=vmargin)
        if vision is None:
            raise RuntimeError("Vision 分割工具不可用；这个原型只实现了 --mask-source auto 在 macOS 上的路径")
        # 支撑物半径：与 colour_views 第 1100–1115 行相同（Vision 分支）；那里在全部选中帧上量，这里也在当前选中的帧上量
        if support is not None and support.get("radius_mm") is None:
            with TM.time("output:support_radius"):
                z_low = min(zlo, support["z_top_mm"] - max(TT.SUPPORT_PROBE_BELOW_MM) - 10.0)
                tall_w = np.concatenate([np.concatenate([vpoly, np.full((len(vpoly), 1), z)], axis=1) for z in (z_low, zhi)]) @ T_wt[:3, :3].T + T_wt[:3, 3]
                side = TT.support_side_frames(self.live, idx, T_tw2)
                vis_meas, _ = self.cached_vision_masks(self.live, side, tall_w, hub_w, margin=vmargin, kind="tall") if side else (None, {})
                vis_meas = vis_meas or vision
                r_meas = TT.measure_support_radius(self.live, vis_meas, T_tw2, support, log=lg) if vis_meas else None
                support["radius_mm"] = (r_meas + 4.0) if r_meas else 35.0
                support["radius_measured_mm"] = r_meas
                lg("  支撑物半径：" + (f"由掩码量得 {r_meas:.1f} mm，加 4 mm 余量" if r_meas else "掩码里量不出来，取 35 mm"))
        rec["support_radius_mm"] = None if support is None else support["radius_mm"]
        # 逐帧掩码：缺的或条件变了的帧交给 colour_views（Vision 部分命中缓存），结果存成缓存条目
        need, vctx = [], {}
        for k in idx:
            fr = self.live.frames[k]
            ve = self.vis_cache.get((k, "band"))
            ctx = {"ring": ring_w, "core": core_w, "vision_id": ve["id"] if ve else -1, "inset": self.pose_inset, **pose_ctx(fr)}
            vctx[k] = ctx
            e = self.view_cache.get(k)
            if e is None or not ctx_equal(e["ctx"], ctx, self.tol, self.strict):
                need.append(k)
                if e is not None:
                    self.counts["views_recomputed"] += 1
                    if not self.strict:
                        d = ctx_diff(e["ctx"], ctx)
                        self.counts["views_recomputed_ring_max_mm"] = max(self.counts.get("views_recomputed_ring_max_mm", 0.0), d.get("ring") or 0.0)
        if len(need) >= 16:
            self.log(f"    t={t_cap:.1f}s：{len(need)} 帧要算逐帧掩码（Vision 已算好 {sum(1 for k in idx if (k, 'band') in self.vis_cache)} 帧）")
        TT._vision_masks = self.cached_vision_masks
        n_selfcheck = 0
        try:
            for c0 in range(0, len(need), a.view_chunk):
                chunk = need[c0:c0 + a.view_chunk]
                with TM.in_phase("views"), TM.time("views:colour_views_call", n=len(chunk)):
                    views_c, infos_c = TT.colour_views(self.live, chunk, T_tw2, roi_poly, grabcut=not a.no_grabcut, debug_dir=None,
                                                       mask_source="vision", support=support, vision_crop=vision_crop,
                                                       roi_height_mm=h_hull, log=quiet)
                by_index = {self.live.frames[k].index: k for k in chunk}
                got = set()
                vi = {v["k"]: v for v in views_c}
                for info in infos_c:
                    k = by_index[info["index"]]
                    if k in vi:
                        e = self.entry_from_view(vi[k], info, vctx[k])
                        if self.args.self_check and n_selfcheck < 3:
                            self._self_check(vi[k], e, T_tw2, support)
                            n_selfcheck += 1
                    else:
                        e = {"k": k, "skipped": info.get("skipped", "no_mask"), "info": dict(info), "ctx": vctx[k]}
                    self.view_cache[k] = e
                    got.add(k)
                    self.counts["views_computed"] += 1
                if len(need) >= 16 and (c0 // a.view_chunk) % 4 == 3:
                    self.log(f"    逐帧掩码 {min(c0 + a.view_chunk, len(need))}/{len(need)}")
                for k in chunk:
                    if k not in got:
                        self.view_cache[k] = {"k": k, "skipped": "not_returned", "info": {}, "ctx": vctx[k]}
                del views_c
        finally:
            TT._vision_masks = _ORIG["_vision_masks"]
        rec["views"] = {"n_selected": len(idx), "n_new_or_recomputed": len(need), "cache_size": len(self.view_cache)}
        if len(need) >= 16:
            self.log(f"    t={t_cap:.1f}s：逐帧掩码完成，开始重解步骤 5、6")
        with TM.in_phase("resolve"), TM.time("resolve:build_views"):
            entries = [self.view_cache[k] for k in idx if "rect" in self.view_cache[k]]
            if a.gpu:
                views = self.build_views_gpu(entries, T_tw2, support)
            else:
                views = [self.build_view(e, T_tw2, support) for e in entries]
        infos = [self.view_cache[k]["info"] for k in idx]
        rec["views"]["n_views"] = len(views)
        rec["views"]["sdf_bytes"] = int(sum(v["sdf"].nbytes for v in views))
        if len(views) < 12:
            rec["stage"] = "too_few_views_after_masks"
            return self._finish(rec, L, t_out, counts0)
        support0 = copy.deepcopy(support) if (a.gpu and a.gpu_check_cpu) else None
        res = self.solve_5_to_8(views, T_tw2, R_cov, z_mid, half_len, half_wid, h_hull, support, lg, rec)
        if a.gpu and a.gpu_check_cpu and final and not self.strict:
            self._gpu_vs_cpu(entries, T_tw2, R_cov, z_mid, half_len, half_wid, h_hull, support0, res, rec)
        if res is None:
            return self._finish(rec, L, t_out, counts0)
        compare, rows, meta_extra = res
        compare["meta"] = self.meta(len(idx), views, meta_extra, select_info, coverage, h_sup, h_cons, h_top, mask_info, support,
                                    pinfo, final, t_cap)
        rec["stage"] = "sections"
        rec["summary"] = self.summarise(compare)
        self.last = {"compare": compare, "rows": rows, "infos": infos, "loc": loc, "T_tw2": T_tw2, "idx": idx, "ok": ok, "T_pw": meta_extra["T_pw"],
                     "pinfo": pinfo, "support": support, "coverage": coverage, "h_sup": h_sup}
        if a.save_each_output:
            d = self.out / "outputs"
            d.mkdir(exist_ok=True)
            RP.write_json(d / f"compare_t{int(round(t_cap)):04d}{'_' + tag if tag else ''}.json", compare)
        return self._finish(rec, L, t_out, counts0)

    def _finish(self, rec, L, t_out, counts0):
        rec["counts_delta"] = {k: v - counts0.get(k, 0) for k, v in self.counts.items() if isinstance(v, int) and v != counts0.get(k, 0)}
        tm0 = getattr(self, "_tm0", {})
        rec["timers_delta"] = {k: {"calls": len(v) - tm0.get(k, 0), "total_s": float(sum(a for a, _ in v[tm0.get(k, 0):]))}
                               for k, v in TM.rec.items() if len(v) > tm0.get(k, 0)}
        if SIL.GPU is not None and getattr(self, "_gpu0", None) is not None:
            g0, g1 = self._gpu0, SIL.GPU.stats
            rec["gpu_delta"] = {op: {key: val - g0.get(op, {}).get(key, 0.0) for key, val in st.items()}
                                for op, st in g1.items() if st.get("calls", 0) != g0.get(op, {}).get("calls", 0)}
        rec["output_seconds"] = time.perf_counter() - t_out
        rec["log"] = L
        rec["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        self.timeline.append(rec)
        s = rec.get("summary") or {}
        self.log(f"  输出 t={rec['t_capture_s']:6.1f}s 帧 {rec['n_frames']}，{rec.get('stage')}："
                 + (f"视角 {rec['views']['n_views']}（新算 {rec['views']['n_new_or_recomputed']}），" if "views" in rec else "")
                 + (f"桨高 {rec['height']['used']:.1f} mm，" if "height" in rec else "")
                 + (f"（保持；这次估计 {rec['hold']['h_raw']:.1f} mm{'，换了' if rec['hold'].get('changed') else ''}）"
                    if rec.get("hold", {}).get("held") else "")
                 + (f"直径 {s.get('diameter_in', float('nan')):.3f} in，c/R 对 UIUC {100 * (s.get('cR_uiuc') or float('nan')):.2f}%、"
                    f"β {s.get('beta_uiuc') or float('nan'):.2f}°、可信 {s.get('n_reliable')}/{s.get('n_band')} 站，" if s else "")
                 + f"本次用时 {rec['output_seconds']:.1f} s")
        return rec

    # ------------------------------------------------------------ 步骤 5 到 8（与 reconstruct_tabletop.py 第 342–447 行、460–470 行的顺序相同）
    def solve_5_to_8(self, views, T_tw2, R_cov, z_mid, half_len, half_wid, h_hull, support, lg, rec):
        a = self.args
        with TM.in_phase("resolve"):
            with TM.time("resolve:step5_filters"):
                views = TT.filter_views_by_area(views, T_tw2, log=lg)
                views = TT.filter_views_by_span(views, T_tw2, R_cov, z_mid, log=lg)
            rec["views"]["n_after_filters"] = len(views)
            if len(views) < 12:
                rec["stage"] = "too_few_views_after_filters"
                return None
            lg("  标记板模式默认不做位姿慢漂移修正；--posefix 可强制开启")
            with TM.time("resolve:step5_coarse_hull"):
                pts2 = TT.coarse_hull(views, T_tw2, half_len, half_wid, h_max=h_hull, voxel=1.0, log=lg)
                hull_tol_px = 1.0
                for tol, frac in ((4.0, 0.12), (8.0, 0.15), (16.0, 0.20)):
                    if len(pts2) >= 200:
                        break
                    lg(f"  粗外形只有 {len(pts2)} 个点，放宽到容差 {tol:.0f} 像素、离群比例 {frac:.2f} 再试")
                    pts2 = TT.coarse_hull(views, T_tw2, half_len, half_wid, h_max=h_hull, voxel=1.0, outlier_frac=frac, tol_px=tol, log=lg)
                    hull_tol_px = tol
            if len(pts2) < 200:
                rec["stage"] = "coarse_hull_empty"
                return None
            with TM.time("resolve:step5_tips_and_frame"):
                T_pw, R_mm, align_info, (tipA, tipB, h_tip) = TT.align_from_hull(pts2, T_tw2)
                if support is not None:
                    TT.apply_support_mask(views)
                tips = TT.refine_tips(views, T_tw2, tipA, tipB, h_tip)
                tip_info = None
                if tips is not None:
                    tA, tB, tip_rec = tips
                    T_pw, R_ref = TT.shift_prop_frame(T_pw, T_tw2, tA, tB)
                    # 9-24 晚合并的"叶尖定准改线"把记录键 n_P/n_Q 改成 n_A/n_B，并新增 fallback 等
                    # n_views 与 reconstruct_tabletop.py 第 400 行相同：[n_P, n_Q]，即 [B 端, A 端]（2026-09-25 改，原来是 [A, B]）
                    tip_info = {"R_coarse_mm": R_mm, "R_refined_mm": R_ref, "spread_mm": tip_rec.get("spread_mm"),
                                "n_views": [tip_rec.get("n_P"), tip_rec.get("n_Q")],
                                "fallback": tip_rec.get("fallback"), "height_mm": tip_rec.get("height_mm"),
                                # 2026-09-26 并入改法 V8：选中的一格与各格的可用视角（height_mm 是抛物线顶点，连续值）
                                "height_rule": tip_rec.get("height_rule"), "height_grid_mm": tip_rec.get("height_grid_mm"),
                                "height_candidates": [[c["height_mm"], c["n_A"], c["n_B"]]
                                                      for c in tip_rec.get("height_candidates", [])]}
                    R_mm = R_ref
            R_measured = R_mm
            if self.R_nom and not a.measured_radius:
                R_mm = self.R_nom
            if support is not None:
                with TM.time("resolve:step5_recentre_support"):
                    hub_t = (T_tw2 @ np.linalg.inv(T_pw))[:2, 3]
                    off = float(np.linalg.norm(hub_t))
                    n_rc = TT.recentre_support(views, T_tw2, hub_t, support)
                    support["axis_offset_before_mm"] = off
                    support["axis_to_hub_mm"] = 0.0 if n_rc else off
                    support["n_views_recentred"] = n_rc
            rec["frame"] = {"R_measured_mm": R_measured, "diameter_in": 2 * R_measured / 25.4, "hull_tol_px": hull_tol_px,
                            "tip_views": None if tip_info is None else tip_info["n_views"], "T_prop_from_world": T_pw.tolist()}
            with TM.time("resolve:step6_sections"):
                h95 = align_info["hull_height_p95_mm"]
                kth = max(1, int(round(a.sil_outlier_frac * len(views))))
                rows = SIL.extract_sections(views, T_pw, R_mm, depth_mesh_prop=None, step=a.sil_step_mm, outliers=kth,
                                            tol_px=a.sil_tol_px, x_rng_default=(-1.0, h95 + 6.0), pick="largest",
                                            refine_passes=12, converge_mm=0.05, reach_mm=6.0, huber_mad=1.5, damping=0.5, carve_retry=True,
                                            min_seen_frac=0.3, init="upper", log=lg)
            for r in rows:
                r.setdefault("c_R", None)
                r.setdefault("beta_deg", None)
                r.setdefault("n_points_A", 0)
                r.setdefault("n_points_B", 0)
            RP.apply_primary(rows, "silhouette")
            for r in rows:
                r.update(RP.blade_uncertainty(r))
            tilt = [0.5 * (r["beta_deg_A_sil"] - r["beta_deg_B_sil"]) for r in rows
                    if r.get("beta_deg_A_sil") is not None and r.get("beta_deg_B_sil") is not None and 0.3 <= r["r_R"] <= 0.9]
            with TM.time("resolve:step8_compare"):
                compare = RP.build_compare(rows, self.pe0, self.uiuc)
        extra = {"R_mm": R_mm, "R_measured_mm": R_measured, "tips": tip_info, "align": align_info, "hull_tol_px": hull_tol_px,
                 "tilt": float(np.median(tilt)) if tilt else None, "n_views": len(views), "T_pw": T_pw}
        return compare, rows, extra

    def meta(self, n_sel, views, ex, select_info, coverage, h_sup, h_cons, h_top, mask_info, support, pinfo, final, t_cap):
        """与 reconstruct_tabletop.py 第 461–476 行同名的字段；只在最后一次输出补上只作诊断的几项（LiDAR 核对、畸变核对）。"""
        m = {"session_id": self.sess.meta.get("session_id"), "prop_model": self.model, "route": self.sess.route,
             "device": self.sess.meta.get("device"), "mode": "tabletop", "primary": "silhouette",
             "surface_prep": self.sess.meta.get("surface_prep", ""), "n_frames": len(self.live.frames),
             "n_frames_with_pose": n_sel, "n_frames_fused": ex["n_views"], "R_mm": ex["R_mm"], "R_measured_mm": ex["R_measured_mm"],
             "radius_source": "measured" if ex["R_mm"] == ex["R_measured_mm"] else "nominal",
             "diameter_in": 2 * ex["R_measured_mm"] / 25.4, "diameter_nominal_in": self.dia_in,
             "tips": ex["tips"], "align": ex["align"], "tilt_about_span_deg": ex["tilt"], "frame_selection": select_info,
             "coverage": coverage, "coarse_hull_tol_px": ex["hull_tol_px"], "split_method": "vision+board", "height_above_table_mm": h_sup,
             "height_by_consistency_mm": h_cons, "hub_top_by_depth_mm": h_top, "height_by_masks": mask_info, "support": support,
             "split_scores": None, "posefix": None, "grabcut": not self.args.no_grabcut, "ref_pe0": self.pe0_path, "ref_uiuc": self.uiuc_path,
             "pipeline_version": __version__, "pose_source": "board",
             "board_poses": {"n_board": pinfo["n_board"], "n_arkit_bridged": pinfo.get("n_arkit_bridged"), "max_rms_px": pinfo["max_rms_px"],
                             "min_markers": self.estimator.min_markers, "marker_edge_inset_mm": pinfo["inset_mm"], "undistort": False},
             "board_occlusion": self.scene.info(), "incremental": {"t_capture_s": t_cap, "strict": self.strict, "final": final}}
        return m

    @staticmethod
    def summarise(c):
        s = c["summary"]
        m = c["meta"]
        st = {f"{r['r_R']:.2f}": {"c_R": r["c_R_recon"], "beta": r["beta_recon"], "c_R_A": r["c_R_A_sil"], "c_R_B": r["c_R_B_sil"],
                                  "beta_A": r["beta_A_sil"], "beta_B": r["beta_B_sil"], "reliable": r["ab_reliable"]}
              for r in c["stations"]}
        return {"cR_uiuc": s["vs_uiuc"]["cR_median_abs_relerr"], "beta_uiuc": s["vs_uiuc"]["beta_median_abs_diff_deg"],
                "cR_pe0": s["vs_pe0"]["cR_median_abs_relerr"], "beta_pe0": s["vs_pe0"]["beta_median_abs_diff_deg"],
                "n_reliable": s["ab_quality"]["n_reliable_stations"], "n_band": s["ab_quality"]["n_stations"],
                "diameter_in": m["diameter_in"], "n_views": m["n_frames_fused"], "stations": st}

    def _self_check(self, v, e, T_tw2, support):
        """核对：缓存条目重建出的带符号距离图与 colour_views 给出的整幅图在裁剪范围里是否逐位相同。"""
        X0, Y0, W, H = e["rect"]
        vb = self.build_view(e, T_tw2, support)
        ref = v["sdf"][Y0:Y0 + H, X0:X0 + W] if self.args.crop == "tight" else v["sdf"][:Y0 + H, :X0 + W]
        same_nan = bool(np.array_equal(np.isnan(ref), np.isnan(vb["sdf"])))
        fin = np.isfinite(ref)
        dmax = float(np.max(np.abs(ref[fin] - vb["sdf"][fin]))) if fin.any() else 0.0
        outside_finite = int(np.isfinite(v["sdf"]).sum() - fin.sum())
        self.counts.setdefault("self_checks", [])
        self.counts["self_checks"].append({"k": e["k"], "nan_pattern_same": same_nan, "max_abs_diff_px": dmax,
                                           "finite_outside_crop": outside_finite})
        self.log(f"  核对帧 {e['k']}：重建的距离图与 colour_views 的整幅图在裁剪范围里 NaN 位置相同 {same_nan}，"
                 f"最大差 {dmax:.3g} 像素，裁剪范围外的有限值 {outside_finite} 个")

    # ------------------------------------------------------------ 最后一次输出之后：写文件
    def write_final(self, subdir, label):
        d = self.out / subdir
        d.mkdir(parents=True, exist_ok=True)
        if self.last is None:
            return None
        c, rows = self.last["compare"], self.last["rows"]
        # 只作诊断的两项，与 reconstruct_tabletop.py 相同的函数，只在最后算一次
        ok = self.last["ok"]
        try:
            nl, pl, li = TT.fit_table_plane(self.live, ok, log=quiet)
            li.pop("angle_to_gravity_deg", None)
            nz = np.array([0.0, 0.0, 1.0])
            c["meta"]["table_plane"] = {"source": "board", "normal_world": nz.tolist(), "point_world_mm": [0.0, 0.0, 0.0],
                                        "lidar_check": {"normal_angle_deg": float(np.degrees(np.arccos(np.clip(nl @ nz, -1, 1)))),
                                                        "height_at_board_origin_mm": float(nl @ pl / nl[2]) if abs(nl[2]) > 1e-6 else None,
                                                        "fit": li}}
        except Exception as e:
            c["meta"]["table_plane"] = {"source": "board", "lidar_check": {"unavailable": str(e)}}
        RP.write_json(d / "compare.json", c)
        RP.write_sections_csv(d / "sections.csv", rows)
        RP.write_plots(d, c, title=f"{self.model} / tabletop incremental ({label})")
        RP.write_json(d / "tabletop_masks.json", self.last["infos"])
        RP.write_json(d / "alignment.json", {"T_prop_from_world": self.last["T_pw"].tolist(),
                                             "R_mm": c["meta"]["R_mm"], "R_measured_mm": c["meta"]["R_measured_mm"], "mode": "tabletop"})
        return d

    def memory_report(self):
        per_frame = {"det_corners": sum(sum(x.nbytes for x in c) for c, _ in self.det.values()),
                     "det_ids": sum(8 * len(i) for _, i in self.det.values()),
                     "pnp": sum((T.nbytes if T is not None else 0) + 8 for T, _ in self.pnp.values()),
                     "rms0": 8 * len(self.rms0), "depth_med": 8 * len(self.depth_med), "inset_val": 8 * len(self.inset_val)}
        n_fr = len(self.live.frames)
        views = [e for e in self.view_cache.values() if "rect" in e]
        view_bytes = [nbytes(e["mask"]) + nbytes(e["unk"]) for e in views]
        crop_px = [e["rect"][2] * e["rect"][3] for e in views]
        vis_bytes = [nbytes(e["entry"]) for e in self.vis_cache.values() if e["entry"] is not None]
        hm_bytes = [nbytes(e["entry"]) for e in self.hmask_cache.values() if e["entry"] is not None]
        return {"n_frames": n_fr, "per_frame_record_bytes_total": per_frame, "per_frame_record_bytes_mean": sum(per_frame.values()) / max(n_fr, 1),
                "n_view_cache": len(views), "view_cache_bytes_total": int(sum(view_bytes)),
                "view_cache_bytes_mean": float(np.mean(view_bytes)) if views else None,
                "view_crop_px_mean": float(np.mean(crop_px)) if views else None,
                "sdf_float32_bytes_if_kept_mean": 4.0 * float(np.mean(crop_px)) if views else None,
                "n_vision_cache": len(vis_bytes), "vision_cache_bytes_total": int(sum(vis_bytes)),
                "n_height_mask_cache": len(hm_bytes), "height_mask_cache_bytes_total": int(sum(hm_bytes)),
                "n_pick_cache": len(self.pick_cache), "pick_cache_bytes_total": 32 * len(self.pick_cache),
                "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
                "gpu_server": SIL.GPU.server_stats() if SIL.GPU is not None else None}


# ---------------------------------------------------------------- 入口
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--board", help="板几何 json；不写时按 meta.json 生成（与 reconstruct.py 相同）")
    ap.add_argument("--board-min-markers", type=int, default=4)
    ap.add_argument("--board-background-gray", type=float, default=None)
    ap.add_argument("--prop-model", nargs="+", default=None)
    ap.add_argument("--diameter-in", type=float, default=None)
    ap.add_argument("--ref-pe0", default=None)
    ap.add_argument("--ref-uiuc", default=None)
    ap.add_argument("--max-frames", type=int, default=120, help="按视角选用的帧数上限（与 reconstruct_tabletop.py 同名参数相同）")
    ap.add_argument("--max-blur-px", type=float, default=8.0)
    ap.add_argument("--no-grabcut", action="store_true")
    ap.add_argument("--sil-step-mm", type=float, default=0.1)
    ap.add_argument("--sil-outlier-frac", type=float, default=0.05)
    ap.add_argument("--sil-tol-px", type=float, default=1.0)
    ap.add_argument("--measured-radius", action="store_true")
    ap.add_argument("--on-table", action="store_true")
    ap.add_argument("--prop-height-mm", type=float, default=None)
    ap.add_argument("--view-bin-deg", type=float, nargs=2, default=[10.0, 8.0])
    ap.add_argument("--min-elevation", type=float, default=15.0)
    ap.add_argument("--support-radius-mm", type=float, default=None)
    # 增量版本自己的参数
    ap.add_argument("--every-sec", type=float, default=10.0, help="每隔多少秒采集时间输出一次当前估计（默认 10）")
    ap.add_argument("--every-frames", type=int, default=None, help="改为每 N 帧输出一次")
    ap.add_argument("--stop-after-frames", type=int, default=None, dest="max_frames_in", help="调试用：只喂前 N 帧")
    ap.add_argument("--tol-mm", type=float, default=2.0, help="缓存条件的容差：范围、裁剪带、毂的位置（mm，默认 2）")
    ap.add_argument("--tol-centre-mm", type=float, default=5.0, help="找桨取点时搜索圈中心的容差（mm，默认 5）")
    ap.add_argument("--tol-pose-mm", type=float, default=1.0, help="帧位姿（相机中心）的容差（mm，默认 1）")
    ap.add_argument("--tol-pose-rot", type=float, default=0.003, help="帧位姿旋转矩阵元素的容差（默认 0.003，约 0.17°）")
    ap.add_argument("--tol-inset-mm", type=float, default=0.02, help="标记向内偏差的容差（mm，默认 0.02）")
    ap.add_argument("--tol-probe-mm", type=float, default=10.0,
                    help="求桨高用的板判据掩码：裁剪带与毂位置的容差（mm，默认 10）。这个裁剪带在桨四周留 45 mm 以上，"
                         "掩码只取与毂相连的一块，挪 10 mm 不改变掩码里的桨")
    # 稳定后保持（2026-09-25）：向内偏差与桨的位置（高度、桨心水平位置、展向）逐次输出的估计有几毫米的散布，
    # 每次按新估计换，裁剪带就挪出 2 mm 容差，120 个视角全部重算。改为：最近 K 次输出的估计取中位数，
    # 与正在用的值相差超过下面的门槛才换成这个中位数，否则沿用。严格收尾不受影响（照旧用全部帧重新定）。
    ap.add_argument("--no-hold", action="store_true", help="不用稳定后保持，每次输出都按当前估计（改动前的做法，供对照）")
    ap.add_argument("--hold-outputs", type=int, default=3, help="取最近几次输出的估计的中位数（默认 3，即 30 s 采集）")
    ap.add_argument("--hold-inset-mm", type=float, default=0.03,
                    help="向内偏差的门槛（mm，默认 0.03）：偏差差 0.27 mm 时相机中心差约 0.66 mm，差 0.03 mm 只差约 0.07 mm，不到位姿容差 1 mm 的十分之一")
    ap.add_argument("--hold-height-mm", type=float, default=2.0,
                    help="桨高的门槛（mm，默认 2）：与缓存对裁剪带的容差 --tol-mm 相同，保持的值与当前估计之差不超过缓存本来就接受的量")
    ap.add_argument("--hold-centre-mm", type=float, default=6.0,
                    help="桨心沿展向的门槛（mm，默认 6）：逐次估计沿展向散布约 ±5 mm；Vision 裁剪带在叶尖外留 20 mm，6 mm 以内仍留 14 mm；"
                         "展向线筛选在两叶 0.3 到 0.85 R 上取点，沿展向挪几毫米不影响")
    ap.add_argument("--hold-lateral-mm", type=float, default=2.0,
                    help="桨心横向（垂直于展向）的门槛（mm，默认 2）：展向线筛选直接受横向偏差影响（容差 6 mm），与 --tol-mm 相同取 2")
    ap.add_argument("--hold-dir-deg", type=float, default=1.0, help="展向的门槛（度，默认 1）：叶尖处约 2.4 mm")
    ap.add_argument("--crop", choices=["anchored", "tight"], default="anchored",
                    help="重解时各视角的距离图怎么裁：anchored 从画面左上角起裁（与事后一次性算逐位相同），tight 紧贴范围（省内存，取样坐标舍入不同）")
    ap.add_argument("--view-chunk", type=int, default=8, help="逐帧掩码一次交给 colour_views 几帧（只影响内存）")
    ap.add_argument("--no-strict", action="store_true", help="不做严格收尾")
    ap.add_argument("--self-check", action="store_true", help="核对前 3 个缓存条目重建的距离图与整幅图相同")
    ap.add_argument("--save-each-output", action="store_true", help="每次输出都写一份 compare.json 到 outputs/")
    ap.add_argument("--gpu", action="store_true",
                    help="重解步骤 5、6 的距离图、粗外形、截面雕刻、逐帧边界线在 Metal GPU 上算（propscan/gpu.py，"
                         "服务端 tools/gpu/gpu_server.swift）；结果与 CPU 路径逐位相同。--self-check 时另核对前 3 个视角的距离图")
    ap.add_argument("--gpu-check-cpu", action="store_true",
                    help="与 --gpu 一起用：最后一次输出（不含严格收尾）之后，同一批视角在 CPU 上再建一次、再解一次步骤 5、6，逐项比较并量 CPU 用时")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sess_dir = Path(args.session_dir).resolve()
    if out.resolve() == sess_dir or sess_dir in out.resolve().parents:
        raise SystemExit("输出目录不能在会话目录里（会话目录只读）")
    log_f = open(out / "log.txt", "w")
    t0 = time.time()

    def log(msg):
        line = f"[{time.time() - t0:8.1f}s] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    log(f"逐帧增量重建：{sess_dir}，输出 {out}；参数 {' '.join(sys.argv[1:])}")
    log(f"  线程：OpenCV {cv2.getNumThreads()}（{CV_THREADS_NOTE}），OPENBLAS_NUM_THREADS={os.environ.get('OPENBLAS_NUM_THREADS')}，"
        f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}")
    if args.gpu:
        SIL.GPU = GPU.GpuSampler(log=log)
        h = SIL.GPU.srv.hello
        log(f"  GPU：{h.get('device')}，着色器运行时编译 {h.get('compile_s', 0):.2f} s，倒角距离每线程组 {h.get('chamfer_threads')} 线程")
    inc = Incremental(args, out, log)
    inc.n_total = len(inc.sess.frames) if not args.max_frames_in else min(args.max_frames_in, len(inc.sess.frames))
    t_first = inc.sess.frames[0].t_sec
    log(f"  会话 {inc.sess.meta.get('session_id')}，型号 {inc.model}，标称直径 {inc.dia_in} in，帧数 {len(inc.sess.frames)}，"
        f"本次喂 {inc.n_total} 帧；手机端桨高 {inc.h_phone} mm（{inc.h_phone_at} s 起可用）")
    next_t = args.every_sec
    last_out_k = -1
    t_ingest = time.time()
    for k in range(inc.n_total):
        inc.ingest(k)
        t_cap = inc.live.frames[k].t_sec - t_first
        due = (args.every_frames and (k + 1) % args.every_frames == 0) or (not args.every_frames and t_cap >= next_t)
        if due:
            inc.output(t_cap)
            last_out_k = k
            while next_t <= t_cap:
                next_t += args.every_sec
    if last_out_k != inc.n_total - 1:
        inc.output(inc.live.frames[-1].t_sec - t_first, final=True)
    else:
        inc.timeline[-1]["final"] = True
    log(f"  增量部分完成，用时 {time.time() - t_ingest:.1f} s")
    d_final = inc.write_final("final", "incremental")
    results = {"final": inc.timeline[-1].get("summary")}
    mem_final = inc.memory_report()
    if not args.no_strict and inc.last is not None:
        log("  严格收尾：条件与最终值不完全相同的缓存全部重算")
        inc.strict = True
        t_s = time.time()
        inc.output(inc.live.frames[-1].t_sec - t_first, final=True, tag="strict")
        log(f"  严格收尾完成，用时 {time.time() - t_s:.1f} s")
        inc.write_final("strict", "strict")
        results["strict"] = inc.timeline[-1].get("summary")
    # 汇总写出
    with open(out / "timeline.jsonl", "w") as f:
        for r in inc.timeline:
            f.write(json.dumps(r, ensure_ascii=False, default=jdefault) + "\n")
    counts = {k: v for k, v in inc.counts.items()}
    RP.write_json(out / "timing.json", {"timers": TM.summary(), "counts": counts, "memory_after_incremental": mem_final,
                                        "memory_after_strict": inc.memory_report(), "elapsed_s": time.time() - t0,
                                        "opencv_threads": cv2.getNumThreads(), "opencv_threads_note": CV_THREADS_NOTE,
                                        "env_threads": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")},
                                        "gpu": ({"client": SIL.GPU.stats, "server": SIL.GPU.server_stats(), "hello": SIL.GPU.srv.hello}
                                                if SIL.GPU is not None else None)})
    if SIL.GPU is not None:
        SIL.GPU.close()
    log(f"完成，用时 {time.time() - t0:.1f} s")
    log_f.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
