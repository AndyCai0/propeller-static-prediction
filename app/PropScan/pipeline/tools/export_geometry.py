#!/usr/bin/env python3
"""导出全局几何（移植清单第 15 项）的回放记录（2026-09-25，第二阶段第三批 C，只供 Swift 回放对照）。

用逐帧增量原型（tools/incremental_reconstruct.py）按采集时间喂帧、每 10 s 输出一次（参数原样传给原型），每次输出记下
全局几何各步的输入与结果；量完支撑物半径就停止这次输出（后面的逐帧掩码与重解这一批用不到），严格收尾同样处理。
只加记录，不改原型的任何计算：各函数套上记录用的外层，原样调用、原样返回。

每次输出记下：
- 当时全部帧的位姿（live.frames[k].pose_arkit，板位姿补帧之后；float64 原始字节，没有的记 NaN）与运动模糊；
- 向内偏差与"稳定后保持"（hold_inset 的输入与结果）；关注点；
- 找桨：每次 locate_prop 的参数与结果；cached_prop_picks 的输入与返回的两端；新算的 prop_picks 每帧的四分之一分辨率掩码
  （_split 的输出，按位压缩）与这一帧的结果；
- 毂顶：hub_height_from_depth 的参数、结果，以及照原函数逐帧算出的每帧高度（只作诊断）；
- 桨高：height_by_masks 的参数与结果、cached_board_masks 返回的掩码（去重后存一次）、iPad 外形半尺寸；
- 保持：hold_place 的输入与结果；
- 支撑物：support_side_frames、measure_support_radius 的输入（Vision 掩码，去重后存一次）与结果；
- 停下时 output() 的局部量：loc、桨高、T_tw2、选中的帧、裁剪带与范围的世界坐标点等。

float64 另给 16 位十六进制位模式。大数组写进 <out>/geometry/blobs.bin，JSON 里记偏移与长度。
会话目录只读；输出写到 --out。

用法（参数与原型相同，原样传给它；不要加 --gpu，重解这一批不做）：
  PROPSCAN_BOARD_MASK_GPU=1 export_geometry.py <session_dir> --out <dir> --prop-model APC 11x5 Sport --max-frames 120
输出：<dir>/geometry/geometry.json、blobs.bin，原型自己的 log.txt、timeline.jsonl、timing.json。
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                  # tools/：incremental_reconstruct
sys.path.insert(0, str(HERE.parent))           # pipeline/：propscan
import incremental_reconstruct as IR  # noqa: E402
import cv2  # noqa: E402

cv2.setNumThreads(0)
TT = IR.TT


def hx(x):
    if x is None:
        return None
    return struct.pack(">d", float(x)).hex()


def hxa(a):
    return None if a is None else [hx(v) for v in np.asarray(a, dtype=np.float64).ravel()]


class StopOutput(Exception):
    pass


class TrapDict(dict):
    """output() 量完支撑物半径后第一次查逐帧掩码缓存时停下。"""

    def get(self, *a, **k):
        raise StopOutput()


class Blobs:
    def __init__(self, path):
        self.f = open(path, "wb")
        self.off = 0
        self.seen = {}

    def put(self, b: bytes, key=None):
        if key is not None and key in self.seen:
            return self.seen[key]
        ref = [self.off, len(b)]
        self.f.write(b)
        self.off += len(b)
        if key is not None:
            self.seen[key] = ref
        return ref

    def put_mask(self, entry):
        """(x0, y0, 按位压缩的 0/1, shape) → 去重后的记录。"""
        x0, y0, bits, shape = entry
        raw = np.ascontiguousarray(bits, dtype=np.uint8).tobytes()
        key = hashlib.sha1(raw + struct.pack("<4q", int(x0), int(y0), int(shape[0]), int(shape[1]))).hexdigest()
        ref = self.put(raw, key)
        return {"x0": int(x0), "y0": int(y0), "h": int(shape[0]), "w": int(shape[1]), "bits": ref, "sha1": key}


STATE = {"inc": None, "blobs": None, "outputs": [], "cur": None, "picks_seq": 0, "in_pick": None, "outer_half": None}


def cur():
    return STATE["cur"]


# ---------------------------------------------------------------- 每次输出
_orig_output = IR.Incremental.output
_orig_finish = IR.Incremental._finish


def _loc_rec(loc):
    if loc is None:
        return None
    return {"centre_world": hxa(loc["centre_world"]), "span_dir_world": hxa(loc["span_dir_world"]), "R_est_mm": hx(loc["R_est_mm"]),
            "n_frames": int(loc["n_frames"]), "height_above_table_mm": hx(loc.get("height_above_table_mm", 0.0)),
            "centre_spread_mm": hx(loc.get("centre_spread_mm")) if loc.get("centre_spread_mm") is not None else None,
            "method": loc.get("method")}


def _capture_locals(L, how):
    c = cur()
    keep = {}
    for name in ("h_cons", "h_top", "n_depth", "h_mask", "h_sup", "R_est", "R_cov", "half_len", "half_wid", "z_mid", "h_hull"):
        if name in L and L[name] is not None and not isinstance(L[name], (dict, list)):
            keep[name] = hx(L[name])
    for name in ("T_tw2", "T_probe", "vring_w", "hub_w", "ring_w", "core_w", "tall_w", "roi_poly", "c_mask", "d_mask", "centre"):
        if name in L and L[name] is not None:
            keep[name] = {"shape": list(np.shape(L[name])), "v": hxa(L[name])}
    for name in ("idx", "idx_h", "ok2", "loc_idx", "sharp_first"):
        if name in L and L[name] is not None:
            keep[name] = [int(k) for k in L[name]]
    if "loc" in L:
        keep["loc"] = _loc_rec(L["loc"])
    if L.get("support") is not None:
        s = L["support"]
        keep["support"] = {k: (hx(v) if isinstance(v, float) else v) for k, v in s.items()}
    if L.get("vision_crop") is not None:
        vp, zlo, zhi, vm = L["vision_crop"]
        keep["vision_crop"] = {"poly": hxa(vp), "zlo": hx(zlo), "zhi": hx(zhi), "margin": int(vm)}
    if L.get("select_info") is not None:
        keep["select_info"] = json.loads(json.dumps(L["select_info"], default=IR.jdefault))
    keep["how"] = how
    c["locals"] = keep


def finish(self, rec, L, t_out, counts0):
    _capture_locals(sys._getframe(1).f_locals, "finish")
    return _orig_finish(self, rec, L, t_out, counts0)


def output(self, t_cap, final=False, tag=None):
    STATE["inc"] = self
    STATE["cur"] = {"t_capture_s": hx(t_cap), "t": float(t_cap), "final": bool(final), "strict": bool(self.strict),
                    "n_frames": len(self.live.frames), "locate": [], "picks_calls": [], "pick_frames": [], "hub": [],
                    "height_by_masks": [], "board_masks_calls": [], "hold_place": [], "hold_inset": [], "side_frames": [],
                    "support_radius": [], "vision_calls": []}
    real_vc = self.view_cache
    self.view_cache = TrapDict()
    t0 = time.perf_counter()
    try:
        rec = _orig_output(self, t_cap, final, tag)
        cur()["stage"] = rec.get("stage")
    except StopOutput:
        tb = sys.exc_info()[2]
        L = None
        while tb is not None:
            if tb.tb_frame.f_code is _orig_output.__code__:
                L = tb.tb_frame.f_locals
            tb = tb.tb_next
        _capture_locals(L, "stop")
        rec = L["rec"]
        rec["stage"] = "stopped_after_support_radius"
        rec["output_seconds"] = time.perf_counter() - t0
        self.timeline.append(rec)
        self.last = {}          # 让原型照常做严格收尾（write_final 已换成空操作）
        cur()["stage"] = rec["stage"]
    finally:
        self.view_cache = real_vc
    c = cur()
    c["output_seconds"] = time.perf_counter() - t0
    c["rec"] = json.loads(json.dumps({k: v for k, v in rec.items() if k not in ("log",)}, default=IR.jdefault))
    STATE["outputs"].append(c)
    return rec


def write_final(self, subdir, label):
    return None


# ---------------------------------------------------------------- 位姿、模糊、偏差保持
_orig_update = IR.Incremental.update_poses


def update_poses(self, ok):
    solved, info = _orig_update(self, ok)
    n = len(self.live.frames)
    P = np.full((n, 16), np.nan)
    for k in range(n):
        W = self.live.frames[k].pose_arkit
        if W is not None:
            P[k] = np.asarray(W, np.float64).ravel()
    c = cur()
    c["poses"] = STATE["blobs"].put(P.astype("<f8").tobytes())
    c["ok"] = [int(k) for k in ok]
    c["inset_mm"] = hx(info["inset_mm"])
    c["inset_raw_mm"] = hx(info["inset_raw_mm"])
    c["n_inset_frames"] = int(info["n_inset_frames"])
    c["solved_none"] = solved is None
    return solved, info


_orig_hold_inset = IR.Incremental.hold_inset


def hold_inset(self, raw, n_vals):
    held0 = self.held["inset"]
    r = _orig_hold_inset(self, raw, n_vals)
    cur()["hold_inset"].append({"raw": hx(raw), "n_vals": int(n_vals), "held_before": hx(held0), "result": hx(r),
                                "hist_len": len(self.hold_hist["inset"])})
    return r


_orig_blur = TT.estimate_blur_px


def estimate_blur_px(session, raw_info, distance_mm):
    b = _orig_blur(session, raw_info, distance_mm)
    c = cur()
    c["blur_distance_mm"] = hx(distance_mm)
    c["blur"] = STATE["blobs"].put(np.asarray(b, "<f8").tobytes())
    return b


_orig_attention = TT.attention_point


def attention_point(session, idx, n, p0):
    x = _orig_attention(session, idx, n, p0)
    cur()["attention"] = hxa(x)
    return x


# ---------------------------------------------------------------- 找桨
_orig_locate = TT.locate_prop


def locate_prop(session, idx, n, p0, centre_guess, search_radius_mm=400.0, R_nominal_mm=None, search_height=True, fixed_height_mm=None,
                methods=("chroma", "saturation"), log=print):
    loc = _orig_locate(session, idx, n, p0, centre_guess, search_radius_mm=search_radius_mm, R_nominal_mm=R_nominal_mm,
                       search_height=search_height, fixed_height_mm=fixed_height_mm, methods=methods, log=log)
    cur()["locate"].append({"idx": [int(k) for k in idx], "n": hxa(n), "p0": hxa(p0), "centre_guess": hxa(centre_guess),
                            "search_radius_mm": hx(search_radius_mm), "R_nominal_mm": hx(R_nominal_mm), "search_height": bool(search_height),
                            "fixed_height_mm": hx(fixed_height_mm), "methods": list(methods), "result": _loc_rec(loc)})
    return loc


_orig_cached_picks = IR.Incremental.cached_prop_picks


def cached_prop_picks(self, session, idx, n, p0, centre_guess, search_radius_mm=400.0):
    out = _orig_cached_picks(self, session, idx, n, p0, centre_guess, search_radius_mm)
    idx_of = {id(session.frames[k]): k for k in idx}
    cur()["picks_calls"].append({"idx": [int(k) for k in idx], "method": TT.SPLIT_METHOD, "centre_guess": hxa(centre_guess),
                                 "search_radius_mm": hx(search_radius_mm),
                                 "picks": [{"k": idx_of[id(fr)], "e1": hxa(e1), "e2": hxa(e2)} for fr, e1, e2 in out]})
    return out


_orig_prop_picks = IR._ORIG["prop_picks"]
_orig_split = TT._split


def prop_picks_rec(session, idx, n, p0, centre_guess, search_radius_mm=400.0):
    assert len(idx) == 1
    STATE["in_pick"] = {"k": int(idx[0]), "method": TT.SPLIT_METHOD}
    try:
        r = _orig_prop_picks(session, idx, n, p0, centre_guess, search_radius_mm)
    finally:
        rec = STATE["in_pick"]
        STATE["in_pick"] = None
    rec["result"] = None if not r else {"e1": hxa(r[0][1]), "e2": hxa(r[0][2])}
    STATE["picks_seq"] += 1
    rec["seq"] = STATE["picks_seq"]
    cur()["pick_frames"].append(rec)
    return r


def split(sub_bgr, roi_s, block_px=None, ctx=None):
    m, info = _orig_split(sub_bgr, roi_s, block_px, ctx)
    p = STATE["in_pick"]
    if p is not None:
        p["shape"] = list(sub_bgr.shape[:2])
        p["block_px"] = block_px
        p["roi"] = STATE["blobs"].put(np.packbits(np.asarray(roi_s, bool)).tobytes())
        if m is None:
            p["mask"] = None
        else:
            mm = (np.asarray(m) > 0).astype(np.uint8)
            if not np.array_equal(mm, np.asarray(m)):
                p["mask_values_not_01"] = True
            p["mask"] = STATE["blobs"].put(np.packbits(mm).tobytes())
    return m, info


# ---------------------------------------------------------------- 毂顶
_orig_hub = TT.hub_height_from_depth


def hub_frames(session, idx, n, p0, centre_world, radius_mm=12.0, min_el_deg=45.0):
    """与 hub_height_from_depth 的循环体逐行相同，只是把每帧的结果也返回（诊断用）。"""
    rows = []
    for k in idx:
        fr = session.frames[k]
        if fr.pose_arkit is None or min(fr.depth_size) == 0:
            rows.append({"k": int(k), "skip": "no_pose"})
            continue
        W = fr.pose_arkit.copy()
        W[:3, 3] *= 1000.0
        cam = W[:3, 3]
        d = centre_world - cam
        el = math.degrees(math.asin(np.clip(-(d @ n) / max(np.linalg.norm(d), 1e-6), -1, 1)))
        if el < min_el_deg:
            rows.append({"k": int(k), "skip": "el", "el": hx(el)})
            continue
        T_cw = TT.cam_from_world(fr)
        fx, fy, cx, cy = fr.depth_intrinsics()
        uv, z = TT._project(centre_world[None, :], T_cw, (fx, fy, cx, cy))
        if z[0] <= 10:
            rows.append({"k": int(k), "skip": "z"})
            continue
        depth = fr.read_depth().astype(np.float64) * 1000.0
        conf = fr.read_conf()
        if conf is not None:
            depth[conf < 1] = 0.0
        h, w = depth.shape
        r = max(1.5, radius_mm * fx / z[0])
        u0, v0 = uv[0]
        us, vs = np.meshgrid(np.arange(int(u0 - r), int(u0 + r) + 1), np.arange(int(v0 - r), int(v0 + r) + 1))
        ok = ((us - u0) ** 2 + (vs - v0) ** 2 <= r * r) & (us >= 0) & (us < w) & (vs >= 0) & (vs < h)
        us, vs = us[ok], vs[ok]
        zz = depth[vs, us]
        good = (zz > 50) & (zz < 1500)
        if good.sum() < 5:
            rows.append({"k": int(k), "skip": "few", "n_good": int(good.sum()), "uv": hxa(uv[0]), "r": hx(r)})
            continue
        P = np.stack([(us[good] - cx) / fx * zz[good], (vs[good] - cy) / fy * zz[good], zz[good]], axis=1)
        Pw = P @ W[:3, :3].T + W[:3, 3]
        rows.append({"k": int(k), "val": hx(float(np.median((Pw - p0) @ n))), "n_good": int(good.sum()), "uv": hxa(uv[0]), "r": hx(r),
                     "el": hx(el)})
    return rows


def hub_height_from_depth(session, idx, n, p0, centre_world, radius_mm=12.0, min_el_deg=45.0, log=print):
    t = time.perf_counter()
    h, nd = _orig_hub(session, idx, n, p0, centre_world, radius_mm=radius_mm, min_el_deg=min_el_deg, log=log)
    dt = time.perf_counter() - t
    rows = hub_frames(session, idx, n, p0, centre_world, radius_mm, min_el_deg)
    cur()["hub"].append({"idx": [int(k) for k in idx], "n": hxa(n), "p0": hxa(p0), "centre_world": hxa(centre_world),
                         "radius_mm": hx(radius_mm), "min_el_deg": hx(min_el_deg), "h_top": hx(h), "n_depth": int(nd),
                         "seconds": dt, "frames": rows})
    return h, nd


# ---------------------------------------------------------------- 桨高
_orig_hbm = TT.height_by_masks


def height_by_masks(session, idx, loc0, n, p0, R_nominal_mm, h0, span_margin=0.4, mask_fn=None, log=print):
    if STATE["outer_half"] is None and getattr(TT.BOARD_MASKER, "scene", None) is not None:
        STATE["outer_half"] = hxa(TT.BOARD_MASKER.scene.outer_half)
    t = time.perf_counter()
    h, c, d, info = _orig_hbm(session, idx, loc0, n, p0, R_nominal_mm, h0, span_margin=span_margin, mask_fn=mask_fn, log=log)
    dt = time.perf_counter() - t
    cur()["height_by_masks"].append({"idx": [int(k) for k in idx], "loc0": _loc_rec(loc0), "n": hxa(n), "p0": hxa(p0),
                                     "R_nominal_mm": hx(R_nominal_mm), "h0": hx(h0), "span_margin": hx(span_margin),
                                     "board_mode": mask_fn is not None, "h": hx(h), "c": hxa(c), "d": hxa(d),
                                     "info": json.loads(json.dumps(info, default=IR.jdefault)),
                                     "best_cover": hx(info.get("best_cover")) if info.get("best_cover") is not None else None,
                                     "seconds_incl_masks": dt})
    return h, c, d, info


_orig_cbm = IR.Incremental.cached_board_masks


def cached_board_masks(self, session, idx, ring_w, hub_w, margin=40, log=print):
    t = time.perf_counter()
    out, failed = _orig_cbm(self, session, idx, ring_w, hub_w, margin=margin, log=log)
    dt = time.perf_counter() - t
    B = STATE["blobs"]
    cur()["board_masks_calls"].append({"idx": [int(k) for k in idx], "ring_w": hxa(ring_w), "hub_w": hxa(hub_w), "margin": int(margin),
                                       "masks": [dict(B.put_mask(e), k=int(k)) for k, e in out.items()],
                                       "failed": {str(k): str(v) for k, v in failed.items()}, "seconds": dt})
    return out, failed


# ---------------------------------------------------------------- 保持
_orig_hold_place = IR.Incremental.hold_place


def hold_place(self, loc, h_sup, have_mask):
    cur0 = self.held["place"]
    loc2, h2, rec = _orig_hold_place(self, loc, h_sup, have_mask)
    cur()["hold_place"].append({"loc_in": _loc_rec(loc), "h_in": hx(h_sup), "have_mask": bool(have_mask),
                                "held_before": None if cur0 is None else {"h": hx(cur0[0]), "c": hxa(cur0[1]), "d": hxa(cur0[2]), "r": hx(cur0[3])},
                                "loc_out": _loc_rec(loc2), "h_out": hx(h2),
                                "rec": json.loads(json.dumps(rec, default=IR.jdefault)),
                                "hist_len": len(self.hold_hist["place"])})
    return loc2, h2, rec


# ---------------------------------------------------------------- 支撑物
_orig_side = TT.support_side_frames


def support_side_frames(session, idx, T_tw, max_el_deg=50.0):
    out = _orig_side(session, idx, T_tw, max_el_deg)
    cur()["side_frames"].append({"idx": [int(k) for k in idx], "T_tw": hxa(T_tw), "max_el_deg": hx(max_el_deg), "result": [int(k) for k in out]})
    return out


_orig_msr = TT.measure_support_radius


def measure_support_radius(session, vision, T_tw, support, log=print):
    sup0 = {k: (hx(v) if isinstance(v, float) else v) for k, v in support.items()}
    t = time.perf_counter()
    r = _orig_msr(session, vision, T_tw, support, log=log)
    dt = time.perf_counter() - t
    B = STATE["blobs"]
    cur()["support_radius"].append({"vision": [dict(B.put_mask(e), k=int(k)) for k, e in vision.items()], "T_tw": hxa(T_tw),
                                    "support": sup0, "result": hx(r), "seconds": dt})
    return r


_orig_cvm = IR.Incremental.cached_vision_masks


def cached_vision_masks(self, session, idx, ring_w, hub_w, margin=60, chunk=24, log=print, kind="band"):
    t = time.perf_counter()
    out, failed = _orig_cvm(self, session, idx, ring_w, hub_w, margin=margin, chunk=chunk, log=log, kind=kind)
    cur()["vision_calls"].append({"kind": kind, "idx": [int(k) for k in idx], "ring_w": hxa(ring_w), "hub_w": hxa(hub_w),
                                  "margin": int(margin), "n_out": 0 if out is None else len(out), "seconds": time.perf_counter() - t})
    return out, failed


IR.Incremental.output = output
IR.Incremental._finish = finish
IR.Incremental.write_final = write_final
IR.Incremental.update_poses = update_poses
IR.Incremental.hold_inset = hold_inset
IR.Incremental.cached_prop_picks = cached_prop_picks
IR.Incremental.cached_board_masks = cached_board_masks
IR.Incremental.hold_place = hold_place
IR.Incremental.cached_vision_masks = cached_vision_masks
IR._ORIG["prop_picks"] = prop_picks_rec
TT._split = split
TT.estimate_blur_px = estimate_blur_px
TT.attention_point = attention_point
TT.locate_prop = locate_prop
TT.hub_height_from_depth = hub_height_from_depth
TT.height_by_masks = height_by_masks
TT.support_side_frames = support_side_frames
TT.measure_support_radius = measure_support_radius


def dump(out: Path, argv, t0):
    inc = STATE["inc"]
    rec = {"session": str(Path(inc.args.session_dir).resolve()), "argv": argv, "n_frames": len(inc.live.frames),
           "R_nom": hx(inc.R_nom), "h_phone": hx(inc.h_phone), "h_phone_at": hx(inc.h_phone_at), "outer_half": STATE["outer_half"],
           "args": {k: (v if not isinstance(v, float) else hx(v)) for k, v in vars(inc.args).items()
                    if isinstance(v, (int, float, str, bool, list, type(None)))},
           "outputs": STATE["outputs"], "elapsed_s": time.time() - t0, "blob_bytes": STATE["blobs"].off,
           "opencv_threads": cv2.getNumThreads()}
    (out / "geometry" / "geometry.json").write_text(json.dumps(rec, ensure_ascii=False, default=IR.jdefault))
    print(f"写出 {out / 'geometry'}：{len(STATE['outputs'])} 次输出，blobs {STATE['blobs'].off / 1e6:.1f} MB，用时 {time.time() - t0:.1f} s",
          flush=True)


if __name__ == "__main__":
    t0 = time.time()
    argv = sys.argv[1:]
    out = Path(argv[argv.index("--out") + 1])
    (out / "geometry").mkdir(parents=True, exist_ok=True)
    STATE["blobs"] = Blobs(out / "geometry" / "blobs.bin")
    IR.main(argv)
    STATE["blobs"].f.close()
    dump(out, argv, t0)
