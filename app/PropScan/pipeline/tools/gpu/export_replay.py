"""export_views.py --replay 的实现（2026-09-25，第二阶段第一批：Swift 重解的回放数据与 Python 重解的逐步记录）。

只加记录，不改任何计算：
- 换掉 Incremental.solve_5_to_8：先把这次重解的输入（各视角的位图、K、T、尺寸、全局几何、参照表）写成 Swift 能直接读的文件，
  再调用原来的 solve_5_to_8，调用期间给下面这些函数套上记录用的外层（调用原函数、原样返回）：
  tabletop.filter_views_by_area / filter_views_by_span / coarse_hull / align_from_hull / apply_support_mask /
  refine_tips / shift_prop_frame / recentre_support，silhouette.carve_slice / _pick_contour / chord_ends_by_median /
  extract_sections。
- 各视角的距离图只记 SHA-256（rect 里的 float32，NaN 统一成 0x7fc00000），前 sdf_keep 个另存原始字节。

输出（<out>/export/replay/）：
- replay.json：视角与全局几何；float64 的量另给十六进制位模式（键名后缀 _hex），Swift 端按位读回。
- bits.bin：各视角的掩码与"不知道"位图（np.packbits，rect 大小）依次拼接，replay.json 里记偏移与长度。
- regions.bin：支撑物区域（gpu.Region.pack，int32 小端），初建一份、圆柱挪位一份。
- trace.json、trace.bin：Python 这一次重解的逐步记录（bin 里是粗外形的点、截面雕刻的场、外包轮廓等数组）。
- sdf_<n>.f32：前 sdf_keep 个视角 rect 里的距离图。
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import struct
import time
from pathlib import Path

import numpy as np

from propscan import gpu as GPU
from propscan import silhouette as SIL
from propscan import tabletop as TT

CANON_NAN = np.uint32(0x7FC00000)


def hx(x):
    """float64 的位模式（16 位十六进制）。"""
    return "%016x" % struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def hxa(a):
    return [hx(v) for v in np.asarray(a, np.float64).ravel()]


def sdf_hash(a):
    a = np.ascontiguousarray(np.asarray(a, np.float32)).copy()
    u = a.view(np.uint32)
    u[np.isnan(a)] = CANON_NAN
    return hashlib.sha256(a.tobytes()).hexdigest()


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        if f != f or f in (float("inf"), float("-inf")):
            return None
        return f
    return o


def hex_floats(o):
    """结果字典里的浮点数另给一份十六进制（同结构，浮点换成字符串）。"""
    if isinstance(o, dict):
        return {str(k): hex_floats(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [hex_floats(v) for v in o]
    if isinstance(o, np.ndarray):
        return hex_floats(o.tolist())
    if isinstance(o, (np.floating, float)):
        return hx(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


class Blob:
    def __init__(self, path):
        self.f = open(path, "wb")
        self.off = 0

    def add(self, arr):
        b = np.ascontiguousarray(arr).tobytes()
        o = self.off
        self.f.write(b)
        self.off += len(b)
        return [o, len(b)]

    def close(self):
        self.f.close()


S = {"tr": None, "rects": {}, "blob": None, "rblob": None, "stage": None}


def _rect_sdf(v):
    X0, Y0, W, H = S["rects"][int(v["k"])]
    return v["sdf"][Y0:Y0 + H, X0:X0 + W]


def _hashes(views):
    return {str(int(v["k"])): sdf_hash(_rect_sdf(v)) for v in views}


def _wrap(mod, name, post, pre=None):
    orig = getattr(mod, name)
    sig = inspect.signature(orig)

    def w(*a, **k):
        if S["tr"] is None:
            return orig(*a, **k)
        ba = sig.bind(*a, **k)
        ba.apply_defaults()
        ctx = pre(ba.arguments) if pre else None
        t0 = time.perf_counter()
        out = orig(*a, **k)
        dt = time.perf_counter() - t0
        post(ba.arguments, out, ctx, dt)
        return out

    w.__wrapped_orig__ = orig
    setattr(mod, name, w)


# ---------------------------------------------------------------- 各函数的记录
def _post_area(A, out, ctx, dt):
    S["tr"]["filter_area"] = {"in": [int(v["k"]) for v in A["views"]], "out": [int(v["k"]) for v in out],
                              "low": A["low"], "high": A["high"], "sec": dt}


def _post_span(A, out, ctx, dt):
    cov = {str(int(v["k"])): v["info"].get("span_cover") for v in A["views"]}
    S["tr"]["filter_span"] = {"in": [int(v["k"]) for v in A["views"]], "out": [int(v["k"]) for v in out],
                              "cover": jsonable(cov), "cover_hex": hex_floats(cov),
                              "R_mm_hex": hx(A["R_mm"]), "z_mid_hex": hx(A["z_mid_mm"]), "sec": dt}


def _post_hull(A, out, ctx, dt):
    S["tr"].setdefault("coarse_hull", []).append({
        "n_views": len(A["views"]), "half_length_hex": hx(A["half_length"]), "half_width_hex": hx(A["half_width"]),
        "h_max": A["h_max"], "voxel": A["voxel"], "outlier_frac": A["outlier_frac"], "tol_px": A["tol_px"],
        "n_pts": int(len(out)), "pts": S["blob"].add(np.asarray(out, np.float64)), "sec": dt})


def _post_align(A, out, ctx, dt):
    T_pw, R, info, (tipA, tipB, h) = out
    S["tr"]["align"] = {"T_pw_hex": hxa(T_pw), "R_hex": hx(R), "info": jsonable(info), "info_hex": hex_floats(info),
                        "tipA_hex": hxa(tipA), "tipB_hex": hxa(tipB), "h_tip_hex": hx(h), "sec": dt}


def _post_apply(A, out, ctx, dt):
    S["tr"]["apply_support_mask"] = {"n": int(out), "hash": _hashes(A["views"]), "sec": dt}


def _pre_tips(A):
    S["stage"] = "tips"


def _post_tips(A, out, ctx, dt):
    S["stage"] = None
    tA, tB, rec = out
    S["tr"]["refine_tips"] = {"tipA_hex": hxa(tA), "tipB_hex": hxa(tB), "rec": jsonable(rec), "rec_hex": hex_floats(rec),
                              "in_tipA_hex": hxa(A["tipA_xy"]), "in_tipB_hex": hxa(A["tipB_xy"]), "in_h_hex": hx(A["height_mm"]),
                              "sec": dt}


def _post_shift(A, out, ctx, dt):
    T_pw, R = out
    S["tr"]["shift_prop_frame"] = {"T_pw_hex": hxa(T_pw), "R_hex": hx(R), "sec": dt}


def _pre_recentre(A):
    T_shift = np.eye(4)
    T_shift[:2, 3] = np.asarray(A["hub_xy"], float)[:2]
    T_wt_new = np.linalg.inv(A["T_tw"]) @ T_shift
    regs = {}
    for v in A["views"]:
        if "support_restore" not in v:
            continue
        reg = GPU.support_region(v["T"], v["K"], v["size"], T_wt_new, A["support"])
        regs[str(int(v["k"]))] = None if reg is None else S["rblob"].add(reg.pack().astype("<i4"))
    return {"T_wt_new": T_wt_new, "regs": regs, "had_restore": [int(v["k"]) for v in A["views"] if "support_restore" in v]}


def _post_recentre(A, out, ctx, dt):
    S["tr"]["recentre_support"] = {"hub_xy_hex": hxa(np.asarray(A["hub_xy"], float)[:2]), "T_wt_new_hex": hxa(ctx["T_wt_new"]),
                                   "n": int(out), "regions": ctx["regs"], "had_restore": ctx["had_restore"],
                                   "hash": _hashes(A["views"]), "sec": dt}


def _post_chord(A, out, ctx, dt):
    rec = {"stage": S["stage"], "n_views": len(A["views"]), "T_hex": hxa(A["T_board_from_prop"]), "z_hex": hx(A["z_prop"]),
           "P_hex": hxa(A["P_xy"]), "Q_hex": hxa(A["Q_xy"]), "reach_mm_hex": hx(A["reach_mm"]), "ds": A["ds"], "h_mm": A["h_mm"],
           "min_slope": A["min_slope"], "min_views": A["min_views"], "from_outside": bool(A["from_outside"]),
           "huber_mm": A["huber_mm"], "huber_mad": A["huber_mad"], "partial": bool(A["partial"]),
           "out": jsonable(out), "out_hex": hex_floats(out), "sec": dt}
    S["tr"].setdefault("chord", []).append(rec)


def _post_carve(A, out, ctx, dt):
    field, xs, ys, n_seen = out
    rec = {"n_views": len(A["views"]), "T_hex": hxa(A["T_board_from_prop"]), "z_hex": hx(A["z_prop"]),
           "x_rng_hex": hxa(A["x_rng"]), "y_rng_hex": hxa(A["y_rng"]), "step": A["step"], "outliers": int(A["outliers"]),
           "tol_px": A["tol_px"], "edge_margin_px": A["edge_margin_px"], "min_seen_frac": A["min_seen_frac"],
           "shape": list(field.shape), "xs0_hex": hx(xs[0]), "ys0_hex": hx(ys[0]),
           "field": S["blob"].add(np.asarray(field, "<f4")), "n_seen": S["blob"].add(np.asarray(n_seen, "<i4")),
           "field_hash": sdf_hash(field), "n_pos": int((field > 0).sum()), "sec": dt}
    S["tr"].setdefault("carve", []).append(rec)


def _post_contour(A, out, ctx, dt):
    rec = {"largest": bool(A["largest"]), "seed_hex": hxa(A["seed_xy"]), "n": None if out is None else int(len(out)),
           "pts": None if out is None else S["blob"].add(np.asarray(out, "<f8")), "sec": dt}
    S["tr"].setdefault("contour", []).append(rec)


def _pre_sections(A):
    S["stage"] = "sections"


def _post_sections(A, out, ctx, dt):
    S["stage"] = None
    S["tr"]["sections"] = {"rows": jsonable(out), "rows_hex": hex_floats(out), "T_pw_hex": hxa(A["T_prop_from_board"]),
                           "R_hex": hx(A["R"]), "sec": dt}


def install(IR, state):
    _wrap(TT, "filter_views_by_area", _post_area)
    _wrap(TT, "filter_views_by_span", _post_span)
    _wrap(TT, "coarse_hull", _post_hull)
    _wrap(TT, "align_from_hull", _post_align)
    _wrap(TT, "apply_support_mask", _post_apply)
    _wrap(TT, "refine_tips", _post_tips, _pre_tips)
    _wrap(TT, "shift_prop_frame", _post_shift)
    _wrap(TT, "recentre_support", _post_recentre, _pre_recentre)
    _wrap(SIL, "chord_ends_by_median", _post_chord)
    _wrap(SIL, "carve_slice", _post_carve)
    _wrap(SIL, "_pick_contour", _post_contour)
    _wrap(SIL, "extract_sections", _post_sections, _pre_sections)
    orig_solve = state["orig_solve"]
    keep = int(state.get("sdf_keep", 3))

    def solve_replay(self, views, T_tw2, R_cov, z_mid, half_len, half_wid, h_hull, support, lg, rec):
        d = self.out / "export" / "replay"
        d.mkdir(parents=True, exist_ok=True)
        if self.args.crop != "anchored":
            raise SystemExit("--replay 只支持 --crop anchored")
        bits = Blob(d / "bits.bin")
        S["rblob"] = Blob(d / "regions.bin")
        S["blob"] = Blob(d / "trace.bin")
        T_wt = np.linalg.inv(T_tw2)
        vmeta = []
        for n, v in enumerate(views):
            e = self.view_cache[v["k"]]
            X0, Y0, W, H = (int(x) for x in e["rect"])
            S["rects"][int(v["k"])] = (X0, Y0, W, H)
            fr = self.live.frames[v["k"]]
            sdf = v["sdf"]
            rs = sdf[Y0:Y0 + H, X0:X0 + W]
            outside = int(np.isfinite(sdf).sum() - np.isfinite(rs).sum())
            reg = None
            if support is not None:
                r = GPU.support_region(v["T"], v["K"], v["size"], T_wt, support)
                if r is not None:
                    reg = S["rblob"].add(r.pack().astype("<i4"))
                    # 核对：Region 画成整幅图与 build_view 用的 support_silhouette 相同
                    w, h = v["size"]
                    same = bool(np.array_equal(r.to_mask((w, h)),
                                               np.unpackbits(v["support_bits"], count=w * h).reshape(h, w))) if "support_bits" in v else None
                else:
                    same = "support_bits" not in v
            else:
                same = None
            if n < keep:
                np.ascontiguousarray(rs, np.float32).tofile(d / f"sdf_{n}.f32")
            vmeta.append({"n": n, "k": int(v["k"]), "index": int(fr.index), "rect": [X0, Y0, W, H], "size": [int(x) for x in v["size"]],
                          "K": [float(x) for x in v["K"]], "K_hex": hxa(v["K"]), "T": np.asarray(v["T"]).tolist(), "T_hex": hxa(v["T"]),
                          "had_sup": bool(e["had_sup"]), "has_support_bits": "support_bits" in v,
                          "entry_info": jsonable(e["info"]), "view_info": jsonable(v["info"]),
                          "mask": bits.add(np.asarray(e["mask"], np.uint8)), "unk": bits.add(np.asarray(e["unk"], np.uint8)),
                          "region": reg, "region_matches_support_bits": same,
                          "sdf_hash": sdf_hash(rs), "outside_rect_finite": outside})
        bits.close()
        a = self.args
        sup = None if support is None else {k: (hx(v) if isinstance(v, float) else v) for k, v in support.items()}
        geo = {"version": 1, "session": str(a.session_dir), "crop": a.crop, "n_views": len(views),
               "T_tw2_hex": hxa(T_tw2), "T_tw2": np.asarray(T_tw2).tolist(), "T_wt_hex": hxa(T_wt),
               "R_cov_hex": hx(R_cov), "z_mid_hex": hx(z_mid), "half_len_hex": hx(half_len), "half_wid_hex": hx(half_wid),
               "h_hull_hex": hx(h_hull), "support": jsonable(support), "support_hex": sup,
               "R_nom_hex": None if self.R_nom is None else hx(self.R_nom), "measured_radius": bool(a.measured_radius),
               "sil_step_mm": a.sil_step_mm, "sil_outlier_frac": a.sil_outlier_frac, "sil_tol_px": a.sil_tol_px,
               "refs": {name: (None if ref is None else {"file": ref.get("file"), "rows_hex": [hxa(r) for r in ref["rows"]],
                                                         "rows": jsonable(ref["rows"])})
                        for name, ref in (("pe0", self.pe0), ("uiuc", self.uiuc))},
               "ref_paths": {"pe0": self.pe0_path, "uiuc": self.uiuc_path},
               "views": vmeta}
        (d / "replay.json").write_text(json.dumps(geo, ensure_ascii=False, indent=1))
        self.log(f"  回放数据：{len(views)} 个视角写到 {d}")
        support_in = copy.deepcopy(support)
        S["tr"] = {"n_views_in": len(views)}
        t0 = time.perf_counter()
        try:
            res = orig_solve(self, views, T_tw2, R_cov, z_mid, half_len, half_wid, h_hull, support, lg, rec)
        finally:
            tr = S["tr"]
            S["tr"] = None
        tr["solve_sec"] = time.perf_counter() - t0
        tr["support_in"] = jsonable(support_in)
        tr["support_out"] = jsonable(support)
        tr["support_out_hex"] = hex_floats(support)
        tr["rec_frame"] = jsonable(rec.get("frame"))
        tr["rec_views"] = jsonable(rec.get("views"))
        if res is not None:
            compare, rows, extra = res
            tr["result"] = {"rows": jsonable(rows), "rows_hex": hex_floats(rows), "summary": jsonable(compare["summary"]),
                            "stations": jsonable(compare["stations"]),
                            "extra": jsonable({k: v for k, v in extra.items() if k != "T_pw"}), "T_pw_hex": hxa(extra["T_pw"])}
        S["blob"].close()
        S["rblob"].close()
        (d / "trace.json").write_text(json.dumps(tr, ensure_ascii=False, indent=1))
        self.log(f"  Python 重解的逐步记录写到 {d / 'trace.json'}（重解 {tr['solve_sec']:.1f} s）")
        return res

    IR.Incremental.solve_5_to_8 = solve_replay
