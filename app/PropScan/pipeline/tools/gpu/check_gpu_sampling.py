#!/usr/bin/env python3
"""GPU 取样与 CPU 路径的逐项核对（2026-09-24，试验）。输入 export_views.py 的导出（views.npz、geometry.json）。

按重解的顺序在同一批视角上各走一遍 CPU 与 GPU：建距离图 → 面积、展向筛选 → 粗外形 → 桨坐标系 → 支撑物区域置 NaN →
叶尖定准 → 圆柱挪位 → 各站位截面（extract_sections，与原型相同的参数）。每一步比较中间结果：
- 距离图：逐像素（NaN 位置、最大差、不同的像素数）；另算倒角距离与精确欧氏距离（scipy）之差，只作参考；
- 支撑物区域：gpu.support_region 与 tabletop.support_silhouette 逐像素；
- 取样：一批点在各视角的值与 mm/像素；
- 粗外形、截面雕刻：第 k 小的值、看到的视角数、保留的格子；
- 逐帧边界线、叶尖、各站位结果：逐项。
CPU 的"建距离图"照抄 incremental_reconstruct.Incremental.build_view（左上角对齐）。

用法：check_gpu_sampling.py <export 目录> --out <结果 json>
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(0)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from propscan import silhouette as SIL  # noqa: E402
from propscan import tabletop as TT  # noqa: E402
from propscan import gpu as GP  # noqa: E402


def quiet(*a, **k):
    pass


def jd(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


def cmp_arrays(a, b, band=None, ref=None):
    """两个 float32 数组：NaN 位置是否相同、有限值的最大差与不同的个数；band 给出时另算 |ref| <= band 范围内的。"""
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    na, nb = np.isnan(a), np.isnan(b)
    out = {"n": int(a.size), "nan_same": bool(np.array_equal(na, nb)), "n_nan_diff": int((na != nb).sum())}
    ia, ib = np.isinf(a), np.isinf(b)
    out["inf_same"] = bool(np.array_equal(ia, ib) and np.array_equal(a[ia], b[ib]))
    fin = np.isfinite(a) & np.isfinite(b)
    d = np.abs(a[fin].astype(np.float64) - b[fin].astype(np.float64))
    both = ~na & ~nb
    out.update(max_abs=float(d.max()) if d.size else 0.0, median_abs=float(np.median(d)) if d.size else 0.0,
               n_diff=int((a[both] != b[both]).sum()))
    if band is not None:
        r = np.asarray(ref if ref is not None else a)
        sel = fin & (np.abs(r) <= band)
        db = np.abs(a[sel].astype(np.float64) - b[sel].astype(np.float64))
        out.update(band_px=band, band_n=int(sel.sum()), band_max_abs=float(db.max()) if db.size else 0.0,
                   band_median_abs=float(np.median(db)) if db.size else 0.0)
    return out


def load(export_dir):
    d = Path(export_dir)
    geo = json.loads((d / "geometry.json").read_text())
    z = np.load(d / "views.npz")
    arrs = {k: z[k] for k in z.files}          # 每次 z[k] 都会重新读：先全读出来，位图对象保持不变
    return geo, arrs


def cpu_view(vm, arrs, n, T_tw, support, timing):
    """incremental_reconstruct.Incremental.build_view（--crop anchored）的同一计算，K、T 用导出的值。"""
    X0, Y0, W, H = vm["rect"]
    restore = np.unpackbits(arrs[f"mask_{n}"], count=W * H).reshape(H, W)
    unknown = np.unpackbits(arrs[f"unk_{n}"], count=W * H).reshape(H, W)
    r2 = np.zeros((Y0 + H, X0 + W), np.uint8)
    u2 = np.ones((Y0 + H, X0 + W), np.uint8)
    r2[Y0:, X0:] = restore
    u2[Y0:, X0:] = unknown
    restore, unknown = r2, u2
    Wl, Hl = X0 + W, Y0 + H
    K = tuple(vm["K"])
    T_cw = np.asarray(vm["T"], float)
    info = dict(vm["info"])
    mask, sup = restore, None
    t0 = time.perf_counter()
    if support is not None:
        sup = TT.support_silhouette(T_cw, K, (Wl, Hl), np.linalg.inv(T_tw), support)
        info["support_masked"] = sup is not None
    if sup is not None:
        mask = restore & (1 - sup)
        info["area_px"] = int(mask.sum())
        info["touches_roi"] = False
    elif vm["had_sup"]:
        info["area_px"] = int(mask.sum())
    t1 = time.perf_counter()
    sdf = SIL.signed_distance_px(mask)
    sdf[unknown > 0] = np.nan
    t2 = time.perf_counter()
    timing["cpu_support_silhouette_s"] += t1 - t0
    timing["cpu_signed_distance_s"] += t2 - t1
    view = {"k": vm["k"], "T": T_cw, "K": K, "size": (Wl, Hl), "sdf": sdf, "info": info}
    if sup is not None:
        view["support_bits"] = np.packbits(sup)
        view["support_restore"] = {"mask": np.packbits(restore), "unknown": np.packbits(unknown)}
    return view, sup, mask


def gpu_build(G, geo, arrs, T_tw, support, timing):
    items, views = [], []
    t0 = time.perf_counter()
    for n, vm in enumerate(geo["views"]):
        X0, Y0, W, H = vm["rect"]
        size = (X0 + W, Y0 + H)
        K = tuple(vm["K"])
        T_cw = np.asarray(vm["T"], float)
        G.ensure_put(vm["k"], vm["rect"], arrs[f"mask_{n}"], arrs[f"unk_{n}"])
        reg = GP.support_region(T_cw, K, size, np.linalg.inv(T_tw), support) if support is not None else None
        items.append({"vid": vm["k"], "size": size, "K": K, "T": T_cw, "cut": reg, "nan": None})
        info = dict(vm["info"])
        if support is not None:
            info["support_masked"] = reg is not None
        v = {"k": vm["k"], "T": T_cw, "K": K, "size": size, "sdf": GP.GpuSdf(G, vm["k"], size, vm["rect"]), "info": info}
        if reg is not None:
            v["support_bits"] = reg
            v["support_restore"] = {"mask": arrs[f"mask_{n}"], "unknown": arrs[f"unk_{n}"]}
        views.append(v)
    t1 = time.perf_counter()
    areas = G.build(items)
    t2 = time.perf_counter()
    for v, a, it, vm in zip(views, areas, items, geo["views"]):
        if it["cut"] is not None:
            v["info"]["area_px"] = int(a)
            v["info"]["touches_roi"] = False
        elif vm["had_sup"]:
            v["info"]["area_px"] = int(a)
    timing["gpu_region_and_put_s"] = t1 - t0
    timing["gpu_build_call_s"] = t2 - t1
    return views, items


def exact_sdf(mask):
    from scipy import ndimage
    m = mask > 0
    din = ndimage.distance_transform_edt(m)
    dout = ndimage.distance_transform_edt(~m)
    return np.where(m, din - 0.5, -(dout - 0.5)).astype(np.float32)


def coarse_raw_cpu(views, T_tw, half_length, half_width, h_max, voxel, outlier_frac, tol_px):
    """tabletop.coarse_hull 的循环，另外把每层的第 k 小值与看到的视角数留下。"""
    T_wt = np.linalg.inv(T_tw)
    xs = np.arange(-half_length, half_length + 1e-9, voxel)
    ys = np.arange(-half_width, half_width + 1e-9, voxel)
    zs = np.arange(1.0, h_max + 1e-9, voxel)
    kth = max(1, int(round(outlier_frac * len(views))))
    parts, seens, keep = [], [], []
    for zv in zs:
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        P = np.stack([X.ravel(), Y.ravel(), np.full(X.size, zv)], axis=1)
        Pw = P @ T_wt[:3, :3].T + T_wt[:3, 3]
        vals = np.full((len(views), len(P)), np.inf, np.float32)
        for n, v in enumerate(views):
            s, _ = SIL._sample_view(v, Pw)
            ok = np.isfinite(s)
            vals[n, ok] = s[ok]
        seen = np.isfinite(vals).sum(axis=0)
        part = np.partition(vals, kth, axis=0)[kth] + tol_px
        good = (part >= 0) & (seen >= max(kth + 3, int(0.4 * len(views))))
        parts.append(part)
        seens.append(seen)
        keep.append(P[good])
    return np.stack(parts), np.stack(seens), np.concatenate(keep), (xs, ys, zs, kth)


def cmp_dict(a, b, path=""):
    """两个结果字典逐项比较：数值给最大差，其余要求相同。返回 (最大数值差, 不同的键列表)。"""
    maxd, diff = 0.0, []
    keys = set(a) | set(b)
    for k in sorted(keys, key=str):
        p = f"{path}.{k}" if path else str(k)
        if k not in a or k not in b:
            diff.append(p + "(缺)")
            continue
        x, y = a[k], b[k]
        if isinstance(x, dict) and isinstance(y, dict):
            m, d = cmp_dict(x, y, p)
            maxd = max(maxd, m)
            diff += d
        elif isinstance(x, (list, tuple, np.ndarray)) and isinstance(y, (list, tuple, np.ndarray)):
            xa, ya = np.asarray(x, dtype=object), np.asarray(y, dtype=object)
            try:
                xf, yf = np.asarray(x, float), np.asarray(y, float)
                if xf.shape != yf.shape:
                    diff.append(p + "(形状)")
                    continue
                both = np.isfinite(xf) & np.isfinite(yf)
                if not np.array_equal(np.isfinite(xf), np.isfinite(yf)):
                    diff.append(p + "(有限性)")
                if both.any():
                    dd = float(np.max(np.abs(xf[both] - yf[both])))
                    maxd = max(maxd, dd)
                    if dd > 0:
                        diff.append(f"{p}(差 {dd:.3g})")
            except (TypeError, ValueError):
                if not np.array_equal(xa, ya):
                    diff.append(p)
        elif isinstance(x, (int, float, np.integer, np.floating)) and isinstance(y, (int, float, np.integer, np.floating)) \
                and not isinstance(x, bool) and not isinstance(y, bool):
            if x is None or y is None:
                continue
            if not (math.isfinite(float(x)) and math.isfinite(float(y))):
                if not (math.isnan(float(x)) and math.isnan(float(y))) and float(x) != float(y):
                    diff.append(p)
                continue
            dd = abs(float(x) - float(y))
            maxd = max(maxd, dd)
            if dd > 0:
                diff.append(f"{p}(差 {dd:.3g})")
        else:
            if x != y:
                diff.append(p)
    return maxd, diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-sections", action="store_true", help="不做 extract_sections 全程比较")
    ap.add_argument("--ref-alignment", default=None,
                    help="用这份 alignment.json 的 T_prop_from_world 作步骤 6、7 的桨坐标系（例如 120 视角事后算的结果）；"
                         "导出的视角少时自己定的桨系不准，截面上的边界线太少")
    ap.add_argument("--support-radius", type=float, default=None, help="支撑物半径改用这个值（mm），例如事后算的 28.5")
    ap.add_argument("--no-filters", action="store_true", help="不按面积、展向筛视角，全部视角都用")
    args = ap.parse_args()
    res = {}
    t_all = time.time()
    geo, arrs = load(args.export_dir)
    T_tw = np.asarray(geo["T_tw2"], float)
    support = copy.deepcopy(geo["support"])
    if args.support_radius is not None:
        support["radius_mm"] = float(args.support_radius)
    res["support_used"] = support
    V = len(geo["views"])
    print(f"视角 {V} 个")
    G = GP.GpuSampler(log=print)
    SIL.GPU = G                     # 开关打开：距离图在 GPU 上的视角走 GPU，CPU 视角照旧
    res["hello"] = G.srv.hello
    print("GPU:", G.srv.hello)

    # ---------------- 1. 距离图
    timing = {"cpu_support_silhouette_s": 0.0, "cpu_signed_distance_s": 0.0}
    cpu_views, sups, masks = [], [], []
    for n, vm in enumerate(geo["views"]):
        v, sup, mask = cpu_view(vm, arrs, n, T_tw, support, timing)
        cpu_views.append(v)
        sups.append(sup)
        masks.append(mask)
    gpu_views, items = gpu_build(G, geo, arrs, T_tw, support, timing)
    # 第二次建（全部位图已在服务端）：只量重建的用时
    t = time.perf_counter()
    G.build(items)
    timing["gpu_build_call_again_s"] = time.perf_counter() - t
    per_view = []
    for n, vm in enumerate(geo["views"]):
        X0, Y0, W, H = vm["rect"]
        c = cpu_views[n]["sdf"]
        g = G.get_sdf(vm["k"])
        rec = {"k": vm["k"], "rect": vm["rect"], "size": vm["size"]}
        rec["cpu_vs_export"] = cmp_arrays(c[Y0:Y0 + H, X0:X0 + W], arrs[f"sdf_{n}"])
        rec["cpu_outside_rect_all_nan"] = bool(np.isnan(c).sum() - np.isnan(c[Y0:Y0 + H, X0:X0 + W]).sum() == c.size - W * H)
        rec["gpu_vs_cpu"] = cmp_arrays(g, c[Y0:Y0 + H, X0:X0 + W], band=5.0, ref=c[Y0:Y0 + H, X0:X0 + W])
        reg = items[n]["cut"]
        if sups[n] is not None or reg is not None:
            rm = reg.to_mask(cpu_views[n]["size"]) if reg is not None else None
            rec["region_same"] = bool(rm is not None and sups[n] is not None and np.array_equal(rm, sups[n]))
            rec["region_px"] = int(sups[n].sum()) if sups[n] is not None else None
        rec["area_cpu"] = cpu_views[n]["info"].get("area_px")
        rec["area_gpu"] = gpu_views[n]["info"].get("area_px")
        # 倒角距离与精确欧氏距离之差（参考；物体内外各减 0.5 之后比较，NaN 区域不算）
        m_rect = masks[n][Y0:Y0 + H, X0:X0 + W]
        ex = exact_sdf(m_rect)
        cr = c[Y0:Y0 + H, X0:X0 + W]
        fin = np.isfinite(cr)
        dd = np.abs(ex[fin].astype(np.float64) - cr[fin])
        band = fin & (np.abs(cr) <= 5.0)
        db = np.abs(ex[band].astype(np.float64) - cr[band])
        rec["chamfer_vs_exact"] = {"max_abs": float(dd.max()), "median_abs": float(np.median(dd)), "band5_max_abs": float(db.max()),
                                   "band5_median_abs": float(np.median(db)), "band5_mean_abs": float(db.mean()),
                                   "band5_frac_over_0.02": float((db > 0.02).mean())}
        per_view.append(rec)
        print(f"  视角 {vm['k']:5d} rect {W}×{H}：GPU 对 CPU NaN 相同 {rec['gpu_vs_cpu']['nan_same']}，最大差 {rec['gpu_vs_cpu']['max_abs']:.3g}，"
              f"不同 {rec['gpu_vs_cpu']['n_diff']}；CPU 对导出 {rec['cpu_vs_export']['max_abs']:.3g}/{rec['cpu_vs_export']['nan_same']}；"
              f"区域相同 {rec.get('region_same')}；面积 {rec['area_cpu']}/{rec['area_gpu']}；倒角对精确 |d|≤5 最大 {db.max():.3f}")
    res["sdf"] = {"per_view": per_view, "timing": timing,
                  "all_gpu_equal": all(r["gpu_vs_cpu"]["nan_same"] and r["gpu_vs_cpu"]["max_abs"] == 0 for r in per_view),
                  "all_region_equal": all(r.get("region_same", True) for r in per_view),
                  "all_area_equal": all(r["area_cpu"] == r["area_gpu"] for r in per_view)}
    print(f"  距离图：CPU 支撑物区域 {timing['cpu_support_silhouette_s']:.2f} s、距离变换 {timing['cpu_signed_distance_s']:.2f} s；"
          f"GPU 区域与上传 {timing['gpu_region_and_put_s']:.2f} s、建图 {timing['gpu_build_call_s']:.3f} s（再建一次 {timing['gpu_build_call_again_s']:.3f} s）")

    # ---------------- 2. 取样（一批点）
    rng = np.random.default_rng(1)
    T_wt = np.linalg.inv(T_tw)
    P = np.stack([rng.uniform(-150, 150, 20000), rng.uniform(-40, 40, 20000), rng.uniform(0, 40, 20000)], axis=1)
    Pw = P @ T_wt[:3, :3].T + T_wt[:3, 3]
    t = time.perf_counter()
    cpu_s = [SIL._sample_view(v, Pw) for v in cpu_views]
    t_cpu = time.perf_counter() - t
    t = time.perf_counter()
    gv, gm = G.sample([v["sdf"].vid for v in gpu_views], Pw, 3)
    t_gpu = time.perf_counter() - t
    cv_ = np.stack([a for a, _ in cpu_s])
    cm_ = np.stack([b for _, b in cpu_s])
    res["sample"] = {"n_points": len(P), "n_views": V, "val": cmp_arrays(gv, cv_), "mm_per_px": cmp_arrays(gm, cm_),
                     "cpu_s": t_cpu, "gpu_call_s": t_gpu, "n_seen_cpu": int(np.isfinite(cv_).sum()), "n_seen_gpu": int(np.isfinite(gv).sum())}
    print(f"  取样 {len(P)} 点 × {V} 视角：值 {res['sample']['val']}；mm/像素最大差 {res['sample']['mm_per_px']['max_abs']:.3g}；"
          f"CPU {t_cpu:.2f} s，GPU 一次调用 {t_gpu:.3f} s")

    # ---------------- 3. 筛视角
    R_cov, z_mid = geo["R_cov"], geo["z_mid"]
    fc = TT.filter_views_by_area(cpu_views, T_tw, log=quiet)
    fc = TT.filter_views_by_span(fc, T_tw, R_cov, z_mid, log=quiet)
    fg = TT.filter_views_by_area(gpu_views, T_tw, log=quiet)
    fg = TT.filter_views_by_span(fg, T_tw, R_cov, z_mid, log=quiet)
    res["filters"] = {"cpu_kept": [v["k"] for v in fc], "gpu_kept": [v["k"] for v in fg],
                      "span_cover_same": [v["info"].get("span_cover") for v in fc] == [v["info"].get("span_cover") for v in fg]}
    res["filters"]["same"] = res["filters"]["cpu_kept"] == res["filters"]["gpu_kept"]
    print(f"  筛视角：CPU 留 {len(fc)}，GPU 留 {len(fg)}，相同 {res['filters']['same']}，展向覆盖比例相同 {res['filters']['span_cover_same']}")
    if len(fc) < 12 or args.no_filters:
        print("  后面的比较用全部视角")
        fc, fg = cpu_views, gpu_views
        res["filters"]["note"] = "筛后不到 12 个视角，后面用全部视角比较"

    # ---------------- 4. 粗外形
    hl, hw_, hh = geo["half_len"], geo["half_wid"], geo["h_hull"]
    t = time.perf_counter()
    part_c, seen_c, pts_c, (xs, ys, zs, kth) = coarse_raw_cpu(fc, T_tw, hl, hw_, hh, 1.0, 0.08, 1.0)
    t_cpu = time.perf_counter() - t
    t = time.perf_counter()
    raw_g, seen_g = G.coarse_hull_vals(fg, T_wt, xs, ys, zs, kth)
    t_gpu_raw = time.perf_counter() - t
    part_g = raw_g + 1.0
    t = time.perf_counter()
    pts_c2 = TT.coarse_hull(fc, T_tw, hl, hw_, h_max=hh, voxel=1.0, log=quiet)
    t_cpu2 = time.perf_counter() - t
    t = time.perf_counter()
    pts_g = TT.coarse_hull(fg, T_tw, hl, hw_, h_max=hh, voxel=1.0, log=quiet)
    t_gpu = time.perf_counter() - t
    fin = np.isfinite(part_c) & np.isfinite(part_g)
    res["coarse_hull"] = {"n_grid": int(part_c.size), "kth": kth, "part": cmp_arrays(part_g, part_c),
                          "inf_same": bool(np.array_equal(np.isinf(part_c), np.isinf(part_g))),
                          "seen_same": bool(np.array_equal(seen_c, seen_g)), "sign_diff": int(((part_c >= 0) != (part_g >= 0))[fin].sum()),
                          "n_pts_cpu": len(pts_c2), "n_pts_gpu": len(pts_g), "pts_same": bool(np.array_equal(pts_c2, pts_g)),
                          "cpu_s": t_cpu2, "gpu_s": t_gpu, "gpu_raw_call_s": t_gpu_raw, "raw_check_cpu_s": t_cpu}
    print(f"  粗外形：{part_c.size} 格，k={kth}；第 k 小 {res['coarse_hull']['part']}；看到的视角数相同 {res['coarse_hull']['seen_same']}；"
          f"点 {len(pts_c2)}/{len(pts_g)} 相同 {res['coarse_hull']['pts_same']}；CPU {t_cpu2:.2f} s，GPU {t_gpu:.3f} s")
    if len(pts_c2) < 200:
        print("  粗外形点太少，后面的步骤不做")
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1, default=jd))
        G.close()
        return

    # ---------------- 5. 桨坐标系、支撑物区域置 NaN、叶尖、圆柱挪位
    T_pw, R_mm, align_info, (tipA, tipB, h_tip) = TT.align_from_hull(pts_c2, T_tw)
    n_ac = TT.apply_support_mask(fc)
    n_ag = TT.apply_support_mask(fg)
    after_mask = [cmp_arrays(G.get_sdf(g["k"]), c["sdf"][g["sdf"].rect[1]:g["sdf"].rect[1] + g["sdf"].rect[3],
                                                         g["sdf"].rect[0]:g["sdf"].rect[0] + g["sdf"].rect[2]]) for c, g in zip(fc, fg)]
    t = time.perf_counter()
    tc = TT.refine_tips(fc, T_tw, tipA, tipB, h_tip)
    t_cpu = time.perf_counter() - t
    t = time.perf_counter()
    tg = TT.refine_tips(fg, T_tw, tipA, tipB, h_tip)
    t_gpu = time.perf_counter() - t
    m, d = cmp_dict({"A": tc[0], "B": tc[1], **tc[2]}, {"A": tg[0], "B": tg[1], **tg[2]})
    res["support_mask"] = {"n_cpu": n_ac, "n_gpu": n_ag, "all_same": all(r["nan_same"] and r["max_abs"] == 0 for r in after_mask)}
    res["refine_tips"] = {"max_abs_diff": m, "diff_keys": d, "cpu_s": t_cpu, "gpu_s": t_gpu,
                          "n_A": [tc[2]["n_A"], tg[2]["n_A"]], "n_B": [tc[2]["n_B"], tg[2]["n_B"]]}
    print(f"  支撑物区域置 NaN：{n_ac}/{n_ag} 个视角，之后距离图全同 {res['support_mask']['all_same']}")
    print(f"  叶尖定准：最大差 {m:.3g}，不同的键 {d[:8]}；CPU {t_cpu:.2f} s，GPU {t_gpu:.3f} s")
    T_pw2, R_ref = TT.shift_prop_frame(T_pw, T_tw, tc[0], tc[1])
    if args.ref_alignment:
        T_pw2 = np.asarray(json.loads(Path(args.ref_alignment).read_text())["T_prop_from_world"], float)
        res["prop_frame"] = f"用 {args.ref_alignment} 的 T_prop_from_world"
        print(f"  桨坐标系改用 {args.ref_alignment}")
    hub_t = (T_tw @ np.linalg.inv(T_pw2))[:2, 3]
    sc, sg = copy.deepcopy(support), copy.deepcopy(support)
    t = time.perf_counter()
    n_rc = TT.recentre_support(fc, T_tw, hub_t, sc)
    t_cpu = time.perf_counter() - t
    t = time.perf_counter()
    n_rg = TT.recentre_support(fg, T_tw, hub_t, sg)
    t_gpu = time.perf_counter() - t
    after_rc = [cmp_arrays(G.get_sdf(g["k"]), c["sdf"][g["sdf"].rect[1]:g["sdf"].rect[1] + g["sdf"].rect[3],
                                                      g["sdf"].rect[0]:g["sdf"].rect[0] + g["sdf"].rect[2]]) for c, g in zip(fc, fg)]
    res["recentre_support"] = {"n_cpu": n_rc, "n_gpu": n_rg, "hub_shift_mm": float(np.linalg.norm(hub_t)),
                               "all_same": all(r["nan_same"] and r["max_abs"] == 0 for r in after_rc),
                               "max_abs": max(r["max_abs"] for r in after_rc), "n_nan_diff": sum(r["n_nan_diff"] for r in after_rc),
                               "cpu_s": t_cpu, "gpu_s": t_gpu}
    print(f"  圆柱挪位 {np.linalg.norm(hub_t):.2f} mm：{n_rc}/{n_rg} 个视角，之后距离图全同 {res['recentre_support']['all_same']}；"
          f"CPU {t_cpu:.2f} s，GPU {t_gpu:.3f} s")

    # ---------------- 6. 截面雕刻、逐帧边界线（几个站位）
    R = geo["R_nom"] or R_ref
    h95 = align_info["hull_height_p95_mm"] if not args.ref_alignment else 23.0      # 事后算的外形高度 95 分位
    T_bp = np.linalg.inv(T_pw2)
    kv = max(1, int(round(geo["sil_outlier_frac"] * len(fc))))
    carve_recs, chord_recs = [], []
    t_cc = t_cg = t_bc = t_bg = 0.0
    for s in (0.25, 0.40, 0.55, 0.70, 0.85):
        r0 = min(s * R, R - 0.25)
        for blade, sign in (("A", 1.0), ("B", -1.0)):
            x_rng, y_rng = (-1.0, h95 + 6.0), (-0.16 * R - 3.0, 0.16 * R + 3.0)
            for mult in (1, 2, 4):
                t = time.perf_counter()
                fcpu, xs_, ys_, nsc = SIL.carve_slice(fc, T_bp, sign * r0, x_rng, y_rng, step=0.1, outliers=kv * mult,
                                                     tol_px=geo["sil_tol_px"], min_seen_frac=0.3)
                t_cc += time.perf_counter() - t
                t = time.perf_counter()
                fgpu, _, _, nsg = SIL.carve_slice(fg, T_bp, sign * r0, x_rng, y_rng, step=0.1, outliers=kv * mult,
                                                 tol_px=geo["sil_tol_px"], min_seen_frac=0.3)
                t_cg += time.perf_counter() - t
                c = cmp_arrays(fgpu, fcpu)
                c.update(station=s, blade=blade, outliers=kv * mult, n_cells=int(fcpu.size),
                         n_seen_same=bool(np.array_equal(nsc, nsg)), sign_diff=int(((fcpu > 0) != (fgpu > 0)).sum()),
                         n_pos_cpu=int((fcpu > 0).sum()), n_pos_gpu=int((fgpu > 0).sum()))
                carve_recs.append(c)
            # 逐帧边界线：初值取 CPU 外包区域的"上沿两端"（与 extract_sections 的 init="upper" 相同）
            contour = SIL._pick_contour(fcpu, xs_, ys_, (0.0, 0.0), largest=True) if False else None
            fc1, xs1, ys1, _ = SIL.carve_slice(fc, T_bp, sign * r0, x_rng, y_rng, step=0.1, outliers=kv, tol_px=geo["sil_tol_px"],
                                               min_seen_frac=0.3)
            contour = SIL._pick_contour(fc1, xs1, ys1, (0.0, 0.0), largest=True)
            if contour is None:
                continue
            uv = np.stack([contour[:, 0], sign * contour[:, 1]], axis=1)
            vmin, vmax = float(uv[:, 1].min()), float(uv[:, 1].max())
            band = max(0.4, 0.03 * (vmax - vmin))
            lo = uv[uv[:, 1] <= vmin + band]
            hi = uv[uv[:, 1] >= vmax - band]
            Pp, Qq = lo[np.argmax(lo[:, 0])], hi[np.argmax(hi[:, 0])]
            P0, Q0 = np.array([Pp[0], sign * Pp[1]]), np.array([Qq[0], sign * Qq[1]])
            for reach in (3.0, 6.0):
                t = time.perf_counter()
                mc = SIL.chord_ends_by_median(fc, T_bp, sign * r0, P0, Q0, reach_mm=reach, huber_mad=1.5)
                t_bc += time.perf_counter() - t
                t = time.perf_counter()
                mg = SIL.chord_ends_by_median(fg, T_bp, sign * r0, P0, Q0, reach_mm=reach, huber_mad=1.5)
                t_bg += time.perf_counter() - t
                if mc is None or mg is None:
                    chord_recs.append({"station": s, "blade": blade, "reach": reach, "cpu_none": mc is None, "gpu_none": mg is None})
                    continue
                m, d = cmp_dict(mc, mg)
                chord_recs.append({"station": s, "blade": blade, "reach": reach, "max_abs_diff": m, "diff_keys": d,
                                   "c_mm": [mc.get("c_mm"), mg.get("c_mm")], "beta_deg": [mc.get("beta_deg"), mg.get("beta_deg")],
                                   "n_P": [mc["n_P"], mg["n_P"]], "n_Q": [mc["n_Q"], mg["n_Q"]]})
    res["carve"] = {"records": carve_recs, "cpu_s": t_cc, "gpu_s": t_cg,
                    "all_equal": all(r["nan_same"] and r["max_abs"] == 0 and r["n_seen_same"] for r in carve_recs),
                    "max_abs": max(r["max_abs"] for r in carve_recs), "sign_diff_total": sum(r["sign_diff"] for r in carve_recs),
                    "cells_total": sum(r["n_cells"] for r in carve_recs)}
    res["chord_ends"] = {"records": chord_recs, "cpu_s": t_bc, "gpu_s": t_bg,
                         "max_abs_diff": max((r.get("max_abs_diff", 0.0) for r in chord_recs), default=0.0)}
    print(f"  截面雕刻 {len(carve_recs)} 次：全同 {res['carve']['all_equal']}，最大差 {res['carve']['max_abs']:.3g}，"
          f"正负不同的格子 {res['carve']['sign_diff_total']}/{res['carve']['cells_total']}；CPU {t_cc:.2f} s，GPU {t_cg:.2f} s")
    print(f"  逐帧边界线 {len(chord_recs)} 次：最大差 {res['chord_ends']['max_abs_diff']:.3g}；CPU {t_bc:.2f} s，GPU {t_bg:.2f} s")

    # ---------------- 7. 各站位（extract_sections，参数同原型）
    if not args.skip_sections:
        kth_s = max(1, int(round(geo["sil_outlier_frac"] * len(fc))))
        kw = dict(depth_mesh_prop=None, step=geo["sil_step_mm"], outliers=kth_s, tol_px=geo["sil_tol_px"],
                  x_rng_default=(-1.0, h95 + 6.0), pick="largest", refine_passes=12, converge_mm=0.05, reach_mm=6.0, huber_mad=1.5,
                  damping=0.5, carve_retry=True, min_seen_frac=0.3, init="upper", log=quiet)
        t = time.perf_counter()
        rows_c = SIL.extract_sections(fc, T_pw2, R, **kw)
        t_cpu = time.perf_counter() - t
        t = time.perf_counter()
        rows_g = SIL.extract_sections(fg, T_pw2, R, **kw)
        t_gpu = time.perf_counter() - t
        m, d = cmp_dict({str(i): r for i, r in enumerate(rows_c)}, {str(i): r for i, r in enumerate(rows_g)})
        res["extract_sections"] = {"n_rows": len(rows_c), "max_abs_diff": m, "diff_keys": d, "cpu_s": t_cpu, "gpu_s": t_gpu,
                                   "c_R_sil": [[r.get("c_R_sil") for r in rows_c], [r.get("c_R_sil") for r in rows_g]],
                                   "beta_sil": [[r.get("beta_deg_sil") for r in rows_c], [r.get("beta_deg_sil") for r in rows_g]]}
        print(f"  extract_sections：{len(rows_c)} 站，最大差 {m:.3g}，不同的键 {len(d)} 个 {d[:6]}；CPU {t_cpu:.1f} s，GPU {t_gpu:.2f} s")
    res["gpu_client_stats"] = G.stats
    res["gpu_server_stats"] = G.server_stats()
    res["elapsed_s"] = time.time() - t_all
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1, default=jd))
    G.close()
    print(f"完成，用时 {res['elapsed_s']:.1f} s，结果 {args.out}")


if __name__ == "__main__":
    main()
