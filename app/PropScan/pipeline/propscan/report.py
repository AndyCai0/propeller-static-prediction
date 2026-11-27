"""误差表 JSON 与 PNG 图。验收线来自 PLAN.md §6：r/R 0.35–0.85，c/R 中位绝对相对误差 ≤ 5%，β 中位绝对差 ≤ 1.5°。"""
from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path

from .refs import interp

BAND = (0.35, 0.85)
LINE_CR = 0.05
LINE_BETA = 1.5


def _in_band(x):
    return BAND[0] - 1e-9 <= x <= BAND[1] + 1e-9


def blade_uncertainty(rec):
    """两叶全差是量测不一致的诊断量，不是标准不确定度或置信区间。"""
    if rec.get("ab_gap_source") == "max_across_runs":
        return {k: rec[k] for k in ("beta_ab_gap_deg", "c_R_ab_gap", "ab_reliable", "ab_gap_source")}
    suffix = "_sil" if rec.get("source", "silhouette") == "silhouette" else ""
    ca, cb = (rec.get(f"c_R_{b}{suffix}") for b in ("A", "B"))
    ba, bb = (rec.get(f"beta_deg_{b}{suffix}") for b in ("A", "B"))
    finite = lambda v: v is not None and math.isfinite(v)
    cg = abs(ca - cb) / ((ca + cb) / 2) if all(finite(v) and v > 0 for v in (ca, cb)) else None
    bg = abs(ba - bb) if all(finite(v) for v in (ba, bb)) else None
    closed = not suffix or all(rec.get(f"open_{b}_sil") is False for b in ("A", "B"))
    solved = all(bool(rec[k]) for b in ("A", "B") if (k := f"reliable_{b}{suffix}") in rec)
    return {"beta_ab_gap_deg": bg, "c_R_ab_gap": cg,
            "ab_reliable": cg is not None and bg is not None and bg <= LINE_BETA and closed and solved,
            "ab_gap_source": "blade_pair"}


# 各方法在 section_rows 里的键名：(弦长比, 桨叶角)。depth = 深度融合网格的截面；silhouette = 彩色帧外形雕刻；
# projection = 轮廓法外包区域的外接矩形两边（旋转平面内宽度、沿推力轴高度）。projection 含截面厚度，桨叶角偏大，
# 它与 PropellerScanner 的量法是否一致没有核对，只作记录。
METHOD_KEYS = {"depth": ("c_R_depth", "beta_deg_depth"), "silhouette": ("c_R_sil", "beta_deg_sil"),
               "projection": ("c_R_proj", "beta_deg_proj")}


def apply_primary(section_rows, mode="auto"):
    """把深度法的结果另存为 c_R_depth / beta_deg_depth，再按 mode 决定 c_R / beta_deg（验收用的主结果）取哪种方法。

    auto：该站位轮廓法有值就取轮廓法，否则取深度法。每个站位写明 source。
    """
    for r in section_rows:
        r["c_R_depth"], r["beta_deg_depth"] = r.get("c_R"), r.get("beta_deg")
        sil_ok = r.get("c_R_sil") is not None and r.get("beta_deg_sil") is not None
        use_sil = (mode == "silhouette") or (mode == "auto" and sil_ok)
        if use_sil and sil_ok:
            r["c_R"], r["beta_deg"], r["source"] = r["c_R_sil"], r["beta_deg_sil"], "silhouette"
        elif use_sil:
            r["c_R"], r["beta_deg"], r["source"] = None, None, "silhouette"
        else:
            r["source"] = "depth"
    return section_rows


def _vs(stations, kc, kb, ref_name):
    ce, be = [], []
    for r in stations:
        if not _in_band(r["r_R"]):
            continue
        c_ref, b_ref = r.get(f"c_R_{ref_name}"), r.get(f"beta_{ref_name}")
        if r.get(kc) is not None and c_ref not in (None, 0):
            ce.append(abs(r[kc] - c_ref) / c_ref)
        if r.get(kb) is not None and b_ref is not None:
            be.append(abs(r[kb] - b_ref))
    return {"n_stations": len(ce),
            "cR_median_abs_relerr": statistics.median(ce) if ce else None,
            "cR_max_abs_relerr": max(ce) if ce else None,
            "beta_median_abs_diff_deg": statistics.median(be) if be else None,
            "beta_max_abs_diff_deg": max(be) if be else None,
            "pass_cR": (statistics.median(ce) <= LINE_CR) if ce else None,
            "pass_beta": (statistics.median(be) <= LINE_BETA) if be else None}


def build_compare(section_rows, pe0=None, uiuc=None):
    stations = []
    for rec in section_rows:
        s = rec["r_R"]
        row = {"r_R": s, "c_R_recon": rec["c_R"], "beta_recon": rec["beta_deg"], "source": rec.get("source", "depth"),
               "c_R_A": rec.get("c_R_A"), "c_R_B": rec.get("c_R_B"),
               "beta_A": rec.get("beta_deg_A"), "beta_B": rec.get("beta_deg_B"),
               "n_points_A": rec.get("n_points_A"), "n_points_B": rec.get("n_points_B"),
               "c_R_depth": rec.get("c_R_depth", rec["c_R"]), "beta_depth": rec.get("beta_deg_depth", rec["beta_deg"]),
               "c_R_sil": rec.get("c_R_sil"), "beta_sil": rec.get("beta_deg_sil"),
               "c_R_A_sil": rec.get("c_R_A_sil"), "c_R_B_sil": rec.get("c_R_B_sil"),
               "beta_A_sil": rec.get("beta_deg_A_sil"), "beta_B_sil": rec.get("beta_deg_B_sil"),
               "c_R_proj": rec.get("c_R_proj"), "beta_proj": rec.get("beta_deg_proj"),
               "sil_open_A": rec.get("open_A_sil"), "sil_open_B": rec.get("open_B_sil")}
        row.update(blade_uncertainty(rec))
        for blade in ("A", "B"):
            if f"reliable_{blade}_sil" in rec:
                row[f"reliable_{blade}_sil"] = rec[f"reliable_{blade}_sil"]
            if f"chord_converged_{blade}_sil" in rec:
                row[f"chord_converged_{blade}_sil"] = rec[f"chord_converged_{blade}_sil"]
                row[f"chord_passes_{blade}_sil"] = rec.get(f"chord_passes_{blade}_sil")
        for name, ref in (("pe0", pe0), ("uiuc", uiuc)):
            if ref is None:
                row[f"c_R_{name}"] = row[f"beta_{name}"] = None
                row[f"c_R_relerr_{name}"] = row[f"beta_diff_{name}"] = None
                continue
            c_ref = interp(ref["rows"], 1, s)
            b_ref = interp(ref["rows"], 2, s)
            row[f"c_R_{name}"] = c_ref
            row[f"beta_{name}"] = b_ref
            row[f"c_R_relerr_{name}"] = (None if (c_ref in (None, 0) or rec["c_R"] is None)
                                         else (rec["c_R"] - c_ref) / c_ref)
            row[f"beta_diff_{name}"] = (None if (b_ref is None or rec["beta_deg"] is None)
                                        else rec["beta_deg"] - b_ref)
        stations.append(row)

    summary = {"band": list(BAND), "line_cR_median_abs_relerr": LINE_CR, "line_beta_median_abs_diff_deg": LINE_BETA,
               "primary_result": "all_stations"}
    band_stations = [r for r in stations if _in_band(r["r_R"])]
    trusted = [r for r in stations if r["ab_reliable"]]
    summary["ab_quality"] = {
        "band": list(BAND), "beta_gap_limit_deg": LINE_BETA,
        "n_stations": len(band_stations),
        "n_reliable_stations": sum(r["ab_reliable"] for r in band_stations),
        "unreliable_r_R": [r["r_R"] for r in band_stations if not r["ab_reliable"]],
        "n_reliable_stations_all_radii": len(trusted),
        "unreliable_r_R_all_radii": [r["r_R"] for r in stations if not r["ab_reliable"]],
        "c_R_ab_gap_definition": "abs(cA-cB)/((cA+cB)/2)",
        "interpretation": "两叶全差；不是标准不确定度或置信区间；可信标志不检验两叶共同偏差"}
    for name in ("pe0", "uiuc"):
        summary[f"vs_{name}_reliable"] = _vs(trusted, "c_R_recon", "beta_recon", name)
        ce = [abs(r[f"c_R_relerr_{name}"]) for r in stations if _in_band(r["r_R"]) and r[f"c_R_relerr_{name}"] is not None]
        be = [abs(r[f"beta_diff_{name}"]) for r in stations if _in_band(r["r_R"]) and r[f"beta_diff_{name}"] is not None]
        summary[f"vs_{name}"] = {
            "n_stations": len(ce),
            "cR_median_abs_relerr": statistics.median(ce) if ce else None,
            "cR_max_abs_relerr": max(ce) if ce else None,
            "beta_median_abs_diff_deg": statistics.median(be) if be else None,
            "beta_max_abs_diff_deg": max(be) if be else None,
            "pass_cR": (statistics.median(ce) <= LINE_CR) if ce else None,
            "pass_beta": (statistics.median(be) <= LINE_BETA) if be else None,
        }
    # 各方法分别与两份参照比较（主结果 vs_pe0 / vs_uiuc 不变，供 Mac 端验收表用）
    methods = {}
    for method, (kc, kb) in (("depth", ("c_R_depth", "beta_depth")), ("silhouette", ("c_R_sil", "beta_sil")),
                             ("projection", ("c_R_proj", "beta_proj"))):
        if not any(r.get(kc) is not None for r in stations):
            continue
        methods[method] = {f"vs_{name}": _vs(stations, kc, kb, name) for name in ("pe0", "uiuc")}
    summary["methods"] = methods
    # 前后缘点迭代没有收敛的"站位-叶"（取了最后两遍的平均，见 silhouette.extract_sections）
    if any(f"chord_converged_{b}_sil" in r for r in stations for b in ("A", "B")):
        summary["sil_unconverged"] = [f"{r['r_R']:.2f}{b}" for r in stations for b in ("A", "B")
                                      if r.get(f"chord_converged_{b}_sil") is False]
    # 深度法与轮廓法之间的差别：两种互相独立的量法，差别大的站位要人工看
    dc = [abs(r["c_R_sil"] - r["c_R_depth"]) / r["c_R_depth"] for r in stations
          if _in_band(r["r_R"]) and r.get("c_R_sil") is not None and r.get("c_R_depth")]
    db = [abs(r["beta_sil"] - r["beta_depth"]) for r in stations
          if _in_band(r["r_R"]) and r.get("beta_sil") is not None and r.get("beta_depth") is not None]
    summary["silhouette_vs_depth"] = {"cR_median_abs_relerr": statistics.median(dc) if dc else None,
                                      "beta_median_abs_diff_deg": statistics.median(db) if db else None}
    # 两份参照之间的差别，作为背景数字
    if pe0 is not None and uiuc is not None:
        ce, be = [], []
        for r in stations:
            if not _in_band(r["r_R"]):
                continue
            cp, cu = r["c_R_pe0"], r["c_R_uiuc"]
            bp, bu = r["beta_pe0"], r["beta_uiuc"]
            if cp not in (None, 0) and cu not in (None, 0):
                ce.append(abs(cp - cu) / cu)
            if bp is not None and bu is not None:
                be.append(abs(bp - bu))
        summary["pe0_vs_uiuc"] = {"cR_median_abs_relerr": statistics.median(ce) if ce else None,
                                  "beta_median_abs_diff_deg": statistics.median(be) if be else None}
    # 两叶差应与该站位采用的方法一致；桌面模式没有深度法两叶数值。
    dc, db = [], []
    expected = sum(_in_band(r["r_R"]) for r in stations)
    for r in stations:
        if not _in_band(r["r_R"]):
            continue
        if r.get("ab_gap_source") == "max_across_runs":
            if r["c_R_ab_gap"] is not None:
                dc.append(r["c_R_ab_gap"])
            if r["beta_ab_gap_deg"] is not None:
                db.append(r["beta_ab_gap_deg"])
            continue
        suffix = "_sil" if r["source"] == "silhouette" else ""
        ca, cb = r.get(f"c_R_A{suffix}"), r.get(f"c_R_B{suffix}")
        ba, bb = r.get(f"beta_A{suffix}"), r.get(f"beta_B{suffix}")
        # 外包区域未闭合的站位不能当成完成了两叶检查。
        if suffix and (r["sil_open_A"] or r["sil_open_B"]):
            continue
        if ca and cb:
            dc.append(abs(ca - cb) / ca)
        if ba is not None and bb is not None:
            db.append(abs(ba - bb))
    summary["blade_A_vs_B"] = {"cR_median_abs_relerr": statistics.median(dc) if dc else None,
                               "beta_median_abs_diff_deg": statistics.median(db) if db else None,
                               "beta_max_abs_diff_deg": max(db) if db else None,
                               "n_stations": len(db), "n_expected_stations": expected,
                               "pass_beta_all_stations": bool(db) and len(db) == expected and max(db) <= LINE_BETA}
    if any(r["ab_gap_source"] == "max_across_runs" for r in stations):
        summary["blade_A_vs_B"]["pass_beta_all_stations"] = bool(expected) and all(r["ab_reliable"] for r in band_stations)
    return {"stations": stations, "summary": summary}


def write_sections_csv(path, section_rows):
    cols = ["r_R", "c_R", "beta_deg", "source", "c_R_depth", "beta_deg_depth", "c_R_sil", "beta_deg_sil",
            "c_R_proj", "beta_deg_proj", "c_R_A", "c_R_B", "beta_deg_A", "beta_deg_B",
            "c_R_A_sil", "c_R_B_sil", "beta_deg_A_sil", "beta_deg_B_sil", "open_A_sil", "open_B_sil",
            "n_points_A", "n_points_B", "n_views_A_sil", "n_views_B_sil", "r_mm",
            "chord_views_A_sil", "chord_views_B_sil", "chord_spread_mm_A_sil", "chord_spread_mm_B_sil"]
    cols += ["beta_ab_gap_deg", "c_R_ab_gap", "ab_reliable", "ab_gap_source"]
    cols += [f"reliable_{b}_sil" for b in ("A", "B") if any(f"reliable_{b}_sil" in r for r in section_rows)]
    for blade in ("A", "B"):
        cols += [f"chord_last_update_mm_{blade}_sil", f"chord_last_update_deg_{blade}_sil"]
        if any(f"chord_passes_{blade}_sil" in r for r in section_rows):
            cols += [f"chord_passes_{blade}_sil", f"chord_converged_{blade}_sil"]      # 前后缘点迭代的遍数、是否收敛
        if any(f"carve_outliers_{blade}_sil" in r for r in section_rows):
            cols += [f"carve_outliers_{blade}_sil"]          # 外包区域实际用的离群数（重雕过的站位比其他站位大）
        for end in ("P", "Q"):
            cols += [f"chord_views_{end}_{blade}_sil", f"chord_two_d_{end}_{blade}_sil"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in section_rows:
            r.update(blade_uncertainty(r))
            w.writerow(["" if r.get(c) is None else (f"{r[c]:.6g}" if isinstance(r[c], float) else r[c]) for c in cols])


def write_plots(out_dir, compare, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    st = compare["stations"]
    xs = [r["r_R"] for r in st]

    def series(key):
        return [r[key] if r[key] is not None else float("nan") for r in st]

    specs = [("c_R", "c/R", "cR_vs_rR.png", ("c_R_depth", "c_R_sil", "c_R_pe0", "c_R_uiuc")),
             ("beta", "beta (deg)", "beta_vs_rR.png", ("beta_depth", "beta_sil", "beta_pe0", "beta_uiuc"))]
    files = {}
    for key, ylabel, fname, (kd, ks, kp, ku) in specs:
        fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
        has_sil = any(r.get(ks) is not None for r in st)
        if any(r.get(kd) is not None for r in st):
            ax.plot(xs, series(kd), "-o", color="#1f5fbf", ms=4, lw=1.6, label="depth fusion")
        if has_sil:
            merged = any(r.get("ab_gap_source") == "max_across_runs" for r in st)
            ax.plot(xs, series(ks), "-", color="#2a9d4b", lw=1.6,
                    label="merged median" if merged else "silhouette mean (A, B)")
            for reliable, label in ((True, "reliable"), (False, "unreliable (open marker)")):
                pts = [r for r in st if bool(r.get("ab_reliable")) == reliable and r.get(ks) is not None]
                if pts:
                    ax.plot([r["r_R"] for r in pts], [r[ks] for r in pts], "D", ms=4.5,
                            mec="#2a9d4b", mfc="#2a9d4b" if reliable else "white", label=label, zorder=4)
            intervals = []
            for r in st:
                if merged:
                    gap = r.get("c_R_ab_gap" if key == "c_R" else "beta_ab_gap_deg")
                    if gap is None or r.get(ks) is None:
                        continue
                    half = gap * (r[ks] if key == "c_R" else 1) / 2
                    lo, hi = r[ks] - half, r[ks] + half
                else:
                    a, b = r.get(f"{key}_A_sil"), r.get(f"{key}_B_sil")
                    if a is None or b is None:
                        continue
                    lo, hi = min(a, b), max(a, b)
                intervals.append((r["r_R"], lo, hi))
            if intervals:
                xx, low, high = zip(*intervals)
                ax.vlines(xx, low, high, color="#2a9d4b", lw=1.4,
                          label="max scan A-B gap (not CI)" if merged else "A-B span (not CI)")
                ax.plot(xx, low, "_", color="#2a9d4b", ms=5)
                ax.plot(xx, high, "_", color="#2a9d4b", ms=5)
        if any(r[kp] is not None for r in st):
            ax.plot(xs, series(kp), "--s", color="#8a8a8a", ms=3.5, lw=1.2, label="APC PE0 design")
        if any(r[ku] is not None for r in st):
            ax.plot(xs, series(ku), "-.^", color="#c8571d", ms=3.5, lw=1.2, label="UIUC measured")
        ax.axvspan(BAND[0], BAND[1], color="#000000", alpha=0.05, lw=0)
        ax.set_xlabel("r/R")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0.1, 1.02)
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=False, fontsize=8)
        if title:
            ax.set_title(title, fontsize=10)
        fig.tight_layout()
        fig.savefig(out_dir / fname)
        plt.close(fig)
        files[key] = fname
    return files


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False))
