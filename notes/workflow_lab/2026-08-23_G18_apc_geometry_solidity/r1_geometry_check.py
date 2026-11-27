#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r1：对同时有 UIUC 实测几何且 r0 一对一对上的 APC 桨，比 PE0 设计弦长分布 vs UIUC 实测（PREREG §2 r1）。
产物：out_r1_geometry_check.json、geometry_r1.csv、log_r1.txt。
同时把 **全部 76 支**对上的桨的 PE0 几何特征写进 pe0_features.csv（r2 用）。"""
import csv
import json
import math
import statistics
from pathlib import Path

import numpy as np

import g18lib as L

HERE = Path(__file__).resolve().parent
med = statistics.median


def pe0_features(rec):
    rr = L.pe0_rows_rR(rec)
    f = L.geom_features_from_rows(rr)
    f["cR_profile"] = [L._interp(rr, 1, g) for g in L.GRID]
    f["twist_profile"] = [L._interp(rr, 2, g) for g in L.GRID]
    # 三种螺距定义在 0.75R 的值（r6 用）
    R = rec["radius_in"]
    tab = sorted(rec["table"], key=lambda t: t["station_in"])
    for key in ("pitch_quoted", "pitch_lete", "pitch_prather"):
        rows = [(t["station_in"] / R, t[key], 0.0) for t in tab]
        f[key + "_075"] = L._interp(rows, 1, 0.75)
        f[key + "_max"] = max(t[key] for t in tab)
    return f


def main():
    rows, props, meta = L.load_rows()
    prop_by = {p["prop"]: p for p in props}
    r0 = json.loads((HERE / "out_r0_mapping.json").read_text())
    matched = r0["matched"]
    pe0_by_file = {r["file"]: r for r in L.load_pe0_all()}
    geo_meas, gdiag = L.load_uiuc_geometry(set(p["prop"] for p in props))
    log = [f"r0 一对一 {len(matched)} 支；UIUC 实测几何对上主清单 {gdiag['n_matched']} 支"]

    # --- 全部 76 支的 PE0 特征 ---
    feat_rows = []
    pe0_feat = {}
    for m in matched:
        rec = pe0_by_file[m["pe0_file"]]
        f = pe0_features(rec)
        assert f["sigma_full"] is not None and f["cR_075"] is not None, m["prop"]
        pe0_feat[m["prop"]] = f
        feat_rows.append({"prop": m["prop"], "family": m["family"], "D_in": m["D_in"], "P_in": m["P_in"],
                          "pe0_file": m["pe0_file"], "pe0_radius_in": rec["radius_in"], "pe0_hubrad_in": rec["hubrad_in"],
                          "pe0_r_min": f["r_min"], "pe0_r_max": f["r_max"], "pe0_n_stations": f["n_rows"],
                          **{"pe0_" + k: f[k] for k in L.FEATURE_KEYS},
                          **{"pe0_" + k: f[k] for k in ("pitch_quoted_075", "pitch_lete_075", "pitch_prather_075",
                                                         "pitch_quoted_max", "pitch_lete_max", "pitch_prather_max")},
                          "has_uiuc_geom": m["prop"] in geo_meas,
                          **({"meas_" + k: geo_meas[m["prop"]][k] for k in L.FEATURE_KEYS} if m["prop"] in geo_meas else {})})
    with open(HERE / "pe0_features.csv", "w", newline="") as fh:
        keys = sorted({k for r in feat_rows for k in r}, key=lambda k: (k not in ("prop", "family", "D_in", "P_in"), k))
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in feat_rows:
            w.writerow(r)
    log.append(f"PE0 r/R 起点范围 {min(f['r_min'] for f in pe0_feat.values()):.3f}–{max(f['r_min'] for f in pe0_feat.values()):.3f}，"
               f"终点 {min(f['r_max'] for f in pe0_feat.values()):.3f}–{max(f['r_max'] for f in pe0_feat.values()):.3f}；"
               f"站位数 {min(f['n_rows'] for f in pe0_feat.values())}–{max(f['n_rows'] for f in pe0_feat.values())}")

    # --- 交集 ---
    inter = [m for m in matched if m["prop"] in geo_meas]
    log.append(f"交集（有 UIUC 实测几何）{len(inter)} 支：" + json.dumps(
        dict(__import__("collections").Counter(m["family"] for m in inter)), ensure_ascii=False))
    per = []
    for m in inter:
        p = m["prop"]
        a = pe0_feat[p]["cR_profile"]
        b = geo_meas[p]["cR_profile"]
        ok = [(x, y, g) for x, y, g in zip(a, b, L.GRID) if x is not None and y is not None and y > 0]
        rel = [(x - y) / y for x, y, g in ok]
        rel_in = [(x - y) / y for x, y, g in ok if g < 0.95 - 1e-9]
        rho, _ = L.spearman([x for x, _, _ in ok], [y for _, y, _ in ok])
        rho_in, _ = L.spearman([x for x, _, g in ok if g < 0.95 - 1e-9], [y for _, y, g in ok if g < 0.95 - 1e-9])
        ta = pe0_feat[p]["twist_profile"]
        tb = geo_meas[p]["beta_profile"]
        tok = [(x, y) for x, y in zip(ta, tb) if x is not None and y is not None]
        per.append({
            "prop": p, "family": m["family"], "D_in": m["D_in"], "P_in": m["P_in"], "n_stations_compared": len(ok),
            "chord_median_rel_err": med(rel), "chord_median_abs_rel_err": med([abs(r) for r in rel]),
            "chord_spearman": rho,
            "chord_median_rel_err_lt095": med(rel_in), "chord_median_abs_rel_err_lt095": med([abs(r) for r in rel_in]),
            "chord_spearman_lt095": rho_in,
            "sigma_pe0": pe0_feat[p]["sigma_full"], "sigma_meas": geo_meas[p]["sigma_full"],
            "cR075_pe0": pe0_feat[p]["cR_075"], "cR075_meas": geo_meas[p]["cR_075"],
            "beta075_pe0_twist": pe0_feat[p]["beta_075"], "beta075_meas": geo_meas[p]["beta_075"],
            "twist_median_abs_diff_deg": med([abs(x - y) for x, y in tok]),
            "twist_median_diff_deg": med([x - y for x, y in tok]),
            "per_station_rel_err": rel,
            "n_uiuc_geom_files": geo_meas[p]["n_geom_files"],
        })
    with open(HERE / "geometry_r1.csv", "w", newline="") as fh:
        keys = [k for k in per[0] if k != "per_station_rel_err"]
        w = csv.DictWriter(fh, fieldnames=keys + [f"rel_err_r{g:.2f}" for g in L.GRID])
        w.writeheader()
        for r in per:
            row = {k: r[k] for k in keys}
            prof = dict(zip([f"rel_err_r{g:.2f}" for g in L.GRID], r["per_station_rel_err"]))
            row.update(prof)
            w.writerow(row)

    def agg(key_pe0, key_meas):
        x = np.array([r[key_pe0] for r in per]); y = np.array([r[key_meas] for r in per])
        rel = (x - y) / y
        rho, rho_p = L.spearman(x, y)
        pr, pr_p = L.pearson(x, y)
        return {"n": len(x), "median_rel_err": float(np.median(rel)), "median_abs_rel_err": float(np.median(np.abs(rel))),
                "p90_abs_rel_err": float(np.percentile(np.abs(rel), 90)), "max_abs_rel_err": float(np.max(np.abs(rel))),
                "spearman": rho, "spearman_p": rho_p, "pearson": pr, "pearson_p": pr_p,
                "range_pe0": [float(x.min()), float(x.max())], "range_meas": [float(y.min()), float(y.max())]}

    across = {"sigma": agg("sigma_pe0", "sigma_meas"), "cR075": agg("cR075_pe0", "cR075_meas"),
              "beta075_twist_vs_beta": agg("beta075_pe0_twist", "beta075_meas")}
    # 逐站跨桨中位相对误差
    station = {}
    for i, g in enumerate(L.GRID):
        vals = [r["per_station_rel_err"][i] for r in per if len(r["per_station_rel_err"]) > i]
        station[f"{g:.2f}"] = {"median_rel_err": float(np.median(vals)), "median_abs_rel_err": float(np.median(np.abs(vals))), "n": len(vals)}
    per_prop_summary = {
        "chord_median_abs_rel_err__median_over_props": med([r["chord_median_abs_rel_err"] for r in per]),
        "chord_median_abs_rel_err__max_over_props": max(r["chord_median_abs_rel_err"] for r in per),
        "chord_spearman__median_over_props": med([r["chord_spearman"] for r in per]),
        "chord_spearman__min_over_props": min(r["chord_spearman"] for r in per),
        "chord_median_abs_rel_err_lt095__median_over_props": med([r["chord_median_abs_rel_err_lt095"] for r in per]),
        "chord_spearman_lt095__median_over_props": med([r["chord_spearman_lt095"] for r in per]),
        "twist_median_abs_diff_deg__median_over_props": med([r["twist_median_abs_diff_deg"] for r in per]),
        "twist_median_diff_deg__median_over_props": med([r["twist_median_diff_deg"] for r in per]),
    }
    by_family = {}
    for fam in sorted({r["family"] for r in per}):
        sub = [r for r in per if r["family"] == fam]
        x = np.array([r["sigma_pe0"] for r in sub]); y = np.array([r["sigma_meas"] for r in sub])
        xc = np.array([r["cR075_pe0"] for r in sub]); yc = np.array([r["cR075_meas"] for r in sub])
        by_family[fam] = {"n": len(sub),
                          "sigma_median_rel_err": float(np.median((x - y) / y)),
                          "sigma_spearman": L.spearman(x, y)[0] if len(sub) >= 3 else None,
                          "cR075_median_rel_err": float(np.median((xc - yc) / yc)),
                          "cR075_spearman": L.spearman(xc, yc)[0] if len(sub) >= 3 else None,
                          "chord_median_abs_rel_err__median": med([r["chord_median_abs_rel_err"] for r in sub])}
    P1 = {"spearman_sigma_ge_0.7": across["sigma"]["spearman"] >= 0.7,
          "cR075_median_abs_rel_err_le_0.15": across["cR075"]["median_abs_rel_err"] <= 0.15}
    P1["pass"] = all(P1.values())
    out = {"n_matched_r0": len(matched), "n_intersection": len(inter), "intersection_by_family": dict(__import__('collections').Counter(m["family"] for m in inter)),
           "across_props": across, "per_station_median": station, "per_prop_summary": per_prop_summary,
           "by_family": by_family, "P1": P1, "per_prop": per,
           "uiuc_geom_diag": {k: v for k, v in gdiag.items()}}
    (HERE / "out_r1_geometry_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, sort_keys=True))
    log.append("across_props: " + json.dumps(across, ensure_ascii=False, indent=1))
    log.append("per_station_median: " + json.dumps(station, ensure_ascii=False))
    log.append("per_prop_summary: " + json.dumps(per_prop_summary, ensure_ascii=False, indent=1))
    log.append("by_family: " + json.dumps(by_family, ensure_ascii=False, indent=1))
    log.append("P1: " + json.dumps(P1))
    (HERE / "log_r1.txt").write_text("\n".join(log))
    print("\n".join(log))


if __name__ == "__main__":
    main()
