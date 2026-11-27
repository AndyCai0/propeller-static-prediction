#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r2：把 PE0 算的 σ / c/R@0.75R 喂给"只用尺寸"的对数线性单一模型；r3：列数配平安慰剂 ≥10 种子。
产物：out_r2_model.json、out_r3_placebo.json、predictions_r2.csv、folds_r2.csv、log_r2_r3.txt。PREREG §2 r2/r3。"""
import csv
import json
import math
from pathlib import Path

import numpy as np

import g18lib as L
import modellib as M

HERE = Path(__file__).resolve().parent


def main():
    rows, props_all, pe0_feat, meas_feat = M.load_population()
    P_all = sorted(props_all.values(), key=lambda p: p["prop"])
    P_int = [p for p in P_all if p["prop"] in meas_feat]
    fam_of = {p["prop"]: p["family"] for p in P_all}
    log = [f"P_all {len(P_all)} 支 / {sum(1 for r in rows)} 行；P_int {len(P_int)} 支 / {sum(1 for r in rows if r['prop'] in meas_feat)} 行"]
    log.append("P_all 按系列: " + json.dumps(dict(__import__('collections').Counter(p['family'] for p in P_all))))
    log.append("P_int 按系列: " + json.dumps(dict(__import__('collections').Counter(p['family'] for p in P_int))))

    arms_def = {
        "S": lambda p: [],
        "S+sigma_PE0": lambda p: [math.log(pe0_feat[p]["sigma_full"])],
        "S+cR_PE0": lambda p: [math.log(pe0_feat[p]["cR_075"])],
        "S+sigma_PE0+cR_PE0": lambda p: [math.log(pe0_feat[p]["sigma_full"]), math.log(pe0_feat[p]["cR_075"])],
        "S+sigma_meas": lambda p: [math.log(meas_feat[p]["sigma_full"])],
        "S+cR_meas": lambda p: [math.log(meas_feat[p]["cR_075"])],
    }
    results = {}
    all_preds = []
    fold_rows = []
    for pop_name, pop in (("P_all", P_all), ("P_int", P_int)):
        fold_map, load, cells = M.make_folds(pop)
        agree = M.g15_fold_agreement(fold_map)
        log.append(f"{pop_name}: 尺寸格 {len(set(cells))} 个，折载 {load}，与 G15 folds.csv 重叠 {agree}")
        for p in pop:
            fold_rows.append({"population": pop_name, "prop": p["prop"], "family": p["family"], "size_cell": L.size_cell(p["diameter_in"], p["pitch_in"]), "fold": fold_map[p["prop"]]})
        arms = ["S", "S+sigma_PE0", "S+cR_PE0", "S+sigma_PE0+cR_PE0"] + (["S+sigma_meas", "S+cR_meas"] if pop_name == "P_int" else [])
        res = {"n_props": len(pop), "n_size_cells": len(set(cells)), "fold_loads": load, "g15_fold_agreement": agree, "arms": {}}
        base = None
        for a in arms:
            per, preds, coefs = M.run_arm(rows, pop, fold_map, arms_def[a])
            if a == "S":
                base = per
            entry = {"coef_full_data": coefs, "coef_names": ["1", "logD", "logP", "P/D", "log10(nD2)"] + {
                "S": [], "S+sigma_PE0": ["log sigma_PE0"], "S+cR_PE0": ["log cR075_PE0"],
                "S+sigma_PE0+cR_PE0": ["log sigma_PE0", "log cR075_PE0"], "S+sigma_meas": ["log sigma_meas"], "S+cR_meas": ["log cR075_meas"]}[a]}
            for t in ("ct", "cq"):
                entry[t] = M.summarise(per[t], None if a == "S" else base[t])
                entry[t]["by_family"] = M.by_family(per[t], fam_of)
                entry[t]["per_prop"] = per[t]
            res["arms"][a] = entry
            for pr in preds:
                pr["population"] = pop_name
                pr["arm"] = a
                all_preds.append(pr)
            log.append(f"{pop_name} {a}: CT {entry['ct']['median_over_props']:.3f}% | CQ {entry['cq']['median_over_props']:.3f}%"
                       + ("" if a == "S" else f" | ΔCT {entry['ct']['paired_diff_median_pp']:+.3f} pp (p={entry['ct']['wilcoxon_p']:.4g}, {entry['ct']['wins']}/{entry['ct']['losses']}) "
                                              f"| ΔCQ {entry['cq']['paired_diff_median_pp']:+.3f} pp (p={entry['cq']['wilcoxon_p']:.4g}, {entry['cq']['wins']}/{entry['cq']['losses']})"))
        # P3（只在 P_int）
        if pop_name == "P_int":
            for t in ("ct", "cq"):
                gain_meas = res["arms"]["S"][t]["median_over_props"] - res["arms"]["S+sigma_meas"][t]["median_over_props"]
                gain_pe0 = res["arms"]["S"][t]["median_over_props"] - res["arms"]["S+sigma_PE0"][t]["median_over_props"]
                res[f"P3_{t}"] = {"gain_meas_pp": gain_meas, "gain_pe0_pp": gain_pe0,
                                  "ratio": (gain_pe0 / gain_meas) if abs(gain_meas) > 1e-12 else None,
                                  "ratio_ge_0.5": (gain_pe0 / gain_meas >= 0.5) if abs(gain_meas) > 1e-12 else None}
                log.append(f"P3 {t}: gain_meas {gain_meas:+.3f} pp, gain_pe0 {gain_pe0:+.3f} pp, ratio {res[f'P3_{t}']['ratio']}")
        results[pop_name] = res

    # ---- r3 安慰剂 ----
    placebo = {}
    for pop_name, pop in (("P_all", P_all), ("P_int", P_int)):
        fold_map, load, cells = M.make_folds(pop)
        base = {t: results[pop_name]["arms"]["S"][t]["per_prop"] for t in ("ct", "cq")}
        seeds = list(range(10))
        pl = {"seeds": seeds, "per_seed": {}}
        names = [p["prop"] for p in pop]
        for sd in seeds:
            rng = np.random.default_rng(sd)
            zmap = dict(zip(names, rng.standard_normal(len(names))))
            per, _, _ = M.run_arm(rows, pop, fold_map, lambda p, zm=zmap: [zm[p]])
            pl["per_seed"][sd] = {t: {k: v for k, v in M.summarise(per[t], base[t]).items() if k != "per_prop"} for t in ("ct", "cq")}
        for t in ("ct", "cq"):
            meds = [pl["per_seed"][sd][t]["median_over_props"] for sd in seeds]
            diffs = [pl["per_seed"][sd][t]["paired_diff_median_pp"] for sd in seeds]
            pl[f"{t}_median_range"] = [min(meds), max(meds)]
            pl[f"{t}_median_median"] = float(np.median(meds))
            pl[f"{t}_paired_diff_range_pp"] = [min(diffs), max(diffs)]
            true_med = results[pop_name]["arms"]["S+sigma_PE0"][t]["median_over_props"]
            true_cR = results[pop_name]["arms"]["S+cR_PE0"][t]["median_over_props"]
            pl[f"{t}_true_sigma_PE0_below_placebo_min"] = bool(true_med < min(meds))
            pl[f"{t}_true_cR_PE0_below_placebo_min"] = bool(true_cR < min(meds))
            log.append(f"r3 {pop_name} {t}: 安慰剂 10 种子中位 |%err| 范围 [{min(meds):.3f}, {max(meds):.3f}]（基线 S {results[pop_name]['arms']['S'][t]['median_over_props']:.3f}）；"
                       f"真 σ_PE0 {true_med:.3f} 低于安慰剂最小值: {pl[f'{t}_true_sigma_PE0_below_placebo_min']}；真 cR_PE0 {true_cR:.3f}: {pl[f'{t}_true_cR_PE0_below_placebo_min']}")
        placebo[pop_name] = pl

    # ---- P2 判定 ----
    P2 = {}
    for t in ("ct", "cq"):
        a = results["P_all"]["arms"]["S+sigma_PE0"][t]
        P2[t] = {"lower_than_S": a["median_over_props"] < results["P_all"]["arms"]["S"][t]["median_over_props"],
                 "wilcoxon_p_lt_0.05": a["wilcoxon_p"] < 0.05,
                 "below_placebo_min": placebo["P_all"][f"{t}_true_sigma_PE0_below_placebo_min"]}
        P2[t]["pass"] = all(P2[t].values())
        log.append(f"P2 {t}: {P2[t]}")
    results["P2"] = P2

    def strip(o):
        if isinstance(o, dict):
            return {k: strip(v) for k, v in o.items()}
        return o
    (HERE / "out_r2_model.json").write_text(json.dumps(strip(results), ensure_ascii=False, indent=1, sort_keys=True))
    (HERE / "out_r3_placebo.json").write_text(json.dumps(placebo, ensure_ascii=False, indent=1, sort_keys=True))
    with open(HERE / "predictions_r2.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["population", "arm", "prop", "family", "rpm", "target", "actual", "pred", "pct_err", "fold"])
        w.writeheader()
        for pr in all_preds:
            w.writerow(pr)
    with open(HERE / "folds_r2.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["population", "prop", "family", "size_cell", "fold"])
        w.writeheader()
        for fr in fold_rows:
            w.writerow(fr)
    (HERE / "log_r2_r3.txt").write_text("\n".join(log))
    print("\n".join(log))


if __name__ == "__main__":
    main()
