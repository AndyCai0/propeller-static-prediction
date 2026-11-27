#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r4 起的扩展轮（每轮只改一处），全部跑在 r2 的同一套折与同一模型形式上。PREREG §2 "r4 起"。
  r4  按系列拆报（apce / apcsf / apcsp）           → out_r4_by_series.json
  r5  转速三分档（按每桨自身 RPM 区间分位）          → out_r5_rpm_tertiles.json
  r6  PE0 三种 PITCH 定义 vs UIUC 标称螺距           → out_r6_pitch_defs.json
  r7  几何列换原值（不取 log）                       → out_r7_raw_vs_log.json
  r8  统计单位换成每桨一行（G13 口径）               → out_r8_per_prop_unit.json
  r9  PE0 六项几何（SIX）一起上                      → out_r9_six_features.json
  r10 实测优先、缺则 PE0 的混用列（覆盖率换精度）     → out_r10_mixed.json
  r11 系列 one-hot vs c/R_PE0：几何列能否吸收系列效应 → out_r11_series_onehot.json
  r12 全 UIUC 237 支：只给 APC 桨 PE0 列（其余置 0+指示列）→ out_r12_uiuc237.json
产物另含 log_r4_plus.txt。本文件不使用任何 LLM。"""
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

import g18lib as L
import modellib as M

HERE = Path(__file__).resolve().parent
log = []


def P(*a):
    s = " ".join(str(x) for x in a)
    log.append(s)
    print(s)


def dump(name, obj):
    (HERE / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True, default=float))


def summ_no_perprop(per, base=None):
    return {k: v for k, v in M.summarise(per, base).items()}


def main():
    rows, props_all, pe0_feat, meas_feat = M.load_population()
    P_all = sorted(props_all.values(), key=lambda p: p["prop"])
    P_int = [p for p in P_all if p["prop"] in meas_feat]
    fam_of = {p["prop"]: p["family"] for p in P_all}
    fold_all, load_all, _ = M.make_folds(P_all)
    fold_int, load_int, _ = M.make_folds(P_int)
    z_sig = lambda p: [math.log(pe0_feat[p]["sigma_full"])]
    z_cR = lambda p: [math.log(pe0_feat[p]["cR_075"])]
    z_none = lambda p: []
    base_all = {}
    arms_all = {}
    for name, zf in (("S", z_none), ("S+sigma_PE0", z_sig), ("S+cR_PE0", z_cR)):
        per, preds, _ = M.run_arm(rows, P_all, fold_all, zf)
        arms_all[name] = (per, preds)
    base_all = arms_all["S"][0]

    # ---------------- r4 按系列拆 ----------------
    P("== r4 按系列拆（P_all，同一套折外预测，只换汇总分组）")
    r4 = {}
    for fam in ("apce", "apcsf", "apcsp"):
        r4[fam] = {}
        props_f = [p for p in P_all if p["family"] == fam]
        for name in ("S", "S+sigma_PE0", "S+cR_PE0"):
            per = arms_all[name][0]
            for t in ("ct", "cq"):
                sub = {p["prop"]: per[t][p["prop"]] for p in props_f}
                bsub = {p["prop"]: base_all[t][p["prop"]] for p in props_f}
                r4[fam].setdefault(name, {})[t] = summ_no_perprop(sub, None if name == "S" else bsub)
            P(f"  {fam} ({len(props_f)}) {name}: CT {r4[fam][name]['ct']['median_over_props']:.3f} | CQ {r4[fam][name]['cq']['median_over_props']:.3f}"
              + ("" if name == "S" else f" | ΔCT {r4[fam][name]['ct']['paired_diff_median_pp']:+.3f} (p={r4[fam][name]['ct']['wilcoxon_p']:.3g}) ΔCQ {r4[fam][name]['cq']['paired_diff_median_pp']:+.3f} (p={r4[fam][name]['cq']['wilcoxon_p']:.3g})"))
    # 系列内 c/R_PE0 的离散度（为什么 apcsf 上效果可能不同）
    for fam in ("apce", "apcsf", "apcsp"):
        v = [pe0_feat[p["prop"]]["cR_075"] for p in P_all if p["family"] == fam]
        s = [pe0_feat[p["prop"]]["sigma_full"] for p in P_all if p["family"] == fam]
        r4[fam]["cR075_PE0_range"] = [min(v), max(v)]
        r4[fam]["cR075_PE0_cv"] = float(np.std(v) / np.mean(v))
        r4[fam]["sigma_PE0_range"] = [min(s), max(s)]
        r4[fam]["sigma_PE0_cv"] = float(np.std(s) / np.mean(s))
        P(f"  {fam}: c/R_PE0 范围 {min(v):.3f}–{max(v):.3f} (CV {r4[fam]['cR075_PE0_cv']:.3f}); σ_PE0 {min(s):.3f}–{max(s):.3f} (CV {r4[fam]['sigma_PE0_cv']:.3f})")
    dump("out_r4_by_series.json", r4)

    # ---------------- r5 转速三分档 ----------------
    P("== r5 转速三分档（每桨自身 RPM 区间按 1/3、2/3 分位切；行级 |%err| 的中位，按桨汇总再跨桨取中位）")
    r5 = {}
    rpm_by_prop = {}
    for r in rows:
        rpm_by_prop.setdefault(r["prop"], []).append(r["rpm"])
    cuts = {p: (np.percentile(v, 100 / 3), np.percentile(v, 200 / 3)) for p, v in rpm_by_prop.items()}

    def tier(pr):
        lo, hi = cuts[pr["prop"]]
        return "low" if pr["rpm"] <= lo else ("high" if pr["rpm"] > hi else "mid")
    for name in ("S", "S+sigma_PE0", "S+cR_PE0"):
        preds = arms_all[name][1]
        r5[name] = {}
        for t in ("ct", "cq"):
            r5[name][t] = {}
            for tr in ("low", "mid", "high"):
                per = {}
                for pr in preds:
                    if pr["target"] == t and tier(pr) == tr:
                        per.setdefault(pr["prop"], []).append(abs(pr["pct_err"]))
                perm = {p: float(np.median(v)) for p, v in per.items()}
                r5[name][t][tr] = {"n_props": len(perm), "median_over_props": float(np.median(list(perm.values())))}
            P(f"  {name} {t}: " + " | ".join(f"{tr} {r5[name][t][tr]['median_over_props']:.3f}" for tr in ("low", "mid", "high")))
    dump("out_r5_rpm_tertiles.json", r5)

    # ---------------- r6 PITCH 定义 ----------------
    P("== r6 PE0 三种 PITCH 定义在 0.75R 的值 / 全展向最大值 vs UIUC 标称螺距（P_all 76 支）")
    r6 = {}
    for key in ("pitch_quoted_075", "pitch_lete_075", "pitch_prather_075", "pitch_quoted_max", "pitch_lete_max", "pitch_prather_max"):
        rel = np.array([(pe0_feat[p["prop"]][key] - p["pitch_in"]) / p["pitch_in"] for p in P_all])
        r6[key] = {"median_rel_err": float(np.median(rel)), "median_abs_rel_err": float(np.median(np.abs(rel))),
                   "p90_abs_rel_err": float(np.percentile(np.abs(rel), 90)), "max_abs_rel_err": float(np.max(np.abs(rel))),
                   "n_within_2pct": int((np.abs(rel) <= 0.02).sum()), "n": len(rel)}
        P(f"  {key}: 中位相对误差 {r6[key]['median_rel_err']:+.4f}，中位绝对 {r6[key]['median_abs_rel_err']:.4f}，p90 {r6[key]['p90_abs_rel_err']:.4f}，≤2% 的 {r6[key]['n_within_2pct']}/{len(rel)}")
    # 同时给：UIUC 实测 β@0.75R 推的几何螺距比 vs 标称 P/D（交集 31 支），作对照
    pdg = np.array([(meas_feat[p["prop"]]["PD_geo"] - p["pitch_over_diameter"]) / p["pitch_over_diameter"] for p in P_int])
    r6["uiuc_meas_PD_geo_vs_nominal_PD"] = {"n": len(pdg), "median_rel_err": float(np.median(pdg)), "median_abs_rel_err": float(np.median(np.abs(pdg)))}
    pdg2 = np.array([(pe0_feat[p["prop"]]["PD_geo"] - p["pitch_over_diameter"]) / p["pitch_over_diameter"] for p in P_all])
    r6["pe0_twist_PD_geo_vs_nominal_PD"] = {"n": len(pdg2), "median_rel_err": float(np.median(pdg2)), "median_abs_rel_err": float(np.median(np.abs(pdg2)))}
    P(f"  对照：UIUC 实测 β@0.75R→几何螺距比 vs 标称 P/D（31 支）：中位 {r6['uiuc_meas_PD_geo_vs_nominal_PD']['median_rel_err']:+.4f}；PE0 TWIST@0.75R→几何螺距比 vs 标称 P/D（76 支）：中位 {r6['pe0_twist_PD_geo_vs_nominal_PD']['median_rel_err']:+.4f}")
    dump("out_r6_pitch_defs.json", r6)

    # ---------------- r7 原值 vs log ----------------
    P("== r7 几何列换原值（不取 log），P_all")
    r7 = {}
    for name, zf in (("S+sigma_PE0_raw", lambda p: [pe0_feat[p]["sigma_full"]]), ("S+cR_PE0_raw", lambda p: [pe0_feat[p]["cR_075"]])):
        per, _, _ = M.run_arm(rows, P_all, fold_all, zf)
        r7[name] = {t: summ_no_perprop(per[t], base_all[t]) for t in ("ct", "cq")}
        P(f"  {name}: CT {r7[name]['ct']['median_over_props']:.3f} (Δ {r7[name]['ct']['paired_diff_median_pp']:+.3f}, p={r7[name]['ct']['wilcoxon_p']:.3g}) | CQ {r7[name]['cq']['median_over_props']:.3f} (Δ {r7[name]['cq']['paired_diff_median_pp']:+.3f}, p={r7[name]['cq']['wilcoxon_p']:.3g})")
    dump("out_r7_raw_vs_log.json", r7)

    # ---------------- r8 每桨一行（G13 口径） ----------------
    P("== r8 统计单位换成每桨一行（y = 跨转速中位 CT/CQ；去掉转速项），P_all")
    r8 = {}
    X_rows = {p["prop"]: [1.0, math.log(p["diameter_in"]), math.log(p["pitch_in"]), p["pitch_over_diameter"]] for p in P_all}
    for name, zf in (("S", z_none), ("S+sigma_PE0", z_sig), ("S+cR_PE0", z_cR)):
        r8[name] = {}
        for t in ("ct", "cq"):
            X = np.array([X_rows[p["prop"]] + zf(p["prop"]) for p in P_all])
            y = np.log(np.array([p[t + "_med"] for p in P_all]))
            f = np.array([fold_all[p["prop"]] for p in P_all])
            yhat = np.full(len(P_all), np.nan)
            for k in range(5):
                pred, _ = L.ols_fit_predict(X[f != k], y[f != k], X[f == k])
                yhat[f == k] = pred
            err = np.abs(np.exp(yhat) - np.exp(y)) / np.exp(y) * 100
            per = {p["prop"]: float(e) for p, e in zip(P_all, err)}
            r8[name][t] = summ_no_perprop(per, None if name == "S" else r8["S"][t]["_per"])
            r8[name][t]["_per"] = per
        P(f"  {name}: CT {r8[name]['ct']['median_over_props']:.3f} | CQ {r8[name]['cq']['median_over_props']:.3f}"
          + ("" if name == "S" else f" | ΔCT {r8[name]['ct']['paired_diff_median_pp']:+.3f} (p={r8[name]['ct']['wilcoxon_p']:.3g}) ΔCQ {r8[name]['cq']['paired_diff_median_pp']:+.3f} (p={r8[name]['cq']['wilcoxon_p']:.3g})"))
    for name in r8:
        for t in ("ct", "cq"):
            r8[name][t].pop("_per")
    dump("out_r8_per_prop_unit.json", r8)

    # ---------------- r9 六项几何 ----------------
    P("== r9 PE0 六项几何（sigma_full, cR_075, r_maxchord, taper, beta_075(=TWIST), tip_slope）一起上，P_all")
    SIX = ["sigma_full", "cR_075", "r_maxchord", "taper", "beta_075", "tip_slope"]
    r9 = {}
    zf6 = lambda p: [pe0_feat[p][k] for k in SIX]
    per, _, _ = M.run_arm(rows, P_all, fold_all, zf6)
    r9["S+SIX_PE0_raw"] = {t: summ_no_perprop(per[t], base_all[t]) for t in ("ct", "cq")}
    zf5 = lambda p: [pe0_feat[p][k] for k in SIX if k != "sigma_full"]
    per, _, _ = M.run_arm(rows, P_all, fold_all, zf5)
    r9["S+FIVE_PE0_raw_no_sigma"] = {t: summ_no_perprop(per[t], base_all[t]) for t in ("ct", "cq")}
    zf2 = lambda p: [math.log(pe0_feat[p]["cR_075"]), pe0_feat[p]["tip_slope"]]
    per, _, _ = M.run_arm(rows, P_all, fold_all, zf2)
    r9["S+logcR+tip_slope"] = {t: summ_no_perprop(per[t], base_all[t]) for t in ("ct", "cq")}
    for name in r9:
        P(f"  {name}: CT {r9[name]['ct']['median_over_props']:.3f} (Δ {r9[name]['ct']['paired_diff_median_pp']:+.3f}, p={r9[name]['ct']['wilcoxon_p']:.3g}) | CQ {r9[name]['cq']['median_over_props']:.3f} (Δ {r9[name]['cq']['paired_diff_median_pp']:+.3f}, p={r9[name]['cq']['wilcoxon_p']:.3g})")
    # 六列配平安慰剂
    meds = {"ct": [], "cq": []}
    names = [p["prop"] for p in P_all]
    for sd in range(10):
        rng = np.random.default_rng(100 + sd)
        zm = dict(zip(names, rng.standard_normal((len(names), 6)).tolist()))
        per, _, _ = M.run_arm(rows, P_all, fold_all, lambda p, zm=zm: zm[p])
        for t in ("ct", "cq"):
            meds[t].append(float(np.median(list(per[t].values()))))
    r9["placebo_6cols_10seeds"] = {t: {"range": [min(meds[t]), max(meds[t])], "median": float(np.median(meds[t]))} for t in ("ct", "cq")}
    P(f"  六列安慰剂 10 种子：CT [{min(meds['ct']):.3f}, {max(meds['ct']):.3f}]，CQ [{min(meds['cq']):.3f}, {max(meds['cq']):.3f}]")
    dump("out_r9_six_features.json", r9)

    # ---------------- r10 混用 ----------------
    P("== r10 混用列：有实测几何用实测、否则用 PE0（P_all，覆盖率 100%），与纯 PE0 列比")
    r10 = {}
    def mixed_sig(p):
        return [math.log(meas_feat[p]["sigma_full"] if p in meas_feat else pe0_feat[p]["sigma_full"])]
    def mixed_cR(p):
        return [math.log(meas_feat[p]["cR_075"] if p in meas_feat else pe0_feat[p]["cR_075"])]
    for name, zf in (("S+sigma_mixed", mixed_sig), ("S+cR_mixed", mixed_cR)):
        per, _, _ = M.run_arm(rows, P_all, fold_all, zf)
        r10[name] = {t: summ_no_perprop(per[t], base_all[t]) for t in ("ct", "cq")}
        # 与纯 PE0 臂配对
        pe0name = "S+sigma_PE0" if "sigma" in name else "S+cR_PE0"
        for t in ("ct", "cq"):
            r10[name][t]["vs_pure_PE0"] = {k: v for k, v in M.summarise(per[t], arms_all[pe0name][0][t]).items() if k.startswith(("paired", "boot", "wilcoxon", "wins", "losses", "ties"))}
        P(f"  {name}: CT {r10[name]['ct']['median_over_props']:.3f} | CQ {r10[name]['cq']['median_over_props']:.3f}；与纯 PE0 臂配对差 CT {r10[name]['ct']['vs_pure_PE0']['paired_diff_median_pp']:+.3f} (p={r10[name]['ct']['vs_pure_PE0']['wilcoxon_p']:.3g}) CQ {r10[name]['cq']['vs_pure_PE0']['paired_diff_median_pp']:+.3f} (p={r10[name]['cq']['vs_pure_PE0']['wilcoxon_p']:.3g})")
    r10["coverage"] = {"n_meas": len(P_int), "n_pe0_only": len(P_all) - len(P_int)}
    dump("out_r10_mixed.json", r10)

    # ---------------- r11 系列 one-hot vs 几何 ----------------
    P("== r11 系列 one-hot（apcsf, apcsp 两列，apce 为基准）vs c/R_PE0：几何列能否吸收系列效应，P_all")
    r11 = {}
    def onehot(p):
        f = fam_of[p]
        return [1.0 if f == "apcsf" else 0.0, 1.0 if f == "apcsp" else 0.0]
    arms = {"S+series": onehot, "S+series+cR_PE0": lambda p: onehot(p) + z_cR(p), "S+series+sigma_PE0": lambda p: onehot(p) + z_sig(p)}
    per_series = None
    per_keep = {}
    for name, zf in arms.items():
        per, _, coefs = M.run_arm(rows, P_all, fold_all, zf)
        per_keep[name] = per
        r11[name] = {t: summ_no_perprop(per[t], base_all[t]) for t in ("ct", "cq")}
        r11[name]["coef_full_data"] = coefs
        if name == "S+series":
            per_series = per
        else:
            for t in ("ct", "cq"):
                r11[name][t]["vs_S+series"] = {k: v for k, v in M.summarise(per[t], per_series[t]).items() if k.startswith(("paired", "boot", "wilcoxon", "wins", "losses", "ties", "mde"))}
        P(f"  {name}: CT {r11[name]['ct']['median_over_props']:.3f} (Δvs S {r11[name]['ct']['paired_diff_median_pp']:+.3f}, p={r11[name]['ct']['wilcoxon_p']:.3g}) | CQ {r11[name]['cq']['median_over_props']:.3f} (Δvs S {r11[name]['cq']['paired_diff_median_pp']:+.3f}, p={r11[name]['cq']['wilcoxon_p']:.3g})"
          + ("" if name == "S+series" else f" | vs S+series: ΔCT {r11[name]['ct']['vs_S+series']['paired_diff_median_pp']:+.3f} (p={r11[name]['ct']['vs_S+series']['wilcoxon_p']:.3g}) ΔCQ {r11[name]['cq']['vs_S+series']['paired_diff_median_pp']:+.3f} (p={r11[name]['cq']['vs_S+series']['wilcoxon_p']:.3g})"))
    # 反向：cR_PE0 臂再加 series
    for t in ("ct", "cq"):
        r11["S+cR_PE0"] = r11.get("S+cR_PE0", {})
        r11["S+cR_PE0"][t] = {k: v for k, v in M.summarise(arms_all["S+cR_PE0"][0][t], base_all[t]).items()}
        r11["S+series+cR_PE0"][t]["vs_S+cR_PE0"] = {k: v for k, v in M.summarise(
            per_keep["S+series+cR_PE0"][t], arms_all["S+cR_PE0"][0][t]).items()
            if k.startswith(("paired", "boot", "wilcoxon", "wins", "losses", "ties", "mde"))}
        P(f"  S+series+cR_PE0 vs S+cR_PE0 ({t}): Δ {r11['S+series+cR_PE0'][t]['vs_S+cR_PE0']['paired_diff_median_pp']:+.3f} pp (p={r11['S+series+cR_PE0'][t]['vs_S+cR_PE0']['wilcoxon_p']:.3g}, MDE {r11['S+series+cR_PE0'][t]['vs_S+cR_PE0']['mde_pp']:.3f})")
    dump("out_r11_series_onehot.json", r11)

    # ---------------- r12 全 UIUC 237 支 ----------------
    P("== r12 全 UIUC 主清单 237 支：S（全库）vs S + [cR_PE0 列（非 APC 桨置 0）+ 'has_PE0' 指示列]；只看 APC 76 支上的折外误差")
    rows237, props237, meta237 = L.load_rows()
    P237 = sorted(props237, key=lambda p: p["prop"])
    fold237, load237, cells237 = M.make_folds(P237)
    P(f"  237 支 / {len(rows237)} 行 / {len(set(cells237))} 格，折载 {load237}")
    r12 = {"n_props": len(P237), "n_rows": len(rows237), "fold_loads": load237}
    apc_set = set(p["prop"] for p in P_all)
    def z12(p):
        if p in apc_set:
            return [math.log(pe0_feat[p]["cR_075"]), 1.0]
        return [0.0, 0.0]
    def z12_sig(p):
        if p in apc_set:
            return [math.log(pe0_feat[p]["sigma_full"]), 1.0]
        return [0.0, 0.0]
    def z12_ind(p):
        return [1.0 if p in apc_set else 0.0]
    res12 = {}
    for name, zf in (("S_237", z_none), ("S_237+hasPE0", z12_ind), ("S_237+cR_PE0+hasPE0", z12), ("S_237+sigma_PE0+hasPE0", z12_sig)):
        per, _, _ = M.run_arm(rows237, P237, fold237, zf)
        res12[name] = per
        sub = {t: {p: per[t][p] for p in per[t] if p in apc_set} for t in ("ct", "cq")}
        allp = {t: per[t] for t in ("ct", "cq")}
        r12[name] = {"apc76": {t: summ_no_perprop(sub[t], None if name == "S_237" else {p: res12["S_237"][t][p] for p in sub[t]}) for t in ("ct", "cq")},
                     "all237": {t: {"median_over_props": float(np.median(list(allp[t].values())))} for t in ("ct", "cq")}}
        P(f"  {name}: APC76 CT {r12[name]['apc76']['ct']['median_over_props']:.3f} | CQ {r12[name]['apc76']['cq']['median_over_props']:.3f}"
          + ("" if name == "S_237" else f" (Δ {r12[name]['apc76']['ct']['paired_diff_median_pp']:+.3f} p={r12[name]['apc76']['ct']['wilcoxon_p']:.3g} / {r12[name]['apc76']['cq']['paired_diff_median_pp']:+.3f} p={r12[name]['apc76']['cq']['wilcoxon_p']:.3g})")
          + f" | 全 237 CT {r12[name]['all237']['ct']['median_over_props']:.3f} CQ {r12[name]['all237']['cq']['median_over_props']:.3f}")
    dump("out_r12_uiuc237.json", r12)

    (HERE / "log_r4_plus.txt").write_text("\n".join(log))


if __name__ == "__main__":
    main()
