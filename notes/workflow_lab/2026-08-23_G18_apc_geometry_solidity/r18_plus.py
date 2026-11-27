#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r18 起（每轮只改一处）。
  r18 PE0 全目录（453 个，只用几何表）按后缀类型的 c/R@0.75R 与 σ 普查——目录后缀字母带多少弦长信息 → out_r18_pe0_census.json
  r19 k=3                                                                                       → out_r19_k3.json
  r20 c/R_PE0 臂的安慰剂加到 20 个种子                                                          → out_r20_placebo20.json
  r21 σ 原值 + c/R 原值同时上                                                                   → out_r21_both_raw.json
产物另含 log_r18_plus.txt。本文件不使用任何 LLM；不读 PERFILES。"""
import json
import math
import re
from collections import defaultdict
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


def main():
    # ---------------- r18 PE0 全目录普查 ----------------
    P("== r18 PE0 全目录普查（453 文件；只用几何表）：按后缀的 c/R@0.75R 与 σ（2 叶且表可算的）")
    pe0 = L.load_pe0_all()
    groups = defaultdict(list)
    n_ok = 0
    for r in pe0:
        if r["blades"] != 2 or not r["table"]:
            continue
        rr = L.pe0_rows_rR(r)
        f = L.geom_features_from_rows(rr)
        if f is None or f["sigma_full"] is None or f["cR_075"] is None:
            continue
        n_ok += 1
        suf = r["suffix"].upper()
        # 归类：类型字母（E/SF/MR/F/R）+ 弦宽修饰符（W/N/NN）+ 其它
        base = re.sub(r"\(.*?\)", "", suf)  # 去括号注释
        base = re.sub(r"-(RH|LH|JK|PC|\d)$", "", base)
        key = base if base else "(none)=Sport"
        groups[key].append((r["model"], f["cR_075"], f["sigma_full"], r["D_decoded"], r["P_decoded"]))
    r18 = {"n_pe0_2blade_usable": n_ok, "by_suffix": {}}
    rows_out = []
    for k in sorted(groups, key=lambda k: -len(groups[k])):
        v = groups[k]
        c = np.array([x[1] for x in v]); s = np.array([x[2] for x in v])
        r18["by_suffix"][k] = {"n": len(v), "cR075_median": float(np.median(c)), "cR075_p10": float(np.percentile(c, 10)),
                               "cR075_p90": float(np.percentile(c, 90)), "sigma_median": float(np.median(s)),
                               "sigma_p10": float(np.percentile(s, 10)), "sigma_p90": float(np.percentile(s, 90)),
                               "D_range": [min(x[3] for x in v), max(x[3] for x in v)]}
        if len(v) >= 3:
            P(f"  {k:>14} n={len(v):3d}  c/R@0.75 中位 {np.median(c):.3f} [p10 {np.percentile(c,10):.3f}, p90 {np.percentile(c,90):.3f}]  σ 中位 {np.median(s):.4f} [{np.percentile(s,10):.4f}, {np.percentile(s,90):.4f}]  D {min(x[3] for x in v):g}–{max(x[3] for x in v):g}")
    # 同尺寸、只差 W/N 修饰符的配对：弦长差多少
    by_size = defaultdict(dict)
    for k, v in groups.items():
        for model, cR, sig, D, Pp in v:
            by_size[(D, Pp)][k] = cR
    pairs = {"W_vs_plain": [], "N_vs_plain": [], "NN_vs_plain": [], "E_vs_plain": [], "SF_vs_plain": [], "SF_vs_E": [], "MR_vs_E": [], "WE_vs_E": []}
    for (D, Pp), d in by_size.items():
        plain = d.get("(none)=Sport")
        if plain:
            for k, name in (("W", "W_vs_plain"), ("N", "N_vs_plain"), ("NN", "NN_vs_plain"), ("E", "E_vs_plain"), ("SF", "SF_vs_plain")):
                if k in d:
                    pairs[name].append(d[k] / plain - 1)
        if "E" in d:
            for k, name in (("SF", "SF_vs_E"), ("MR", "MR_vs_E"), ("WE", "WE_vs_E")):
                if k in d:
                    pairs[name].append(d[k] / d["E"] - 1)
    r18["same_size_pairs_cR075_ratio_minus_1"] = {k: {"n": len(v), "median": (float(np.median(v)) if v else None), "min": (float(min(v)) if v else None), "max": (float(max(v)) if v else None)} for k, v in pairs.items()}
    for k, v in r18["same_size_pairs_cR075_ratio_minus_1"].items():
        P(f"  同尺寸配对 {k}: n={v['n']}, c/R@0.75 相对差中位 {v['median']}, 范围 [{v['min']}, {v['max']}]")
    dump("out_r18_pe0_census.json", r18)

    # ---------------- 建模底座 ----------------
    rows, props_all, pe0_feat, meas_feat = M.load_population()
    P_all = sorted(props_all.values(), key=lambda p: p["prop"])
    fold_all, load_all, cells = M.make_folds(P_all)
    z_sig = lambda p: [math.log(pe0_feat[p]["sigma_full"])]
    z_cR = lambda p: [math.log(pe0_feat[p]["cR_075"])]
    z_none = lambda p: []
    base = M.run_arm(rows, P_all, fold_all, z_none)[0]

    # ---------------- r19 k=3 ----------------
    P("== r19 k=3（seed 31337），P_all")
    f, load = L.grouped_folds(cells, k=3, seed=31337)
    fm = {p["prop"]: fi for p, fi in zip(P_all, f)}
    b = M.run_arm(rows, P_all, fm, z_none)[0]
    r19 = {"fold_loads": load, "S": {t: {"median_over_props": float(np.median(list(b[t].values())))} for t in ("ct", "cq")}}
    for name, zf in (("S+sigma_PE0", z_sig), ("S+cR_PE0", z_cR)):
        per, _, _ = M.run_arm(rows, P_all, fm, zf)
        r19[name] = {t: {k: v for k, v in M.summarise(per[t], b[t]).items() if k in ("median_over_props", "paired_diff_median_pp", "wilcoxon_p", "wins", "losses")} for t in ("ct", "cq")}
        P(f"  {name}: CT {r19[name]['ct']['median_over_props']:.3f} (Δ {r19[name]['ct']['paired_diff_median_pp']:+.3f} p={r19[name]['ct']['wilcoxon_p']:.2g}) | CQ {r19[name]['cq']['median_over_props']:.3f} (Δ {r19[name]['cq']['paired_diff_median_pp']:+.3f} p={r19[name]['cq']['wilcoxon_p']:.2g})  [S: {r19['S']['ct']['median_over_props']:.3f} / {r19['S']['cq']['median_over_props']:.3f}]")
    dump("out_r19_k3.json", r19)

    # ---------------- r20 20 个种子安慰剂 ----------------
    P("== r20 安慰剂 20 个种子（0–19），P_all，一列 N(0,1) 每桨常数")
    names = [p["prop"] for p in P_all]
    meds = {"ct": [], "cq": []}
    diffs = {"ct": [], "cq": []}
    for sd in range(20):
        rng = np.random.default_rng(sd)
        zm = dict(zip(names, rng.standard_normal(len(names))))
        per, _, _ = M.run_arm(rows, P_all, fold_all, lambda p, zm=zm: [zm[p]])
        for t in ("ct", "cq"):
            s = M.summarise(per[t], base[t])
            meds[t].append(s["median_over_props"]); diffs[t].append(s["paired_diff_median_pp"])
    true = {"S+sigma_PE0": M.run_arm(rows, P_all, fold_all, z_sig)[0], "S+cR_PE0": M.run_arm(rows, P_all, fold_all, z_cR)[0]}
    r20 = {}
    for t in ("ct", "cq"):
        r20[t] = {"placebo_median_range": [min(meds[t]), max(meds[t])], "placebo_median_p05": float(np.percentile(meds[t], 5)),
                  "placebo_paired_diff_range": [min(diffs[t]), max(diffs[t])],
                  "true_sigma_PE0": float(np.median(list(true["S+sigma_PE0"][t].values()))),
                  "true_cR_PE0": float(np.median(list(true["S+cR_PE0"][t].values())))}
        r20[t]["n_placebo_below_true_sigma"] = int(sum(1 for m in meds[t] if m <= r20[t]["true_sigma_PE0"]))
        r20[t]["n_placebo_below_true_cR"] = int(sum(1 for m in meds[t] if m <= r20[t]["true_cR_PE0"]))
        P(f"  {t}: 安慰剂 20 种子中位范围 [{min(meds[t]):.3f}, {max(meds[t]):.3f}]；真 σ_PE0 {r20[t]['true_sigma_PE0']:.3f}（≤ 它的安慰剂 {r20[t]['n_placebo_below_true_sigma']}/20）；真 c/R_PE0 {r20[t]['true_cR_PE0']:.3f}（≤ 它的安慰剂 {r20[t]['n_placebo_below_true_cR']}/20）")
    dump("out_r20_placebo20.json", r20)

    # ---------------- r21 两列原值 ----------------
    P("== r21 σ 原值 + c/R 原值同时上，P_all")
    per, _, _ = M.run_arm(rows, P_all, fold_all, lambda p: [pe0_feat[p]["sigma_full"], pe0_feat[p]["cR_075"]])
    r21 = {t: {k: v for k, v in M.summarise(per[t], base[t]).items() if k in ("median_over_props", "paired_diff_median_pp", "wilcoxon_p", "wins", "losses", "boot95_lo", "boot95_hi")} for t in ("ct", "cq")}
    P(f"  S+sigma_raw+cR_raw: CT {r21['ct']['median_over_props']:.3f} (Δ {r21['ct']['paired_diff_median_pp']:+.3f} p={r21['ct']['wilcoxon_p']:.2g}) | CQ {r21['cq']['median_over_props']:.3f} (Δ {r21['cq']['paired_diff_median_pp']:+.3f} p={r21['cq']['wilcoxon_p']:.2g})")
    dump("out_r21_both_raw.json", r21)

    (HERE / "log_r18_plus.txt").write_text("\n".join(log))


if __name__ == "__main__":
    main()
