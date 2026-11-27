#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r13 起（每轮只改一处），同一模型形式。
  r13 留一系列（leave-one-series-out）：几何列能否把模型带到没见过的系列   → out_r13_loso.json
  r14 σ 的展向范围换成 [0.30, 1.00]（sigma_30）                               → out_r14_sigma30.json
  r15 c/R 取哪个站位最有信息（0.30…0.95、cR_max）                             → out_r15_station_scan.json
  r16 折种子敏感性（seed 31337 → 1,2,3,4）                                    → out_r16_fold_seed.json
  r17 10 折（k=10）                                                           → out_r17_k10.json
产物另含 log_r13_plus.txt。本文件不使用任何 LLM。"""
import json
import math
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
    rows, props_all, pe0_feat, meas_feat = M.load_population()
    P_all = sorted(props_all.values(), key=lambda p: p["prop"])
    fam_of = {p["prop"]: p["family"] for p in P_all}
    fold_all, load_all, cells = M.make_folds(P_all)
    z_sig = lambda p: [math.log(pe0_feat[p]["sigma_full"])]
    z_cR = lambda p: [math.log(pe0_feat[p]["cR_075"])]
    z_none = lambda p: []
    base = M.run_arm(rows, P_all, fold_all, z_none)[0]

    # ---------------- r13 留一系列 ----------------
    P("== r13 留一系列（训练 = 另两个系列；测试 = 藏起来的那个系列；误差按桨）")
    r13 = {}
    for held in ("apce", "apcsf", "apcsp"):
        fold_loso = {p["prop"]: (0 if p["family"] == held else 1) for p in P_all}
        # run_arm 以 fold 值分折：fold 0 = 测试（藏起来的系列），fold 1 = 其余；但 run_arm 会把每个折都当测试一次——只取 fold 0 的结果
        r13[held] = {}
        for name, zf in (("S", z_none), ("S+sigma_PE0", z_sig), ("S+cR_PE0", z_cR)):
            per, preds, _ = M.run_arm(rows, P_all, fold_loso, zf)
            sub = {t: {p: per[t][p] for p in per[t] if fam_of[p] == held} for t in ("ct", "cq")}
            if name == "S":
                bsub = sub
            r13[held][name] = {t: M.summarise(sub[t], None if name == "S" else bsub[t]) for t in ("ct", "cq")}
            P(f"  藏 {held} ({len(sub['ct'])}) {name}: CT {r13[held][name]['ct']['median_over_props']:.3f} | CQ {r13[held][name]['cq']['median_over_props']:.3f}"
              + ("" if name == "S" else f" | ΔCT {r13[held][name]['ct']['paired_diff_median_pp']:+.3f} (p={r13[held][name]['ct']['wilcoxon_p']:.3g}) ΔCQ {r13[held][name]['cq']['paired_diff_median_pp']:+.3f} (p={r13[held][name]['cq']['wilcoxon_p']:.3g})"))
        # 藏起来的系列的 c/R 是否落在训练系列范围内
        tr = [pe0_feat[p["prop"]]["cR_075"] for p in P_all if p["family"] != held]
        te = [pe0_feat[p["prop"]]["cR_075"] for p in P_all if p["family"] == held]
        r13[held]["cR_train_range"] = [min(tr), max(tr)]
        r13[held]["cR_test_range"] = [min(te), max(te)]
        r13[held]["n_test_outside_train_range"] = int(sum(1 for v in te if v < min(tr) or v > max(tr)))
        P(f"    c/R 训练范围 {min(tr):.3f}–{max(tr):.3f}，测试范围 {min(te):.3f}–{max(te):.3f}，测试落在训练范围外的 {r13[held]['n_test_outside_train_range']}/{len(te)}")
    dump("out_r13_loso.json", r13)

    # ---------------- r14 sigma_30 ----------------
    P("== r14 σ 展向范围 [0.30,1.00]（sigma_30）代替 [0.15,1.00]，P_all 五折")
    r14 = {}
    per, _, _ = M.run_arm(rows, P_all, fold_all, lambda p: [math.log(pe0_feat[p]["sigma_30"])])
    r14["S+sigma30_PE0"] = {t: M.summarise(per[t], base[t]) for t in ("ct", "cq")}
    P(f"  S+sigma30_PE0: CT {r14['S+sigma30_PE0']['ct']['median_over_props']:.3f} (Δ {r14['S+sigma30_PE0']['ct']['paired_diff_median_pp']:+.3f}, p={r14['S+sigma30_PE0']['ct']['wilcoxon_p']:.3g}) | CQ {r14['S+sigma30_PE0']['cq']['median_over_props']:.3f} (Δ {r14['S+sigma30_PE0']['cq']['paired_diff_median_pp']:+.3f}, p={r14['S+sigma30_PE0']['cq']['wilcoxon_p']:.3g})")
    dump("out_r14_sigma30.json", r14)

    # ---------------- r15 站位扫描 ----------------
    P("== r15 c/R 取哪个站位（PE0 曲线在 0.30…0.95 各站 + cR_max），P_all 五折，只报跨桨中位")
    pe0_recs = {r["file"]: r for r in L.load_pe0_all()}
    r0 = json.loads((HERE / "out_r0_mapping.json").read_text())
    file_of = {m["prop"]: m["pe0_file"] for m in r0["matched"]}
    prof = {}
    for p in P_all:
        rr = L.pe0_rows_rR(pe0_recs[file_of[p["prop"]]])
        prof[p["prop"]] = {g: L._interp(rr, 1, g) for g in L.GRID}
    r15 = {}
    for g in L.GRID:
        if g < 0.30 or g > 0.95:
            continue
        per, _, _ = M.run_arm(rows, P_all, fold_all, lambda p, g=g: [math.log(prof[p][g])])
        r15[f"cR@{g:.2f}"] = {t: {k: v for k, v in M.summarise(per[t], base[t]).items() if k in ("median_over_props", "paired_diff_median_pp", "wilcoxon_p", "wins", "losses")} for t in ("ct", "cq")}
    per, _, _ = M.run_arm(rows, P_all, fold_all, lambda p: [math.log(pe0_feat[p]["cR_max"])])
    r15["cR_max"] = {t: {k: v for k, v in M.summarise(per[t], base[t]).items() if k in ("median_over_props", "paired_diff_median_pp", "wilcoxon_p", "wins", "losses")} for t in ("ct", "cq")}
    for k, v in r15.items():
        P(f"  {k}: CT {v['ct']['median_over_props']:.3f} (Δ {v['ct']['paired_diff_median_pp']:+.3f}, p={v['ct']['wilcoxon_p']:.3g}) | CQ {v['cq']['median_over_props']:.3f} (Δ {v['cq']['paired_diff_median_pp']:+.3f}, p={v['cq']['wilcoxon_p']:.3g})")
    dump("out_r15_station_scan.json", r15)

    # ---------------- r16 折种子 ----------------
    P("== r16 折种子敏感性（grouped_folds seed 31337 → 1,2,3,4），P_all")
    r16 = {}
    for sd in (31337, 1, 2, 3, 4):
        f, load = L.grouped_folds(cells, k=5, seed=sd)
        fm = {p["prop"]: fi for p, fi in zip(P_all, f)}
        b = M.run_arm(rows, P_all, fm, z_none)[0]
        r16[sd] = {"fold_loads": load}
        for name, zf in (("S+sigma_PE0", z_sig), ("S+cR_PE0", z_cR)):
            per, _, _ = M.run_arm(rows, P_all, fm, zf)
            r16[sd][name] = {t: {k: v for k, v in M.summarise(per[t], b[t]).items() if k in ("median_over_props", "paired_diff_median_pp", "wilcoxon_p", "wins", "losses")} for t in ("ct", "cq")}
        r16[sd]["S"] = {t: {"median_over_props": float(np.median(list(b[t].values())))} for t in ("ct", "cq")}
        P(f"  seed {sd} 折载 {load}: S CT {r16[sd]['S']['ct']['median_over_props']:.3f} CQ {r16[sd]['S']['cq']['median_over_props']:.3f} | +σ CT {r16[sd]['S+sigma_PE0']['ct']['median_over_props']:.3f} (Δ {r16[sd]['S+sigma_PE0']['ct']['paired_diff_median_pp']:+.3f} p={r16[sd]['S+sigma_PE0']['ct']['wilcoxon_p']:.2g}) CQ {r16[sd]['S+sigma_PE0']['cq']['median_over_props']:.3f} (Δ {r16[sd]['S+sigma_PE0']['cq']['paired_diff_median_pp']:+.3f} p={r16[sd]['S+sigma_PE0']['cq']['wilcoxon_p']:.2g}) | +cR CT {r16[sd]['S+cR_PE0']['ct']['median_over_props']:.3f} (Δ {r16[sd]['S+cR_PE0']['ct']['paired_diff_median_pp']:+.3f} p={r16[sd]['S+cR_PE0']['ct']['wilcoxon_p']:.2g}) CQ {r16[sd]['S+cR_PE0']['cq']['median_over_props']:.3f} (Δ {r16[sd]['S+cR_PE0']['cq']['paired_diff_median_pp']:+.3f} p={r16[sd]['S+cR_PE0']['cq']['wilcoxon_p']:.2g})")
    dump("out_r16_fold_seed.json", r16)

    # ---------------- r17 十折 ----------------
    P("== r17 k=10（seed 31337），P_all")
    f, load = L.grouped_folds(cells, k=10, seed=31337)
    fm = {p["prop"]: fi for p, fi in zip(P_all, f)}
    b = M.run_arm(rows, P_all, fm, z_none)[0]
    r17 = {"fold_loads": load, "S": {t: {"median_over_props": float(np.median(list(b[t].values())))} for t in ("ct", "cq")}}
    for name, zf in (("S+sigma_PE0", z_sig), ("S+cR_PE0", z_cR)):
        per, _, _ = M.run_arm(rows, P_all, fm, zf)
        r17[name] = {t: {k: v for k, v in M.summarise(per[t], b[t]).items() if k in ("median_over_props", "paired_diff_median_pp", "wilcoxon_p", "wins", "losses")} for t in ("ct", "cq")}
        P(f"  {name}: CT {r17[name]['ct']['median_over_props']:.3f} (Δ {r17[name]['ct']['paired_diff_median_pp']:+.3f} p={r17[name]['ct']['wilcoxon_p']:.2g}) | CQ {r17[name]['cq']['median_over_props']:.3f} (Δ {r17[name]['cq']['paired_diff_median_pp']:+.3f} p={r17[name]['cq']['wilcoxon_p']:.2g})  [S: {r17['S']['ct']['median_over_props']:.3f} / {r17['S']['cq']['median_over_props']:.3f}]")
    dump("out_r17_k10.json", r17)

    (HERE / "log_r13_plus.txt").write_text("\n".join(log))


if __name__ == "__main__":
    main()
