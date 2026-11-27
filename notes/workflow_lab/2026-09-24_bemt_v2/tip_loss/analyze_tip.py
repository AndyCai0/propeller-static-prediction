"""汇总：叶尖损失各配置在留出集 76 支上的并列表（与 ../pe0_thickness/REPORT.txt 表 2.1、2.4 同样的列），判断标准，标定参数。

列与算法（与 ../pe0_thickness/analyze_t.py、within_series.py 相同）：
  - CT、CQ 误差：每支桨内各转速 |相对误差| 的平均，再取中位 / 平均 / 90 分位；CT 偏差中位；
  - r(D)：各桨 CT 偏差与直径的相关；自助法 95% 区间：np.random.default_rng(2026).integers(0, 76, (5000, 76)) 这一个抽样矩阵，
    所有配置共用；另给与 v2_4p（本目录 v2_P）相关系数之差的区间；
  - 薄电动内 r(D) 与区间：系列内按桨重抽 5,000 次，每个系列新建 default_rng(2026)；每英寸斜率 = np.polyfit(D, 偏差) 的斜率；
  - r(P/D)；按直径三档（≤10、11 到 12、≥13 英寸）的 CT 偏差均值；薄电动三档（8 到 10、11 到 12、13 到 21）；
  - 桨内 d lnCT / d ln rpm：每支桨 np.polyfit(ln rpm, ln CT预测, 1) 的斜率，取 76 支中位（实测 +0.119）；
    桨内离散：mean|e − ē| 的中位；按系列的桨内斜率中位；
  - CT、CQ 误差不超过 10% 的桨数；
  - 另加一列：薄电动按 UIUC 卷号（volume-1 17 支、volume-4 17 支）的偏差均值（volume_check.json 的卷号）。
判断标准：(1a) |r(D)| < 0.4；(1b) 薄电动内 |r(D)| < 0.4；(2) CT、CQ 误差中位不高于 v2_4p（本目录 v2_P，与 calib_v2_4p.json 相同）；
(3) 桨内斜率中位在 +0.07 到 +0.20。满足 (1b)、(2)、(3) 的配置才算 MS1101。
输出 results_table.csv、results_summary.json、bias_vs_D_tip.png、params_table.txt（屏幕）。"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P = HERE.parent
CONFIGS = [("v2_P", "第二版 v2_4p（现行 Prandtl）"), ("v2_none", "第二版，不计叶尖损失"), ("v2_k", "第二版，Prandtl × k（k 标定）"),
           ("v2_shenG", "第二版，Shen 式，g 标定"), ("v2_shen01", "第二版，Shen 式，g = 0.1"), ("v2_chord", "第二版，按叶尖弦长调整（e 标定）"),
           ("q_P", "all5_q（现行 Prandtl）"), ("q_none", "all5_q，不计叶尖损失"), ("q_k", "all5_q，Prandtl × k（k 标定）"),
           ("q_shenG", "all5_q，Shen 式，g 标定"), ("q_shen01", "all5_q，Shen 式，g = 0.1"), ("q_chord", "all5_q，按叶尖弦长调整（e 标定）"),
           ("v2_k_m900", "补充：第二版，Prandtl × k，上限 900 次"), ("q_k_m900", "补充：all5_q，Prandtl × k，上限 900 次")]
CONFIGS = [(k, l) for k, l in CONFIGS if (HERE / f"calib_{k}.json").exists()]
vol = json.loads((HERE / "volume_check.json").read_text())["volume_by_prop"]

base_rows = list(csv.DictReader(open(HERE / "calib_v2_P_props.csv")))
names = [r["prop"] for r in base_rows]
D = np.array([float(r["D_in"]) for r in base_rows]); PD = np.array([float(r["P_in"]) / float(r["D_in"]) for r in base_rows])
SER = np.array([r["series"] for r in base_rows]); TE = SER == "Thin Electric"; SP = SER == "Sport"; SF = SER == "Slow Flyer"
V = np.array([vol[n] for n in names])
rng = np.random.default_rng(2026)
BOOT = rng.integers(0, len(names), size=(5000, len(names)))


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def rboot(x, y):
    return np.array([np.corrcoef(x[i], y[i])[0, 1] for i in BOOT])


def series_boot(x, y):
    r_ = np.random.default_rng(2026)
    idx = r_.integers(0, len(x), size=(5000, len(x)))
    rb = np.array([np.corrcoef(x[i], y[i])[0, 1] for i in idx])
    return [float(np.nanquantile(rb, 0.025)), float(np.nanquantile(rb, 0.975))]


def load(key):
    rows = {r["prop"]: r for r in csv.DictReader(open(HERE / f"calib_{key}_props.csv"))}
    g = lambda c: np.array([float(rows[n][c]) for n in names])  # noqa: E731
    rr = list(csv.DictReader(open(HERE / f"calib_{key}_rows.csv")))
    sp, sc = {}, {}
    for n in names:
        x = [r for r in rr if r["prop"] == n]
        lr = np.log([float(r["rpm"]) for r in x]); ct = np.array([float(r["CT_pred_heldout"]) for r in x])
        e = ct / np.array([float(r["CT_meas"]) for r in x]) - 1
        sp[n] = np.polyfit(lr, np.log(ct), 1)[0]; sc[n] = np.mean(np.abs(e - e.mean()))
        if key == "v2_P":
            sm = np.polyfit(lr, np.log([float(r["CT_meas"]) for r in x]), 1)[0]
            MEAS_SLOPE[n] = sm
    return dict(bt=g("CT_bias_heldout"), bq=g("CQ_bias_heldout"), mt=g("CT_MAPE_heldout"), mq=g("CQ_MAPE_heldout"),
                slope=np.array([sp[n] for n in names]), scatter=np.array([sc[n] for n in names]),
                J=json.loads((HERE / f"calib_{key}.json").read_text()))


MEAS_SLOPE = {}
sets = {k: load(k) for k, _ in CONFIGS}
ms = np.array([MEAS_SLOPE[n] for n in names])
ref = sets["v2_P"]
CT_REF, CQ_REF = float(np.median(ref["mt"])), float(np.median(ref["mq"]))
r_ref = rboot(ref["bt"], D)
table = []
for key, lab in CONFIGS:
    s = sets[key]; bt = s["bt"]
    rb = rboot(bt, D)
    row = dict(key=key, model=lab,
               CT_med=float(np.median(s["mt"])), CT_mean=float(np.mean(s["mt"])), CT_p90=float(np.quantile(s["mt"], 0.9)),
               CQ_med=float(np.median(s["mq"])), CQ_mean=float(np.mean(s["mq"])), CQ_p90=float(np.quantile(s["mq"], 0.9)),
               CT_bias_med=float(np.median(bt)), CQ_bias_med=float(np.median(s["bq"])),
               rD=corr(bt, D), rD_ci=[float(np.quantile(rb, 0.025)), float(np.quantile(rb, 0.975))],
               rD_minus_v2_ci=[float(np.quantile(rb - r_ref, 0.025)), float(np.quantile(rb - r_ref, 0.975))],
               rPD=corr(bt, PD),
               rD_TE=corr(bt[TE], D[TE]), rD_TE_ci=series_boot(D[TE], bt[TE]), TE_slope_pct_per_in=float(100 * np.polyfit(D[TE], bt[TE], 1)[0]),
               rD_Sport=corr(bt[SP], D[SP]), rD_Sport_ci=series_boot(D[SP], bt[SP]),
               bins={lab_: float(bt[f].mean()) for lab_, f in (("D<=10", D <= 10), ("11-12", (D > 10) & (D < 13)), ("D>=13", D >= 13))},
               TE_bins={lab_: float(bt[TE & f].mean()) for lab_, f in (("8-10", D <= 10), ("11-12", (D > 10) & (D < 13)), ("13-21", D >= 13))},
               TE_vol={v: float(bt[TE & (V == v)].mean()) for v in ("volume-1", "volume-4")},
               TE_vol4_rD=corr(bt[TE & (V == "volume-4")], D[TE & (V == "volume-4")]),
               TE_vol1_rD=corr(bt[TE & (V == "volume-1")], D[TE & (V == "volume-1")]),
               series_bias_med={"Thin Electric": float(np.median(bt[TE])), "Sport": float(np.median(bt[SP])), "Slow Flyer": float(np.median(bt[SF]))},
               slope_med=float(np.median(s["slope"])), scatter_med=float(np.median(s["scatter"])),
               slope_by_series={"Thin Electric": float(np.median(s["slope"][TE])), "Sport": float(np.median(s["slope"][SP])),
                                "Slow Flyer": float(np.median(s["slope"][SF]))},
               n_CT10=int((s["mt"] <= 0.10).sum()), n_CQ10=int((s["mq"] <= 0.10).sum()))
    row["crit1a"] = abs(row["rD"]) < 0.4
    row["crit1b"] = abs(row["rD_TE"]) < 0.4
    row["crit2"] = (row["CT_med"] <= CT_REF + 1e-12) and (row["CQ_med"] <= CQ_REF + 1e-12)
    row["crit3"] = 0.07 <= row["slope_med"] <= 0.20
    row["ms1101"] = row["crit1b"] and row["crit2"] and row["crit3"]
    J = s["J"]
    fp = J["full_fit"]["params"]
    pr = {}
    for n in ["CLmax", "CD0", "CL0", "CDmax", "re_q", "tip_k", "tip_g", "tip_e"]:
        vals = [f["params"][n] for f in J["folds"]]
        pr[n] = dict(full=fp[n], fold_min=float(min(vals)), fold_max=float(max(vals)))
    row["params"] = pr
    row["J_full"] = J["full_fit"]["J_fit"]; row["J_folds"] = [f["J_fit"] for f in J["folds"]]
    row["in_sample_CT_med"] = J["full_fit"]["in_sample"]["CT"]["median"]; row["in_sample_CQ_med"] = J["full_fit"]["in_sample"]["CQ"]["median"]
    row["n_hit_maxfev"] = int(J["full_fit"]["hit_maxfev"]) + sum(int(f["hit_maxfev"]) for f in J["folds"])
    row["nfev"] = [J["full_fit"]["nfev"]] + [f["nfev"] for f in J["folds"]]
    table.append(row)

out = dict(v2_4p_CT_median=CT_REF, v2_4p_CQ_median=CQ_REF, measured_slope_median=float(np.median(ms)),
           measured_slope_by_series={"Thin Electric": float(np.median(ms[TE])), "Sport": float(np.median(ms[SP])), "Slow Flyer": float(np.median(ms[SF]))},
           rows=table)
(HERE / "results_summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
with open(HERE / "results_table.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["key", "model", "CT_med_%", "CT_mean_%", "CT_p90_%", "CQ_med_%", "CQ_mean_%", "CQ_p90_%", "CT_bias_med_%",
                "r(CTbias,D)", "r_ci_lo", "r_ci_hi", "r-r_v2_ci_lo", "r-r_v2_ci_hi", "r(CTbias,P/D)", "r_TE(D)", "r_TE_ci_lo", "r_TE_ci_hi",
                "TE_slope_%/in", "CTbias_D<=10_%", "CTbias_11-12_%", "CTbias_D>=13_%", "TE_8-10_%", "TE_11-12_%", "TE_13-21_%",
                "TE_vol1_%", "TE_vol4_%", "Sport_bias_med_%", "r_Sport(D)", "SlowFlyer_bias_med_%",
                "dlnCT/dlnrpm_med", "slope_TE", "slope_Sport", "within_scatter_med_%", "n_CT<=10%", "n_CQ<=10%",
                "crit1a", "crit1b", "crit2", "crit3", "ms1101"])
    for r in table:
        w.writerow([r["key"], r["model"]] + [f"{100*r[k]:.1f}" for k in ("CT_med", "CT_mean", "CT_p90", "CQ_med", "CQ_mean", "CQ_p90", "CT_bias_med")]
                   + [f"{r['rD']:+.2f}", f"{r['rD_ci'][0]:+.2f}", f"{r['rD_ci'][1]:+.2f}", f"{r['rD_minus_v2_ci'][0]:+.2f}", f"{r['rD_minus_v2_ci'][1]:+.2f}",
                      f"{r['rPD']:+.2f}", f"{r['rD_TE']:+.2f}", f"{r['rD_TE_ci'][0]:+.2f}", f"{r['rD_TE_ci'][1]:+.2f}", f"{r['TE_slope_pct_per_in']:+.2f}"]
                   + [f"{100*r['bins'][k]:+.1f}" for k in ("D<=10", "11-12", "D>=13")] + [f"{100*r['TE_bins'][k]:+.1f}" for k in ("8-10", "11-12", "13-21")]
                   + [f"{100*r['TE_vol']['volume-1']:+.1f}", f"{100*r['TE_vol']['volume-4']:+.1f}", f"{100*r['series_bias_med']['Sport']:+.1f}",
                      f"{r['rD_Sport']:+.2f}", f"{100*r['series_bias_med']['Slow Flyer']:+.1f}"]
                   + [f"{r['slope_med']:+.3f}", f"{r['slope_by_series']['Thin Electric']:+.3f}", f"{r['slope_by_series']['Sport']:+.3f}",
                      f"{100*r['scatter_med']:.1f}", r["n_CT10"], r["n_CQ10"], r["crit1a"], r["crit1b"], r["crit2"], r["crit3"], r["ms1101"]])

print(f"实测桨内斜率中位 {out['measured_slope_median']:+.3f}（薄电动 {out['measured_slope_by_series']['Thin Electric']:+.3f}，Sport {out['measured_slope_by_series']['Sport']:+.3f}）；"
      f"v2_4p CT {100*CT_REF:.2f}% CQ {100*CQ_REF:.2f}%")
print("\n表 1（留出集 76 支）")
for r in table:
    print(f"| {r['model']} | {100*r['CT_med']:.1f} / {100*r['CT_mean']:.1f} / {100*r['CT_p90']:.1f}% | {100*r['CQ_med']:.1f} / {100*r['CQ_mean']:.1f} / {100*r['CQ_p90']:.1f}% "
          f"| {100*r['CT_bias_med']:+.1f}% | {r['rD']:+.2f} [{r['rD_ci'][0]:+.2f}, {r['rD_ci'][1]:+.2f}] | {r['rPD']:+.2f} | {r['rD_TE']:+.2f} "
          f"| {100*r['bins']['D<=10']:+.1f} / {100*r['bins']['11-12']:+.1f} / {100*r['bins']['D>=13']:+.1f}% | {r['slope_med']:+.3f} | {100*r['scatter_med']:.1f}% "
          f"| {r['n_CT10']} / {r['n_CQ10']} |")
print("\n与 v2_4p 的相关系数之差 95% 区间：" + "；".join(f"{r['key']} [{r['rD_minus_v2_ci'][0]:+.2f}, {r['rD_minus_v2_ci'][1]:+.2f}]" for r in table))
print("\n表 2（系列内）")
for r in table:
    print(f"| {r['model']} | {r['rD_TE']:+.2f} [{r['rD_TE_ci'][0]:+.2f}, {r['rD_TE_ci'][1]:+.2f}] | {r['TE_slope_pct_per_in']:+.2f}% "
          f"| {100*r['TE_bins']['8-10']:+.1f} / {100*r['TE_bins']['11-12']:+.1f} / {100*r['TE_bins']['13-21']:+.1f}% "
          f"| {100*r['TE_vol']['volume-1']:+.1f} / {100*r['TE_vol']['volume-4']:+.1f}% | {100*r['series_bias_med']['Sport']:+.1f}% | {r['rD_Sport']:+.2f} "
          f"| {r['slope_by_series']['Sport']:+.3f} | {r['slope_by_series']['Thin Electric']:+.3f} | {100*r['series_bias_med']['Slow Flyer']:+.1f}% "
          f"| vol4 内 r(D) {r['TE_vol4_rD']:+.2f}，vol1 内 {r['TE_vol1_rD']:+.2f} |")
print("\n表 3（判断标准）")
for r in table:
    print(f"| {r['key']} | (1a) {'满足' if r['crit1a'] else '不满足'} {r['rD']:+.2f} | (1b) {'满足' if r['crit1b'] else '不满足'} {r['rD_TE']:+.2f} "
          f"| (2) {'满足' if r['crit2'] else '不满足'} CT {100*r['CT_med']:.2f}%、CQ {100*r['CQ_med']:.2f}% | (3) {'满足' if r['crit3'] else '不满足'} {r['slope_med']:+.3f} "
          f"| MS1101 {'算' if r['ms1101'] else '不算'} |")
print("\n表 4（标定参数：76 支一起标定的值，括号为 5 折范围）")
for r in table:
    pr = r["params"]
    parts = []
    for n in ["CLmax", "CD0", "CL0", "CDmax", "re_q", "tip_k", "tip_g", "tip_e"]:
        v = pr[n]
        if n == "re_q" and not r["key"].startswith("q_"):
            continue
        if n.startswith("tip_") and v["full"] == {"tip_k": 1.0, "tip_g": 1.0, "tip_e": 0.0}[n] and v["fold_min"] == v["fold_max"]:
            continue
        parts.append(f"{n} {v['full']:.4g}（{v['fold_min']:.4g} 到 {v['fold_max']:.4g}）")
    print(f"| {r['key']} | " + "，".join(parts) + f" | J {r['J_full']:.5f}（5 折 {min(r['J_folds']):.5f} 到 {max(r['J_folds']):.5f}）"
          f" | 样本内 CT {100*r['in_sample_CT_med']:.1f} / CQ {100*r['in_sample_CQ_med']:.1f}% | 次数 {r['nfev']}，到上限 {r['n_hit_maxfev']} 次 |")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
show = [k for k, _ in CONFIGS if k not in ("v2_P",) and not k.endswith("_m900")]
nc = 3; nr = int(np.ceil(len(show) / nc))
fig, axes = plt.subplots(nr, nc, figsize=(13, 3.6 * nr), dpi=130, sharex=True, sharey=True)
MK = {"Thin Electric": "o", "Sport": "s", "Slow Flyer": "^"}
for ax, k in zip(axes.ravel(), show):
    for s_, m in MK.items():
        sel = SER == s_
        ax.scatter(D[sel], 100 * ref["bt"][sel], s=12, marker=m, color="#bbbbbb", lw=0)
        ax.scatter(D[sel], 100 * sets[k]["bt"][sel], s=16, marker=m, color="#2a78d6" if k.startswith("v2") else "#1baf7a", lw=0, alpha=0.9, label=s_)
    sel = TE & (V == "volume-4")
    ax.scatter(D[sel], 100 * sets[k]["bt"][sel], s=40, marker="o", facecolor="none", edgecolor="#d03030", lw=0.7, label="TE volume-4")
    ax.axhline(0, color="#444", lw=0.8); ax.grid(alpha=0.25)
    rr = next(r for r in table if r["key"] == k)
    ax.set_title(f"{k}: r(D) {rr['rD']:+.2f}, Thin Electric r(D) {rr['rD_TE']:+.2f}\n(grey: v2_4p, r {corr(ref['bt'], D):+.2f})", fontsize=8)
for ax in axes.ravel()[len(show):]:
    ax.axis("off")
for ax in axes[-1]:
    ax.set_xlabel("Diameter (in)")
for ax in axes[:, 0]:
    ax.set_ylabel("held-out CT bias, %")
axes.ravel()[0].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(HERE / "bias_vs_D_tip.png")
