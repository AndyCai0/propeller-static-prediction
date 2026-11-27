"""汇总：第二版与极曲线模型并列（results_table.csv / results_summary.json），偏差与直径的图（bias_vs_D_polars.png），
相关系数差的自助法区间（按桨重抽 5000 次）、偏差与 0.75R 雷诺数的相关。只读已写好的结果文件，另做一次第二版求解取 0.75R 雷诺数。"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
P = HERE.parent
sys.path.insert(0, str(HERE))
import evalkit as ek  # noqa: E402
from bemt_v2 import FULL, Polar2, Batch  # noqa: E402

props, folds = ek.load()
names = [p["prop"] for p in props]
D = np.array([p["D_in"] for p in props]); ser = np.array([p["series"] for p in props])
PD = np.array([p["P_in"] / p["D_in"] for p in props])


def ols_r2(y, cols):
    X = np.column_stack([np.ones_like(y)] + cols)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    return float(1 - res.var() / y.var()), [float(b) for b in beta]

# 0.75R 雷诺数（第二版不标定求解，各转速平均）
cases, pid = [], []
for i, p in enumerate(props):
    for r in p["rows"]:
        cases.append(dict(**p["geom"], rpm=r["rpm"])); pid.append(i)
b = Batch(cases); o = b.solve(Polar2(), FULL, detail=True); pid = np.array(pid)
j75 = np.argmin(np.abs(b.x - 0.75), axis=1)
re75_rows = o["Re"][np.arange(len(pid)), j75]
re75 = np.bincount(pid, weights=re75_rows) / np.bincount(pid)
with open(HERE / "prop_re75.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["prop", "series", "D_in", "Re075_mean_over_rpm"])
    for i, p in enumerate(props):
        w.writerow([p["prop"], p["series"], p["D_in"], f"{re75[i]:.0f}"])


def col(path, key):
    rows = {r["prop"]: r for r in csv.DictReader(open(path))}
    return np.array([float(rows[n][key]) for n in names])


sets = {}   # 名称 → (CT 偏差, CQ 偏差, CT 误差, CQ 误差)
unc = HERE / "uncal_props.csv"
for k, lab in (("base_v2", "第二版 不标定"), ("tab_split50", "极曲线 E63/ClarkY 0.5 不标定"),
               ("tab_clarky", "极曲线 全部 Clark Y 不标定"), ("tab_series50", "极曲线 按系列 不标定"),
               ("tab_split70", "极曲线 E63/ClarkY 0.7 不标定（敏感性）"), ("tab_split30", "极曲线 E63/ClarkY 0.3 不标定（敏感性）"),
               ("tab_split50_anchor20", "极曲线 0.5，Viterna 从 20° 接 不标定（敏感性）"),
               ("tab_split50_nosnel", "极曲线 0.5，不加 Snel 不标定（敏感性）"),
               ("tab_split50_ncrit5", "极曲线 0.5，n_crit 5 不标定（敏感性）"), ("tab_clarky_ncrit5", "极曲线 全部 Clark Y，n_crit 5 不标定（敏感性）")):
    sets[lab] = tuple(col(unc, f"{k}_{m}") for m in ("CT_bias", "CQ_bias", "CT_MAPE", "CQ_MAPE"))
for cfg, lab in (("v2_4p", "第二版 v2_4p 留出集"), ("v2R_4p", "第二版 v2R_4p 留出集（k 参与标定）")):
    f = P / f"calib_{cfg}_props.csv"
    sets[lab] = tuple(col(f, m) for m in ("CT_bias_heldout", "CQ_bias_heldout", "CT_MAPE_heldout", "CQ_MAPE_heldout"))
for cfg, lab in (("split50", "极曲线 E63/ClarkY 0.5 标定 3 参 留出集"), ("clarky", "极曲线 全部 Clark Y 标定 3 参 留出集"),
                 ("series50", "极曲线 按系列 标定 3 参 留出集"), ("split50_ncrit5", "极曲线 0.5，n_crit 5，标定 3 参 留出集"),
                 ("split50_da", "极曲线 0.5，标定升力、阻力、迎角平移 留出集（探索性）")):
    f = HERE / f"calib_tab_{cfg}_props.csv"
    if f.exists():
        sets[lab] = tuple(col(f, m) for m in ("CT_bias_heldout", "CQ_bias_heldout", "CT_MAPE_heldout", "CQ_MAPE_heldout"))

rng = np.random.default_rng(2026)
BOOT = rng.integers(0, len(props), size=(5000, len(props)))
ref_ct = sets["第二版 v2_4p 留出集"][0]


def rboot(x, y):
    return np.array([np.corrcoef(x[i], y[i])[0, 1] for i in BOOT])


r_ref_boot = rboot(ref_ct, D)
table = []
for lab, (bt, bq, mt, mq) in sets.items():
    st = ek.structure(props, bt, bq, mt, mq)
    rb = rboot(bt, D)
    diff = rb - r_ref_boot
    row = dict(model=lab, CT_mape_median=st["CT"]["mape_median"], CT_mape_p90=st["CT"]["mape_p90"], CT_bias_median=st["CT"]["bias_median"],
               CQ_mape_median=st["CQ"]["mape_median"], CQ_mape_p90=st["CQ"]["mape_p90"], CQ_bias_median=st["CQ"]["bias_median"],
               r_CTbias_D=st["CT"]["corr_with_D"], r_CTbias_D_ci95=[float(np.quantile(rb, 0.025)), float(np.quantile(rb, 0.975))],
               r_diff_vs_v2_4p_ci95=[float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))],
               r_CTbias_logRe75=float(np.corrcoef(bt, np.log(re75))[0, 1]),
               r_CTbias_D_excl_4in=float(np.corrcoef(bt[D > 5], D[D > 5])[0, 1]),
               r_CQbias_D=st["CQ"]["corr_with_D"],
               r_CTbias_PD=st["CT"]["corr_with_P_over_D"], r_CQbias_PD=st["CQ"]["corr_with_P_over_D"],
               CT_bias_sd=float(np.std(bt)), CQ_bias_sd=float(np.std(bq)),
               CT_bias_R2_on_D_PD=ols_r2(bt, [D, PD])[0], CT_bias_R2_on_D=ols_r2(bt, [D])[0], CT_bias_R2_on_PD=ols_r2(bt, [PD])[0],
               CQ_bias_R2_on_D_PD=ols_r2(bq, [D, PD])[0],
               CT_bias_bin_mean={k: v["bias_mean"] for k, v in st["CT"]["bins"].items()},
               CT_bias_bin_median={k: v["bias_median"] for k, v in st["CT"]["bins"].items()},
               CQ_bias_bin_mean={k: v["bias_mean"] for k, v in st["CQ"]["bins"].items()},
               r_CTbias_D_within_series=st["CT"]["corr_with_D_within_series"],
               CT_bias_series_median={k: v["bias_median"] for k, v in st["CT"]["series"].items()},
               CT_mape_bin_median={k: float(np.median(mt[f(D)])) for k, f in ek.BINS})
    table.append(row)
(HERE / "results_summary.json").write_text(json.dumps(table, indent=1, ensure_ascii=False))
with open(HERE / "results_table.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "CT_MAPE_median_%", "CT_MAPE_p90_%", "CT_bias_median_%", "CQ_MAPE_median_%", "CQ_MAPE_p90_%", "CQ_bias_median_%",
                "r(CT_bias,D)", "r_ci95_lo", "r_ci95_hi", "r_minus_v2_4p_ci95_lo", "r_minus_v2_4p_ci95_hi", "r(CT_bias,lnRe75)",
                "CT_bias_mean_D<=10_%", "CT_bias_mean_11-12_%", "CT_bias_mean_D>=13_%", "CT_MAPE_median_D<=10_%", "CT_MAPE_median_11-12_%",
                "CT_MAPE_median_D>=13_%", "r(CQ_bias,D)", "r(CT_bias,P/D)", "r(CQ_bias,P/D)", "CT_bias_SD_%", "R2(CT_bias ~ D + P/D)"])
    for r in table:
        w.writerow([r["model"]] + [f"{100*r[k]:.1f}" for k in ("CT_mape_median", "CT_mape_p90", "CT_bias_median", "CQ_mape_median", "CQ_mape_p90", "CQ_bias_median")]
                   + [f"{r['r_CTbias_D']:+.2f}", f"{r['r_CTbias_D_ci95'][0]:+.2f}", f"{r['r_CTbias_D_ci95'][1]:+.2f}",
                      f"{r['r_diff_vs_v2_4p_ci95'][0]:+.2f}", f"{r['r_diff_vs_v2_4p_ci95'][1]:+.2f}", f"{r['r_CTbias_logRe75']:+.2f}"]
                   + [f"{100*r['CT_bias_bin_mean'][k]:+.1f}" for k in ("D<=10", "11-12", "D>=13")]
                   + [f"{100*r['CT_mape_bin_median'][k]:.1f}" for k in ("D<=10", "11-12", "D>=13")] + [f"{r['r_CQbias_D']:+.2f}", f"{r['r_CTbias_PD']:+.2f}", f"{r['r_CQbias_PD']:+.2f}", f"{100*r['CT_bias_sd']:.1f}", f"{r['CT_bias_R2_on_D_PD']:.2f}"])
for r in table:
    print(f"{r['model']:<42} CT {100*r['CT_mape_median']:4.1f}% (p90 {100*r['CT_mape_p90']:4.1f}) 偏 {100*r['CT_bias_median']:+5.1f} | CQ {100*r['CQ_mape_median']:4.1f}% 偏 {100*r['CQ_bias_median']:+5.1f}"
          f" | r(D) {r['r_CTbias_D']:+.2f} [{r['r_CTbias_D_ci95'][0]:+.2f},{r['r_CTbias_D_ci95'][1]:+.2f}] Δr [{r['r_diff_vs_v2_4p_ci95'][0]:+.2f},{r['r_diff_vs_v2_4p_ci95'][1]:+.2f}]"
          f" r(lnRe) {r['r_CTbias_logRe75']:+.2f} r(P/D) {r['r_CTbias_PD']:+.2f} sd {100*r['CT_bias_sd']:.1f} R2 {r['CT_bias_R2_on_D_PD']:.2f} | 档 {100*r['CT_bias_bin_mean']['D<=10']:+5.1f} {100*r['CT_bias_bin_mean']['11-12']:+5.1f} {100*r['CT_bias_bin_mean']['D>=13']:+5.1f}")

# 图：留出集 CT、CQ 偏差与直径，每个模型一列
show = [("第二版 v2_4p 留出集", "#7a7a7a", "v2, 4-param calibrated"),
        ("极曲线 E63/ClarkY 0.5 标定 3 参 留出集", "#2a78d6", "polars E63 (r/R<=0.5) + Clark Y,\nn_crit 9, 3-param calibrated"),
        ("极曲线 全部 Clark Y 标定 3 参 留出集", "#eb6834", "polars Clark Y only,\nn_crit 9, 3-param calibrated"),
        ("极曲线 0.5，n_crit 5，标定 3 参 留出集", "#1baf7a", "polars E63 + Clark Y,\nn_crit 5, 3-param calibrated")]
show = [s_ for s_ in show if s_[0] in sets]
MK = {"Thin Electric": "o", "Sport": "s", "Slow Flyer": "^"}
fig, axes = plt.subplots(2, len(show), figsize=(3.6 * len(show), 7.2), dpi=140, sharex=True, sharey="row")
for c_, (lab, col_, en) in enumerate(show):
    for r_, (t, k) in enumerate((("CT", 0), ("CQ", 1))):
        ax = axes[r_, c_]
        y = 100 * sets[lab][k]
        for s_, m in MK.items():
            sel = ser == s_
            ax.scatter(D[sel], y[sel], s=16, marker=m, color=col_, alpha=0.85, lw=0, label=s_)
        rr = np.corrcoef(sets[lab][k], D)[0, 1]
        ax.axhline(0, color="#444", lw=0.8); ax.grid(alpha=0.25)
        ax.set_title(f"{en}\n{t} bias, r with D = {rr:+.2f}", fontsize=8)
        if c_ == 0:
            ax.set_ylabel(f"{t} bias, % (held-out, mean over RPM)", fontsize=8)
        if r_ == 1:
            ax.set_xlabel("Diameter (in)", fontsize=8)
        ax.tick_params(labelsize=7)
axes[0, 0].legend(frameon=False, fontsize=7, loc="lower left")
fig.tight_layout(); fig.savefig(HERE / "bias_vs_D_polars.png")
print("saved")
