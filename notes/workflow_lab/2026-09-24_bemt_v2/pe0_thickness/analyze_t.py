"""汇总：第二版 v2_4p、all5_q、上一轮极曲线配置与本轮 T1、T2、T3 并列（留出集 76 支）。

列：CT、CQ 误差中位 / 平均 / 90 分位；CT 偏差中位；CT 偏差与直径的相关（按桨重抽 5,000 次的自助法 95% 区间，种子 2026，
与 ../polars_diam_bias/analyze.py 相同的抽样矩阵），与 v2_4p 的相关之差的区间；与螺距比的相关；薄电动系列内与直径的相关；
按直径三档的 CT 偏差均值；桨内 d lnCT / d ln rpm 中位（预测，实测 +0.12）；桨内误差离散中位；CT、CQ 误差不超过 10% 的桨数；
事先写定的三条判断标准。
桨内指标的算法与 ../polars_diam_bias/rpm_trend.py 相同：每支桨对 (ln rpm, ln CT预测) 线性拟合取斜率；离散 = mean|e − ē|。
本轮配置用 calib_t_<配置>_rows.csv（各折留出桨的逐行预测）；v2_4p 与上一轮 split50、split50_ncrit5、clarky 用各折参数重算，
并与 rpm_trend.json 核对；all5_q 取 ../re_lift/within_prop.json（同样定义），不重算。
输出 results_table.csv、results_summary.json、bias_vs_D_pe0.png、rpm_slope_pe0.png。
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
PREV = PARENT / "polars_diam_bias"
sys.path.insert(0, str(HERE))
import calib_t as C  # noqa: E402
import polar_bemt_t as pt  # noqa: E402
import polar_bemt as pb  # noqa: E402
import evalkit as ek  # noqa: E402
from bemt_v2 import FULL, Polar2  # noqa: E402

props, folds, thick = C.load()
names = [p["prop"] for p in props]
D = np.array([p["D_in"] for p in props]); PD = np.array([p["P_in"] / p["D_in"] for p in props])
SER = np.array([p["series"] for p in props])
rpm_all = np.concatenate([[r["rpm"] for r in p["rows"]] for p in props])
pid_all = np.concatenate([[i] * len(p["rows"]) for i, p in enumerate(props)])
ct_meas = np.concatenate([[r["CT"] for r in p["rows"]] for p in props])

NEW = [("T1_n9", "T1 E63(≤0.5)+ClarkY，PE0 厚度，n_crit 9"), ("T2_n9", "T2 全部 ClarkY，PE0 厚度，n_crit 9"),
       ("T3_n9", "T3 PE0 翼型标签，PE0 厚度，n_crit 9"),
       ("T1_n5", "T1 E63(≤0.5)+ClarkY，PE0 厚度，n_crit 5"), ("T2_n5", "T2 全部 ClarkY，PE0 厚度，n_crit 5"),
       ("T3_n5", "T3 PE0 翼型标签，PE0 厚度，n_crit 5")]
REF = [("v2_4p", "第二版 v2_4p", PARENT / "calib_v2_4p_props.csv"),
       ("all5_q", "第二版 all5_q（re_lift）", PARENT / "re_lift" / "calib_all5_q_props.csv"),
       ("split50", "上一轮极曲线 E63(≤0.5)+ClarkY 原厚度 n_crit 9（主配置）", PREV / "calib_tab_split50_props.csv"),
       ("clarky", "上一轮极曲线 全部 ClarkY 原厚度 n_crit 9", PREV / "calib_tab_clarky_props.csv"),
       ("split50_ncrit5", "上一轮极曲线 E63(≤0.5)+ClarkY 原厚度 n_crit 5", PREV / "calib_tab_split50_ncrit5_props.csv")]


def col(path, key):
    rows = {r["prop"]: r for r in csv.DictReader(open(path))}
    return np.array([float(rows[n][key]) for n in names])


def within(ct_pred):
    """→ 每支桨的预测斜率、实测斜率、桨内离散。"""
    sp, sm, sc = [], [], []
    for i in range(len(props)):
        m = pid_all == i
        x = np.log(rpm_all[m])
        e = ct_pred[m] / ct_meas[m] - 1
        sp.append(np.polyfit(x, np.log(ct_pred[m]), 1)[0]); sm.append(np.polyfit(x, np.log(ct_meas[m]), 1)[0])
        sc.append(np.mean(np.abs(e - e.mean())))
    return np.array(sp), np.array(sm), np.array(sc)


def heldout_rows_prev(json_path, start, nc, scheme):
    """用各折参数重算留出桨逐行 CT（上一轮配置或第二版），与 rpm_trend.py 的做法相同。"""
    pb.N_CRIT[0] = nc
    j = json.loads(Path(json_path).read_text())
    data = ek.make_data(props, scheme)
    ct = np.zeros(len(data.pid))
    for fp in j["folds"]:
        o = data.predict(start.with_(**fp["params"]), FULL)
        m = np.isin(data.pid, [names.index(n) for n in fp["held_out"]])
        ct[m] = o["CT"][m]
    return ct


sets = {}
rt_prev = json.loads((PREV / "rpm_trend.json").read_text())
check = {}
for key, lab, path in REF:
    sets[key] = dict(label=lab, bt=col(path, "CT_bias_heldout"), bq=col(path, "CQ_bias_heldout"),
                     mt=col(path, "CT_MAPE_heldout"), mq=col(path, "CQ_MAPE_heldout"))
for key, start, nc in (("v2_4p", Polar2(), 9.0), ("split50", pb.TabPolar(e63_rmax=0.5), 9.0), ("clarky", pb.TabPolar(e63_rmax=0.0), 9.0),
                       ("split50_ncrit5", pb.TabPolar(e63_rmax=0.5), 5.0)):
    jp = PARENT / "calib_v2_4p.json" if key == "v2_4p" else PREV / f"calib_tab_{key}.json"
    ct = heldout_rows_prev(jp, start, nc, "all")
    sp, sm, sc = within(ct)
    sets[key].update(slope=sp, slope_meas=sm, scatter=sc)
    check[key] = dict(slope_median_here=float(np.median(sp)), slope_median_rpm_trend_json=rt_prev[key]["dlnCT_dlnrpm_predicted_median"],
                      scatter_median_here=float(np.median(sc)), scatter_median_rpm_trend_json=rt_prev[key]["CT_within_prop_scatter_median"],
                      row_mape_consistent=float(np.max(np.abs(np.bincount(pid_all, weights=np.abs(ct / ct_meas - 1)) / np.bincount(pid_all) - sets[key]["mt"]))))
    print("核对", key, check[key], flush=True)
wp = json.loads((PARENT / "re_lift" / "within_prop.json").read_text())["configs"]["all5_q"]
sets["all5_q"].update(slope_median_json=wp["pred_slope_median"], scatter_median_json=wp["within_scatter_median"])
for key, lab in NEW:
    f = HERE / f"calib_t_{key}_props.csv"
    if not f.exists():
        print("缺", f.name); continue
    sets[key] = dict(label=lab, bt=col(f, "CT_bias_heldout"), bq=col(f, "CQ_bias_heldout"), mt=col(f, "CT_MAPE_heldout"), mq=col(f, "CQ_MAPE_heldout"))
    rows = list(csv.DictReader(open(HERE / f"calib_t_{key}_rows.csv")))
    assert [r["prop"] for r in rows] == [names[i] for i in pid_all]
    ct = np.array([float(r["CT_pred_heldout"]) for r in rows])
    sp, sm, sc = within(ct)
    sets[key].update(slope=sp, slope_meas=sm, scatter=sc)
    # 逐行文件与 props 文件一致
    check[key] = dict(row_mape_consistent=float(np.max(np.abs(np.bincount(pid_all, weights=np.abs(ct / ct_meas - 1)) / np.bincount(pid_all) - sets[key]["mt"]))))

rng = np.random.default_rng(2026)
BOOT = rng.integers(0, len(props), size=(5000, len(props)))


def rboot(x, y):
    return np.array([np.corrcoef(x[i], y[i])[0, 1] for i in BOOT])


r_ref = rboot(sets["v2_4p"]["bt"], D)
v2 = json.loads((PARENT / "calib_v2_4p.json").read_text())["cv_held_out"]
CT_REF, CQ_REF = v2["CT"]["median"], v2["CQ"]["median"]
meas_slope = float(np.median(sets["v2_4p"]["slope_meas"]))
table = []
order = ["v2_4p", "all5_q", "split50", "clarky", "split50_ncrit5"] + [k for k, _ in NEW]
for key in order:
    if key not in sets:
        continue
    s = sets[key]
    st = ek.structure(props, s["bt"], s["bq"], s["mt"], s["mq"])
    rb = rboot(s["bt"], D)
    slope_med = float(np.median(s["slope"])) if "slope" in s else s["slope_median_json"]
    scat_med = float(np.median(s["scatter"])) if "scatter" in s else s["scatter_median_json"]
    row = dict(key=key, model=s["label"],
               CT_med=float(np.median(s["mt"])), CT_mean=float(np.mean(s["mt"])), CT_p90=float(np.quantile(s["mt"], 0.9)),
               CQ_med=float(np.median(s["mq"])), CQ_mean=float(np.mean(s["mq"])), CQ_p90=float(np.quantile(s["mq"], 0.9)),
               CT_bias_med=float(np.median(s["bt"])), CQ_bias_med=float(np.median(s["bq"])),
               rD=st["CT"]["corr_with_D"], rD_ci=[float(np.quantile(rb, 0.025)), float(np.quantile(rb, 0.975))],
               rD_minus_v2_ci=[float(np.quantile(rb - r_ref, 0.025)), float(np.quantile(rb - r_ref, 0.975))],
               rPD=st["CT"]["corr_with_P_over_D"], rD_TE=st["CT"]["corr_with_D_within_series"]["Thin Electric"],
               rD_Sport=st["CT"]["corr_with_D_within_series"]["Sport"],
               bins={k: v["bias_mean"] for k, v in st["CT"]["bins"].items()},
               CQ_bins={k: v["bias_mean"] for k, v in st["CQ"]["bins"].items()},
               series_bias={k: v["bias_median"] for k, v in st["CT"]["series"].items()},
               slope_med=slope_med, scatter_med=scat_med,
               n_CT10=int((s["mt"] <= 0.10).sum()), n_CQ10=int((s["mq"] <= 0.10).sum()))
    row["crit1_absr_lt_0p4"] = abs(row["rD"]) < 0.4
    row["crit2_err_not_worse"] = (row["CT_med"] <= CT_REF + 1e-12) and (row["CQ_med"] <= CQ_REF + 1e-12)
    row["crit3_slope_0p07_0p20"] = 0.07 <= row["slope_med"] <= 0.20
    row["all3"] = row["crit1_absr_lt_0p4"] and row["crit2_err_not_worse"] and row["crit3_slope_0p07_0p20"]
    table.append(row)
out = dict(v2_4p_CT_median=CT_REF, v2_4p_CQ_median=CQ_REF, measured_slope_median=meas_slope, rows=table, checks=check)
(HERE / "results_summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
with open(HERE / "results_table.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["key", "model", "CT_med_%", "CT_mean_%", "CT_p90_%", "CQ_med_%", "CQ_mean_%", "CQ_p90_%", "CT_bias_med_%",
                "r(CTbias,D)", "r_ci_lo", "r_ci_hi", "r-r_v2_ci_lo", "r-r_v2_ci_hi", "r(CTbias,P/D)", "r(CTbias,D)_ThinElectric",
                "CTbias_D<=10_%", "CTbias_11-12_%", "CTbias_D>=13_%", "dlnCT/dlnrpm_med", "within_scatter_med_%", "n_CT<=10%", "n_CQ<=10%",
                "crit1", "crit2", "crit3", "all3"])
    for r in table:
        w.writerow([r["key"], r["model"]] + [f"{100*r[k]:.1f}" for k in ("CT_med", "CT_mean", "CT_p90", "CQ_med", "CQ_mean", "CQ_p90", "CT_bias_med")]
                   + [f"{r['rD']:+.2f}", f"{r['rD_ci'][0]:+.2f}", f"{r['rD_ci'][1]:+.2f}", f"{r['rD_minus_v2_ci'][0]:+.2f}", f"{r['rD_minus_v2_ci'][1]:+.2f}",
                      f"{r['rPD']:+.2f}", f"{r['rD_TE']:+.2f}"]
                   + [f"{100*r['bins'][k]:+.1f}" for k in ("D<=10", "11-12", "D>=13")]
                   + [f"{r['slope_med']:+.3f}", f"{100*r['scatter_med']:.1f}", r["n_CT10"], r["n_CQ10"],
                      r["crit1_absr_lt_0p4"], r["crit2_err_not_worse"], r["crit3_slope_0p07_0p20"], r["all3"]])
print(f"实测桨内斜率中位 {meas_slope:+.3f}；v2_4p CT {100*CT_REF:.2f}% CQ {100*CQ_REF:.2f}%")
for r in table:
    print(f"{r['key']:<15} CT {100*r['CT_med']:4.1f}/{100*r['CT_mean']:4.1f}/{100*r['CT_p90']:4.1f} CQ {100*r['CQ_med']:4.1f}/{100*r['CQ_mean']:4.1f}/{100*r['CQ_p90']:4.1f}"
          f" 偏 {100*r['CT_bias_med']:+5.1f} r(D) {r['rD']:+.2f} [{r['rD_ci'][0]:+.2f},{r['rD_ci'][1]:+.2f}] Δ[{r['rD_minus_v2_ci'][0]:+.2f},{r['rD_minus_v2_ci'][1]:+.2f}]"
          f" r(P/D) {r['rPD']:+.2f} r_TE(D) {r['rD_TE']:+.2f} 档 {100*r['bins']['D<=10']:+5.1f} {100*r['bins']['11-12']:+5.1f} {100*r['bins']['D>=13']:+5.1f}"
          f" 斜率 {r['slope_med']:+.3f} 离散 {100*r['scatter_med']:.1f}% n10 {r['n_CT10']}/{r['n_CQ10']} 标准 {int(r['crit1_absr_lt_0p4'])}{int(r['crit2_err_not_worse'])}{int(r['crit3_slope_0p07_0p20'])}")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
MK = {"Thin Electric": "o", "Sport": "s", "Slow Flyer": "^"}
show = [k for k in ("T1_n9", "T2_n9", "T3_n9", "T1_n5", "T2_n5", "T3_n5") if k in sets]
EN = {"T1_n9": "T1: E63 (r/R<=0.5) + Clark Y, PE0 thickness, n_crit 9", "T2_n9": "T2: Clark Y camber, PE0 thickness, n_crit 9",
      "T3_n9": "T3: PE0 airfoil labels, PE0 thickness, n_crit 9", "T1_n5": "T1, n_crit 5", "T2_n5": "T2, n_crit 5", "T3_n5": "T3, n_crit 5"}
if show:
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), dpi=140, sharex=True, sharey=True)
    for ax, k in zip(axes.ravel(), show):
        for s_, m in MK.items():
            sel = SER == s_
            ax.scatter(D[sel], 100 * sets["v2_4p"]["bt"][sel], s=12, marker=m, color="#bbbbbb", lw=0)
            ax.scatter(D[sel], 100 * sets[k]["bt"][sel], s=16, marker=m, color="#2a78d6" if k.endswith("n9") else "#1baf7a", lw=0, alpha=0.9, label=s_)
        rr = np.corrcoef(sets[k]["bt"], D)[0, 1]
        ax.axhline(0, color="#444", lw=0.8); ax.grid(alpha=0.25)
        ax.set_title(f"{EN[k]}\nheld-out CT bias, r with D = {rr:+.2f} (grey: v2_4p, r = {np.corrcoef(sets['v2_4p']['bt'], D)[0, 1]:+.2f})", fontsize=7.5)
    for ax in axes[1]:
        ax.set_xlabel("Diameter (in)")
    for ax in axes[:, 0]:
        ax.set_ylabel("CT bias, % (mean over rpm)")
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(HERE / "bias_vs_D_pe0.png")
    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=140)
    meas = sets["v2_4p"]["slope_meas"]
    for k, c in (("v2_4p", "#7a7a7a"), ("split50", "#9ab8e0"), ("T1_n9", "#2a78d6"), ("T3_n9", "#eb6834"), ("T1_n5", "#1baf7a"), ("T3_n5", "#8a4fd1")):
        if k in sets and "slope" in sets[k]:
            ax.scatter(meas, sets[k]["slope"], s=14, color=c, lw=0, alpha=0.85, label=f"{k}: median {np.median(sets[k]['slope']):+.2f}")
    lim = [-0.3, 1.2]
    ax.plot(lim, lim, color="#444", lw=0.8); ax.set_xlim(lim); ax.set_ylim(lim); ax.grid(alpha=0.25)
    ax.set_xlabel(f"measured d ln CT / d ln rpm (UIUC), median {np.median(meas):+.2f}"); ax.set_ylabel("predicted (held-out)")
    ax.legend(frameon=False, fontsize=7); ax.set_title("Within one propeller: CT change with rpm", fontsize=9)
    fig.tight_layout(); fig.savefig(HERE / "rpm_slope_pe0.png")
