"""系列内的直径相关：直径与系列在这 76 支桨里高度重合（13 英寸以上 19 支里 18 支是薄电动；Sport 多在 7 到 11 英寸），
所以另看薄电动系列（34 支，8 到 21 英寸）内部与 Sport 系列（31 支）内部 CT 偏差与直径的相关，
自助法 95% 区间（系列内按桨重抽 5,000 次，种子 2026），以及去掉 4.2 英寸的 apcsp_4.2x2 后的全体相关。
只读 results 的 props 文件，不重新求解。输出 within_series.json。"""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P = HERE.parent
FILES = {"v2_4p": P / "calib_v2_4p_props.csv", "all5_q": P / "re_lift/calib_all5_q_props.csv",
         "split50": P / "polars_diam_bias/calib_tab_split50_props.csv", "split50_ncrit5": P / "polars_diam_bias/calib_tab_split50_ncrit5_props.csv"}
for k in ("T1_n9", "T2_n9", "T3_n9", "T1_n5", "T2_n5", "T3_n5"):
    FILES[k] = HERE / f"calib_t_{k}_props.csv"
out = {}
for k, f in FILES.items():
    rows = list(csv.DictReader(open(f)))
    D = np.array([float(r["D_in"]) for r in rows]); b = np.array([float(r["CT_bias_heldout"]) for r in rows])
    ser = np.array([r["series"] for r in rows]); name = np.array([r["prop"] for r in rows])
    o = {}
    for s in ("Thin Electric", "Sport"):
        m = ser == s
        x, y = D[m], b[m]
        rng = np.random.default_rng(2026)
        idx = rng.integers(0, m.sum(), size=(5000, m.sum()))
        rb = np.array([np.corrcoef(x[i], y[i])[0, 1] for i in idx])
        o[s] = dict(n=int(m.sum()), r=float(np.corrcoef(x, y)[0, 1]), ci=[float(np.nanquantile(rb, 0.025)), float(np.nanquantile(rb, 0.975))],
                    slope_pct_per_in=float(100 * np.polyfit(x, y, 1)[0]))
    te = ser == "Thin Electric"
    o["TE_bins"] = {lab: float(100 * b[te & f_(D)].mean()) for lab, f_ in (("8-10", lambda d: d <= 10), ("11-12", lambda d: (d > 10) & (d < 13)), ("13-21", lambda d: d >= 13))}
    keep = name != "apcsp_4.2x2"
    o["r_all_excl_4.2x2"] = float(np.corrcoef(D[keep], b[keep])[0, 1])
    m = (ser == "Sport") & keep
    o["r_Sport_excl_4.2x2"] = float(np.corrcoef(D[m], b[m])[0, 1])
    out[k] = o
    print(f"{k:<15} TE r {o['Thin Electric']['r']:+.2f} [{o['Thin Electric']['ci'][0]:+.2f},{o['Thin Electric']['ci'][1]:+.2f}] 斜率 {o['Thin Electric']['slope_pct_per_in']:+.2f}%/in"
          f" 档 {o['TE_bins']['8-10']:+.1f} {o['TE_bins']['11-12']:+.1f} {o['TE_bins']['13-21']:+.1f} | Sport r {o['Sport']['r']:+.2f} [{o['Sport']['ci'][0]:+.2f},{o['Sport']['ci'][1]:+.2f}]"
          f" 去 4.2x2 {o['r_Sport_excl_4.2x2']:+.2f} | 全体去 4.2x2 {o['r_all_excl_4.2x2']:+.2f}")
(HERE / "within_series.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))

# 桨内 d lnCT / d ln rpm 按系列的中位数：实测与预测。v2_4p、split50、split50_ncrit5 取 ../polars_diam_bias/rpm_trend_props.csv，
# 本轮配置由 calib_t_<配置>_rows.csv 计算（与 analyze_t.py 同一算法）。
prev = list(csv.DictReader(open(P / "polars_diam_bias/rpm_trend_props.csv")))
ser = {r["prop"]: r["series"] for r in prev}
slopes = {"measured": {r["prop"]: float(r["dlnCT_dlnrpm_measured"]) for r in prev}}
for k in ("v2_4p", "split50", "split50_ncrit5"):
    slopes[k] = {r["prop"]: float(r[f"{k}_dlnCT_dlnrpm_pred"]) for r in prev}
for k in ("T1_n9", "T2_n9", "T3_n9", "T1_n5", "T2_n5", "T3_n5"):
    rows = list(csv.DictReader(open(HERE / f"calib_t_{k}_rows.csv")))
    d = {}
    for p in sorted({r["prop"] for r in rows}):
        rr = [r for r in rows if r["prop"] == p]
        x = np.log([float(r["rpm"]) for r in rr]); y = np.log([float(r["CT_pred_heldout"]) for r in rr])
        d[p] = float(np.polyfit(x, y, 1)[0])
    slopes[k] = d
by_series = {}
for k, d in slopes.items():
    by_series[k] = {s: float(np.median([v for p, v in d.items() if ser[p] == s])) for s in ("Thin Electric", "Sport", "Slow Flyer")}
    print(f"桨内斜率中位 {k:<15} " + "  ".join(f"{s} {v:+.3f}" for s, v in by_series[k].items()))
out["_within_prop_slope_by_series"] = by_series
(HERE / "within_series.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
