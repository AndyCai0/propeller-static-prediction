"""桨内随转速的误差变化（同一几何、只有雷诺数变）与桨间偏差分开看。用各折标定参数重算留出桨的逐行预测。
每支桨：CT 相对误差对 ln(rpm) 的斜率（每 ln 单位，即转速变 e 倍时误差变几个百分点）、|偏差|、桨内离散 mean|e − 偏差|。
输出 rpm_trend.json、rpm_trend_props.csv。"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P = HERE.parent
sys.path.insert(0, str(HERE))
import evalkit as ek  # noqa: E402
import polar_bemt as pb  # noqa: E402
from bemt_v2 import FULL, Polar2  # noqa: E402

props, folds = ek.load()
D = np.array([p["D_in"] for p in props])
CFG = {
    "v2_4p": (P / "calib_v2_4p.json", Polar2(), 9.0, "all"),
    "split50": (HERE / "calib_tab_split50.json", pb.TabPolar(e63_rmax=0.5), 9.0, "all"),
    "clarky": (HERE / "calib_tab_clarky.json", pb.TabPolar(e63_rmax=0.0), 9.0, "all"),
    "split50_ncrit5": (HERE / "calib_tab_split50_ncrit5.json", pb.TabPolar(e63_rmax=0.5), 5.0, "all"),
    "split50_da": (HERE / "calib_tab_split50_da.json", pb.TabPolar(e63_rmax=0.5, CDmax=2.5), 9.0, "all"),
}
out, per = {}, {}
for name, (f, start, nc, scheme) in CFG.items():
    pb.N_CRIT[0] = nc
    j = json.loads(f.read_text())
    data = ek.make_data(props, scheme)
    et = np.zeros(len(data.pid)); eq = np.zeros(len(data.pid))
    for fp in j["folds"]:
        o = data.predict(start.with_(**fp["params"]), FULL)
        held = {n for n in fp["held_out"]}
        m = np.array([props[i]["prop"] in held for i in data.pid])
        et[m] = (o["CT"] / data.meas[:, 0] - 1)[m]; eq[m] = (o["CQ"] / data.meas[:, 1] - 1)[m]
    rpm = np.array([c for c in np.concatenate([[r["rpm"] for r in p["rows"]] for p in props])])
    slope_t, slope_q, absb, scat, sl_meas, sl_pred = [], [], [], [], [], []
    ct_pred = data.meas[:, 0] * (1 + et)
    for i in range(len(props)):
        m = data.pid == i
        x = np.log(rpm[m])
        slope_t.append(np.polyfit(x, et[m], 1)[0] if np.ptp(x) > 0 else np.nan)
        slope_q.append(np.polyfit(x, eq[m], 1)[0] if np.ptp(x) > 0 else np.nan)
        b = et[m].mean(); absb.append(abs(b)); scat.append(np.mean(np.abs(et[m] - b)))
        sl_meas.append(np.polyfit(x, np.log(data.meas[m, 0]), 1)[0] if np.ptp(x) > 0 else np.nan)
        sl_pred.append(np.polyfit(x, np.log(ct_pred[m]), 1)[0] if np.ptp(x) > 0 else np.nan)
    slope_t, slope_q, absb, scat, sl_meas, sl_pred = map(np.array, (slope_t, slope_q, absb, scat, sl_meas, sl_pred))
    lnr = np.array([np.log(max(r["rpm"] for r in p["rows"]) / min(r["rpm"] for r in p["rows"])) for p in props])
    out[name] = dict(CT_slope_per_lnrpm_median=float(np.nanmedian(slope_t)), CT_slope_per_lnrpm_mean=float(np.nanmean(slope_t)),
                     CQ_slope_per_lnrpm_median=float(np.nanmedian(slope_q)),
                     CT_abs_bias_median=float(np.median(absb)), CT_within_prop_scatter_median=float(np.median(scat)),
                     CT_row_mape_median_of_props=float(np.median(np.bincount(data.pid, weights=np.abs(et)) / np.bincount(data.pid))),
                     dlnCT_dlnrpm_measured_median=float(np.nanmedian(sl_meas)), dlnCT_dlnrpm_predicted_median=float(np.nanmedian(sl_pred)),
                     ln_rpm_range_median=float(np.median(lnr)), n_props_single_rpm=int(np.isnan(slope_t).sum()),
                     corr_CTslope_D=float(np.corrcoef(slope_t[~np.isnan(slope_t)], D[~np.isnan(slope_t)])[0, 1]))
    per[name] = (slope_t, absb, scat, sl_meas, sl_pred)
    print(name, {k: round(v, 4) for k, v in out[name].items()}, flush=True)
(HERE / "rpm_trend.json").write_text(json.dumps(out, indent=1))
with open(HERE / "rpm_trend_props.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["prop", "series", "D_in", "n_rows"] + ["dlnCT_dlnrpm_measured"] + [f"{n}_{k}" for n in CFG for k in ("CT_err_slope_lnrpm", "CT_abs_bias", "CT_within_scatter", "dlnCT_dlnrpm_pred")])
    for i, p in enumerate(props):
        w.writerow([p["prop"], p["series"], p["D_in"], len(p["rows"]), f"{per['v2_4p'][3][i]:.5f}"]
                   + [f"{per[n][k][i]:.5f}" for n in CFG for k in (0, 1, 2, 4)])

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=140)
show = (("v2_4p", "#7a7a7a", "v2, 4-param calibrated"), ("split50", "#2a78d6", "polars E63 + Clark Y, n_crit 9"),
        ("split50_ncrit5", "#1baf7a", "polars E63 + Clark Y, n_crit 5"))
ax = axes[0]
meas = per["v2_4p"][3]
for n, c, lab in show:
    ax.scatter(meas, per[n][4], s=16, color=c, alpha=0.85, lw=0, label=f"{lab}: median {np.nanmedian(per[n][4]):+.2f}")
lim = [-0.2, 0.9]
ax.plot(lim, lim, color="#444", lw=0.8); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel(f"measured d ln CT / d ln rpm (UIUC), median {np.nanmedian(meas):+.2f}")
ax.set_ylabel("predicted d ln CT / d ln rpm (held-out)")
ax.set_title("Within one propeller: how CT changes with rpm (Reynolds number)", fontsize=9)
ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=7, loc="upper left")
ax = axes[1]
for n, c, lab in show:
    ax.scatter(D + {"v2_4p": -0.2, "split50": 0.0, "split50_ncrit5": 0.2}[n], 100 * per[n][0], s=16, color=c, alpha=0.85, lw=0, label=lab)
ax.axhline(0, color="#444", lw=0.8)
ax.set_xlabel("Diameter (in)"); ax.set_ylabel("slope of CT error vs ln rpm (percentage points)")
ax.set_title("Within-propeller error trend with rpm, by diameter", fontsize=9)
ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(HERE / "rpm_slope.png")
