"""第 1 步：看叶尖几何与载荷是否随直径系统变化（重点薄电动 34 支）。不标定，只用已有参数求解。

几何（APC PE0，按 r/R 线性插值）：
  c/R 在 0.75、0.85、0.90、0.95、0.98R 与 PE0 最后一站（1.0R）；叶尖弦长比 c(0.90)/c(0.75)、c(0.95)/c(0.75)、c(0.98)/c(0.75)；
  桨叶角 β 在 0.75、0.90、0.95R，β(0.95) − β(0.75)；局部螺距比 π·x·tanβ 在 0.95R 与 0.75R 之比。
载荷（第二版 v2_4p 与 all5_q 的 76 支一起标定参数 full_fit，Options = FULL，现行 Prandtl）：
  每支桨取实测转速的中位那一行，看 dT/dr 沿半径的分布（除以 T/R 归一）、F、迎角；
  标量：r/R > 0.85 的推力占比，F 在 0.90、0.95、0.98R 的值，0.95R 的雷诺数；
  叶尖损失使推力、扭矩减少多少：同一参数下"现行 Prandtl"与"不计叶尖损失（叶根照旧）"之比，对该桨全部转速行取平均。
相关：薄电动系列内各量与直径的相关；与 v2_4p、all5_q 留出集 CT 偏差的相关（逐桨，来自已有 _props.csv）。
输出 explore_tip.json、explore_tip_props.csv、explore_geom.png、explore_load.png、explore_scalars.png。
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(P)); sys.path.insert(0, str(P / "re_lift"))
from apc_data import load_apc  # noqa: E402
from bemt_v2 import FULL, Polar2  # noqa: E402
from relift import patched  # noqa: E402
from tiploss import PolarT, TBatch  # noqa: E402

props = load_apc()
names = [p["prop"] for p in props]
D = np.array([p["D_in"] for p in props]); PD = np.array([p["P_in"] / p["D_in"] for p in props])
SER = np.array([p["series"] for p in props])
TE = SER == "Thin Electric"


def interp(p, key, x):
    g = p["geom"]
    return float(np.interp(x, g["r_R"], g[key]))


# ---------------- 几何
geo = {}
for i, p in enumerate(props):
    g = p["geom"]
    d = {f"c_R_{x:.2f}": interp(p, "c_R", x) for x in (0.75, 0.85, 0.90, 0.95, 0.98)}
    d["c_R_last"] = float(g["c_R"][np.argmax(g["r_R"])])
    for x in (0.90, 0.95, 0.98):
        d[f"cratio_{x:.2f}"] = d[f"c_R_{x:.2f}"] / d["c_R_0.75"]
    for x in (0.75, 0.90, 0.95):
        d[f"beta_{x:.2f}"] = interp(p, "beta_deg", x)
    d["dbeta_095_075"] = d["beta_0.95"] - d["beta_0.75"]
    pr = lambda x: math.pi * x * math.tan(math.radians(interp(p, "beta_deg", x)))  # noqa: E731
    d["pitchratio_095_over_075"] = pr(0.95) / pr(0.75)
    d["hub_r_R"] = float(g["hub_r_R"])
    geo[p["prop"]] = d

# ---------------- 载荷
CAL_V2 = json.loads((P / "calib_v2_4p.json").read_text())["full_fit"]["params"]
CAL_Q = json.loads((P / "re_lift" / "calib_all5_q.json").read_text())["full_fit"]["params"]
mid_cases, mid_idx = [], []
all_cases, pid = [], []
for i, p in enumerate(props):
    rp = sorted(r["rpm"] for r in p["rows"])
    rmid = rp[len(rp) // 2]
    mid_cases.append(dict(**p["geom"], rpm=rmid))
    for r in p["rows"]:
        all_cases.append(dict(**p["geom"], rpm=r["rpm"])); pid.append(i)
pid = np.array(pid)
bmid = TBatch(mid_cases)
ball = TBatch(all_cases)
xs = bmid.x  # (76, 40)


def at(arr, x0):
    return np.array([np.interp(x0, xs[k], arr[k]) for k in range(arr.shape[0])])


load = {}
curves = {}
for key, par, relift in (("v2_4p", CAL_V2, False), ("all5_q", CAL_Q, True)):
    pp = PolarT(**Polar2().as_dict()).with_(**par)
    ctx = patched() if relift else None
    if ctx:
        ctx.__enter__()
    try:
        o = bmid.solve(pp, FULL, detail=True)
        oa_p = ball.solve(pp, FULL)
        oa_n = ball.solve(pp.with_(tip_model="none"), FULL)
    finally:
        if ctx:
            ctx.__exit__(None, None, None)
    dT = o["dT_dr"]; T = o["T"][:, None]; R = bmid.R
    dTn = dT * R / T  # 归一化：∫ dTn d(r/R) = 1
    w = bmid.w
    outer = (dT * w * (xs > 0.85)).sum(axis=1) / (dT * w).sum(axis=1)
    rat_T = np.bincount(pid, weights=oa_p["T"] / oa_n["T"]) / np.bincount(pid)
    rat_Q = np.bincount(pid, weights=oa_p["Q"] / oa_n["Q"]) / np.bincount(pid)
    load[key] = dict(outer_frac=outer, F090=at(o["F"], 0.90), F095=at(o["F"], 0.95), F098=at(o["F"], 0.98),
                     alpha090_deg=np.degrees(at(o["alpha"], 0.90)), phi090_deg=np.degrees(at(o["phi"], 0.90)),
                     Re095=at(o["Re"], 0.95), T_tip_ratio=rat_T, Q_tip_ratio=rat_Q)
    curves[key] = dict(dTn=dTn, F=o["F"], alpha=np.degrees(o["alpha"]))

# ---------------- 留出集偏差（已有结果）
def col(path, k):
    rows = {r["prop"]: r for r in csv.DictReader(open(path))}
    return np.array([float(rows[n][k]) for n in names])


bias = {"v2_4p": col(P / "calib_v2_4p_props.csv", "CT_bias_heldout"),
        "all5_q": col(P / "re_lift" / "calib_all5_q_props.csv", "CT_bias_heldout")}


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def partial(a, b, c):
    """a 与 b 在控制 c（线性）后的偏相关。"""
    ra = a - np.polyval(np.polyfit(c, a, 1), c); rb = b - np.polyval(np.polyfit(c, b, 1), c)
    return corr(ra, rb)


summary = {"n_TE": int(TE.sum()), "geometry": {}, "load": {}}
gkeys = list(next(iter(geo.values())).keys())
for k in gkeys:
    v = np.array([geo[n][k] for n in names])
    summary["geometry"][k] = dict(
        TE_corr_with_D=corr(v[TE], D[TE]), TE_corr_with_bias_v2=corr(v[TE], bias["v2_4p"][TE]),
        TE_partial_bias_v2_given_D=partial(v[TE], bias["v2_4p"][TE], D[TE]),
        TE_bins={lab: float(v[TE & m].mean()) for lab, m in (("8-10", D <= 10), ("11-12", (D > 10) & (D < 13)), ("13-21", D >= 13))},
        TE_range=[float(v[TE].min()), float(v[TE].max())], all_median=float(np.median(v)))
for key in load:
    summary["load"][key] = {}
    for k, v in load[key].items():
        summary["load"][key][k] = dict(
            TE_corr_with_D=corr(v[TE], D[TE]), TE_corr_with_bias=corr(v[TE], bias[key][TE]),
            TE_partial_bias_given_D=partial(v[TE], bias[key][TE], D[TE]),
            TE_bins={lab: float(v[TE & m].mean()) for lab, m in (("8-10", D <= 10), ("11-12", (D > 10) & (D < 13)), ("13-21", D >= 13))},
            all_corr_with_D=corr(v, D), all_median=float(np.median(v)))
summary["TE_corr_PD_with_D"] = corr(PD[TE], D[TE])
summary["TE_PD_bins"] = {lab: float(PD[TE & m].mean()) for lab, m in (("8-10", D <= 10), ("11-12", (D > 10) & (D < 13)), ("13-21", D >= 13))}
(HERE / "explore_tip.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))

with open(HERE / "explore_tip_props.csv", "w", newline="") as f:
    w = csv.writer(f)
    lk = list(load["v2_4p"].keys())
    w.writerow(["prop", "series", "D_in", "P_in"] + gkeys + [f"{k}_{m}" for k in load for m in lk] + ["CTbias_v2_4p", "CTbias_all5_q"])
    for i, p in enumerate(props):
        w.writerow([p["prop"], p["series"], p["D_in"], p["P_in"]] + [f"{geo[p['prop']][k]:.5f}" for k in gkeys]
                   + [f"{load[k][m][i]:.5g}" for k in load for m in lk] + [f"{bias['v2_4p'][i]:.5f}", f"{bias['all5_q'][i]:.5f}"])

print(f"薄电动 {TE.sum()} 支；螺距比与直径相关 {summary['TE_corr_PD_with_D']:+.2f}，分档螺距比 {summary['TE_PD_bins']}")
print("几何（薄电动内）：量  与D相关  与v2偏差相关  控制D后偏相关  分档均值 8-10/11-12/13-21")
for k, s in summary["geometry"].items():
    b = s["TE_bins"]
    print(f"  {k:<26} {s['TE_corr_with_D']:+.2f}  {s['TE_corr_with_bias_v2']:+.2f}  {s['TE_partial_bias_v2_given_D']:+.2f}   "
          f"{b['8-10']:.4f} / {b['11-12']:.4f} / {b['13-21']:.4f}")
for key in load:
    print(f"载荷 {key}（薄电动内）：")
    for k, s in summary["load"][key].items():
        b = s["TE_bins"]
        print(f"  {k:<14} {s['TE_corr_with_D']:+.2f}  {s['TE_corr_with_bias']:+.2f}  {s['TE_partial_bias_given_D']:+.2f}   "
              f"{b['8-10']:.4g} / {b['11-12']:.4g} / {b['13-21']:.4g}   全体中位 {s['all_median']:.4g}")

# ---------------- 图
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import cm  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402

norm = Normalize(vmin=8, vmax=21); cmap = cm.viridis
te_idx = np.where(TE)[0]
fig, axs = plt.subplots(2, 2, figsize=(12, 8.5), dpi=130)
for i in te_idx:
    g = props[i]["geom"]; col_ = cmap(norm(D[i]))
    c75 = np.interp(0.75, g["r_R"], g["c_R"])
    axs[0, 0].plot(g["r_R"], g["c_R"], color=col_, lw=0.9)
    axs[0, 1].plot(g["r_R"], g["c_R"] / c75, color=col_, lw=0.9)
    axs[1, 0].plot(g["r_R"], g["beta_deg"], color=col_, lw=0.9)
    pr75 = math.pi * 0.75 * math.tan(math.radians(np.interp(0.75, g["r_R"], g["beta_deg"])))
    axs[1, 1].plot(g["r_R"], math.pi * g["r_R"] * np.tan(np.radians(g["beta_deg"])) / pr75, color=col_, lw=0.9)
axs[0, 0].set_ylabel("c / R"); axs[0, 1].set_ylabel("c / c(0.75R)"); axs[1, 0].set_ylabel("beta (deg)")
axs[1, 1].set_ylabel("local pitch ratio / value at 0.75R")
for ax in axs.ravel():
    ax.set_xlim(0.5, 1.0); ax.grid(alpha=0.25); ax.set_xlabel("r / R")
axs[1, 1].set_ylim(0.8, 1.2)
fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=axs, label="diameter (in)", shrink=0.8)
fig.suptitle("APC Thin Electric (34 props): tip geometry from PE0, colour = diameter", fontsize=10)
fig.savefig(HERE / "explore_geom.png")

fig, axs = plt.subplots(2, 3, figsize=(15, 8.5), dpi=130)
for row, key in enumerate(("v2_4p", "all5_q")):
    cv = curves[key]
    for i in te_idx:
        col_ = cmap(norm(D[i]))
        axs[row, 0].plot(xs[i], cv["dTn"][i], color=col_, lw=0.9)
        axs[row, 1].plot(xs[i], cv["F"][i], color=col_, lw=0.9)
        axs[row, 2].plot(xs[i], cv["alpha"][i], color=col_, lw=0.9)
    axs[row, 0].set_ylabel(f"{key}: dT/d(r/R) / T"); axs[row, 1].set_ylabel(f"{key}: Prandtl F (tip x hub)")
    axs[row, 2].set_ylabel(f"{key}: alpha (deg)")
for ax in axs.ravel():
    ax.set_xlim(0.5, 1.0); ax.grid(alpha=0.25); ax.set_xlabel("r / R")
fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=axs, label="diameter (in)", shrink=0.8)
fig.suptitle("Thin Electric, median-rpm row, full-fit parameters, current Prandtl tip loss", fontsize=10)
fig.savefig(HERE / "explore_load.png")

fig, axs = plt.subplots(2, 4, figsize=(16, 7.5), dpi=130)
items = [("geo", "cratio_0.95", "c(0.95R)/c(0.75R)"), ("geo", "c_R_0.75", "c(0.75R)/R"), ("geo", "dbeta_095_075", "beta(0.95)-beta(0.75) deg"),
         ("geo", "pitchratio_095_over_075", "local P/D at 0.95R / at 0.75R"),
         ("v2_4p", "outer_frac", "v2_4p: thrust share r/R>0.85"), ("v2_4p", "F095", "v2_4p: F at 0.95R"),
         ("v2_4p", "T_tip_ratio", "v2_4p: T(Prandtl)/T(no tip loss)"), ("v2_4p", "alpha090_deg", "v2_4p: alpha at 0.90R (deg)")]
MK = {"Thin Electric": "o", "Sport": "s", "Slow Flyer": "^"}
for ax, (src, k, lab) in zip(axs.ravel(), items):
    v = np.array([geo[n][k] for n in names]) if src == "geo" else load[src][k]
    for s_, m in MK.items():
        sel = SER == s_
        ax.scatter(D[sel], v[sel], s=14, marker=m, lw=0, alpha=0.85, label=s_,
                   color={"Thin Electric": "#2a78d6", "Sport": "#eb6834", "Slow Flyer": "#1baf7a"}[s_])
    ax.set_title(f"{lab}\nThin Electric r with D = {corr(v[TE], D[TE]):+.2f}", fontsize=8)
    ax.grid(alpha=0.25); ax.set_xlabel("diameter (in)")
axs[0, 0].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(HERE / "explore_scalars.png")
print("图已写出")
