"""由 results_*.json、props_*.csv 画 by_series.png 与 paired_diff.png（复核后补存；图按 .gitignore 不入库）。"""
import json, csv, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in ["PingFang SC", "Hiragino Sans GB", "Heiti SC", "Arial Unicode MS"]:
    if any(f == x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f; break
plt.rcParams["axes.unicode_minus"] = False
M = ["pooled", "series", "nn"]; lab = {"pooled": "一组参数", "series": "按系列分组", "nn": "几何最近邻 K=12"}
col = {"pooled": "#8c8c8c", "series": "#2b6cb0", "nn": "#d97706"}
R = {m: json.load(open(f"results_{m}.json")) for m in M}
P = {m: {r["prop"]: r for r in csv.DictReader(open(f"props_{m}.csv"))} for m in M}
fams = sorted(R["pooled"]["by_series"], key=lambda f: -R["pooled"]["by_series"][f]["n"])
name = {"gwsdd": "GWS 直驱", "apce": "APC 薄电动", "apcsp": "APC 运动", "da4002": "DA4002", "apcsf": "APC 慢飞", "grcp": "Graupner CAM", "mas": "MA Scimitar",
        "grsn": "Graupner 超尼龙", "gwssf": "GWS 慢飞", "ma": "Master Airscrew", "kyosho": "Kyosho", "grcsp": "Graupner CAM 运动", "mae": "MA 电动", "mi": "Micro Invent"}
fig, axes = plt.subplots(2, 1, figsize=(11, 8.5), sharex=True)
x = np.arange(len(fams)); w = 0.27
for ax, k, t in zip(axes, ("CT", "CQ"), ("推力系数 CT", "扭矩系数 CQ")):
    tops = np.zeros(len(fams))
    for j, m in enumerate(M):
        v = [100 * R[m]["by_series"][f][f"{k}_median"] for f in fams]
        ax.bar(x + (j - 1) * w, v, w, color=col[m], label=lab[m]); tops = np.maximum(tops, v)
    ax.axhline(100 * R["pooled"]["held_out_stats"][k]["median"], color=col["pooled"], ls="--", lw=1)
    ax.set_ylabel(f"{t} 留出集误差中位 (%)"); ax.grid(axis="y", alpha=.3); ax.set_axisbelow(True)
    for f_i, f in enumerate(fams):
        fb = sum("fallback" in P["series"][p]["source"] for p in P["series"] if P["series"][p]["family"] == f)
        if fb: ax.text(x[f_i], tops[f_i] + 0.3, "系列退回\n一组参数", ha="center", va="bottom", fontsize=7.5, color="#2b6cb0")
axes[0].legend(ncol=3, frameon=False); axes[0].set_title("117 支 UIUC 桨，同一折划分，按系列看三种分法的留出集误差（虚线为一组参数的总体中位；支数 3 以上的系列）")
axes[1].set_xticks(x); axes[1].set_xticklabels([f"{name.get(f, f)}\n(n={R['pooled']['by_series'][f]['n']})" for f in fams], rotation=45, ha="right", fontsize=9)
plt.tight_layout(); plt.savefig("by_series.png", dpi=140)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
props = list(P["pooled"])
for ax, k in zip(axes, ("CT", "CQ")):
    for m in ("series", "nn"):
        d = np.sort([100 * (float(P[m][p][f"{k}_MAPE"]) - float(P["pooled"][p][f"{k}_MAPE"])) for p in props])
        out = int((d < -25).sum() + (d > 15).sum())
        ax.plot(d, np.arange(1, len(d) + 1) / len(d), color=col[m], label=f"{lab[m]}（{out} 支在横轴范围外）")
    ax.axvline(0, color="k", lw=.8); ax.set_xlim(-25, 15); ax.grid(alpha=.3)
    ax.set_xlabel(f"{k} 误差相对一组参数的变化（百分点，负为改善）"); ax.set_ylabel("桨的累计比例"); ax.legend(frameon=False, fontsize=8)
fig.suptitle("逐支配对：分组标定相对一组参数的误差变化（117 支；按系列在 0 处的竖段是退回一组参数的 24 支）")
plt.tight_layout(); plt.savefig("paired_diff.png", dpi=140); print("ok")
