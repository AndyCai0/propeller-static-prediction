"""极曲线对照图 polars_vs_polar2.png：E63、Clark Y（NeuralFoil，n_crit 9）与第二版通用翼型（Polar2），同一雷诺数。
实线 = 求解器实际使用的曲线（失速点 α_s 之前查表，之后 Viterna 外推，CDmax 2.0；不含 Snel，Snel 依赖站位 c/r）；
点线 = NeuralFoil 在 α_s 之后的原始输出（求解器不用）；空心圈 = NeuralFoil 自报可信度 < 0.5 的点。
灰实线 = Polar2 默认参数、第二版全部新项（Viterna、CLmax 随雷诺数）；灰虚线 = v2_4p 全部 76 支一起标定的参数。马赫数取 0。"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import polar_bemt as pb  # noqa: E402
import csv  # noqa: E402
from bemt_v2 import FULL, Polar2  # noqa: E402
import bemt_v2  # noqa: E402

T = pb.tables()
conf = {}
for r in csv.DictReader(open(HERE / "polar_table.csv")):
    conf[(r["airfoil"], int(r["Re"]), float(r["alpha_deg"]))] = float(r["confidence"])
v24 = json.loads((HERE.parent / "calib_v2_4p.json").read_text())["full_fit"]["params"]
P_def = Polar2(); P_cal = Polar2().with_(**v24)
COL = {"e63": "#2a78d6", "clarky": "#eb6834"}
LAB = {"e63": "E63 (NeuralFoil)", "clarky": "Clark Y (NeuralFoil)"}
RES = (20e3, 30e3, 50e3, 80e3, 120e3, 200e3, 300e3)
a = np.radians(np.arange(-10, 30.01, 0.1))
fig, axes = plt.subplots(4, 4, figsize=(16, 14), dpi=120)
for k, re in enumerate(RES):
    axl = axes[2 * (k // 4), k % 4]; axd = axes[2 * (k // 4) + 1, k % 4]
    Re = np.full_like(a, re); M = np.zeros_like(a); cr = np.zeros_like(a)
    for af in pb.AIRFOILS:
        tp = pb.TabPolar(e63_rmax=(2.0 if af == "e63" else 0.0), blend=1e-6)
        x = np.full_like(a, 0.5)
        cl, cd, _ = pb.clcd_tab(tp, FULL.with_(stall_delay=False), a, Re, M, cr, x)
        axl.plot(np.degrees(a), cl, color=COL[af], lw=1.8, label=LAB[af] + ", as used")
        axd.plot(np.degrees(a), cd, color=COL[af], lw=1.8)
        i = list(T.re).index(re)
        m = T.adeg >= T.as_deg[af][i]
        axl.plot(T.adeg[m], T.cl[af][i][m], color=COL[af], lw=1.0, ls=":", label=LAB[af] + ", raw after stall")
        axd.plot(T.adeg[m], T.cd[af][i][m], color=COL[af], lw=1.0, ls=":")
        low = np.array([conf[(af, int(re), float(v))] < 0.5 for v in T.adeg]) & (T.adeg >= -10)
        axl.plot(T.adeg[low], T.cl[af][i][low], "o", ms=3.5, mfc="none", mec=COL[af], mew=0.7, label=LAB[af] + ", confidence < 0.5")
        ias = np.argmin(np.abs(T.adeg - T.as_deg[af][i]))
        axl.plot(T.adeg[ias], T.cl[af][i][ias], "o", ms=6, color=COL[af], mec="white", mew=1.2)
    pb.N_CRIT[0] = 5.0
    for af in pb.AIRFOILS:
        tp = pb.TabPolar(e63_rmax=(2.0 if af == "e63" else 0.0), blend=1e-6)
        cl5, _, _ = pb.clcd_tab(tp, FULL.with_(stall_delay=False), a, Re, M, cr, np.full_like(a, 0.5))
        axl.plot(np.degrees(a), cl5, color=COL[af], lw=0.9, ls="-.", alpha=0.8, label=LAB[af].replace("(NeuralFoil)", "n_crit 5") + ", as used")
    pb.N_CRIT[0] = 9.0
    for P, ls, lab in ((P_def, "-", "Polar2 default (v2 all terms on)"), (P_cal, "--", "Polar2, v2_4p calibrated")):
        cl, cd, _ = pb._CLCD_ORIG(P, FULL.with_(stall_delay=False), a, Re, M, cr)
        axl.plot(np.degrees(a), cl, color="#555555", lw=1.4, ls=ls, label=lab)
        axd.plot(np.degrees(a), cd, color="#555555", lw=1.4, ls=ls)
    axl.set_title(f"Re = {re/1e3:g}k: lift", fontsize=10); axd.set_title(f"Re = {re/1e3:g}k: drag", fontsize=10)
    axl.set_ylim(-0.6, 1.8); axd.set_ylim(0, 0.6)
    for ax in (axl, axd):
        ax.set_xlim(-10, 30); ax.grid(alpha=0.25); ax.axvline(0, color="#999", lw=0.6)
        ax.tick_params(labelsize=8)
    axl.set_ylabel("cl", fontsize=9); axd.set_ylabel("cd", fontsize=9); axd.set_xlabel("alpha (deg, from chord line)", fontsize=9)
h, l = axes[0, 0].get_legend_handles_labels()
for ax in (axes[2, 3], axes[3, 3]):
    ax.axis("off")
axes[2, 3].legend(h, l, loc="center", frameon=False, fontsize=9)
axes[3, 3].text(0.0, 0.95, "Filled dot: stall point alpha_s where the solver\nswitches from the table to Viterna.\n"
                "NeuralFoil 0.3.2 (xxxlarge), n_crit = 9 unless labelled;\ndash-dot = n_crit 5 lift (sensitivity run).\nA neural-network surrogate trained on XFOIL;\n"
                "not wind-tunnel data and not XFOIL itself.\nMach = 0 (the solver divides cl by sqrt(1-M^2)).",
                va="top", fontsize=9, transform=axes[3, 3].transAxes)
fig.tight_layout()
fig.savefig(HERE / "polars_vs_polar2.png")
print("saved")
