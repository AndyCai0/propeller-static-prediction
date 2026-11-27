"""留出集偏差与直径、螺距比的关系：第一版原样 对 第二版 4 参数标定后（留出集）。输出 bias_vs_D.png。"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
v1 = {r["prop"]: r for r in csv.DictReader(open(HERE.parent / "2026-09-21_bemt/apc_props.csv"))}
v2 = list(csv.DictReader(open(HERE / "calib_v2_4p_props.csv")))
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=150)
for ax, (t, xkey, xlabel) in zip(axes, [("CT", "D", "Diameter (in)"), ("CQ", "PD", "Pitch / diameter")]):
    xs = [float(p["D_in"]) if xkey == "D" else float(p["P_in"]) / float(p["D_in"]) for p in v2]
    ax.scatter(xs, [100 * float(v1[p["prop"]][f"{t}_bias"]) for p in v2], s=16, color="#999999", label="v1 as-is")
    ax.scatter(xs, [100 * float(p[f"{t}_bias_heldout"]) for p in v2], s=16, color="#1f5fbf", label="v2, 4-param calibrated (held-out)")
    ax.axhline(0, color="#444", lw=0.8)
    ax.set_xlabel(xlabel); ax.set_ylabel(f"{t} bias, % (mean over RPM)")
    ax.grid(alpha=0.3); ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(HERE / "bias_vs_D.png")
