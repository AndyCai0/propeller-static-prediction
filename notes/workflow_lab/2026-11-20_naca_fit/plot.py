"""画 0.5R、0.75R 两站：量得上侧（平滑后）、闪光灯压力面、按 Clark Y 推算的截面、拟合出的 NACA 四位翼型。"""
import matplotlib; matplotlib.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS"]
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as R  # noqa: E402  （重新运行一次拟合，约 1 分钟）
res = {(q["prop"], q["r"], q["blade"]): q for q in json.load(open(HERE / "result.json"))}
fig, axs = plt.subplots(3, 4, figsize=(18, 9))
for i, pid in enumerate(("11x5_merged", "11x9_s1004", "11x9_s0034")):
    P = [p for p in R.D["props"] if p["id"] == pid][0]
    for j, (r, bl) in enumerate(((0.5, "A"), (0.5, "B"), (0.75, "A"), (0.75, "B"))):
        ax = axs[i, j]
        row = [q for q in P["rows"] if q["r"] == r and q["blade"] == bl][0]
        c = row["c_meas"]; t = row["t_ratio"]
        D = np.asarray(row["design"]); ax.plot(D[:, 0] / row["c_design"], D[:, 1] / row["c_design"], color="0.6", lw=1, label="按 Clark Y 推算")
        if row["smooth"]:
            S = np.asarray(row["smooth"]); ax.plot(S[:, 0] / c, S[:, 1] / c, "k", lw=1.6, label="量得（平滑后）")
        if row.get("torch"):
            T = np.asarray(row["torch"]["pts"]); ax.plot(T[:, 0] / c, T[:, 1] / c, color="tab:orange", lw=1.2, label="闪光灯压力面")
        q = res[(pid, r, bl)]
        for key, col in (("U_smooth", "tab:blue"), ("UT_smooth", "tab:red")):
            v = q.get(key)
            if v:
                (xu, yu), (xl, yl) = R.naca_sides(v["m"], v["p"], t)
                ax.plot(np.r_[xu, xl[::-1]], np.r_[yu, yl[::-1]], color=col, lw=1, ls="--", label=f"拟合 {key} m={v['m']*100:.1f}% p={v['p']:.2f}")
        ax.set_title(f"{pid} {r}R {bl}  t/c={t:.3f}", fontsize=9); ax.set_aspect(2.5); ax.set_ylim(-0.08, 0.2); ax.grid(alpha=.3)
        ax.legend(fontsize=6, loc="upper right")
plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS"]
fig.suptitle("纵向放大 2.5 倍；坐标为各自量得的前后缘连线（x/c, y/c）")
fig.tight_layout(); fig.savefig(HERE / "fit_sections.png", dpi=110)
