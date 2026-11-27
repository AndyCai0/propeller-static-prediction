"""0.75R 处三种翼型设置的 cl、cd 随迎角变化（Re = 3 万、7 万），写 polars_compare.png 与 polars_compare.json。
(a)、(b) 用 bemt_v2.clcd（Options = FULL，c/r 取 0.75R 的 0.162，马赫数 0）；(c) 用 ms1101_data.TablePolar（borrow）。"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from bemt_v2 import FULL, Polar2, clcd  # noqa: E402

from ms1101_data import TablePolar  # noqa: E402

CAL = json.load(open(HERE.parent / "calib_v2_4p.json"))
P = {"a": Polar2(), "b": Polar2().with_(**CAL["full_fit"]["params"])}


def main():
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    import matplotlib.pyplot as plt
    tp = TablePolar("borrow")
    a = np.linspace(-4, 16, 81)
    out = {}
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
    for Re, ls in ((30000.0, "--"), (70000.0, "-")):
        A = a[None, :]; R_ = np.full_like(A, Re); X = np.full_like(A, 0.75)
        cl_t, cd_t, _, _, _ = tp.eval(A, R_, X)
        rec = {"c_table": dict(cl=cl_t[0].tolist(), cd=cd_t[0].tolist())}
        axs[0].plot(a, cl_t[0], "C2", ls=ls, label=f"(c) 自带极曲线 Re {Re/1e3:.0f}k")
        axs[1].plot(cd_t[0], cl_t[0], "C2", ls=ls, label=f"(c) Re {Re/1e3:.0f}k")
        for k, col in (("a", "C7"), ("b", "C0")):
            cl, cd, _ = clcd(P[k], FULL, np.radians(A), R_, np.zeros_like(A), np.full_like(A, 0.162), X)
            rec[k] = dict(cl=cl[0].tolist(), cd=cd[0].tolist())
            axs[0].plot(a, cl[0], col, ls=ls, label=f"({k}) Re {Re/1e3:.0f}k")
            axs[1].plot(cd[0], cl[0], col, ls=ls, label=f"({k}) Re {Re/1e3:.0f}k")
        out[f"Re_{int(Re)}"] = rec
    out["alpha_deg"] = a.tolist()
    axs[0].set_xlabel("迎角 α (°)"); axs[0].set_ylabel("cl"); axs[0].grid(alpha=0.3); axs[0].legend(fontsize=7)
    axs[1].set_xlabel("cd"); axs[1].set_ylabel("cl"); axs[1].set_xlim(0, 0.2); axs[1].grid(alpha=0.3)
    fig.suptitle("r/R = 0.75 处的翼型数据：程序的参数化翼型与数据集极曲线")
    fig.tight_layout(); fig.savefig(HERE / "polars_compare.png", dpi=130)
    (HERE / "polars_compare.json").write_text(json.dumps(out))
    for Re in (30000, 70000):
        for al in (2.0, 4.0, 6.0):
            i = int(np.argmin(np.abs(a - al)))
            r = out[f"Re_{Re}"]
            print(f"Re {Re:6d} α {al:4.1f}°: cl a {r['a']['cl'][i]:.3f} b {r['b']['cl'][i]:.3f} 表 {r['c_table']['cl'][i]:.3f} | "
                  f"cd a {r['a']['cd'][i]:.4f} b {r['b']['cd'][i]:.4f} 表 {r['c_table']['cd'][i]:.4f}")


if __name__ == "__main__":
    main()
