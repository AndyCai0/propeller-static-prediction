"""用 NeuralFoil 生成 E63 与 Clark Y 的升阻力表（不是实测，也不是 XFOIL 本身，见 REPORT.txt §3）。

翼型坐标：airfoils/e63.dat、airfoils/clarky.dat，从 UIUC 翼型坐标库下载（m-selig.ae.illinois.edu/ads/coord/）。
  E63 是 Selig 格式（后缘→上表面→前缘→下表面→后缘）；clarky.dat 是 Lednicer 格式（上、下表面各从前缘到后缘），
  这里转成 Selig 格式。两个文件的弦线都是前缘 (0,0) 到后缘 (1,~0)，迎角按弦线量，
  与 APC PE0 文件里 TWIST 的定义（前缘、后缘分模线的连线）一致。

输出：
  polar_table.csv   全部翼型 × 雷诺数 × 迎角的 cl、cd、cm、NeuralFoil 自报的可信度（analysis_confidence）
  polar_summary.csv 每个翼型、每个雷诺数的零升迎角、升力线斜率、最大升力点（Viterna 外推的起点）、最小阻力
用法：python polars.py [n_crit]   （默认 n_crit = 9，即 XFOIL 常用的低湍流风洞值）
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import neuralfoil as nf

HERE = Path(__file__).resolve().parent
AIRFOILS = ("e63", "clarky")
RE_REQUESTED = (20e3, 30e3, 50e3, 80e3, 120e3, 200e3, 300e3)          # 简报要求的 7 个雷诺数
RE_GRID = tuple(sorted(set(RE_REQUESTED) | {10e3, 15e3, 40e3, 65e3, 100e3, 150e3, 250e3, 400e3, 500e3}))
ALPHA_DEG = np.round(np.arange(-15.0, 25.0 + 1e-9, 0.25), 3)
MODEL_SIZE = "xxxlarge"
LIN_FIT = (-2.0, 4.0)       # 升力线拟合区间（度）
STALL_SEARCH = (0.0, 20.0)  # 在这个迎角区间里找最大升力点


def read_dat(name):
    lines = (HERE / "airfoils" / f"{name}.dat").read_text().splitlines()
    pts = []
    for ln in lines[1:]:
        f = ln.split()
        if len(f) != 2:
            pts.append(None)
            continue
        try:
            pts.append((float(f[0]), float(f[1])))
        except ValueError:
            pts.append(None)
    if name == "clarky":
        # Lednicer：第一行是点数（61 61），然后空行分隔上、下表面，各从前缘到后缘
        groups, cur = [], []
        for p in pts:
            if p is None:
                if cur:
                    groups.append(cur); cur = []
            else:
                cur.append(p)
        if cur:
            groups.append(cur)
        groups = [g for g in groups if len(g) > 5]
        up, lo = np.array(groups[0]), np.array(groups[1])
        xy = np.vstack([up[::-1], lo[1:]])
    else:
        xy = np.array([p for p in pts if p is not None])
    return xy


def lin_fit(alpha_deg, cl):
    m = (alpha_deg >= LIN_FIT[0]) & (alpha_deg <= LIN_FIT[1])
    a, b = np.polyfit(np.radians(alpha_deg[m]), cl[m], 1)   # cl = a·α + b
    return a, -b / a                                        # 斜率（每弧度）、零升迎角（弧度）


def main(n_crit=9.0):
    rows, summ = [], []
    A, R = np.meshgrid(ALPHA_DEG, np.array(RE_GRID))
    for name in AIRFOILS:
        xy = read_dat(name)
        t = np.ptp(xy[:, 1])
        out = nf.get_aero_from_coordinates(xy, alpha=A.ravel(), Re=R.ravel(), n_crit=n_crit, model_size=MODEL_SIZE)
        cl = np.asarray(out["CL"]).reshape(A.shape); cd = np.asarray(out["CD"]).reshape(A.shape)
        cm = np.asarray(out["CM"]).reshape(A.shape); conf = np.asarray(out["analysis_confidence"]).reshape(A.shape)
        for i, re in enumerate(RE_GRID):
            for j, a in enumerate(ALPHA_DEG):
                rows.append(dict(airfoil=name, n_crit=n_crit, Re=int(re), alpha_deg=float(a), cl=f"{cl[i, j]:.5f}",
                                 cd=f"{cd[i, j]:.6f}", cm=f"{cm[i, j]:.5f}", confidence=f"{conf[i, j]:.3f}",
                                 requested_Re=int(re in RE_REQUESTED)))
            slope, a0 = lin_fit(ALPHA_DEG, cl[i])
            m = (ALPHA_DEG >= STALL_SEARCH[0]) & (ALPHA_DEG <= STALL_SEARCH[1])
            js = np.flatnonzero(m)[np.argmax(cl[i][m])]
            jmin = int(np.argmin(cd[i]))
            summ.append(dict(airfoil=name, n_crit=n_crit, Re=int(re), max_thickness_of_coords=round(float(t), 4),
                             lift_slope_per_rad=round(float(slope), 4), alpha0_deg=round(float(np.degrees(a0)), 3),
                             alpha_clmax_deg=float(ALPHA_DEG[js]), clmax=round(float(cl[i, js]), 4),
                             cd_at_clmax=round(float(cd[i, js]), 5), cdmin=round(float(cd[i, jmin]), 5),
                             alpha_cdmin_deg=float(ALPHA_DEG[jmin]),
                             conf_min_m5_to_15=round(float(conf[i][(ALPHA_DEG >= -5) & (ALPHA_DEG <= 15)].min()), 3)))
    tag = "" if n_crit == 9.0 else f"_ncrit{n_crit:g}"
    for fn, data in ((f"polar_table{tag}.csv", rows), (f"polar_summary{tag}.csv", summ)):
        with open(HERE / fn, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    for s in summ:
        if s["Re"] in [int(r) for r in RE_REQUESTED]:
            print(s)


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 9.0)
