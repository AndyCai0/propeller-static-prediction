"""按厚度比网格生成升阻力表：E63、Clark Y、NACA 4412（= PE0 的 APC12）三种中弧线，厚度按 sections.scale_thickness 缩放。

与上一轮 ../polars_diam_bias/polars.py 相同的设置：NeuralFoil 0.3.2，xxxlarge 模型，16 个雷诺数（1 万到 50 万），
迎角 −15° 到 +25° 每 0.25°，马赫数 0，n_crit 9 或 5；每个翼型、每个厚度一次调用，迎角与雷诺数数组的排法与上一轮相同。
数值按上一轮 CSV 的位数取整后保存（cl、cm 5 位小数，cd 6 位，可信度 3 位），所以在原厚度（k = 1）处与上一轮表逐值相同。

厚度网格（目标厚度比，最大厚度 / 弦长，竖直方向量）：
  0.04 0.05 0.06 0.08 0.10 … 0.24（每 0.02） 0.27 0.30 0.35 0.40，再加各翼型的原厚度
  （E63 0.04272、Clark Y 0.11707、NACA 4412 0.12000；与网格点相差不到 0.001 的网格点由原厚度代替，只有 NACA 4412 的 0.12 被代替）。
  理由：76 支桨求解器 40 个站位的 PE0 厚度比为 0.0425 到 0.396，中位 0.126，95 分位 0.284，12% 的站位超过 0.24（Sport 根部）；
  0.24 以上站位少、载荷小，所以网格放宽。慢飞系列全在 0.0425 到 0.09，所以 0.04 到 0.06 加密。
  缩放系数 k 先取 目标 / 原厚度，再按实际缩放后的最大厚度修正两次，使实际厚度等于目标（E63 坐标点稀，直接缩放会差 0.2%）。
输出：polar3_ncrit<n>.npz（各翼型 cl、cd、cm、可信度，形状 [厚度, 雷诺数, 迎角]，以及厚度网格、k、实际厚度），
      polar3_summary_ncrit<n>.csv（每个翼型、厚度、雷诺数的零升迎角、升力线斜率、失速点、最小阻力、可信度）。
用法：python polars_t.py 9   或   python polars_t.py 5
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import neuralfoil as nf

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "polars_diam_bias"
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(PREV))
import sections as S  # noqa: E402
from polars import RE_GRID, ALPHA_DEG, MODEL_SIZE, lin_fit  # noqa: E402  上一轮的网格与拟合区间
from polar_bemt import stall_angle  # noqa: E402  上一轮的失速点规则

FAMILIES = ("e63", "clarky", "naca4412")
T_BASE = (0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24, 0.27, 0.30, 0.35, 0.40)


def native_t(fam):
    return S.max_thickness(S.read_dat(fam))["t"]


def t_grid(fam):
    t0 = native_t(fam)
    g = sorted([t for t in T_BASE if abs(t - t0) >= 1e-3] + [t0])
    return np.array(g), t0


def scaled_coords(fam, t_target):
    base = S.read_dat(fam)
    t0 = native_t(fam)
    if t_target == t0:
        return base.copy(), 1.0, t0
    k = t_target / t0
    for _ in range(3):
        xy = S.scale_thickness(base, k)
        ta = S.max_thickness(xy)["t"]
        k = k * t_target / ta
    xy = S.scale_thickness(base, k)
    return xy, k, S.max_thickness(xy)["t"]


def rnd(a, nd):
    return np.array([float(f"{v:.{nd}f}") for v in np.ravel(a)]).reshape(np.shape(a))


def run_one(xy, n_crit):
    A, R = np.meshgrid(ALPHA_DEG, np.array(RE_GRID))
    out = nf.get_aero_from_coordinates(xy, alpha=A.ravel(), Re=R.ravel(), n_crit=n_crit, model_size=MODEL_SIZE)
    sh = A.shape
    return (np.asarray(out["CL"]).reshape(sh), np.asarray(out["CD"]).reshape(sh), np.asarray(out["CM"]).reshape(sh),
            np.asarray(out["analysis_confidence"]).reshape(sh))


def main(n_crit=9.0):
    t0 = time.time()
    store = dict(re=np.array(RE_GRID, float), alpha=ALPHA_DEG.copy(), n_crit=n_crit)
    summ = []
    for fam in FAMILIES:
        grid, tn = t_grid(fam)
        NT, NR, NA = len(grid), len(RE_GRID), len(ALPHA_DEG)
        CL = np.zeros((NT, NR, NA)); CD = np.zeros_like(CL); CM = np.zeros_like(CL); CF = np.zeros_like(CL)
        ks, tas, cambers = [], [], []
        for it, t in enumerate(grid):
            xy, k, ta = scaled_coords(fam, float(t))
            ks.append(k); tas.append(ta); cambers.append(S.max_thickness(xy)["camber"])
            cl, cd, cm, cf = run_one(xy, n_crit)
            CL[it], CD[it], CM[it], CF[it] = rnd(cl, 5), rnd(cd, 6), rnd(cm, 5), rnd(cf, 3)
            for i, re in enumerate(RE_GRID):
                slope, a0 = lin_fit(ALPHA_DEG, CL[it, i])
                as_ = stall_angle(ALPHA_DEG, CL[it, i])
                m = (ALPHA_DEG >= 0) & (ALPHA_DEG <= 20)
                js = np.flatnonzero(m)[np.argmax(CL[it, i][m])]
                band = (ALPHA_DEG >= -5) & (ALPHA_DEG <= 15)
                summ.append(dict(n_crit=n_crit, airfoil=fam, t_target=round(float(t), 5), k=round(k, 5), t_achieved=round(ta, 5),
                                 camber=round(cambers[-1], 5), Re=int(re), lift_slope_per_rad=round(float(slope), 4),
                                 alpha0_deg=round(float(np.degrees(a0)), 3), alpha_stall_rule_deg=as_,
                                 cl_at_stall=round(float(np.interp(as_, ALPHA_DEG, CL[it, i])), 4),
                                 alpha_clmax_0_20_deg=float(ALPHA_DEG[js]), clmax_0_20=round(float(CL[it, i, js]), 4),
                                 cl_at_4deg=round(float(np.interp(4.0, ALPHA_DEG, CL[it, i])), 4),
                                 cdmin=round(float(CD[it, i].min()), 5),
                                 conf_min_m5_15=round(float(CF[it, i][band].min()), 3), conf_mean_0_10=round(float(CF[it, i][(ALPHA_DEG >= 0) & (ALPHA_DEG <= 10)].mean()), 3)))
            print(f"[{time.time() - t0:5.0f}s] n_crit {n_crit:g} {fam} t {t:.4f} k {k:.4f} achieved {ta:.5f}", flush=True)
        store[f"{fam}_t"] = grid; store[f"{fam}_k"] = np.array(ks); store[f"{fam}_t_achieved"] = np.array(tas)
        store[f"{fam}_t_native"] = tn; store[f"{fam}_camber"] = np.array(cambers)
        store[f"{fam}_cl"] = CL; store[f"{fam}_cd"] = CD; store[f"{fam}_cm"] = CM; store[f"{fam}_conf"] = CF
    tag = f"ncrit{n_crit:g}"
    np.savez_compressed(HERE / f"polar3_{tag}.npz", **store)
    with open(HERE / f"polar3_summary_{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)
    # 自检：原厚度处与上一轮表逐值相同（字符串比较）
    prev = PREV / ("polar_table.csv" if n_crit == 9.0 else f"polar_table_ncrit{n_crit:g}.csv")
    rows = list(csv.DictReader(open(prev)))
    ri = {int(r): i for i, r in enumerate(RE_GRID)}; ai = {float(a): j for j, a in enumerate(ALPHA_DEG)}
    chk = {}
    for fam in ("e63", "clarky"):
        it = int(np.flatnonzero(store[f"{fam}_t"] == store[f"{fam}_t_native"])[0])
        n = bad = 0
        for r in rows:
            if r["airfoil"] != fam:
                continue
            i, j = ri[int(r["Re"])], ai[float(r["alpha_deg"])]
            n += 1
            mine = (f"{store[f'{fam}_cl'][it, i, j]:.5f}", f"{store[f'{fam}_cd'][it, i, j]:.6f}", f"{store[f'{fam}_cm'][it, i, j]:.5f}",
                    f"{store[f'{fam}_conf'][it, i, j]:.3f}")
            if mine != (r["cl"], r["cd"], r["cm"], r["confidence"]):
                bad += 1
        chk[fam] = dict(rows_compared=n, rows_different=bad, prev_file=prev.name)
    print("自检 k = 1 与上一轮表：", chk, flush=True)
    (HERE / f"selfcheck_polars_{tag}.json").write_text(json.dumps(chk, indent=1))


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 9.0)
