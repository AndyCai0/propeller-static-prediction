"""凹面（压力面）量不准会给叶素动量结果带来多少误差（2026-11-20，Andy 问）。

思路：现行程序不读截面形状，只读弦长、桨叶角；截面形状通过标定的翼型参数整体代表。若改为按量得的截面定翼型，
凹面多量深（或浅）δ，弯度线移动 δ/2，零升迎角按薄翼理论变化 Δα0 = −(1/π)∫(dz/dx)(cosθ−1)dθ。
零升迎角整体平移等于把该站的升阻曲线沿迎角平移，在叶素动量里与该站桨叶角加 −Δα0 相同（升力、阻力、失速一起平移）。
所以：逐站算 Δα0(r) = k·δ/c(r)，k 由误差沿弦向的分布决定（下面算三种分布），再把它加到 76 支 APC 设计几何的桨叶角上，
用 all5_q 全样本参数在全部 UIUC 静态转速上算 ln C_T、ln C_Q 的变化，取桨内平均。
不包括：弯度变化对最大升力系数、阻力最小点的额外影响（只做平移）。
"""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[3]
V2 = REPO / "notes/workflow_lab/2026-09-24_bemt_v2"
sys.path.insert(0, str(V2)); sys.path.insert(0, str(V2 / "re_lift"))
from bemt_v2 import FULL, Batch  # noqa: E402
from relift import PolarR, patched  # noqa: E402
from apc_data import load_apc  # noqa: E402

cal5 = json.load(open(V2 / "re_lift/calib_all5_q.json"))["full_fit"]["params"]
P5 = PolarR(**{k: v for k, v in cal5.items() if k != "re_m"})


# ---- 1. 误差沿弦向的分布 → 系数 k（Δα0 = k·δ/c，弧度；δ 为下表面整体下移的最大量） ----
def k_factor(shape):
    th = np.linspace(1e-6, math.pi - 1e-6, 20001)
    x = 0.5 * (1 - np.cos(th))
    if shape == "全弦抛物线":
        d = 4 * x * (1 - x)
    elif shape == "中后段鼓包 0.3–0.9c":
        d = np.where((x > 0.3) & (x < 0.9), np.sin(math.pi * (x - 0.3) / 0.6) ** 2, 0.0)
    elif shape == "前中段鼓包 0.1–0.6c":
        d = np.where((x > 0.1) & (x < 0.6), np.sin(math.pi * (x - 0.1) / 0.5) ** 2, 0.0)
    z = 0.5 * d                       # 凹面量得更深：下表面往上凹进，弯度线往上 d/2，弯度增加
    dz = np.gradient(z, x)
    a0 = -(1 / math.pi) * np.trapezoid(dz * (np.cos(th) - 1), th)
    return -a0                         # 弯度增加 → α0 变负；返回 |Δα0|/(δ/c)


SHAPES = ["全弦抛物线", "中后段鼓包 0.3–0.9c", "前中段鼓包 0.1–0.6c"]
K = {s: k_factor(s) for s in SHAPES}

# ---- 2. 叶素动量 ----
props = load_apc()


def cases_for(dalpha_fn):
    out, idx = [], []
    for i, p in enumerate(props):
        g = p["geom"]
        db = dalpha_fn(g)
        for r in p["rows"]:
            out.append(dict(r_R=g["r_R"], c_R=g["c_R"], beta_deg=np.asarray(g["beta_deg"]) + db, R=g["R"], B=2, hub_r_R=g["hub_r_R"], rpm=r["rpm"]))
            idx.append(i)
    return out, np.array(idx)


def solve(cases):
    with patched():
        return Batch(cases).solve(P5, FULL)


def per_prop(v, idx):
    return np.array([v[idx == i].mean() for i in range(len(props))])


base_cases, idx = cases_for(lambda g: 0.0)
b0 = solve(base_cases)
lnT0, lnQ0 = np.log(b0["CT"]), np.log(b0["CQ"])

res = {"k": K, "runs": {}}
names = [p["prop"] for p in props]
pick = [n for n in names if n in ("apcsp_11x5", "apcsp_11x9")]
lines = []
for shape in SHAPES[:2]:
    for d_mm in (0.05, 0.1, 0.2, 0.3, 0.5):
        for sgn in (+1, -1):
            def fn(g, d_mm=d_mm, sgn=sgn, shape=shape):
                c_mm = np.asarray(g["c_R"]) * g["R"] * 1000.0
                return sgn * np.degrees(K[shape] * d_mm / np.maximum(c_mm, 1.0))
            o = solve(cases_for(fn)[0])
            dT = per_prop(np.log(o["CT"]) - lnT0, idx) * 100
            dQ = per_prop(np.log(o["CQ"]) - lnQ0, idx) * 100
            key = f"{shape}|{d_mm}|{sgn:+d}"
            res["runs"][key] = dict(
                T_abs_median=float(np.median(np.abs(dT))), T_abs_q3=float(np.percentile(np.abs(dT), 75)), T_abs_max=float(np.abs(dT).max()),
                Q_abs_median=float(np.median(np.abs(dQ))), Q_abs_q3=float(np.percentile(np.abs(dQ), 75)), Q_abs_max=float(np.abs(dQ).max()),
                picks={n: dict(dT=float(dT[names.index(n)]), dQ=float(dQ[names.index(n)])) for n in pick})
            lines.append((shape, d_mm, sgn, res["runs"][key]))

# 0.75R 处的等效桨叶角
eq = {}
for n in pick:
    g = props[names.index(n)]["geom"]
    c75 = float(np.interp(0.75, g["r_R"], np.asarray(g["c_R"]) * g["R"] * 1000))
    eq[n] = dict(c75_mm=c75, **{f"dalpha0_deg_per_0.1mm_{s}": math.degrees(K[s] * 0.1 / c75) for s in SHAPES})
res["equiv_075R"] = eq
json.dump(res, open(Path(__file__).with_name("result.json"), "w"), ensure_ascii=False, indent=1)

print("k:", {s: round(v, 3) for s, v in K.items()})
print("0.75R:", json.dumps(eq, ensure_ascii=False, indent=0))
print("形状 | δ mm | 符号 | 76 支 |ΔC_T| 中位/上四分位/最大 | |ΔC_Q| 中位/上四分位/最大 | 11x5 ΔT/ΔQ | 11x9 ΔT/ΔQ")
for shape, d, s, r in lines:
    pk = r["picks"]
    print(f"{shape} | {d} | {s:+d} | {r['T_abs_median']:.2f}/{r['T_abs_q3']:.2f}/{r['T_abs_max']:.2f} | {r['Q_abs_median']:.2f}/{r['Q_abs_q3']:.2f}/{r['Q_abs_max']:.2f} | "
          + " | ".join(f"{pk[n]['dT']:+.2f}/{pk[n]['dQ']:+.2f}" for n in pick))
