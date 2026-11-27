"""桨叶角整体偏差对叶素动量法静态结果的影响（2026-10-25，Andy 问均值 1.5° 的偏差对应多少结果偏差）。
几何：APC 官方 PE0 设计几何（apc_data.load_apc，76 支有 PE0 几何又有 UIUC 静态实测的 APC 桨；2026-11-27 更正，原注释误写成 UIUC 实测几何）；翼型参数：第二版标定后全样本参数 calib_v2_4p.json；
转速：每支桨取实测转速中最接近 5000 rpm 的一个。桨叶角逐站加同一偏移 Δβ（−3° 到 +3°，每 0.25°），记 CT、CP 相对 Δβ=0 的变化。
输出 sens_beta_sweep.json。"""
import json, math, sys
import numpy as np
B2 = "notes/workflow_lab/2026-09-24_bemt_v2"
sys.path.insert(0, B2)
from apc_data import load_apc
from bemt_v2 import FULL, Polar2, solve_one
cal = json.load(open(B2 + "/calib_v2_4p.json")); p = Polar2().with_(**cal["full_fit"]["params"])
dbs = [round(x, 2) for x in np.arange(-3, 3.001, 0.25)]
out = {"dbeta_deg": dbs, "params": cal["full_fit"]["params"], "rpm_target": 5000, "props": []}
for q in load_apc():
    g = q["geom"]; m = min(q["rows"], key=lambda r: abs(r["rpm"] - 5000)); rpm = m["rpm"]
    res = []
    for d in dbs:
        o = solve_one(g["r_R"], g["c_R"], np.asarray(g["beta_deg"]) + d, g["R"], g["B"], rpm, g["hub_r_R"], p, FULL)
        res.append((o["CT"], o["CP"]))
    i0 = dbs.index(0.0); ct0, cp0 = res[i0]
    out["props"].append(dict(prop=q["prop"], series=q["series"], D_in=q["D_in"], P_in=q["P_in"], PD=q["P_in"] / q["D_in"], rpm=rpm,
        CT_meas=m["CT"], CP_meas=m["CQ"] * 2 * math.pi, CT0=ct0, CP0=cp0,
        dCT_pct=[100 * (c / ct0 - 1) for c, _ in res], dCP_pct=[100 * (c / cp0 - 1) for _, c in res]))
json.dump(out, open(__file__.replace(".py", ".json"), "w"), ensure_ascii=False, indent=1)
# 汇总表
P = out["props"]
print(f"{len(P)} 支桨；Δβ 对应的 CT、CP 变化（%）：中位 [10%–90% 分位]")
print("Δβ      ΔCT 中位 [范围]          ΔCP 中位 [范围]")
for d in (-2, -1.5, -1, -0.5, 0.5, 1, 1.5, 2):
    i = dbs.index(float(d)); a = np.array([x["dCT_pct"][i] for x in P]); b = np.array([x["dCP_pct"][i] for x in P])
    print(f"{d:+.1f}°  {np.median(a):+6.1f} [{np.percentile(a,10):+6.1f}, {np.percentile(a,90):+6.1f}]   {np.median(b):+6.1f} [{np.percentile(b,10):+6.1f}, {np.percentile(b,90):+6.1f}]")
for name in ("apcsp_11x5", "apcsp_11x9"):
    x = next(q for q in P if q["prop"] == name); i = dbs.index(1.5); j = dbs.index(-1.5)
    print(f"{name} rpm {x['rpm']:.0f} P/D {x['PD']:.2f}: +1.5° CT {x['dCT_pct'][i]:+.1f}% CP {x['dCP_pct'][i]:+.1f}%; −1.5° CT {x['dCT_pct'][j]:+.1f}% CP {x['dCP_pct'][j]:+.1f}%")
# CT 敏感性与 P/D 的关系
i = dbs.index(-1.5)
for lo, hi in ((0, 0.5), (0.5, 0.65), (0.65, 0.8), (0.8, 2)):
    sel = [q for q in P if lo <= q["PD"] < hi]
    if sel: print(f"P/D {lo}–{hi}: {len(sel)} 支，−1.5° 时 ΔCT 中位 {np.median([q['dCT_pct'][i] for q in sel]):+.1f}%，ΔCP 中位 {np.median([q['dCP_pct'][i] for q in sel]):+.1f}%")
