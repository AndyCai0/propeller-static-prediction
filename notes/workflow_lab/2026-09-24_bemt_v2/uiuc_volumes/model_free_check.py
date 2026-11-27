"""不用叶素动量模型的检查：薄电动 34 支在同一 Re75 下的实测 CT、CQ，按经验关系 ln X = a + b·ln(P/D) + c·ln(c75/R) + δ·[第 4 卷] 拟合，
看卷号项 δ 在 CT 与 CQ 上各是多少。P/D 用标称，c75/R 用 APC PE0 几何（与模型输入相同）。
Re75 = ρ·(0.75·Ω·R)·c75/μ，ρ、μ 与 bemt_v2.py 相同；每支桨按 ln Re75 线性插值到 Re75 = 45k、60k、75k（超出该桨实测范围不算）。
另给第 1 卷 S2 换算（volume_bias.py 同一公式）后的 δ。自助法：两卷各自按桨重抽 5000 次，种子 2026。
输出 model_free_check.json、model_free_check.log（外壳 tee）。"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P = HERE.parent
sys.path.insert(0, str(P))
from apc_data import load_apc  # noqa: E402

RHO, MU = 1.225, 1.81e-5
props = [p for p in load_apc() if p["series"] == "Thin Electric"]
VOL = json.loads((P / "tip_loss/volume_check.json").read_text())["volume_by_prop"]
SR = json.loads((HERE / "volume_bias.json").read_text())["Sr_in2"]
out = {}
for scen in ("S0", "S2"):
    for Re_t in (45e3, 60e3, 75e3):
        rows = []
        for p in props:
            R = p["geom"]["R"]; c75 = float(np.interp(0.75, p["geom"]["r_R"], p["geom"]["c_R"]))
            rpm = np.array([r["rpm"] for r in p["rows"]]); o = np.argsort(rpm); rpm = rpm[o]
            ct = np.array([r["CT"] for r in p["rows"]])[o]; cq = np.array([r["CQ"] for r in p["rows"]])[o]
            if scen == "S2" and VOL[p["prop"]] == "volume-1":
                ct = ct / (1 - SR / (math.pi * p["D_in"] ** 2))
            Re = RHO * 0.75 * 2 * math.pi * rpm / 60 * R * c75 * R / MU
            if not (Re.min() <= Re_t <= Re.max()):
                continue
            lr = np.log(Re)
            rows.append(dict(prop=p["prop"], v4=float(VOL[p["prop"]] == "volume-4"), PD=p["P_in"] / p["D_in"], cR=c75, D=p["D_in"],
                             CT=float(np.exp(np.interp(math.log(Re_t), lr, np.log(ct)))), CQ=float(np.exp(np.interp(math.log(Re_t), lr, np.log(cq))))))
        v4 = np.array([r["v4"] for r in rows]); X = np.column_stack([np.ones(len(rows)), np.log([r["PD"] for r in rows]), np.log([r["cR"] for r in rows]), v4])
        res = {}
        for k in ("CT", "CQ"):
            y = np.log([r[k] for r in rows])
            coef = np.linalg.lstsq(X, y, rcond=None)[0]
            r_ = np.random.default_rng(2026); i1, i4 = np.where(v4 == 0)[0], np.where(v4 == 1)[0]; bs = []
            for _ in range(5000):
                idx = np.concatenate([i1[r_.integers(0, len(i1), len(i1))], i4[r_.integers(0, len(i4), len(i4))]])
                bs.append(np.linalg.lstsq(X[idx], y[idx], rcond=None)[0])
            bs = np.array(bs)
            resid = y - X @ coef
            res[k] = dict(delta=float(np.exp(coef[3]) - 1), delta_ci=[float(np.exp(np.quantile(bs[:, 3], 0.025)) - 1), float(np.exp(np.quantile(bs[:, 3], 0.975)) - 1)],
                          b_PD=float(coef[1]), c_cR=float(coef[2]), resid_sd=float(resid.std()),
                          resid_by_vol={"volume-1": [round(float(x), 4) for x in resid[v4 == 0]], "volume-4": [round(float(x), 4) for x in resid[v4 == 1]]})
        out[f"{scen} Re75={Re_t/1e3:.0f}k"] = dict(n=len(rows), n_v1=int((v4 == 0).sum()), n_v4=int((v4 == 1).sum()), **res)
        print(f"{scen} Re75 {Re_t/1e3:.0f}k：{len(rows)} 支（第 1 卷 {int((v4==0).sum())}、第 4 卷 {int((v4==1).sum())}）"
              f" | 卷号项：CT {100*res['CT']['delta']:+.1f}% [{100*res['CT']['delta_ci'][0]:+.1f}, {100*res['CT']['delta_ci'][1]:+.1f}]"
              f"，CQ {100*res['CQ']['delta']:+.1f}% [{100*res['CQ']['delta_ci'][0]:+.1f}, {100*res['CQ']['delta_ci'][1]:+.1f}]"
              f" | ln(P/D) 系数 CT {res['CT']['b_PD']:.2f}、CQ {res['CQ']['b_PD']:.2f}；ln(c/R) 系数 CT {res['CT']['c_cR']:.2f}、CQ {res['CQ']['c_cR']:.2f}"
              f" | 残差标准差 CT {100*res['CT']['resid_sd']:.1f}%、CQ {100*res['CQ']['resid_sd']:.1f}%")
(HERE / "model_free_check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
