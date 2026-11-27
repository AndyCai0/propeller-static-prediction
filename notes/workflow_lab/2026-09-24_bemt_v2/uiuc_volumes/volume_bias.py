"""按 UIUC 卷号看叶素动量第二版（v2_4p）与 all5_q 的留出集偏差，并对实测做有出处的修正后重算。预测值一律不变。

预测：../tip_loss/calib_v2_P_rows.csv（与 calib_v2_4p 逐位相同，见 tip_loss/REPORT.txt 一、5 (2)）、../tip_loss/calib_q_P_rows.csv（与 re_lift/calib_all5_q 相同）。
本程序先用逐行文件重算每桨偏差，与 ../calib_v2_4p_props.csv、../re_lift/calib_all5_q_props.csv 核对。
误差 e = 预测/实测 − 1；每桨偏差 = 桨内各转速 e 的平均；误差 = |e| 的平均（与 calibrate.Data.prop_errors 相同）。

实测修正的几种情形（只动第 1 卷数据文件里的静态 CT；CQ 不动，理由见 REPORT 第二部分）：
  S0 原样。
  S1 撤掉第 1 卷第 3 版（2015）的支架阻力修正，回到 Brandt 论文原表的推力：CT × (1 − S0/(4A))，S0 = 5.96 in²
     （由 thesis_vs_online.py 反推，77/79 支一致；Selig & Ananda 2015 修正式在 V = 0 时的形式）。只是敏感性，方向与"修正"相反。
  S2 把第 1 卷换算到第 2 卷新支架的水平：CT / (1 − Sr/(4A))，Sr 取 same_prop_volumes.py 两对同名桨（GWS 9x5、APC Sport 9x6）的平均，
     范围用三对里的最小、最大（12.6、15.6 in²）再各算一次。随直径的换算沿用 Selig & Ananda 式（支架阻力 ∝ 桨盘载荷 × 固定面积，占推力之比 ∝ 1/D²）。
  A 取第 1 卷各桨的真实直径，薄电动等于标称（Brandt 2005 表 A.1）；没有几何表的按标称。
输出 volume_bias.json、volume_bias_rows.csv、volume_bias.log（外壳 tee）、bias_by_volume.png。"""
from __future__ import annotations

import csv
import html
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P = HERE.parent
REPO = HERE.parents[3]
UIUC = REPO / "notes/datasets/UIUC_propDB/UIUC-propDB"
sys.path.insert(0, str(P))
from apc_data import load_apc  # noqa: E402

RHO, MU = 1.225, 1.81e-5  # 与 bemt_v2.py 相同，只用于换算雷诺数与分档
IN2M = 0.0254

props = load_apc()
names = [p["prop"] for p in props]
N = len(names)
D = np.array([p["D_in"] for p in props]); PD = np.array([p["P_in"] / p["D_in"] for p in props])
SER = np.array([p["series"] for p in props]); TE = SER == "Thin Electric"
VOL = json.loads((P / "tip_loss/volume_check.json").read_text())["volume_by_prop"]
V = np.array([VOL[n] for n in names])
V1, V4 = V == "volume-1", V == "volume-4"
c75R = np.array([float(np.interp(0.75, p["geom"]["r_R"], p["geom"]["c_R"])) for p in props])
Rm = np.array([p["geom"]["R"] for p in props])

sp_json = json.loads((HERE / "same_prop_volumes.json").read_text())
tvo = json.loads((HERE / "thesis_vs_online.json").read_text())
S0_IN2 = float(np.median([r["SCD_in2_implied"] for r in tvo["props"] if r.get("SCD_in2_implied") and r["SCD_in2_implied"] > 1]))
pair_res = [sp_json[k]["SCD_residual_in2_if_v2_clean"] for k in ("gwsdd_9x5", "apcsp_9x6", "apc 9x4 Free Flight")]
SR_IN2 = float(np.mean(pair_res[:2])); SR_LO, SR_HI = float(min(pair_res)), float(max(pair_res))

# ---- 逐行：文件所在卷号 ----
file_vol = {}
for p in props:
    for r in p["rows"]:
        if r["file"] not in file_vol:
            hits = sorted(UIUC.glob(f"volume-*/data/{r['file']}"))
            assert len(hits) == 1, r["file"]
            file_vol[r["file"]] = hits[0].parent.parent.name


def load_rows(path):
    rr = list(csv.DictReader(open(path)))
    out, k = [], 0
    for i, p in enumerate(props):
        for r in p["rows"]:
            x = rr[k]; k += 1
            assert x["prop"] == p["prop"] and abs(float(x["rpm"]) - r["rpm"]) < 0.06 and abs(float(x["CT_meas"]) / r["CT"] - 1) < 1e-5  # 逐行文件的转速只留 1 位小数
            out.append(dict(i=i, prop=p["prop"], rpm=r["rpm"], file=r["file"], fvol=file_vol[r["file"]],
                            CT_meas=r["CT"], CQ_meas=r["CQ"], CT_pred=float(x["CT_pred_heldout"]), CQ_pred=float(x["CQ_pred_heldout"])))
    assert k == len(rr)
    return out


MODELS = {"v2_4p": load_rows(P / "tip_loss/calib_v2_P_rows.csv"), "all5_q": load_rows(P / "tip_loss/calib_q_P_rows.csv")}
REF = {"v2_4p": P / "calib_v2_4p_props.csv", "all5_q": P / "re_lift/calib_all5_q_props.csv"}
PID = np.array([r["i"] for r in MODELS["v2_4p"]])
CNT = np.bincount(PID, minlength=N)
RPM = np.array([r["rpm"] for r in MODELS["v2_4p"]])
FV1 = np.array([r["fvol"] == "volume-1" for r in MODELS["v2_4p"]])
DROW = D[PID]
AROW_IN2 = math.pi * DROW ** 2 / 4


def per_prop(x):
    return np.bincount(PID, weights=x, minlength=N) / CNT


def prop_stats(rows, ct_meas):
    ctp = np.array([r["CT_pred"] for r in rows]); cqp = np.array([r["CQ_pred"] for r in rows]); cqm = np.array([r["CQ_meas"] for r in rows])
    et = ctp / ct_meas - 1; eq = cqp / cqm - 1
    return dict(bt=per_prop(et), mt=per_prop(abs(et)), bq=per_prop(eq), mq=per_prop(abs(eq)), et=et, eq=eq)


# 核对
check = {}
for m, rows in MODELS.items():
    s = prop_stats(rows, np.array([r["CT_meas"] for r in rows]))
    ref = {r["prop"]: r for r in csv.DictReader(open(REF[m]))}
    d = max(max(abs(s[k][i] - float(ref[n][c])) for i, n in enumerate(names))
            for k, c in (("bt", "CT_bias_heldout"), ("mt", "CT_MAPE_heldout"), ("bq", "CQ_bias_heldout"), ("mq", "CQ_MAPE_heldout")))
    check[m] = float(d)
print(f"核对：由逐行文件重算的每桨偏差、误差与已有 _props.csv 的最大差 v2_4p {check['v2_4p']:.1e}，all5_q {check['all5_q']:.1e}（文件保留 5 位小数）")
assert max(check.values()) < 1e-5

rng = np.random.default_rng(2026)
BOOT = rng.integers(0, N, size=(5000, N))  # 与 tip_loss/analyze_tip.py 同一抽样


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def boot_ci(x, y, idx=None):
    if idx is None:
        idx = BOOT
    rb = np.array([np.corrcoef(x[i], y[i])[0, 1] for i in idx])
    return [float(np.nanquantile(rb, 0.025)), float(np.nanquantile(rb, 0.975))]


def sub_boot(mask):
    r_ = np.random.default_rng(2026)
    w = np.where(mask)[0]
    return w[r_.integers(0, len(w), size=(5000, len(w)))]


def summary(s):
    bt = s["bt"]
    o = dict(CT_med=float(np.median(s["mt"])), CQ_med=float(np.median(s["mq"])), CT_bias_mean=float(bt.mean()), CT_bias_med=float(np.median(bt)),
             CQ_bias_mean=float(s["bq"].mean()),
             rD=corr(bt, D), rD_ci=boot_ci(bt, D),
             tiers={k: float(bt[f].mean()) for k, f in (("<=10", D <= 10), ("11-12", (D > 10) & (D < 13)), (">=13", D >= 13))},
             TE_rD=corr(bt[TE], D[TE]), TE_rD_ci=boot_ci(bt, D, sub_boot(TE)),
             TE_tiers={k: float(bt[TE & f].mean()) for k, f in (("8-10", D <= 10), ("11-12", (D > 10) & (D < 13)), ("13-21", D >= 13))},
             TE_mean=float(bt[TE].mean()),
             TE_v1_mean=float(bt[TE & V1].mean()), TE_v1_rD=corr(bt[TE & V1], D[TE & V1]), TE_v1_rD_ci=boot_ci(bt, D, sub_boot(TE & V1)),
             TE_v4_mean=float(bt[TE & V4].mean()), TE_v4_rD=corr(bt[TE & V4], D[TE & V4]), TE_v4_rD_ci=boot_ci(bt, D, sub_boot(TE & V4)),
             TE_v1_CQ=float(s["bq"][TE & V1].mean()), TE_v4_CQ=float(s["bq"][TE & V4].mean()),
             v1_all_rD=corr(bt[V1 | (V == "volume-1+volume-2")], D[V1 | (V == "volume-1+volume-2")]),
             n_CT10=int((s["mt"] <= 0.10).sum()), n_CQ10=int((s["mq"] <= 0.10).sum()))
    # 薄电动：卷号固定效应 + 共同直径斜率；以及分卷斜率
    X = np.column_stack([np.ones(TE.sum()), V4[TE].astype(float), D[TE]])
    coef = np.linalg.lstsq(X, bt[TE], rcond=None)[0]
    o["TE_fe"] = dict(alpha=float(coef[0]), delta_vol4=float(coef[1]), beta_per_in=float(coef[2]))
    return o


def fe_boot(bt):
    """薄电动：卷内按桨重抽（两卷各自重抽，保持 17 + 17），5000 次，种子 2026。"""
    r_ = np.random.default_rng(2026)
    i1, i4 = np.where(TE & V1)[0], np.where(TE & V4)[0]
    out = []
    for _ in range(5000):
        idx = np.concatenate([i1[r_.integers(0, len(i1), len(i1))], i4[r_.integers(0, len(i4), len(i4))]])
        X = np.column_stack([np.ones(len(idx)), V4[idx].astype(float), D[idx]])
        out.append(np.linalg.lstsq(X, bt[idx], rcond=None)[0])
    out = np.array(out)
    return {k: [float(np.quantile(out[:, j], 0.025)), float(np.quantile(out[:, j], 0.975))] for j, k in enumerate(("alpha", "delta_vol4", "beta_per_in"))}


def decompose(o):
    """薄电动 13–21 英寸档与 8–10 英寸档的偏差差，拆成"卷号"与"直径"两部分（按固定效应模型）。"""
    big, small = TE & (D >= 13), TE & (D <= 10)
    fe = o["TE_fe"]
    dv = V4[big].mean() - V4[small].mean(); dd = D[big].mean() - D[small].mean()
    return dict(observed=o["TE_tiers"]["13-21"] - o["TE_tiers"]["8-10"], vol_part=fe["delta_vol4"] * dv, D_part=fe["beta_per_in"] * dd,
                share_vol4_big=float(V4[big].mean()), share_vol4_small=float(V4[small].mean()), meanD_big=float(D[big].mean()), meanD_small=float(D[small].mean()))


SCEN = {
    "S0 原样": np.ones(len(PID)),
    f"S1 撤掉第 1 卷 2015 年支架阻力修正（S·CD {S0_IN2:.2f} in²）": np.where(FV1, 1 - S0_IN2 / (4 * AROW_IN2), 1.0),
    f"S2 第 1 卷换算到新支架水平（剩余 S·CD {SR_IN2:.1f} in²）": np.where(FV1, 1 / (1 - SR_IN2 / (4 * AROW_IN2)), 1.0),
    f"S2 低（{SR_LO:.1f} in²）": np.where(FV1, 1 / (1 - SR_LO / (4 * AROW_IN2)), 1.0),
    f"S2 高（{SR_HI:.1f} in²）": np.where(FV1, 1 / (1 - SR_HI / (4 * AROW_IN2)), 1.0),
}
results = {}
for m, rows in MODELS.items():
    ctm = np.array([r["CT_meas"] for r in rows])
    results[m] = {}
    for sname, fac in SCEN.items():
        s = prop_stats(rows, ctm * fac)
        o = summary(s)
        o["TE_fe_ci"] = fe_boot(s["bt"])
        o["decomp"] = decompose(o)
        o["per_prop_bt"] = {n: float(s["bt"][i]) for i, n in enumerate(names)}
        results[m][sname] = o

print(f"\nS0 = {S0_IN2:.2f} in²（第 3 版修正反推）；Sr = {SR_IN2:.1f} in²（两对同名桨平均），范围 {SR_LO:.1f}–{SR_HI:.1f}")
print("第 1 卷静态 CT 在 S2 下的放大倍数：" + "，".join(f"{d:.0f} in {1/(1 - SR_IN2/(math.pi*d*d)):.3f}" for d in (8, 9, 10, 11, 14, 17, 19)))
print("\n表 A 各情形（预测不变，只改实测；偏差为每桨偏差的平均，括号为自助法 95% 区间）")
hdr = ("| 模型 | 情形 | CT 误差中位 | CQ 误差中位 | 76 支 r(D) | 76 支三档 ≤10/11-12/≥13 | 薄电动 r(D) | 薄电动三档 8-10/11-12/13-21 "
       "| 第 1 卷薄电动 均值、r(D) | 第 4 卷薄电动 均值、r(D) | 卷号差 δ、每英寸 β（固定效应） |")
print(hdr)
for m in MODELS:
    for sname, o in results[m].items():
        t, tt, fe, ci = o["tiers"], o["TE_tiers"], o["TE_fe"], o["TE_fe_ci"]
        print(f"| {m} | {sname} | {100*o['CT_med']:.1f}% | {100*o['CQ_med']:.1f}% | {o['rD']:+.2f} [{o['rD_ci'][0]:+.2f}, {o['rD_ci'][1]:+.2f}] "
              f"| {100*t['<=10']:+.1f} / {100*t['11-12']:+.1f} / {100*t['>=13']:+.1f}% | {o['TE_rD']:+.2f} [{o['TE_rD_ci'][0]:+.2f}, {o['TE_rD_ci'][1]:+.2f}] "
              f"| {100*tt['8-10']:+.1f} / {100*tt['11-12']:+.1f} / {100*tt['13-21']:+.1f}% "
              f"| {100*o['TE_v1_mean']:+.1f}%，{o['TE_v1_rD']:+.2f} [{o['TE_v1_rD_ci'][0]:+.2f}, {o['TE_v1_rD_ci'][1]:+.2f}] "
              f"| {100*o['TE_v4_mean']:+.1f}%，{o['TE_v4_rD']:+.2f} [{o['TE_v4_rD_ci'][0]:+.2f}, {o['TE_v4_rD_ci'][1]:+.2f}] "
              f"| δ {100*fe['delta_vol4']:+.1f} [{100*ci['delta_vol4'][0]:+.1f}, {100*ci['delta_vol4'][1]:+.1f}]，β {100*fe['beta_per_in']:+.2f} [{100*ci['beta_per_in'][0]:+.2f}, {100*ci['beta_per_in'][1]:+.2f}] %/in |")
print("\n表 B 薄电动 13–21 英寸档减 8–10 英寸档的偏差差，按固定效应模型拆分（卷号部分 = δ × 两档第 4 卷占比之差；直径部分 = β × 两档平均直径之差）")
for m in MODELS:
    for sname, o in results[m].items():
        dc = o["decomp"]
        print(f"| {m} | {sname} | 观测 {100*dc['observed']:+.1f} 个百分点 | 卷号部分 {100*dc['vol_part']:+.1f} | 直径部分 {100*dc['D_part']:+.1f} "
              f"| 残余 {100*(dc['observed']-dc['vol_part']-dc['D_part']):+.1f} | 第 4 卷占比 {dc['share_vol4_big']:.2f} 对 {dc['share_vol4_small']:.2f}，平均直径 {dc['meanD_big']:.1f} 对 {dc['meanD_small']:.1f} in |")

# ---- 不修正时的逐项核对 ----
diag = {}
s0 = {m: prop_stats(rows, np.array([r["CT_meas"] for r in rows])) for m, rows in MODELS.items()}
print("\n表 C CT 与 CQ 的偏差（S0，每桨偏差的平均）")
for lab, msk in (("薄电动 volume-1", TE & V1), ("薄电动 volume-4", TE & V4), ("Sport volume-1", (SER == "Sport") & V1), ("Slow Flyer volume-1", (SER == "Slow Flyer") & V1)):
    parts = []
    for m in MODELS:
        s = s0[m]
        parts.append(f"{m} CT {100*s['bt'][msk].mean():+.1f}% CQ {100*s['bq'][msk].mean():+.1f}% 差 {100*(s['bt'][msk].mean()-s['bq'][msk].mean()):+.1f}")
    print(f"| {lab}（{msk.sum()} 支） | " + " | ".join(parts) + " |")
    diag.setdefault("CT_CQ_bias", {})[lab] = {m: dict(CT=float(s0[m]["bt"][msk].mean()), CQ=float(s0[m]["bq"][msk].mean())) for m in MODELS}

# 转速：每支桨内按转速三等分
print("\n表 D 每支桨内按转速分三段的 CT 误差平均（S0；先桨内平均再对桨平均），以及桨内 e 对 ln rpm 的斜率（中位）")
for m in MODELS:
    et = s0[m]["et"]; eq = s0[m]["eq"]
    for lab, msk in (("薄电动 volume-1", TE & V1), ("薄电动 volume-4", TE & V4), ("Sport volume-1", (SER == "Sport") & V1)):
        lows, mids, highs, slopes, qlows, qhighs = [], [], [], [], [], []
        for i in np.where(msk)[0]:
            k = np.where(PID == i)[0]; o = np.argsort(RPM[k]); k = k[o]
            th = np.array_split(k, 3)
            lows.append(et[th[0]].mean()); mids.append(et[th[1]].mean()); highs.append(et[th[2]].mean())
            qlows.append(eq[th[0]].mean()); qhighs.append(eq[th[2]].mean())
            slopes.append(np.polyfit(np.log(RPM[k]), et[k], 1)[0])
        rec = dict(low=float(np.mean(lows)), mid=float(np.mean(mids)), high=float(np.mean(highs)), slope_med=float(np.median(slopes)),
                   CQ_low=float(np.mean(qlows)), CQ_high=float(np.mean(qhighs)))
        diag.setdefault("rpm_thirds", {}).setdefault(m, {})[lab] = rec
        print(f"| {m} | {lab} | 低 {100*rec['low']:+.1f}% 中 {100*rec['mid']:+.1f}% 高 {100*rec['high']:+.1f}% | e 对 ln rpm 斜率中位 {rec['slope_med']:+.3f} "
              f"| CQ 低 {100*rec['CQ_low']:+.1f}% 高 {100*rec['CQ_high']:+.1f}% |")

# 实测桨内 d lnCT / d ln rpm、雷诺数与马赫数范围、最低转速的推力
print("\n表 E 转速、雷诺数、叶尖马赫数与最低转速处的推力（薄电动）")
CTM = np.array([r["CT_meas"] for r in MODELS["v2_4p"]])
n_rps = RPM / 60
Re75 = RHO * (0.75 * 2 * math.pi * n_rps * Rm[PID]) * (c75R[PID] * Rm[PID]) / MU
Mtip = 2 * math.pi * n_rps * Rm[PID] / 343.0
Tn = CTM * RHO * n_rps ** 2 * (D[PID] * IN2M) ** 4
for lab, msk in (("薄电动 volume-1", TE & V1), ("薄电动 volume-4", TE & V4)):
    rows_m = np.isin(PID, np.where(msk)[0])
    ms_, lowT, lowrpm, nrow = [], [], [], []
    for i in np.where(msk)[0]:
        k = np.where(PID == i)[0]
        ms_.append(np.polyfit(np.log(RPM[k]), np.log(CTM[k]), 1)[0])
        lowT.append(Tn[k][np.argmin(RPM[k])]); lowrpm.append(RPM[k].min()); nrow.append(len(k))
    rec = dict(rpm=[float(RPM[rows_m].min()), float(RPM[rows_m].max())], Re75=[float(Re75[rows_m].min()), float(Re75[rows_m].max())],
               Re75_median=float(np.median(Re75[rows_m])), Mtip_max=float(Mtip[rows_m].max()), meas_slope_med=float(np.median(ms_)),
               lowest_rpm_thrust_N=[float(min(lowT)), float(np.median(lowT)), float(max(lowT))], rows_per_prop=[int(min(nrow)), int(max(nrow))])
    diag.setdefault("ranges", {})[lab] = rec
    print(f"| {lab} | 转速 {rec['rpm'][0]:.0f}–{rec['rpm'][1]:.0f} | Re75 {rec['Re75'][0]/1e3:.0f}k–{rec['Re75'][1]/1e3:.0f}k（中位 {rec['Re75_median']/1e3:.0f}k） "
          f"| 叶尖马赫数最高 {rec['Mtip_max']:.2f} | 实测桨内 d lnCT/d ln rpm 中位 {rec['meas_slope_med']:+.3f} "
          f"| 最低转速处推力 {rec['lowest_rpm_thrust_N'][0]:.2f} / {rec['lowest_rpm_thrust_N'][1]:.2f} / {rec['lowest_rpm_thrust_N'][2]:.2f} N（最小/中位/最大） | 每桨行数 {rec['rows_per_prop']} |")

# 同雷诺数档内比较两卷薄电动（逐行 e，先桨内平均）
print("\n表 F 同一 Re75 档内两卷薄电动的 CT、CQ 误差（S0；每档内先桨内平均再对桨平均，括号为桨数）")
bins = [(3e4, 5e4), (5e4, 7e4), (7e4, 9e4), (9e4, 1.2e5), (1.2e5, 1.6e5), (1.6e5, 2.5e5)]
for m in MODELS:
    et = s0[m]["et"]; eq = s0[m]["eq"]
    line = []
    for lo, hi in bins:
        cell = []
        for lab, msk in (("v1", TE & V1), ("v4", TE & V4)):
            vals, qv = [], []
            for i in np.where(msk)[0]:
                k = np.where((PID == i) & (Re75 >= lo) & (Re75 < hi))[0]
                if len(k):
                    vals.append(et[k].mean()); qv.append(eq[k].mean())
            cell.append((lab, len(vals), float(np.mean(vals)) if vals else None, float(np.mean(qv)) if qv else None))
        diag.setdefault("Re_bins", {}).setdefault(m, []).append(dict(lo=lo, hi=hi, cells=cell))
        line.append(f"{lo/1e3:.0f}–{hi/1e3:.0f}k: " + "，".join(f"{c[0]} CT {100*c[2]:+.1f}% CQ {100*c[3]:+.1f}%（{c[1]}）" if c[2] is not None else f"{c[0]} 无" for c in cell))
    print(f"{m}：\n  " + "\n  ".join(line))

# 推力零点：r = CT实测/CT预测 − 1 = a_i + ΔT/T预测，按卷分别回归（桨固定效应）
print("\n表 G 推力零点检查：实测/预测 − 1 = 桨常数 + ΔT / T预测（按卷分开，桨固定效应最小二乘）")
for m, rows in MODELS.items():
    ctp = np.array([r["CT_pred"] for r in rows])
    Tp = ctp * RHO * n_rps ** 2 * (D[PID] * IN2M) ** 4
    rr = CTM / ctp - 1
    for lab, msk in (("薄电动 volume-1", TE & V1), ("薄电动 volume-4", TE & V4), ("Sport volume-1", (SER == "Sport") & V1)):
        ids = np.where(msk)[0]; k = np.isin(PID, ids)
        X = np.column_stack([(PID[k][:, None] == ids[None, :]).astype(float), 1 / Tp[k]])
        coef, *_ = np.linalg.lstsq(X, rr[k], rcond=None)
        res_ = rr[k] - X @ coef
        dT = float(coef[-1])
        # 自助：按桨重抽
        r_ = np.random.default_rng(2026); bs = []
        for _ in range(1000):
            pick = ids[r_.integers(0, len(ids), len(ids))]
            kk = np.concatenate([np.where(PID == i)[0] for i in pick])
            grp = np.concatenate([np.full((PID == i).sum(), j) for j, i in enumerate(pick)])
            Xb = np.column_stack([(grp[:, None] == np.arange(len(pick))[None, :]).astype(float), 1 / Tp[kk]])
            bs.append(np.linalg.lstsq(Xb, rr[kk], rcond=None)[0][-1])
        ci = [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]
        diag.setdefault("zero_offset_N", {}).setdefault(m, {})[lab] = dict(dT=dT, ci=ci, resid_sd=float(res_.std()))
        print(f"| {m} | {lab} | ΔT {dT:+.3f} N [{ci[0]:+.3f}, {ci[1]:+.3f}] | 残差标准差 {100*res_.std():.1f}% |")

# 最低转速处的数据质量：实测 ln CT 对 ln rpm 的二次拟合残差
print("\n表 H 实测数据的平滑程度：每支桨 ln CT、ln CP 对 ln rpm 做二次拟合，最低 3 个转速点与其余点的残差均方根")
CQM = np.array([r["CQ_meas"] for r in MODELS["v2_4p"]])
for lab, msk in (("薄电动 volume-1", TE & V1), ("薄电动 volume-4", TE & V4), ("Sport volume-1", (SER == "Sport") & V1), ("Slow Flyer volume-1", (SER == "Slow Flyer") & V1)):
    lo_t, rest_t, lo_q, rest_q = [], [], [], []
    for i in np.where(msk)[0]:
        k = np.where(PID == i)[0]; k = k[np.argsort(RPM[k])]
        x = np.log(RPM[k])
        for y, lo_, rest_ in ((np.log(CTM[k]), lo_t, rest_t), (np.log(CQM[k]), lo_q, rest_q)):
            res_ = y - np.polyval(np.polyfit(x, y, 2), x)
            lo_.extend(res_[:3]); rest_.extend(res_[3:])
    rms = lambda a: float(np.sqrt(np.mean(np.square(a))))  # noqa: E731
    rec = dict(CT_low3=rms(lo_t), CT_rest=rms(rest_t), CQ_low3=rms(lo_q), CQ_rest=rms(rest_q))
    diag.setdefault("smoothness", {})[lab] = rec
    print(f"| {lab} | CT 最低 3 点 {100*rec['CT_low3']:.1f}%、其余 {100*rec['CT_rest']:.1f}% | CQ 最低 3 点 {100*rec['CQ_low3']:.1f}%、其余 {100*rec['CQ_rest']:.1f}% |")

# 直径：要消掉第 4 卷的 CT 平移需要的直径差，以及它对 CQ 的连带影响
print("\n表 I 直径取值能解释多少（第 4 卷薄电动，S0）")
for m in MODELS:
    bt, bq = s0[m]["bt"], s0[m]["bq"]
    b4t, b4q = bt[TE & V4].mean(), bq[TE & V4].mean()
    b1t, b1q = bt[TE & V1].mean(), bq[TE & V1].mean()
    # 若第 4 卷的系数所用直径 Du 与 PE0 直径 Dp 之比为 k：实测 CT ∝ k^-4、CQ ∝ k^-5，偏差 (1+b) ∝ k^4、k^5
    k_needed = ((1 + b1t) / (1 + b4t)) ** (1 / 4)  # 让第 4 卷 CT 偏差等于第 1 卷
    q_after = (1 + b4q) * k_needed ** 5 - 1
    rec = dict(k_needed=float(k_needed), CQ_bias_vol4_after=float(q_after), CQ_bias_vol1=float(b1q))
    diag.setdefault("diameter", {})[m] = rec
    print(f"| {m} | 要让第 4 卷 CT 偏差（{100*b4t:+.1f}%）等于第 1 卷（{100*b1t:+.1f}%），第 4 卷所用直径需比 PE0 直径大 {100*(k_needed-1):+.1f}%"
          f"（18 in 桨约 {18*(k_needed-1):.2f} in）| 这时第 4 卷 CQ 偏差会从 {100*b4q:+.1f}% 变为 {100*q_after:+.1f}%（第 1 卷 {100*b1q:+.1f}%） |")

# 第 1 卷内按测试期
page = (UIUC / "volume-1/propDB-volume-1.html").read_text(errors="ignore")
period = {}
for m_ in re.finditer(r"\[(\d)\]((?:(?!\[\d\]).){0,1500}?)data/([A-Za-z0-9_.\-]+?)_static_([A-Za-z0-9]+)\.txt", page, flags=re.S):
    period[m_.group(3)] = int(m_.group(1))
PER_NAME = {1: "Brandt 论文", 2: "2007 夏", 3: "2007 秋", 4: "2007 冬", 5: "2008 夏", 6: "2008 秋", 7: "2008 冬"}
print("\n表 J 第 1 卷内按测试期（数据集第 1 卷网页每桨的 [n] 标号；S0）")
v1_idx = [i for i, n in enumerate(names) if V[i] in ("volume-1",)]
for m in MODELS:
    bt = s0[m]["bt"]
    groups = {}
    for i in v1_idx:
        groups.setdefault((SER[i], period.get(names[i])), []).append(i)
    for (ser, pn), ii in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1] or 0)):
        ii = np.array(ii)
        diag.setdefault("period", {}).setdefault(m, {})[f"{ser} | {pn}"] = dict(n=int(len(ii)), bias=float(bt[ii].mean()), D=[float(D[ii].min()), float(D[ii].max())],
                                                                                 props=[names[i] for i in ii])
        print(f"| {m} | {ser} | [{pn}] {PER_NAME.get(pn, '?')} | {len(ii)} 支，D {D[ii].min():.0f}–{D[ii].max():.0f} in | CT 偏差平均 {100*bt[ii].mean():+.1f}% |")

# 第 1 卷薄电动：PE0 与 UIUC 实测几何的差（G18 r1 已算好）与偏差的关系
g18 = json.loads((REPO / "notes/workflow_lab/2026-08-23_G18_apc_geometry_solidity/out_r1_geometry_check.json").read_text())["per_prop"]
gp = {g["prop"]: g for g in g18}
te1 = [i for i in np.where(TE & V1)[0] if names[i] in gp]
if te1:
    ch = np.array([gp[names[i]]["chord_median_rel_err"] for i in te1]); tw = np.array([gp[names[i]]["twist_median_diff_deg"] for i in te1])
    c75d = np.array([gp[names[i]]["cR075_pe0"] / gp[names[i]]["cR075_meas"] - 1 for i in te1])
    rec = dict(n=len(te1), props=[names[i] for i in te1], chord_rel_med=float(np.median(ch)), c75_rel_med=float(np.median(c75d)), twist_diff_med=float(np.median(tw)),
               r_bias_chord={m: corr(s0[m]["bt"][te1], ch) for m in MODELS}, r_bias_twist={m: corr(s0[m]["bt"][te1], tw) for m in MODELS})
    diag["geometry_vol1_TE"] = rec
    print(f"\n表 K 第 1 卷薄电动 {len(te1)} 支：PE0 弦长比 UIUC 实测（PropellerScanner）大，逐站中位 {100*rec['chord_rel_med']:+.1f}%（0.75R 处 {100*rec['c75_rel_med']:+.1f}%）；"
          f"PE0 桨叶角减实测，逐站中位 {rec['twist_diff_med']:+.2f}°；与 CT 偏差的相关：弦长 " + "，".join(f"{m} {v:+.2f}" for m, v in rec["r_bias_chord"].items())
          + "；桨叶角 " + "，".join(f"{m} {v:+.2f}" for m, v in rec["r_bias_twist"].items()))

out = dict(check_max_diff=check, S0_in2=S0_IN2, Sr_in2=SR_IN2, Sr_range_in2=[SR_LO, SR_HI], scenarios=results, diag=diag, period_map=period)
(HERE / "volume_bias.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
with open(HERE / "volume_bias_rows.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["prop", "series", "D_in", "volume_prop", "volume_file", "rpm", "Re75", "CT_meas", "CT_meas_S1", "CT_meas_S2", "CQ_meas",
                "CT_pred_v2_4p", "CQ_pred_v2_4p", "CT_pred_all5_q", "CQ_pred_all5_q"])
    f1 = list(SCEN.values())[1]; f2 = list(SCEN.values())[2]
    for k, r in enumerate(MODELS["v2_4p"]):
        q = MODELS["all5_q"][k]
        w.writerow([r["prop"], SER[r["i"]], D[r["i"]], V[r["i"]], r["fvol"], r["rpm"], f"{Re75[k]:.0f}", r["CT_meas"], f"{r['CT_meas']*f1[k]:.6f}",
                    f"{r['CT_meas']*f2[k]:.6f}", r["CQ_meas"], f"{r['CT_pred']:.6f}", f"{r['CQ_pred']:.8f}", f"{q['CT_pred']:.6f}", f"{q['CQ_pred']:.8f}"])

# 图：薄电动 CT 偏差对直径，按卷；S0 与 S2
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
keys = list(SCEN.keys())
fig, axes = plt.subplots(2, 2, figsize=(11, 8), dpi=130, sharex=True, sharey=True)
for r_, m in enumerate(MODELS):
    for c_, sk in enumerate((keys[0], keys[2])):
        ax = axes[r_, c_]; o = results[m][sk]
        bt = np.array([o["per_prop_bt"][n] for n in names])
        for lab, msk, col, mk in (("Thin Electric vol-1", TE & V1, "#2a78d6", "o"), ("Thin Electric vol-4", TE & V4, "#d03030", "s"),
                                  ("other series vol-1/2", ~TE, "#aaaaaa", ".")):
            ax.scatter(D[msk], 100 * bt[msk], s=26 if mk != "." else 18, marker=mk, color=col, label=lab, alpha=0.9, lw=0)
        for msk, col in ((TE & V1, "#2a78d6"), (TE & V4, "#d03030")):
            cf = np.polyfit(D[msk], 100 * bt[msk], 1); xx = np.array([D[msk].min(), D[msk].max()])
            ax.plot(xx, np.polyval(cf, xx), color=col, lw=1)
        ax.axhline(0, color="#444", lw=0.8); ax.grid(alpha=0.25)
        ax.set_title(f"{m}, {'S0 as published' if c_ == 0 else 'S2 vol-1 scaled to new-rig level'}\n"
                     f"TE vol-1 {100*o['TE_v1_mean']:+.1f}% (r {o['TE_v1_rD']:+.2f}), TE vol-4 {100*o['TE_v4_mean']:+.1f}% (r {o['TE_v4_rD']:+.2f})", fontsize=8.5)
        if r_ == 1:
            ax.set_xlabel("Diameter (in)")
        if c_ == 0:
            ax.set_ylabel("held-out CT bias (%)")
axes[0, 0].legend(fontsize=7, loc="lower left")
fig.tight_layout(); fig.savefig(HERE / "bias_by_volume.png")
print("\n图：bias_by_volume.png")
