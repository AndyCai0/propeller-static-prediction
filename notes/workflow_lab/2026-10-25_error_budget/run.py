"""误差预算：弦长、桨叶角灵敏度，联合扰动核线性性，翼型项与数据项，两支手机桨的线性公式验证。

Andy 2026-10-25 定做。公式：ln(C_T 预测/C_T 实测) ≈ S_c·(δc/c) + S_β·δβ + ε_翼型 + ε_数据。
两组桨：A = 76 支 APC（APC PE0 设计几何 + UIUC 静态实测，apc_data.load_apc），翼型参数 all5_q 全样本值（re_lift）；
        B = 117 支 UIUC 实测几何两叶桨（10-13 几何分层实验 run_tiers.load_uiuc），翼型参数取该实验 T2 五折标定值的中位数（4 参数，FULL；该实验没有全样本拟合）。
灵敏度：每支桨逐站弦长整体乘 (1+δ)、桨叶角整体加 Δ，在全部实测转速上算 ln(C_T 扰动/C_T 基准) 的桨内平均；S_c = 该量/δ（δ = 1%），S_β = 该量/Δ（Δ = 1°）。
线性性：δ = 3%、5%、−3% 与 Δ = 0.5°、1.5°、−1° 的每单位效应与 1%、1° 的比；联合扰动（δ = 3% 与 Δ = ±1°）与两项单独之和的差。
翼型项：A 用 re_lift/calib_all5_q_props.csv 的留出折逐桨误差与偏差；B 用 geom_tiers/props_T2.csv 的留出折逐桨误差与偏差（几何已是实验室实测，剩余误差代表翼型与模型）。
数据项：不重算，引 truth_table/unit_selfcheck.md 的 UIUC 对 ETH 7 支桨 C_T 11.0%、C_Q 7.6%。
手机桨验证：9-23 正反合并 11x5、10-04 反面 11x9 的 compare.json，算 0.35–0.85R 带内与全部测得站位的 δc/c、δβ 平均，
        按该桨在 B 组（实测几何）的 S_c、S_β 线性预测手机几何相对 UIUC 几何的 ln C_T 差，与直接用两套几何各算一遍（all5_q）的差比较。
输出 result.json、tables.md、sens_vs_pitch.png。
"""
from __future__ import annotations
import csv, json, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
V2 = REPO / "notes/workflow_lab/2026-09-24_bemt_v2"; GT = REPO / "notes/workflow_lab/2026-10-13_geom_tiers"
sys.path.insert(0, str(V2)); sys.path.insert(0, str(V2 / "re_lift")); sys.path.insert(0, str(GT))
from bemt_v2 import FULL, Batch, Polar2  # noqa: E402
from relift import PolarR, patched  # noqa: E402
from apc_data import load_apc  # noqa: E402
import run_tiers  # noqa: E402

cal5 = json.load(open(V2 / "re_lift/calib_all5_q.json"))["full_fit"]["params"]
P5 = PolarR(**{k: v for k, v in cal5.items() if k != "re_m"})
t2 = json.load(open(GT / "results_T2.json")); P_T2 = Polar2().with_(**{k: float(np.median([f["params"][k] for f in t2["folds"]])) for k in t2["params"]})   # T2 没有全样本拟合，取五折参数的中位数

def solve(cases, p, relift):
    b = Batch(cases)
    if relift:
        with patched():
            return b.solve(p, FULL)
    return b.solve(p, FULL)

def cases_for(props, dc=0.0, db=0.0):
    out, idx = [], []
    for i, p in enumerate(props):
        for r in p["rows"]:
            out.append(dict(r_R=p["r_R"], c_R=np.asarray(p["c_R"]) * (1 + dc), beta_deg=np.asarray(p["beta"]) + db, R=p["R"], B=2, hub_r_R=p["hub"], rpm=r["rpm"]))
            idx.append(i)
    return out, np.array(idx)

def per_prop_mean(vals, idx, n):
    return np.array([vals[idx == i].mean() for i in range(n)])

def q(x):
    x = np.asarray(x, float); return dict(median=float(np.median(x)), q1=float(np.percentile(x, 25)), q3=float(np.percentile(x, 75)), mean=float(x.mean()), n=int(x.size))

def fmt(d, scale=1.0, unit="", digits=2):
    return f"{d['median']*scale:.{digits}f}{unit}（四分位 {d['q1']*scale:.{digits}f} 到 {d['q3']*scale:.{digits}f}，平均 {d['mean']*scale:.{digits}f}）"

# ---- 数据 ----
A = []
for p in load_apc():
    g = p["geom"]; A.append(dict(prop=p["prop"], series=p["series"], D_in=p["D_in"] if "D_in" in p else None, P_in=p.get("P_in"), r_R=g["r_R"], c_R=g["c_R"], beta=g["beta_deg"], R=g["R"], hub=g["hub_r_R"], rows=p["rows"]))
B = []
for p in run_tiers.load_uiuc():
    B.append(dict(prop=p["prop"], series=p["family"], D_in=p["D_in"], P_in=p["P_in"], r_R=p["r_R"], c_R=p["c_R"], beta=p["beta"], R=p["R"], hub=0.0, rows=p["rows"]))
print("A", len(A), "B", len(B))

PERT = [("c", 0.01, 0.0), ("c", 0.03, 0.0), ("c", 0.05, 0.0), ("c", -0.03, 0.0), ("b", 0.0, 0.5), ("b", 0.0, 1.0), ("b", 0.0, 1.5), ("b", 0.0, -1.0), ("j", 0.03, -1.0), ("j", 0.03, 1.0)]
result = {"sets": {}}
tables = []
for name, props, p, relift in (("A_apc76_pe0_all5q", A, P5, True), ("B_uiuc117_meas_T2", B, P_T2, False), ("B_uiuc117_meas_all5q", B, P5, True)):
    n = len(props)
    base_cases, idx = cases_for(props); base = solve(base_cases, p, relift)
    lnT0, lnQ0 = np.log(base["CT"]), np.log(base["CQ"])
    eff = {}
    for kind, dc, db in PERT:
        o = solve(cases_for(props, dc, db)[0], p, relift)
        eff[(kind, dc, db)] = (per_prop_mean(np.log(o["CT"]) - lnT0, idx, n), per_prop_mean(np.log(o["CQ"]) - lnQ0, idx, n))
    Sc_T, Sc_Q = eff[("c", 0.01, 0.0)][0] / 0.01, eff[("c", 0.01, 0.0)][1] / 0.01
    Sb_T, Sb_Q = eff[("b", 0.0, 1.0)][0] / 1.0, eff[("b", 0.0, 1.0)][1] / 1.0
    lin = {}
    for kind, dc, db in PERT:
        if kind == "c" and dc != 0.01:
            lin[f"c{dc:+.2f}"] = dict(CT=q(eff[(kind, dc, db)][0] / dc / Sc_T), CQ=q(eff[(kind, dc, db)][1] / dc / Sc_Q))
        if kind == "b" and db != 1.0:
            lin[f"b{db:+.1f}"] = dict(CT=q(eff[(kind, dc, db)][0] / db / Sb_T), CQ=q(eff[(kind, dc, db)][1] / db / Sb_Q))
    joint = {}
    for dc, db in ((0.03, -1.0), (0.03, 1.0)):
        jt, jq = eff[("j", dc, db)]
        st = eff[("c", 0.03, 0.0)][0] + eff[("b", 0.0, db)][0]; sq = eff[("c", 0.03, 0.0)][1] + eff[("b", 0.0, db)][1]
        joint[f"c+3%,b{db:+.0f}deg"] = dict(CT_joint=q(jt), CT_sum=q(st), CT_joint_minus_sum=q(jt - st), CQ_joint=q(jq), CQ_sum=q(sq), CQ_joint_minus_sum=q(jq - sq))
    PD = np.array([p_["P_in"] / p_["D_in"] if p_["P_in"] and p_["D_in"] else np.nan for p_ in props])
    bins = [(0, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 2.0)]
    by_pd = []
    for lo, hi in bins:
        m = (PD >= lo) & (PD < hi)
        if m.sum(): by_pd.append(dict(bin=f"{lo}–{hi}", n=int(m.sum()), Sc_T=float(np.median(Sc_T[m])), Sb_T=float(np.median(Sb_T[m])), Sc_Q=float(np.median(Sc_Q[m])), Sb_Q=float(np.median(Sb_Q[m]))))
    result["sets"][name] = dict(n=n, Sc_T=q(Sc_T), Sc_Q=q(Sc_Q), Sb_T=q(Sb_T), Sb_Q=q(Sb_Q), linearity=lin, joint=joint, by_pitch_ratio=by_pd,
                                per_prop={props[i]["prop"]: dict(Sc_T=float(Sc_T[i]), Sb_T=float(Sb_T[i]), Sc_Q=float(Sc_Q[i]), Sb_Q=float(Sb_Q[i]), PD=float(PD[i]) if not np.isnan(PD[i]) else None) for i in range(n)})
    tables += [f"\n### {name}（{n} 支）\n", "| 量 | C_T | C_Q |", "|---|---|---|",
               f"| S_c：弦长每 +1%，ln C 的变化（%） | {fmt(result['sets'][name]['Sc_T'], 1, '')} | {fmt(result['sets'][name]['Sc_Q'], 1, '')} |",
               f"| S_β：桨叶角每 +1°，ln C 的变化（%） | {fmt(result['sets'][name]['Sb_T'], 100, '')} | {fmt(result['sets'][name]['Sb_Q'], 100, '')} |"]
    tables += ["", "| 线性性：每单位效应 / 1% 或 1° 的效应 | C_T 中位 | C_Q 中位 |", "|---|---|---|"]
    for k, v in lin.items(): tables.append(f"| {k} | {v['CT']['median']:.3f} | {v['CQ']['median']:.3f} |")
    tables += ["", "| 联合扰动 | C_T 联合 | C_T 两项之和 | 差 | C_Q 联合 | C_Q 两项之和 | 差 |", "|---|---|---|---|---|---|---|"]
    for k, v in joint.items():
        tables.append(f"| {k} | {100*v['CT_joint']['median']:+.2f}% | {100*v['CT_sum']['median']:+.2f}% | {100*v['CT_joint_minus_sum']['median']:+.2f}（四分位 {100*v['CT_joint_minus_sum']['q1']:+.2f} 到 {100*v['CT_joint_minus_sum']['q3']:+.2f}） | {100*v['CQ_joint']['median']:+.2f}% | {100*v['CQ_sum']['median']:+.2f}% | {100*v['CQ_joint_minus_sum']['median']:+.2f} |")
    tables += ["", "| 螺距比 P/D | 支数 | S_c C_T | S_β C_T（%/°） | S_c C_Q | S_β C_Q（%/°） |", "|---|---|---|---|---|---|"]
    for b in by_pd: tables.append(f"| {b['bin']} | {b['n']} | {b['Sc_T']:.2f} | {100*b['Sb_T']:.1f} | {b['Sc_Q']:.2f} | {100*b['Sb_Q']:.1f} |")

# ---- 翼型项 ----
def read_csv(path): return list(csv.DictReader(open(path, encoding="utf-8")))
a5 = read_csv(V2 / "re_lift/calib_all5_q_props.csv"); t2p = read_csv(GT / "props_T2.csv")
air = {}
for name, rows in (("A_all5q_heldout", a5), ("B_T2_heldout", t2p)):
    air[name] = dict(n=len(rows), CT_abs=q([float(r["CT_MAPE_heldout"]) for r in rows]), CT_bias=q([float(r["CT_bias_heldout"]) for r in rows]),
                     CQ_abs=q([float(r["CQ_MAPE_heldout"]) for r in rows]), CQ_bias=q([float(r["CQ_bias_heldout"]) for r in rows]))
    fam_key = "series" if "series" in rows[0] else "family"
    fams = {}
    for r in rows: fams.setdefault(r[fam_key], []).append(r)
    air[name]["by_family"] = {k: dict(n=len(v), CT_abs=float(np.median([float(r["CT_MAPE_heldout"]) for r in v])), CT_bias=float(np.median([float(r["CT_bias_heldout"]) for r in v])), CQ_abs=float(np.median([float(r["CQ_MAPE_heldout"]) for r in v]))) for k, v in fams.items() if len(v) >= 5}
result["airfoil_term"] = air
tables += ["\n### 翼型项（几何给定后留出折的剩余误差）\n", "| 组 | 支数 | C_T 误差中位 | C_T 偏差中位（四分位） | C_Q 误差中位 | C_Q 偏差中位（四分位） |", "|---|---|---|---|---|---|"]
for k, v in air.items():
    tables.append(f"| {k} | {v['n']} | {100*v['CT_abs']['median']:.1f}% | {100*v['CT_bias']['median']:+.1f}%（{100*v['CT_bias']['q1']:+.1f} 到 {100*v['CT_bias']['q3']:+.1f}） | {100*v['CQ_abs']['median']:.1f}% | {100*v['CQ_bias']['median']:+.1f}%（{100*v['CQ_bias']['q1']:+.1f} 到 {100*v['CQ_bias']['q3']:+.1f}） |")
tables += ["", "| B 组按系列（≥5 支） | 支数 | C_T 误差中位 | C_T 偏差中位 | C_Q 误差中位 |", "|---|---|---|---|---|"]
for k, v in sorted(air["B_T2_heldout"]["by_family"].items()):
    tables.append(f"| {k} | {v['n']} | {100*v['CT_abs']:.1f}% | {100*v['CT_bias']:+.1f}% | {100*v['CQ_abs']:.1f}% |")
result["data_term"] = dict(source="notes/answer_side_inventory_2026-09-02/truth_table/unit_selfcheck.md 第 22–36 行", CT_rel_diff_median=0.110, CQ_rel_diff_median=0.076, note="UIUC 与 ETH 都测过的 7 支桨，按桨尖速度分档比较，不重算")

# ---- 手机桨验证 ----
phone = {}
apcd = {p["prop"]: p for p in load_apc()}
Bmap = {p["prop"]: p for p in B}
tables += ["\n### 两支手机桨：线性公式预测的几何差效应 对 直接计算\n", "| 桨 | 范围 | δc/c 平均 | δβ 平均 | S_c、S_β（该桨，B 组实测几何） | 线性预测 Δln C_T | 直接计算 Δln C_T（手机几何 − UIUC 几何，all5_q） | 线性预测 Δln C_Q | 直接 Δln C_Q |", "|---|---|---|---|---|---|---|---|---|"]
for label, key, inp in (("APC 11x5 Sport（9-23 正反合并）", "apcsp_11x5", V2 / "inputs/merge_fb_compare.json"), ("APC 11x9（10-04 反面）", "apcsp_11x9", V2 / "inputs/recon_20261004_180946_11x9_compare.json")):
    st = json.load(open(inp))["stations"]; ap = apcd[key]; R, hub = ap["geom"]["R"], ap["geom"]["hub_r_R"]
    def g(kc, kb):
        rows = [s for s in st if s.get(kc) is not None and s.get(kb) is not None]
        return np.array([s["r_R"] for s in rows]), np.array([s[kc] for s in rows]), np.array([s[kb] for s in rows])
    rm, cm, bm = g("c_R_recon", "beta_recon"); ru, cu, bu = g("c_R_uiuc", "beta_uiuc")
    rpms = [r["rpm"] for r in ap["rows"]]
    def run(r_, c_, b_):
        o = solve([dict(r_R=r_, c_R=c_, beta_deg=b_, R=R, B=2, hub_r_R=hub, rpm=x) for x in rpms], P5, True); return np.log(o["CT"]).mean(), np.log(o["CQ"]).mean()
    tP, qP = run(rm, cm, bm); tU, qU = run(ru, cu, bu)
    sens = result["sets"]["B_uiuc117_meas_T2"]["per_prop"].get(key) or result["sets"]["A_apc76_pe0_all5q"]["per_prop"][key]
    common = np.intersect1d(rm, ru)
    for rng_name, lo, hi in (("0.35–0.85R", 0.35, 0.85), ("全部共有站位", 0.0, 1.01)):
        sel = (common >= lo - 1e-9) & (common <= hi + 1e-9); rr = common[sel]
        dcc = np.array([cm[rm == x][0] / cu[ru == x][0] - 1 for x in rr]); dbb = np.array([bm[rm == x][0] - bu[ru == x][0] for x in rr])
        predT = sens["Sc_T"] * dcc.mean() + sens["Sb_T"] * dbb.mean(); predQ = sens["Sc_Q"] * dcc.mean() + sens["Sb_Q"] * dbb.mean()
        phone[f"{key}|{rng_name}"] = dict(n_st=int(sel.sum()), dcc_mean=float(dcc.mean()), dbb_mean=float(dbb.mean()), Sc_T=sens["Sc_T"], Sb_T=sens["Sb_T"], pred_dlnCT=float(predT), direct_dlnCT=float(tP - tU), pred_dlnCQ=float(predQ), direct_dlnCQ=float(qP - qU))
        tables.append(f"| {label} | {rng_name}（{sel.sum()} 站） | {100*dcc.mean():+.1f}% | {dbb.mean():+.2f}° | {sens['Sc_T']:.2f}、{100*sens['Sb_T']:.1f}%/° | {100*predT:+.1f}% | {100*(tP-tU):+.1f}% | {100*predQ:+.1f}% | {100*(qP-qU):+.1f}% |")
result["phone_check"] = phone
(HERE / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float))
(HERE / "tables.md").write_text("\n".join(tables) + "\n", encoding="utf-8")
print("\n".join(tables))

# ---- 图 ----
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]; plt.rcParams["axes.unicode_minus"] = False
pp = result["sets"]["B_uiuc117_meas_T2"]["per_prop"]
pd_ = np.array([v["PD"] for v in pp.values() if v["PD"]]); sc = np.array([v["Sc_T"] for v in pp.values() if v["PD"]]); sb = np.array([100 * v["Sb_T"] for v in pp.values() if v["PD"]])
scq = np.array([v["Sc_Q"] for v in pp.values() if v["PD"]]); sbq = np.array([100 * v["Sb_Q"] for v in pp.values() if v["PD"]])
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
ax[0].scatter(pd_, sc, s=14, color="tab:blue", label="$C_T$"); ax[0].scatter(pd_, scq, s=14, color="tab:red", marker="s", label="$C_Q$"); ax[0].set_xlabel("螺距比 P/D"); ax[0].set_ylabel("$S_c$：弦长每 +1% 的 ln C 变化（%）"); ax[0].grid(alpha=0.3); ax[0].legend(); ax[0].set_title("(a) 弦长灵敏度")
ax[1].scatter(pd_, sb, s=14, color="tab:blue", label="$C_T$"); ax[1].scatter(pd_, sbq, s=14, color="tab:red", marker="s", label="$C_Q$"); ax[1].set_xlabel("螺距比 P/D"); ax[1].set_ylabel("$S_β$：桨叶角每 +1° 的 ln C 变化（%）"); ax[1].grid(alpha=0.3); ax[1].legend(); ax[1].set_title("(b) 桨叶角灵敏度")
fig.suptitle("117 支 UIUC 实测几何桨的几何灵敏度（叶素动量第二版，T2 标定参数）", fontsize=10); fig.tight_layout(); fig.savefig(HERE / "sens_vs_pitch.png", dpi=150)
print("saved fig")
