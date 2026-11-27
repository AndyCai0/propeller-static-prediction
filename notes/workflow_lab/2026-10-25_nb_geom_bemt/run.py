"""新版手机几何（10-25 现行默认“不合格标记板帧不补帧”）的叶素动量重跑、误差预算线性检验与作图。

做法照 ../2026-10-25_phone_geom_uncalibrated/run.py（未改它）与 ../2026-10-25_error_budget/run.py 的手机桨验证段。
桨与几何：
  APC 11x5 Sport：9-23 正面（inputs/after_s0923a_compare.json）、9-23 反面（inputs/after_s0923b_compare.json）、
                  两面合并（merged_11x5_compare.json，merge_tabletop.py 由两份 sections.csv 合并，见 merge_11x5.log）；
  APC 11x9：10-04 反面（inputs/after_s1004_compare.json）。
  手机几何取 c_R_recon、beta_recon，有值的站位原样全部使用（11x5 三份都是 0.20–0.95R 共 16 站；11x9 为 0.15–0.95R 共 17 站）。
  对照：同一文件里的 UIUC 实测几何 c_R_uiuc、beta_uiuc（0.15–1.00R 共 18 站，三份 11x5 文件逐站相同，已核对）。
  旧几何复现：9-24 合并版 merge_fb_compare.json、10-04 流水线版 recon_20261004_180946_11x9_compare.json，用本脚本同一套代码重算，
  与 phone_geom_uncalibrated/result.json、error_budget/result.json 逐项比对，确认代码一致后再并列旧新数字。
  诊断（不进主表结论，只用来解释差别）：UIUC 几何截到手机站位范围；11x5 合并、反面去掉 0.20R 站。
翼型参数三组：不标定（bemt_v2.Polar2 默认，QPROP 示例值）、v2_4p 全样本标定、all5_q 全样本标定（relift.PolarR + patched()）。
求解：bemt_v2.Batch，Options FULL，40 站位，两叶，R 与桨毂半径取 apc_data.load_apc 的 PE0 值；实测为 UIUC 静态 16 个转速点。
  Batch 一次解全部转速，与 solve_one 逐点调用结果相同（旧几何复现核对）；Re 为数组，不经过 relift 的标量分支。
误差预算：S_c、S_β 取 error_budget/result.json 的 B_uiuc117_meas_T2 per_prop（该桨在 117 支 UIUC 实测几何组的值），
  δc/c、δβ 为手机相对 UIUC 的逐站平均（带内 0.35–0.85R 与全部共有站位两种），线性预测 = S_c·δc/c + S_β·δβ，
  直接计算 = 16 转速点平均 ln C(手机几何) − 平均 ln C(UIUC 几何)，all5_q。
  另加诊断范围“0.25R 以外的共有站位”：11x5 手机几何 0.20R 站受支撑物遮挡（合并 β 11.9°、反面 1.9°，UIUC 30.2°），等权平均时这一站主导 δβ。
输出：result.json、tables.md（含 geom_precision.py 的几何精度表）、ct_cq_vs_rpm.png。
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np

T0 = time.time()
HERE = Path(__file__).resolve().parent
WL = HERE.parent
V2 = WL / "2026-09-24_bemt_v2"
sys.path.insert(0, str(V2)); sys.path.insert(0, str(V2 / "re_lift")); sys.path.insert(0, str(HERE))
from apc_data import load_apc          # noqa: E402
from bemt_v2 import FULL, Batch, Polar2  # noqa: E402
from relift import PolarR, patched     # noqa: E402
import geom_precision                  # noqa: E402

props = {p["prop"]: p for p in load_apc()}
cal4 = json.load(open(V2 / "calib_v2_4p.json"))["full_fit"]["params"]
cal5 = json.load(open(V2 / "re_lift/calib_all5_q.json"))["full_fit"]["params"]
MODELS = {
    "不标定（QPROP 示例值）": (Polar2(), False),
    "标定 v2_4p": (Polar2().with_(**cal4), False),
    "标定 all5_q": (PolarR(**{k: v for k, v in cal5.items() if k not in ("re_m",)}), True),
}
MSHORT = {"不标定（QPROP 示例值）": "不标定", "标定 v2_4p": "v2_4p", "标定 all5_q": "all5_q"}

IN = HERE / "inputs"; V2IN = V2 / "inputs"
PROPS = {
    "apcsp_11x5": dict(title="APC 11x5 Sport", phone={
        "正面": IN / "after_s0923a_compare.json", "反面": IN / "after_s0923b_compare.json", "合并": HERE / "merged_11x5_compare.json"},
        old=("9-24 合并版", V2IN / "merge_fb_compare.json"), old_title="APC 11x5 Sport（9-23 正反合并）", main="合并"),
    "apcsp_11x9": dict(title="APC 11x9", phone={"10-04 反面": IN / "after_s1004_compare.json"},
        old=("10-04 流水线版", V2IN / "recon_20261004_180946_11x9_compare.json"), old_title="APC 11x9（10-04 反面）", main="10-04 反面"),
}


def geom(path, kc, kb, drop=(), rng=None):
    st = json.load(open(path))["stations"]
    rows = [s for s in st if s.get(kc) is not None and s.get(kb) is not None and round(s["r_R"], 2) not in drop
            and (rng is None or rng[0] - 1e-9 <= s["r_R"] <= rng[1] + 1e-9)]
    return np.array([s["r_R"] for s in rows]), np.array([s[kc] for s in rows]), np.array([s[kb] for s in rows])


def solve(g, R, hub, rpms, p, relift):
    b = Batch([dict(r_R=g[0], c_R=g[1], beta_deg=g[2], R=R, B=2, hub_r_R=hub, rpm=float(x)) for x in rpms], 40)
    if relift:
        with patched():
            o = b.solve(p, FULL)
    else:
        o = b.solve(p, FULL)
    return np.asarray(o["CT"], float), np.asarray(o["CQ"], float)


def metrics(g, R, hub, rpm_m, ct_m, cq_m, rpm_d, p, rl):
    ct, cq = solve(g, R, hub, rpm_m, p, rl)
    ctd, cqd = solve(g, R, hub, rpm_d, p, rl)
    bt, bq = ct / ct_m - 1, cq / cq_m - 1
    return dict(ct_err=float(np.median(np.abs(bt))), ct_bias=float(np.median(bt)), ct_bias_lo=float(bt[0]), ct_bias_hi=float(bt[-1]),
                cq_err=float(np.median(np.abs(bq))), cq_bias=float(np.median(bq)), cq_bias_lo=float(bq[0]), cq_bias_hi=float(bq[-1]),
                rise_meas=float(ct_m[-1] / ct_m[0] - 1), rise_model=float(ct[-1] / ct[0] - 1),
                mean_lnCT=float(np.log(ct).mean()), mean_lnCQ=float(np.log(cq).mean()),
                rpm=rpm_m.tolist(), CT=ct.tolist(), CQ=cq.tolist(), rpm_dense=rpm_d.tolist(), CT_dense=ctd.tolist(), CQ_dense=cqd.tolist())


out = {"cases": {}, "checks": {}}
for key, P in PROPS.items():
    ap = props[key]; R, hub = ap["geom"]["R"], ap["geom"]["hub_r_R"]
    meas = ap["rows"]
    rpm_m = np.array([r["rpm"] for r in meas]); ct_m = np.array([r["CT"] for r in meas]); cq_m = np.array([r["CQ"] for r in meas])
    rpm_d = np.linspace(rpm_m.min() * 0.95, rpm_m.max() * 1.03, 30)
    mainf = P["phone"][P["main"]]
    G = {f"手机 {k}": geom(f, "c_R_recon", "beta_recon") for k, f in P["phone"].items()}
    G["UIUC 实测几何"] = geom(mainf, "c_R_uiuc", "beta_uiuc")
    G[f"旧：手机 {P['old'][0]}"] = geom(P["old"][1], "c_R_recon", "beta_recon")
    G["旧：UIUC 实测几何"] = geom(P["old"][1], "c_R_uiuc", "beta_uiuc")
    gm = G[f"手机 {P['main']}"]
    G[f"诊断：UIUC 几何截到 {gm[0].min():.2f}–{gm[0].max():.2f}R"] = geom(mainf, "c_R_uiuc", "beta_uiuc", rng=(gm[0].min(), gm[0].max()))
    if key == "apcsp_11x5":
        G["诊断：手机 合并 去掉 0.20R"] = geom(mainf, "c_R_recon", "beta_recon", drop=(0.2,))
        G["诊断：手机 反面 去掉 0.20R"] = geom(P["phone"]["反面"], "c_R_recon", "beta_recon", drop=(0.2,))
    case = {"prop": key, "R": R, "hub_r_R": hub, "meas": {"rpm": rpm_m.tolist(), "CT": ct_m.tolist(), "CQ": cq_m.tolist()},
            "geoms": {k: dict(r_R=v[0].tolist(), c_R=v[1].tolist(), beta=v[2].tolist()) for k, v in G.items()}, "runs": {}}
    for gname, g in G.items():
        for mname, (p, rl) in MODELS.items():
            case["runs"][f"{gname} | {mname}"] = metrics(g, R, hub, rpm_m, ct_m, cq_m, rpm_d, p, rl)
    out["cases"][key] = case
    print(f"{key} 完成 {time.time()-T0:.0f}s", flush=True)

# ---- 旧几何复现核对 ----
old_res = json.load(open(WL / "2026-10-25_phone_geom_uncalibrated/result.json"))["cases"]
chk = {}
for key, P in PROPS.items():
    oc = old_res[P["old_title"]]["runs"]
    for mname in MODELS:
        for og, ng in (("手机几何", f"旧：手机 {P['old'][0]}"), ("UIUC 实测几何", "旧：UIUC 实测几何")):
            o = oc[f"{og} | {mname}"]; n = out["cases"][key]["runs"][f"{ng} | {mname}"]
            chk[f"{key} | {og} | {mname}"] = dict(max_rel_diff_CT=float(np.max(np.abs(np.array(n["CT"]) / np.array(o["CT"]) - 1))),
                                                  max_rel_diff_CQ=float(np.max(np.abs(np.array(n["CQ"]) / np.array(o["CQ"]) - 1))))
        # 旧报告的 UIUC 几何与本次主文件的 UIUC 几何应完全相同
    out["checks"]["repro_vs_phone_geom_uncalibrated"] = chk
print("复现最大相对差 C_T、C_Q：", max(v["max_rel_diff_CT"] for v in chk.values()), max(v["max_rel_diff_CQ"] for v in chk.values()))

# ---- 误差预算线性检验 ----
eb = json.load(open(WL / "2026-10-25_error_budget/result.json"))
sensB = eb["sets"]["B_uiuc117_meas_T2"]["per_prop"]
budget = {}
for key, P in PROPS.items():
    case = out["cases"][key]; s = sensB[key]
    U = case["geoms"]["UIUC 实测几何"]; ru, cu, bu = map(np.array, (U["r_R"], U["c_R"], U["beta"]))
    uT = case["runs"]["UIUC 实测几何 | 标定 all5_q"]
    trunc_name = [g for g in case["geoms"] if g.startswith("诊断：UIUC 几何截到")][0]
    tT = case["runs"][f"{trunc_name} | 标定 all5_q"]
    names = [f"手机 {k}" for k in P["phone"]] + [f"旧：手机 {P['old'][0]}"]
    for gname in names:
        Gm = case["geoms"][gname]; rm, cm, bm = map(np.array, (Gm["r_R"], Gm["c_R"], Gm["beta"]))
        pT = case["runs"][f"{gname} | 标定 all5_q"]
        if gname.startswith("旧"):
            UO = case["geoms"]["旧：UIUC 实测几何"]; ru_, cu_, bu_ = map(np.array, (UO["r_R"], UO["c_R"], UO["beta"])); uT_ = case["runs"]["旧：UIUC 实测几何 | 标定 all5_q"]
        else:
            ru_, cu_, bu_, uT_ = ru, cu, bu, uT
        common = np.intersect1d(np.round(rm, 4), np.round(ru_, 4))
        for rng_name, lo, hi in (("0.35–0.85R", 0.35, 0.85), ("全部共有站位", 0.0, 1.01), ("诊断：0.25R 以外的共有站位", 0.25, 1.01)):
            rr = common[(common >= lo - 1e-9) & (common <= hi + 1e-9)]
            dcc = np.array([cm[np.isclose(rm, x)][0] / cu_[np.isclose(ru_, x)][0] - 1 for x in rr])
            dbb = np.array([bm[np.isclose(rm, x)][0] - bu_[np.isclose(ru_, x)][0] for x in rr])
            predT = s["Sc_T"] * dcc.mean() + s["Sb_T"] * dbb.mean(); predQ = s["Sc_Q"] * dcc.mean() + s["Sb_Q"] * dbb.mean()
            d = dict(n_st=int(rr.size), dcc_mean=float(dcc.mean()), dbb_mean=float(dbb.mean()), Sc_T=s["Sc_T"], Sb_T=s["Sb_T"], Sc_Q=s["Sc_Q"], Sb_Q=s["Sb_Q"],
                     pred_dlnCT=float(predT), pred_dlnCQ=float(predQ),
                     direct_dlnCT=pT["mean_lnCT"] - uT_["mean_lnCT"], direct_dlnCQ=pT["mean_lnCQ"] - uT_["mean_lnCQ"])
            if not gname.startswith("旧"):
                d.update(direct_vs_trunc_dlnCT=pT["mean_lnCT"] - tT["mean_lnCT"], direct_vs_trunc_dlnCQ=pT["mean_lnCQ"] - tT["mean_lnCQ"])
            budget[f"{key} | {gname} | {rng_name}"] = d
out["budget"] = budget
oldpc = eb["phone_check"]
bchk = {}
for key, P in PROPS.items():
    for rng_name in ("0.35–0.85R", "全部共有站位"):
        n = budget[f"{key} | 旧：手机 {P['old'][0]} | {rng_name}"]; o = oldpc[f"{key}|{rng_name}"]
        bchk[f"{key}|{rng_name}"] = {k: abs(n[k] - o[k]) for k in ("dcc_mean", "dbb_mean", "pred_dlnCT", "direct_dlnCT", "pred_dlnCQ", "direct_dlnCQ")}
out["checks"]["repro_vs_error_budget_phone_check"] = bchk
print("误差预算复现最大差：", max(max(v.values()) for v in bchk.values()))

# ---- 表 ----
geo_rows, geo_lines = geom_precision.main()
out["geom_precision"] = geo_rows
L = ["## 表 1 几何精度（r/R 0.35–0.85 共 11 站；带符号为手机减参照）\n"] + geo_lines
pct = lambda x: f"{100*x:.1f}%"; sp = lambda x: f"{100*x:+.1f}%"


def run_row(gname, mname, d):
    return (f"| {gname} | {MSHORT[mname]} | {pct(d['ct_err'])} | {sp(d['ct_bias'])} | {sp(d['ct_bias_lo'])} → {sp(d['ct_bias_hi'])} | "
            f"{pct(d['cq_err'])} | {sp(d['cq_bias'])} | {sp(d['cq_bias_lo'])} → {sp(d['cq_bias_hi'])} | {sp(d['rise_meas'])} / {sp(d['rise_model'])} |")


HDR = ["| 几何 | 翼型参数 | C_T 误差中位 | C_T 偏差中位 | C_T 偏差（最低 → 最高转速） | C_Q 误差中位 | C_Q 偏差中位 | C_Q 偏差（最低 → 最高转速） | C_T 升幅 实测 / 程序 |",
       "|---|---|---|---|---|---|---|---|---|"]
for key, P in PROPS.items():
    case = out["cases"][key]; m = case["meas"]
    L += [f"\n## 表 2-{P['title']} 叶素动量结果（UIUC 实测 16 点，{min(m['rpm']):.0f}–{max(m['rpm']):.0f} rpm；误差 = 程序/实测 − 1）\n"] + HDR
    for gname in [f"手机 {k}" for k in P["phone"]] + ["UIUC 实测几何"]:
        for mname in MODELS:
            L.append(run_row(gname, mname, case["runs"][f"{gname} | {mname}"]))
    L += ["", f"诊断行（{P['title']}）：", ""] + HDR
    for gname in [g for g in case["geoms"] if g.startswith("诊断")]:
        for mname in MODELS:
            L.append(run_row(gname, mname, case["runs"][f"{gname} | {mname}"]))

L += ["\n## 表 3 旧几何 → 新几何（手机几何；旧值为本脚本复现、与 phone_geom_uncalibrated/result.json 一致）\n",
      "| 桨 | 翼型参数 | C_T 误差中位 旧 → 新 | C_T 偏差中位 旧 → 新 | C_T 低转速端偏差 旧 → 新 | C_T 高转速端偏差 旧 → 新 | C_Q 误差中位 旧 → 新 | C_Q 偏差中位 旧 → 新 | 程序 C_T 升幅 旧 → 新（实测） |",
      "|---|---|---|---|---|---|---|---|---|"]
for key, P in PROPS.items():
    case = out["cases"][key]
    for mname in MODELS:
        o = case["runs"][f"旧：手机 {P['old'][0]} | {mname}"]; n = case["runs"][f"手机 {P['main']} | {mname}"]
        L.append(f"| {P['title']}（{P['old'][0]} → 10-25 不补帧{'合并' if key=='apcsp_11x5' else ''}） | {MSHORT[mname]} | {pct(o['ct_err'])} → {pct(n['ct_err'])} | {sp(o['ct_bias'])} → {sp(n['ct_bias'])} | "
                 f"{sp(o['ct_bias_lo'])} → {sp(n['ct_bias_lo'])} | {sp(o['ct_bias_hi'])} → {sp(n['ct_bias_hi'])} | {pct(o['cq_err'])} → {pct(n['cq_err'])} | {sp(o['cq_bias'])} → {sp(n['cq_bias'])} | "
                 f"{sp(o['rise_model'])} → {sp(n['rise_model'])}（{sp(n['rise_meas'])}） |")

L += ["\n## 表 4 误差预算：线性预测 对 直接计算（all5_q；Δln C = 手机几何 − UIUC 几何，16 转速点平均；S_c、S_β 取 error_budget B 组该桨值）\n",
      "| 桨 / 几何 | 范围 | δc/c 平均 | δβ 平均 | 线性预测 Δln C_T | 直接 Δln C_T | 差（预测 − 直接） | 线性预测 Δln C_Q | 直接 Δln C_Q | 差（预测 − 直接） | 直接 Δln C_T、C_Q（UIUC 截到手机站位范围后） |",
      "|---|---|---|---|---|---|---|---|---|---|---|"]
for k, d in budget.items():
    key, gname, rng_name = k.split(" | ")
    tr = f"{sp(d['direct_vs_trunc_dlnCT'])}、{sp(d['direct_vs_trunc_dlnCQ'])}" if "direct_vs_trunc_dlnCT" in d else "—"
    L.append(f"| {PROPS[key]['title']} {gname} | {rng_name}（{d['n_st']} 站） | {sp(d['dcc_mean'])} | {d['dbb_mean']:+.2f}° | {sp(d['pred_dlnCT'])} | {sp(d['direct_dlnCT'])} | {100*(d['pred_dlnCT']-d['direct_dlnCT']):+.1f} | "
             f"{sp(d['pred_dlnCQ'])} | {sp(d['direct_dlnCQ'])} | {100*(d['pred_dlnCQ']-d['direct_dlnCQ']):+.1f} | {tr} |")
L += ["", "S_c、S_β（B_uiuc117_meas_T2）：" + "；".join(f"{PROPS[k]['title']} S_c(C_T) {sensB[k]['Sc_T']:.3f}、S_β(C_T) {100*sensB[k]['Sb_T']:.2f}%/°、S_c(C_Q) {sensB[k]['Sc_Q']:.3f}、S_β(C_Q) {100*sensB[k]['Sb_Q']:.2f}%/°" for k in PROPS)]
L += ["", "复现核对：叶素动量 C_T、C_Q 与 phone_geom_uncalibrated/result.json 逐点最大相对差 "
      f"{max(v['max_rel_diff_CT'] for v in chk.values()):.1e}、{max(v['max_rel_diff_CQ'] for v in chk.values()):.1e}；误差预算各量与 error_budget/result.json 最大差 {max(max(v.values()) for v in bchk.values()):.1e}。"]
(HERE / "tables.md").write_text("# 表（run.py 写出）\n\n" + "\n".join(L) + "\n", encoding="utf-8")
out["elapsed_s"] = time.time() - T0
(HERE / "result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print("\n".join(L))

# ---- 图 ----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["PingFang SC", "Heiti SC", "Songti SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
col = {"不标定（QPROP 示例值）": "tab:red", "标定 v2_4p": "tab:green", "标定 all5_q": "tab:blue"}
for j, (key, P) in enumerate(PROPS.items()):
    case = out["cases"][key]
    for i, (coef, ylab) in enumerate((("CT", "推力系数 $C_T$"), ("CQ", "扭矩系数 $C_Q$"))):
        ax = axes[i, j]
        ax.plot(case["meas"]["rpm"], case["meas"][coef], "ko", ms=5, label="UIUC 实测", zorder=5)
        for mname, c in col.items():
            d = case["runs"][f"手机 {P['main']} | {mname}"]
            ax.plot(d["rpm_dense"], d[f"{coef}_dense"], color=c, lw=2.0, label=f"手机几何，{MSHORT[mname]}")
            d = case["runs"][f"UIUC 实测几何 | {mname}"]
            ax.plot(d["rpm_dense"], d[f"{coef}_dense"], color=c, lw=1.2, ls="--", label=f"UIUC 实测几何，{MSHORT[mname]}")
        ax.set_xlabel("转速 (rpm)"); ax.set_ylabel(ylab); ax.grid(alpha=0.3)
        if i == 0:
            ax.set_title(f"{P['title']}（手机几何：{'9-23 正反合并' if key=='apcsp_11x5' else '10-04 反面'}，10-25 不补帧）")
        if i == 0 and j == 0:
            ax.legend(fontsize=7.5, loc="lower right", ncol=2)
        m = np.array(case["meas"][coef]); ax.set_ylim(0.6 * m.min(), 1.25 * m.max())
fig.suptitle("10-25 现行默认几何的叶素动量预测与 UIUC 静态实测（两叶，40 站位；实线手机几何，虚线 UIUC 实测几何）", fontsize=11)
fig.tight_layout()
fig.savefig(HERE / "ct_cq_vs_rpm.png", dpi=150)
print("saved", HERE / "ct_cq_vs_rpm.png", f"用时 {time.time()-T0:.0f}s")
