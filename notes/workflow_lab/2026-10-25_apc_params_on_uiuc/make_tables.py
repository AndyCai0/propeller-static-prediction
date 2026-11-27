"""由 result.json 生成 tables.md，由 props_*.csv 画两张图。用法：python3 make_tables.py"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "result.json").read_text())
TAGS = [("a_default", "(a) 默认"), ("b_v2_4p", "(b) v2_4p"), ("c_all5_q", "(c) all5_q"), ("d_T2_cv", "(d) T2 五折自标定")]
COL = {"a_default": "#2a78d6", "b_v2_4p": "#eb6834", "c_all5_q": "#1baf7a", "d_T2_cv": "#eda100"}
pc = lambda x: f"{100 * x:.1f}"  # noqa: E731
sg = lambda x: f"{100 * x:+.1f}"  # noqa: E731
L = []


def grp_table(names, title):
    L.append(f"### {title}\n")
    L.append("| 分组 | 支数 | 参数 | CT 误差中位（Q1–Q3） | CT 偏差中位 | CT 10% 内 | CQ 误差中位（Q1–Q3） | CQ 偏差中位 | CQ 10% 内 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for g in names:
        if g not in R["groups"]:
            continue
        G = R["groups"][g]
        for tag, lab in TAGS:
            ct, cq = G[tag]["CT"], G[tag]["CQ"]
            L.append(f"| {g if tag == 'a_default' else ''} | {G['n'] if tag == 'a_default' else ''} | {lab} | "
                     f"{pc(ct['MAPE']['median'])}（{pc(ct['MAPE']['q1'])}–{pc(ct['MAPE']['q3'])}） | {sg(ct['bias_median'])} | {ct['n_within_10pct']} | "
                     f"{pc(cq['MAPE']['median'])}（{pc(cq['MAPE']['q1'])}–{pc(cq['MAPE']['q3'])}） | {sg(cq['bias_median'])} | {cq['n_within_10pct']} |")
    L.append("")


L.append("# 表格：APC 标定参数直接预测 117 支 UIUC 桨（单位 %，误差为每桨各转速相对误差绝对值的平均，偏差为带符号平均）\n")
L.append(f"由 make_tables.py 从 result.json 生成。117 支桨、{R['n_rows']} 个转速点；几何全用 UIUC 实测（10-13 T2 档）。\n")
grp_table(["全部", "APC", "非 APC"], "表 1 全部、APC、非 APC")
grp_table([f"系列 {s}" for s in ["apce", "apcsp", "apcsf", "gwsdd", "gwssf", "grcp", "mas", "da4002", "kyosho", "其余"]]
          + ["其余中的 APC（apcff、apc29ff）", "其余中的非 APC"], "表 2 按系列")
grp_table(["直径 ≤5 in", "直径 5–8 in", "直径 9–11 in", "直径 ≥12 in", "非 APC 直径 ≤5 in", "非 APC 直径 9–11 in"], "表 3 按直径")
grp_table(["APC 中在 76 支标定集里的", "APC 中不在 76 支标定集里的"], "表 4 APC 34 支按是否在 9-24 的 76 支标定集里")

L.append("### 表 5 逐支配对差（固定参数减 (d) 自标定留出，百分点；中位（Q1 到 Q3）；变差支数/总支数）\n")
L.append("| 分组 | 比较 | CT | CQ |")
L.append("|---|---|---|---|")
for g in ("全部", "APC", "非 APC"):
    for key, lab in (("a_default_minus_d", "(a) − (d)"), ("b_v2_4p_minus_d", "(b) − (d)"), ("c_all5_q_minus_d", "(c) − (d)"), ("c_minus_b", "(c) − (b)")):
        P = R["paired"][g][key]
        cell = lambda k: f"{sg(P[k]['median'])}（{sg(P[k]['q1'])} 到 {sg(P[k]['q3'])}）；{P[k]['n_worse']}/{P[k]['n']}"  # noqa: E731
        L.append(f"| {g if key == 'a_default_minus_d' else ''} | {lab} | {cell('CT')} | {cell('CQ')} |")
L.append("")
L.append("### 表 6 带符号偏差与直径的相关系数\n")
L.append("| 参数 | CT（117 支） | CQ（117 支） | CT（非 APC 83 支） | CQ（非 APC 83 支） |")
L.append("|---|---|---|---|---|")
for tag, lab in TAGS:
    a, b = R["bias_corr_D"][tag], R["bias_corr_D_nonAPC"][tag]
    L.append(f"| {lab} | {a['CT']:+.2f} | {a['CQ']:+.2f} | {b['CT']:+.2f} | {b['CQ']:+.2f} |")
L.append("")

A = R["apc31"]
L.append("### 表 7 31 支同时有 APC 设计几何的桨：几何来源 × 翼型参数\n")
L.append("“10-13 现有”的行直接取 ../2026-10-13_geom_tiers/apc31.csv 与 props_T2.csv；“本次”的行由 run.py 计算。")
L.append("all5_q 留出折 = 每支桨取它在 9-24 re_lift 五折里所在折的参数（该桨不参与该组参数的标定）；全样本 = 76 支一起标定的参数（这 31 支都在里面）。\n")
L.append("| 几何 | 翼型参数 | 来源 | CT 误差中位（Q1–Q3） | CT 偏差中位 | CQ 误差中位（Q1–Q3） | CQ 偏差中位 |")
L.append("|---|---|---|---|---|---|---|")
LAB = {"default": ("默认", "10-13 现有"), "v2fold": ("v2_4p 留出折", "10-13 现有"), "a5fold": ("all5_q 留出折", "本次"),
       "a5full": ("all5_q 全样本", "本次"), "v2full": ("v2_4p 全样本", "本次"), "T2cv": ("117 支 T2 五折自标定留出", "10-13 现有")}
for col in A["summary"]:
    g, st = col.split("_", 1)
    S = A["summary"][col]
    L.append(f"| {'APC 设计' if g == 'apc' else 'UIUC 实测'} | {LAB[st][0]} | {LAB[st][1]} | {pc(S['CT']['MAPE']['median'])}（{pc(S['CT']['MAPE']['q1'])}–{pc(S['CT']['MAPE']['q3'])}） | "
             f"{sg(S['CT']['bias_median'])} | {pc(S['CQ']['MAPE']['median'])}（{pc(S['CQ']['MAPE']['q1'])}–{pc(S['CQ']['MAPE']['q3'])}） | {sg(S['CQ']['bias_median'])} |")
L.append("")
L.append("### 表 8 同一组参数下几何从 APC 设计换成 UIUC 实测，带符号偏差的逐支移动（UIUC 减 APC，百分点）\n")
L.append("| 翼型参数 | CT 移动中位（Q1 到 Q3） | 与桨叶角差相关 | 与弦长差相关 | CQ 移动中位（Q1 到 Q3） | 与桨叶角差相关 | 与弦长差相关 |")
L.append("|---|---|---|---|---|---|---|")
for st, S in A["bias_shift_uiuc_minus_apc"].items():
    c, q = S["CT"], S["CQ"]
    L.append(f"| {LAB[st][0]} | {sg(c['median'])}（{sg(c['q1'])} 到 {sg(c['q3'])}） | {c['corr_dbeta']:+.2f} | {c['corr_dc']:+.2f} | "
             f"{sg(q['median'])}（{sg(q['q1'])} 到 {sg(q['q3'])}） | {q['corr_dbeta']:+.2f} | {q['corr_dc']:+.2f} |")
L.append("")
L.append("### 表 9 所用参数\n")
L.append("| 参数 | 默认 | v2_4p 全样本 | all5_q 全样本 |")
L.append("|---|---|---|---|")
dflt = dict(CLmax=1.2, CD0=0.028, CL0=0.50, CDmax=2.0, re_q=0.0)
for k in ("CLmax", "CD0", "CL0", "CDmax", "re_q"):
    L.append(f"| {k} | {dflt[k]} | {R['params']['b_v2_4p'].get(k, 0.0):.4f} | {R['params']['c_all5_q'].get(k, 0.0):.4f} |")
L.append("")
(HERE / "tables.md").write_text("\n".join(L), encoding="utf-8")

# ---- 图 ----
plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
series = ["apce", "apcsp", "apcsf", "gwsdd", "gwssf", "grcp", "mas", "da4002", "kyosho", "其余"]
fig, axs = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True)
x = np.arange(len(series)); w = 0.2
for ax, k in zip(axs, ("CT", "CQ")):
    for j, (tag, lab) in enumerate(TAGS):
        v = [100 * R["groups"][f"系列 {s}"][tag][k]["MAPE"]["median"] for s in series]
        ax.bar(x + (j - 1.5) * w, v, w * 0.9, color=COL[tag], label=lab)
    ax.set_ylabel(f"{k} 误差中位（%）")
    ax.grid(axis="y", color="#dddddd", lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axs[0].legend(ncol=4, frameon=False, loc="upper left")
axs[1].set_xticks(x); axs[1].set_xticklabels([f"{s}\n{R['groups'][f'系列 {s}']['n']} 支" for s in series])
axs[0].set_title("按系列的逐桨误差中位：三组固定参数与 10-13 五折自标定留出（117 支，UIUC 实测几何）")
fig.tight_layout(); fig.savefig(HERE / "fig_series_mape.png", dpi=150); plt.close(fig)

rows = {tag: list(csv.DictReader(open(HERE / f"props_{tag}.csv"))) for tag, _ in TAGS}
fig, ax = plt.subplots(figsize=(9, 5.5))
for tag, lab in TAGS[:3]:
    D = np.array([float(r["D_in"]) for r in rows[tag]]); b = np.array([100 * float(r["CT_bias"]) for r in rows[tag]])
    apc = np.array([r["is_apc"] == "1" for r in rows[tag]])
    off = {"a_default": -0.15, "b_v2_4p": 0.0, "c_all5_q": 0.15}[tag]
    ax.scatter(D[~apc] + off, b[~apc], s=22, color=COL[tag], alpha=0.75, label=f"{lab}（非 APC，实心）", edgecolor="white", linewidth=0.5)
    ax.scatter(D[apc] + off, b[apc], s=22, facecolor="none", edgecolor=COL[tag], alpha=0.9, label=f"{lab}（APC，空心）")
ax.axhline(0, color="#888888", lw=0.8)
ax.set_xlabel("直径（in）；三组点左右错开 0.15 in 以免重叠"); ax.set_ylabel("CT 带符号偏差（%，预测/实测 − 1 的桨内平均）")
ax.set_title("CT 偏差对直径：APC 标定参数直接用于 117 支 UIUC 桨")
ax.grid(color="#e5e5e5", lw=0.6); ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.legend(frameon=False, fontsize=8, ncol=2)
fig.tight_layout(); fig.savefig(HERE / "fig_ct_bias_vs_D.png", dpi=150); plt.close(fig)
print("ok")
