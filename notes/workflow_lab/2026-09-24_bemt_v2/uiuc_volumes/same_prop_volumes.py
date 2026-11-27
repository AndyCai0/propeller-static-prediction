"""同一型号在两卷都有静态实测时直接比较（第 1 卷：Brandt 旧支架；第 2 卷：Deters 新支架，整流罩包住扭矩传感器与支杆，
与第 4 卷同一套天平设计，见 P065 第 2 页、P066 第 3 页）。
只读数据文件与 thesis_vs_online.csv（第 1 卷 GWS 9x5 的论文原表值）。输出 same_prop_volumes.json、same_prop_volumes.log（由外壳 tee）。
比较方法：第 2 卷曲线按转速线性插值到第 1 卷的转速点（只取两边重叠的转速范围），逐点求比值，再取平均；
另把两边各自按 ln rpm 做一次线性拟合，在共同转速 3000、4500、6000 rpm 处比较，避免个别点的起伏。
两卷的真实直径：第 1 卷 GWS 9x5 为 9.00 in（Brandt 2005 表 A.1）；第 2 卷三支都是 9.00 in（数据集第 2 卷几何图）。
第 1 卷 APC Sport 9x6、APC 29 Free Flight 9x4 没有几何图，直径按标称 9 in 看待（未核实）。"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
UIUC = REPO / "notes/datasets/UIUC_propDB/UIUC-propDB"
PAIRS = [("gwsdd_9x5", "volume-1/data/gwsdd_9x5_static_jb1002.txt", "volume-2/data/gwsdd_9x5_static_0797rd.txt", "同型号同名；第 1 卷为 Brandt 论文运行 jb1002"),
         ("apcsp_9x6", "volume-1/data/apcsp_9x6_static_2532rd.txt", "volume-2/data/apcsp_9x6_static_0758ga.txt", "同型号同名；第 1 卷为 2007–2008 年测试期"),
         ("apc 9x4 Free Flight", "volume-1/data/apc29ff_9x4_static_2534rd.txt", "volume-2/data/apcff_9x4_static_1016rd.txt",
          "第 1 卷名为 '29 Free Flight 9x4'，第 2 卷名为 'Free Flight 9x4'，是否同一产品未核实")]


def read(p):
    out = []
    for ln in (UIUC / p).read_text(errors="ignore").splitlines():
        f = ln.split()
        if len(f) == 3:
            try:
                out.append([float(x) for x in f])
            except ValueError:
                pass
    a = np.array(out)
    return a[np.argsort(a[:, 0])]


thesis = {}
for r in csv.DictReader(open(HERE / "thesis_vs_online.csv")):
    if r["run"] == "jb1002":
        thesis[float(r["rpm"])] = (float(r["CT_thesis"]), float(r["CP_thesis"]))

res = {}
A9 = math.pi * (9 * 0.0254) ** 2 / 4
for name, f1, f2, note in PAIRS:
    a1, a2 = read(f1), read(f2)
    lo, hi = max(a1[0, 0], a2[0, 0]), min(a1[-1, 0], a2[-1, 0])
    m = (a1[:, 0] >= lo) & (a1[:, 0] <= hi)
    ct2 = np.interp(a1[m, 0], a2[:, 0], a2[:, 1]); cp2 = np.interp(a1[m, 0], a2[:, 0], a2[:, 2])
    rt = a1[m, 1] / ct2; rp = a1[m, 2] / cp2
    fit = {}
    for lab, a in (("v1", a1), ("v2", a2)):
        fit[lab] = [np.polyfit(np.log(a[:, 0]), a[:, k], 1) for k in (1, 2)]
    at = {}
    for rpm in (3000, 4500, 6000):
        if lo <= rpm <= hi:
            v = {lab: [float(np.polyval(fit[lab][k], math.log(rpm))) for k in (0, 1)] for lab in fit}
            at[rpm] = dict(CT_v1=v["v1"][0], CT_v2=v["v2"][0], CP_v1=v["v1"][1], CP_v2=v["v2"][1],
                           CT_ratio=v["v1"][0] / v["v2"][0], CP_ratio=v["v1"][1] / v["v2"][1])
    rec = dict(note=note, file_v1=f1, file_v2=f2, rpm_overlap=[float(lo), float(hi)], n_points=int(m.sum()),
               CT_ratio_v1_over_v2=dict(mean=float(rt.mean()), min=float(rt.min()), max=float(rt.max())),
               CP_ratio_v1_over_v2=dict(mean=float(rp.mean()), min=float(rp.min()), max=float(rp.max())),
               loglin_fit_at=at)
    if name == "gwsdd_9x5" and thesis:
        tr = np.array(sorted(thesis)); tct = np.array([thesis[x][0] for x in tr]); tcp = np.array([thesis[x][1] for x in tr])
        mm = (tr >= a2[0, 0]) & (tr <= a2[-1, 0])
        c2 = np.interp(tr[mm], a2[:, 0], a2[:, 1]); p2 = np.interp(tr[mm], a2[:, 0], a2[:, 2])
        rth = tct[mm] / c2
        rec["thesis_over_v2"] = dict(CT=float(rth.mean()), CP=float((tcp[mm] / p2).mean()), n=int(mm.sum()))
        # 若第 2 卷没有支架阻力，旧支架的总支架阻力（S·CD，静态动量式）
        rec["SCD_total_in2_if_v2_clean"] = float(4 * A9 * (1 - rth.mean()) / 0.0254 ** 2)
    # 第 3 版之后仍比第 2 卷低的部分，按同一静态动量式折成 S·CD（T_v1 = T_v2·(1 − S·CD/(4A))）
    rec["SCD_residual_in2_if_v2_clean"] = float(4 * A9 * (1 - rt.mean()) / 0.0254 ** 2)
    res[name] = rec
    print(f"== {name}（{note}）")
    print(f"   重叠转速 {lo:.0f}–{hi:.0f} rpm，{m.sum()} 点；CT 第 1 卷 / 第 2 卷 = {rt.mean():.4f}（{rt.min():.3f}–{rt.max():.3f}）；"
          f"CP 比 = {rp.mean():.4f}（{rp.min():.3f}–{rp.max():.3f}）")
    for rpm, v in at.items():
        print(f"   ln rpm 线性拟合在 {rpm} rpm：CT {v['CT_v1']:.4f} / {v['CT_v2']:.4f} = {v['CT_ratio']:.4f}；CP {v['CP_v1']:.4f} / {v['CP_v2']:.4f} = {v['CP_ratio']:.4f}")
    if "thesis_over_v2" in rec:
        t = rec["thesis_over_v2"]
        print(f"   Brandt 论文原表（2015 年修正前）/ 第 2 卷：CT {t['CT']:.4f}，CP {t['CP']:.4f}（{t['n']} 点）")
        print(f"   若第 2 卷支架没有阻力：旧支架总 S·CD ≈ {rec['SCD_total_in2_if_v2_clean']:.1f} in²；第 3 版已按 5.96 in² 补回，剩余 ≈ {rec['SCD_residual_in2_if_v2_clean']:.1f} in²")
    else:
        print(f"   若第 2 卷支架没有阻力：第 3 版之后旧支架剩余 S·CD ≈ {rec['SCD_residual_in2_if_v2_clean']:.1f} in²")
ct = np.array([res[k]["CT_ratio_v1_over_v2"]["mean"] for k in res]); cp = np.array([res[k]["CP_ratio_v1_over_v2"]["mean"] for k in res])
print(f"\n三对平均：CT 比 {ct.mean():.4f}（{ct.min():.4f}–{ct.max():.4f}），CP 比 {cp.mean():.4f}（{cp.min():.4f}–{cp.max():.4f}）；只用前两对（同名）：CT {ct[:2].mean():.4f}，CP {cp[:2].mean():.4f}")
res["_summary"] = dict(CT_ratio_mean_3=float(ct.mean()), CP_ratio_mean_3=float(cp.mean()), CT_ratio_mean_2=float(ct[:2].mean()), CP_ratio_mean_2=float(cp[:2].mean()))
(HERE / "same_prop_volumes.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
