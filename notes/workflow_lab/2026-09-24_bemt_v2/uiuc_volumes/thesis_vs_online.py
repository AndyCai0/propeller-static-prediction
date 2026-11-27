"""第 1 卷：Brandt 2005 硕士论文附录 B 的静态表（2015 年支架阻力修正之前）与数据集在线文件（第 3 版，含修正）逐行比较。
只读 PDF 与数据文件。输出 thesis_vs_online.csv（逐行）、thesis_vs_online.json（逐桨汇总）、thesis_vs_online.log。
修正公式（Selig & Ananda 2015，数据集 volume-1/uiuc-props-wind-tunnel-correction-new.pdf 式 5–15）在静态 V = 0 时化为
  T = T'/(1 − S·CD/(4A))，A = πD²/4；于是 S·CD = 4A·(1 − CT_论文/CT_在线)，若修正真按此式做、支架固定，则 S·CD 应不随桨变。"""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

import fitz
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
UIUC = REPO / "notes/datasets/UIUC_propDB/UIUC-propDB"
PDF = UIUC / "volume-1/Brandt_2005_UIUC-MS-Thesis.pdf"

doc = fitz.open(PDF)
lines, page_of = [], []
for i, p in enumerate(doc):
    for ln in p.get_text().splitlines():
        lines.append(ln.strip()); page_of.append(i + 1)

def find(s, start=0):
    for k in range(start, len(lines)):
        if lines[k] == s:
            return k
    raise KeyError(s)

# ---- 表 A.1：真实直径（按表内顺序取"型号 t_hub t_tip Dtrue c75"五元组；品牌、系列按顺序与附录 B 对齐）----
a0 = find("Table A.1: Summary of Propeller Geometry")
a1 = find("Appendix B", a0)
num = re.compile(r"^-?\d+(\.\d+)?$")
tok = [(lines[k], page_of[k]) for k in range(a0 + 1, a1) if lines[k]]
dtrue_seq = []
i = 0
while i < len(tok):
    t = tok[i][0]
    if "×" in t and i + 4 < len(tok) and all(num.match(x[0]) for x in tok[i + 1:i + 5]):
        dtrue_seq.append(dict(desig=t.split()[-1], D_true_in=float(tok[i + 3][0]), c75_in=float(tok[i + 4][0]), pdf_page=tok[i][1]))
        i += 5; continue
    i += 1

# ---- 附录 B：静态表 ----
b0 = find("Tabulated Static Performance Data", a1)
c0 = find("Appendix C", b0)
tables = []
cur = None
for k in range(b0, c0):
    t = lines[k]
    if t.startswith("Run:"):
        hdr = [x for x in lines[max(b0, k - 8):k] if x and not x.startswith("######")]
        figs = [x for x in hdr if x.startswith("Fig")]
        pre = [x for x in hdr if not x.startswith("Fig") and not num.match(x) and not all(num.match(y) for y in x.split())]
        cur = dict(brand=pre[-3] if len(pre) >= 3 else None, style=pre[-2] if len(pre) >= 2 else None,
                   desig=pre[-1], run=t.split(":", 1)[1].strip(), page=page_of[k], rows=[])
        tables.append(cur); continue
    f = t.split()
    if cur is not None and len(f) == 3 and all(num.match(x) for x in f):
        cur["rows"].append(tuple(float(x) for x in f))

# ---- 在线文件：按运行编号匹配 ----
online = {}
for p in (UIUC / "volume-1/data").glob("*_static_*.txt"):
    run = p.stem.split("_static_")[1]
    online[run] = p

def read_static(p):
    out = []
    for ln in p.read_text(errors="ignore").splitlines():
        f = ln.split()
        if len(f) == 3:
            try:
                out.append(tuple(float(x) for x in f))
            except ValueError:
                pass
    return out

assert len(dtrue_seq) == len(tables), (len(dtrue_seq), len(tables))
for a, tb in zip(dtrue_seq, tables):
    assert a["desig"] == tb["desig"], (a, tb["desig"])
    tb["D_true_in"] = a["D_true_in"]; tb["tableA1_pdf_page"] = a["pdf_page"]
rows_out, per = [], []
for tb in tables:
    p = online.get(tb["run"])
    D_in = tb["D_true_in"]
    rec = dict(brand=tb["brand"], style=tb["style"], desig=tb["desig"], run=tb["run"], pdf_page=tb["page"], D_true_in=D_in,
               online_file=p.name if p else None, n_thesis=len(tb["rows"]))
    if p is None:
        per.append(rec); continue
    on = read_static(p)
    onr = np.array([r[0] for r in on]); onct = np.array([r[1] for r in on]); oncp = np.array([r[2] for r in on])
    rat_t, rat_p, same_rpm = [], [], 0
    for rpm, ct, cp in tb["rows"]:
        j = int(np.argmin(abs(onr - rpm)))
        d = abs(onr[j] - rpm)
        if d <= 1.0:
            same_rpm += 1
            ct_on, cp_on = onct[j], oncp[j]
        else:  # 转速对不上时线性插值
            if rpm < onr.min() or rpm > onr.max():
                continue
            o = np.argsort(onr)
            ct_on = float(np.interp(rpm, onr[o], onct[o])); cp_on = float(np.interp(rpm, onr[o], oncp[o]))
        rat_t.append(ct_on / ct); rat_p.append(cp_on / cp)
        rows_out.append(dict(run=tb["run"], desig=tb["desig"], style=tb["style"], brand=tb["brand"], rpm=rpm,
                             CT_thesis=ct, CP_thesis=cp, CT_online=ct_on, CP_online=cp_on, rpm_match=d <= 1.0))
    rt, rp = np.array(rat_t), np.array(rat_p)
    rec.update(n_online=len(on), n_matched=len(rt), n_same_rpm=same_rpm,
               CT_ratio_mean=float(rt.mean()) if len(rt) else None, CT_ratio_min=float(rt.min()) if len(rt) else None,
               CT_ratio_max=float(rt.max()) if len(rt) else None,
               CP_ratio_mean=float(rp.mean()) if len(rp) else None, CP_ratio_absmax_dev=float(abs(rp - 1).max()) if len(rp) else None)
    if D_in and len(rt):
        A = math.pi * (D_in * 0.0254) ** 2 / 4
        rec["SCD_m2_implied"] = float(4 * A * (1 - 1 / rt.mean()))
        rec["SCD_in2_implied"] = rec["SCD_m2_implied"] / 0.0254 ** 2
    per.append(rec)

with open(HERE / "thesis_vs_online.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys())); w.writeheader(); w.writerows(rows_out)
(HERE / "thesis_vs_online.json").write_text(json.dumps(dict(props=per), indent=1, ensure_ascii=False))

print(f"表 A.1 解析到 {len(dtrue_seq)} 支（PDF 第 {dtrue_seq[0]['pdf_page']}–{dtrue_seq[-1]['pdf_page']} 页）；附录 B 静态表 {len(tables)} 个；在线静态文件 {len(online)} 个")
print(f"{'品牌':<16}{'系列':<18}{'型号':<9}{'运行':<8}{'D_true':>7}{'行':>4}{'同转速':>6}{'CT比 均值':>10}{'最小':>7}{'最大':>7}{'CP比':>8}{'S·CD in²':>10}")
for r in per:
    if r.get("CT_ratio_mean") is None:
        print(f"{str(r['brand']):<16}{str(r['style']):<18}{r['desig']:<9}{r['run']:<8}  无在线文件或无重叠")
        continue
    print(f"{str(r['brand']):<16}{str(r['style']):<18}{r['desig']:<9}{r['run']:<8}{(r['D_true_in'] or float('nan')):7.2f}{r['n_matched']:4d}{r['n_same_rpm']:6d}"
          f"{r['CT_ratio_mean']:10.4f}{r['CT_ratio_min']:7.4f}{r['CT_ratio_max']:7.4f}{r['CP_ratio_mean']:8.4f}{r.get('SCD_in2_implied', float('nan')):10.2f}")
ok_all = [r for r in per if r.get("SCD_in2_implied") is not None]
ok = [r for r in ok_all if abs(r["CT_ratio_mean"] - 1) > 1e-6]  # 两支在线值与论文相同（未加修正），不计入 S·CD 统计
s = np.array([r["SCD_in2_implied"] for r in ok]); D = np.array([r["D_true_in"] for r in ok]); cr = np.array([r["CT_ratio_mean"] for r in ok])
print(f"\n有真实直径且在线文件对得上 {len(ok_all)} 支，其中 {len(ok_all) - len(ok)} 支 CT 未变；下面统计其余 {len(ok)} 支：CT 比（在线/论文）中位 {np.median(cr):.4f}，范围 {cr.min():.4f}–{cr.max():.4f}；与 1/D² 的相关 {np.corrcoef(cr - 1, 1 / D**2)[0,1]:+.3f}")
print(f"反推 S·CD 中位 {np.median(s):.2f} in²（{np.median(s)*0.0254**2*1e4:.1f} cm²），四分位 {np.percentile(s,25):.2f}–{np.percentile(s,75):.2f} in²，与 D 的相关 {np.corrcoef(s, D)[0,1]:+.3f}")
# 按直径分组的 CP 比
cp = np.array([r["CP_ratio_mean"] for r in ok_all]); D = np.array([r["D_true_in"] for r in ok_all]); cr = np.array([r["CT_ratio_mean"] for r in ok_all])
for lo, hi in ((0, 10.5), (10.5, 30)):
    m = (D > lo) & (D <= hi)
    print(f"D_true {lo}–{hi} in：{m.sum()} 支，CP 比（在线/论文）{cp[m].min():.4f}–{cp[m].max():.4f}；CT 比 {cr[m].min():.4f}–{cr[m].max():.4f}")
nz = [r for r in ok_all if abs(r["CT_ratio_mean"] - 1) < 1e-6]
print("CT 比恰为 1（在线未加支架阻力修正）的：", [(r["brand"], r["style"], r["desig"], r["run"]) for r in nz])
te = [r for r in ok if r["style"] == "Thin Electric"]
print("薄电动：" + "；".join(f"{r['desig']} D {r['D_true_in']:.2f} CT比 {r['CT_ratio_mean']:.4f} CP比 {r['CP_ratio_mean']:.4f}" for r in te))
