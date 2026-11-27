"""第 1 步的旁支检查（看数据时发现的，不属于叶尖损失本身）：留出集 CT 偏差与 UIUC 数据卷号、弦长的关系。
只读已有 _props.csv 与 UIUC 静态文件名（apc_data.load_apc 的 rows[*]["file"] 不含卷号，这里按文件名在各卷里查找）。
输出 volume_check.json、volume_check.log（由外壳 tee）。"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P = HERE.parent
REPO = P.parents[2]
UIUC = REPO / "notes/datasets/UIUC_propDB/UIUC-propDB"
sys.path.insert(0, str(P))
from apc_data import load_apc  # noqa: E402

props = load_apc()
names = [p["prop"] for p in props]
vol = {}
for p in props:
    files = sorted({r["file"] for r in p["rows"]})
    vs = sorted({f.parent.parent.name for fn in files for f in UIUC.glob(f"volume-*/data/{fn}")})
    vol[p["prop"]] = "+".join(vs)


def col(path, k):
    rows = {r["prop"]: r for r in csv.DictReader(open(path))}
    return np.array([float(rows[n][k]) for n in names])


D = np.array([p["D_in"] for p in props]); SER = np.array([p["series"] for p in props])
V = np.array([vol[n] for n in names])
c75 = np.array([float(np.interp(0.75, p["geom"]["r_R"], p["geom"]["c_R"])) for p in props])
out = {"volume_by_prop": vol}
for key, path in (("v2_4p", P / "calib_v2_4p_props.csv"), ("all5_q", P / "re_lift/calib_all5_q_props.csv")):
    b = col(path, "CT_bias_heldout")
    tab = {}
    for s in sorted(set(SER)):
        for v in sorted(set(V[SER == s])):
            m = (SER == s) & (V == v)
            tab[f"{s} | {v}"] = dict(n=int(m.sum()), D_range=[float(D[m].min()), float(D[m].max())],
                                    bias_mean=float(b[m].mean()), bias_min=float(b[m].min()), bias_max=float(b[m].max()))
    te = SER == "Thin Electric"
    o = dict(table=tab)
    for lab, m in (("TE_all", te), ("TE_D>=12", te & (D >= 12)), ("TE_D<=11", te & (D <= 11))):
        o[lab] = dict(n=int(m.sum()), r_bias_D=float(np.corrcoef(b[m], D[m])[0, 1]))
    m = te & (D >= 12)
    v1 = m & (V == "volume-1"); v4 = m & (V == "volume-4")
    o["TE_D>=12_by_volume"] = {"volume-1": dict(n=int(v1.sum()), props=[names[i] for i in np.where(v1)[0]], bias_mean=float(b[v1].mean()) if v1.any() else None),
                               "volume-4": dict(n=int(v4.sum()), bias_mean=float(b[v4].mean()) if v4.any() else None)}
    # 薄电动内：偏差对直径、c(0.75R)/R 的偏相关
    def pc(a, bb, cc):
        ra = a - np.polyval(np.polyfit(cc, a, 1), cc); rb = bb - np.polyval(np.polyfit(cc, bb, 1), cc)
        return float(np.corrcoef(ra, rb)[0, 1])
    o["TE_partial"] = dict(r_bias_D=float(np.corrcoef(b[te], D[te])[0, 1]), r_bias_c75=float(np.corrcoef(b[te], c75[te])[0, 1]),
                           partial_bias_D_given_c75=pc(b[te], D[te], c75[te]), partial_bias_c75_given_D=pc(b[te], c75[te], D[te]))
    # 卷号（volume-4 = 1）与 c(0.75R)/R、直径互相控制后的偏相关（薄电动 34 支）
    v4 = (V == "volume-4").astype(float)
    o["TE_partial_volume"] = dict(r_bias_vol4=float(np.corrcoef(b[te], v4[te])[0, 1]),
                                  partial_bias_vol4_given_c75=pc(b[te], v4[te], c75[te]), partial_bias_c75_given_vol4=pc(b[te], c75[te], v4[te]),
                                  partial_bias_vol4_given_D=pc(b[te], v4[te], D[te]), partial_bias_D_given_vol4=pc(b[te], D[te], v4[te]))
    # 同样 c(0.75R)/R ≈ 0.108（14 英寸以上）时两卷的偏差
    same_c = te & (c75 < 0.1105)
    o["TE_c75_about_0.108"] = {v: dict(n=int((same_c & (V == v)).sum()), props=[names[i] for i in np.where(same_c & (V == v))[0]],
                                       bias=[round(float(b[i]), 4) for i in np.where(same_c & (V == v))[0]],
                                       bias_mean=float(b[same_c & (V == v)].mean()) if (same_c & (V == v)).any() else None)
                               for v in ("volume-1", "volume-4")}
    # 薄电动内、只看 volume-4 与 volume-1 各自与直径的相关
    for v in ("volume-1", "volume-4"):
        m = te & (V == v)
        if m.sum() >= 4:
            o[f"TE_{v}_r_bias_D"] = dict(n=int(m.sum()), r=float(np.corrcoef(b[m], D[m])[0, 1]),
                                         D_range=[float(D[m].min()), float(D[m].max())])
    out[key] = o
    print(f"== {key}")
    for k, t in tab.items():
        print(f"  {k:<32} n {t['n']:2d}  D {t['D_range'][0]:4.1f}–{t['D_range'][1]:4.1f}  偏差均值 {100*t['bias_mean']:+6.1f}%  范围 {100*t['bias_min']:+6.1f} 到 {100*t['bias_max']:+6.1f}%")
    print(f"  薄电动 ≥12 英寸：volume-1 {o['TE_D>=12_by_volume']['volume-1']}；volume-4 {o['TE_D>=12_by_volume']['volume-4']}")
    print(f"  薄电动内偏相关：{o['TE_partial']}")
    print(f"  薄电动内卷号的偏相关：{o['TE_partial_volume']}")
    print(f"  c(0.75R)/R < 0.1105 的薄电动：{o['TE_c75_about_0.108']}")
    for v in ("volume-1", "volume-4"):
        if f"TE_{v}_r_bias_D" in o:
            print(f"  薄电动 {v}：{o[f'TE_{v}_r_bias_D']}")
(HERE / "volume_check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
