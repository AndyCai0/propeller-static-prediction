"""10-04 18:09 会话（APC 11x9，笔帽架高、反面朝上、iPad 标记板）重建几何用叶素动量法算静态 CT、CP，与 UIUC apcsp_11x9 实测 16 个转速点比。
输入 inputs/recon_20261004_180946_11x9_compare.json：流水线 recon_a/sections.csv 换 11x9 参照重比的 compare（会话 meta 型号误填 11x8E，Andy 10-04 定实为 11x9）。
几何：重建原样（站位 0.15–0.95）、重建加 PE0 的 0.95 以外站位、APC PE0 11x9 整支、UIUC 实测几何、UIUC 几何只换 0.35–0.85（与 geom_err.py 同口径）。
模型：第二版标定后（calib_v2_4p.json 全样本参数）；另给该桨留出那一折与不标定的数。
第二段：以 PE0 为基准，分段、分弦长与桨叶角替换成重建值，看差从哪里来（5022 rpm）。输出 bemt_1004_11x9.json 与 bemt_1004_11x9.md。"""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
from apc_data import load_apc
from bemt_v2 import FULL, Polar2, solve_one

HERE = Path(__file__).resolve().parent
st = json.loads((HERE / "inputs/recon_20261004_180946_11x9_compare.json").read_text())["stations"]
ap = {p["prop"]: p for p in load_apc()}["apcsp_11x9"]
hub, R, B = ap["geom"]["hub_r_R"], ap["geom"]["R"], 2
cal = json.loads((HERE / "calib_v2_4p.json").read_text())
p_full = Polar2().with_(**cal["full_fit"]["params"])
p_fold = next(Polar2().with_(**f["params"]) for f in cal["folds"]
              if any((h.get("prop") if isinstance(h, dict) else h) == "apcsp_11x9" for h in f["held_out"]))
r_p, c_p, b_p = (np.array(ap["geom"][k]) for k in ("r_R", "c_R", "beta_deg"))

def geom(kc, kb):
    rows = [s for s in st if s.get(kc) is not None and s.get(kb) is not None]
    return (np.array([s["r_R"] for s in rows]), np.array([s[kc] for s in rows]), np.array([s[kb] for s in rows]))
r_m, c_m, b_m = geom("c_R_recon", "beta_recon")
def replaced(kc, kb):
    r_u, c_u, b_u = geom("c_R_uiuc", "beta_uiuc"); r_x, c_x, b_x = geom(kc, kb)
    c, b = c_u.copy(), b_u.copy(); sel = (r_u >= 0.35 - 1e-9) & (r_u <= 0.85 + 1e-9)
    c[sel] = np.interp(r_u[sel], r_x, c_x); b[sel] = np.interp(r_u[sel], r_x, b_x); return r_u, c, b
tip = r_p > r_m.max() + 1e-9
G = {"重建原样（0.15–0.95）": (r_m, c_m, b_m),
     "重建 + PE0 的 0.95 以外站位": (np.concatenate([r_m, r_p[tip]]), np.concatenate([c_m, c_p[tip]]), np.concatenate([b_m, b_p[tip]])),
     "APC PE0 11x9 整支": (r_p, c_p, b_p),
     "UIUC 实测几何": geom("c_R_uiuc", "beta_uiuc"),
     "UIUC 几何、0.35–0.85 换成重建": replaced("c_R_recon", "beta_recon"),
     "UIUC 几何、0.35–0.85 换成 PE0": replaced("c_R_pe0", "beta_pe0")}
models = {"第二版标定后（全样本参数）": p_full, "第二版标定后（该桨留出的那一折）": p_fold, "第二版不标定": Polar2()}
meas = ap["rows"]
out = {"n_meas": len(meas), "models": {}, "breakdown_5022rpm": {}}
md = ["# 10-04 重建几何（APC 11x9）的叶素动量结果\n", f"UIUC apcsp_11x9 静态实测 {len(meas)} 个转速点（{meas[0]['rpm']:.0f}–{meas[-1]['rpm']:.0f} rpm）；误差 = |程序/实测 − 1| 的中位，偏差 = 程序/实测 − 1 的中位。\n"]
for mname, p in models.items():
    md += [f"\n## {mname}\n", "| 几何 | CT 误差中位 | CT 偏差中位 | CP 误差中位 | CP 偏差中位 | 5022 rpm CT / CP（实测 0.1175 / 0.0726） |", "|---|---|---|---|---|---|"]
    out["models"][mname] = {}
    for gname, g in G.items():
        e_ct, e_cp, b_ct, b_cp, ct5, cp5 = [], [], [], [], None, None
        for r in meas:
            o = solve_one(g[0], g[1], g[2], R, B, r["rpm"], hub, p, FULL)
            cp_meas = r["CQ"] * 2 * math.pi
            e_ct.append(abs(o["CT"] / r["CT"] - 1)); e_cp.append(abs(o["CP"] / cp_meas - 1))
            b_ct.append(o["CT"] / r["CT"] - 1); b_cp.append(o["CP"] / cp_meas - 1)
            if abs(r["rpm"] - 5022) < 1: ct5, cp5 = o["CT"], o["CP"]
        d = dict(ct_err=float(np.median(e_ct)), ct_bias=float(np.median(b_ct)), cp_err=float(np.median(e_cp)), cp_bias=float(np.median(b_cp)), ct_5022=ct5, cp_5022=cp5)
        out["models"][mname][gname] = d
        md.append(f"| {gname} | {100*d['ct_err']:.1f}% | {100*d['ct_bias']:+.1f}% | {100*d['cp_err']:.1f}% | {100*d['cp_bias']:+.1f}% | {ct5:.4f} / {cp5:.4f} |")
# 分解：PE0 为基准，5022 rpm，标定后全样本参数
def run(r, c, b): return solve_one(r, c, b, R, B, 5022, hub, p_full, FULL)
base = run(r_p, c_p, b_p)
md += ["\n## 差从哪里来（PE0 整支为基准，5022 rpm，第二版标定后）\n", "| 替换 | 站数 | CT 相对 PE0 | CP 相对 PE0 |", "|---|---|---|---|"]
def variant(name, lo, hi, what):
    c, b = c_p.copy(), b_p.copy(); sel = (r_p >= lo - 1e-9) & (r_p <= hi + 1e-9) & (r_p >= r_m.min() - 1e-9) & (r_p <= r_m.max() + 1e-9)
    if what in ("both", "chord"): c[sel] = np.interp(r_p[sel], r_m, c_m)
    if what in ("both", "beta"): b[sel] = np.interp(r_p[sel], r_m, b_m)
    o = run(r_p, c, b); d = dict(n=int(sel.sum()), ct=float(o["CT"] / base["CT"] - 1), cp=float(o["CP"] / base["CP"] - 1))
    out["breakdown_5022rpm"][name] = d; md.append(f"| {name} | {d['n']} | {100*d['ct']:+.1f}% | {100*d['cp']:+.1f}% |")
variant("0.15–0.95 弦长与桨叶角都换成重建", 0.15, 0.95, "both")
variant("0.15–0.95 只换弦长", 0.15, 0.95, "chord")
variant("0.15–0.95 只换桨叶角", 0.15, 0.95, "beta")
variant("只换 0.15–0.30", 0.15, 0.30, "both")
variant("只换 0.35–0.85", 0.35, 0.85, "both")
variant("只换 0.90–0.95", 0.90, 0.95, "both")
for gname in ("重建原样（0.15–0.95）", "重建 + PE0 的 0.95 以外站位"):
    o = run(*G[gname]); d = dict(n=None, ct=float(o["CT"] / base["CT"] - 1), cp=float(o["CP"] / base["CP"] - 1))
    out["breakdown_5022rpm"][gname] = d; md.append(f"| {gname} | — | {100*d['ct']:+.1f}% | {100*d['cp']:+.1f}% |")
(HERE / "bemt_1004_11x9.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
(HERE / "bemt_1004_11x9.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
