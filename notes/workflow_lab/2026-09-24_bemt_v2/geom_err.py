"""三份手机量出的几何（APC 11x5 Sport，9-23 正面、反面、正反合并）相对 UIUC 实测几何，换算成静态 CT、CP 差。
做法同 bemt_err.py：UIUC 几何为基准，只把 r/R 0.35–0.85 的站位换成量得值，其余站位用 UIUC。
比较四种模型：粗略脚本（bemt_sensitivity.py 的 polar、bemt，即原 bemt_err.py 的数）、第一版、第二版不标定、第二版标定后。
条件：D = 11 in、两叶、5000 rpm（与 bemt_err.py 相同），另算 3000、6000 rpm。桨毂半径取 APC 11x5-PERF.PE0 的值（与标定时一致）。
输入 compare.json 从 scratchpad 复制到 inputs/（原位置见 REPORT）。输出 geom_err.json、geom_err.md。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from apc_data import REPO, load_apc
from bemt_v2 import FULL, V1, Polar2, solve_one

HERE = Path(__file__).resolve().parent
INP = HERE / "inputs"
FILES = [("正面 21:01", "front3_20260923_210107_compare.json"), ("反面 21:09", "back4_20260923_210941_compare.json"),
         ("正反合并", "merge_fb_compare.json")]
D_IN = 11.0
R = D_IN * 0.0254 / 2
B = 2

# 粗略脚本的 polar 与 bemt（原样取出，与 bemt_err.py 相同）
src = (REPO / "notes/workflow_lab/2026-09-21_propscan_image_depth/bemt_sensitivity.py").read_text(encoding="utf-8")
ns = {"np": np}
exec(src[src.index("def polar("):src.index("ref = None")], ns)
rough_bemt = ns["bemt"]


def geom(st, kc, kb):
    rows = [s for s in st if s.get(kc) is not None and s.get(kb) is not None]
    return (np.array([s["r_R"] for s in rows]), np.array([s[kc] for s in rows]), np.array([s[kb] for s in rows]))


def replaced(st, kc, kb, which="both"):
    r_u, c_u, b_u = geom(st, "c_R_uiuc", "beta_uiuc")
    r_m, c_m, b_m = geom(st, kc, kb)
    c, b = c_u.copy(), b_u.copy()
    sel = (r_u >= 0.35 - 1e-9) & (r_u <= 0.85 + 1e-9)
    if not np.isin(r_u[sel], r_m).all():
        return None
    if which in ("both", "chord"):
        c[sel] = np.interp(r_u[sel], r_m, c_m)
    if which in ("both", "beta"):
        b[sel] = np.interp(r_u[sel], r_m, b_m)
    return r_u, c, b


def main():
    props = {p["prop"]: p for p in load_apc()}
    ap = props["apcsp_11x5"]
    hub = ap["geom"]["hub_r_R"]
    cal = json.loads((HERE / "calib_v2_4p.json").read_text())
    p_cal = Polar2().with_(**cal["full_fit"]["params"])
    models = {
        "粗略脚本": None,
        "第一版": (Polar2(), V1),
        "第二版不标定": (Polar2(), FULL),
        "第二版标定后": (p_cal, FULL),
    }

    def run(model, g, rpm):
        if model == "粗略脚本":
            ct, cp, _ = rough_bemt(*g, B=B, D=2 * R, rpm=rpm)
            return ct, cp
        p, opt = models[model]
        o = solve_one(g[0], g[1], g[2], R, B, rpm, hub, p, opt)
        return o["CT"], o["CP"]

    out, md = {}, []
    for label, fn in FILES:
        st = json.loads((INP / fn).read_text())["stations"]
        base = geom(st, "c_R_uiuc", "beta_uiuc")
        variants = [("两叶平均", replaced(st, "c_R_recon", "beta_recon")),
                    ("A 叶", replaced(st, "c_R_A_sil", "beta_A_sil")),
                    ("B 叶", replaced(st, "c_R_B_sil", "beta_B_sil")),
                    ("只换桨叶角", replaced(st, "c_R_recon", "beta_recon", "beta")),
                    ("只换弦长", replaced(st, "c_R_recon", "beta_recon", "chord")),
                    ("APC 设计几何（同段替换）", replaced(st, "c_R_pe0", "beta_pe0"))]
        out[label] = {}
        for rpm in (5000.0, 3000.0, 6000.0):
            for m in models:
                ref = run(m, base, rpm)
                rec = {"UIUC 几何": dict(CT=ref[0], CP=ref[1])}
                for vn, g in variants:
                    if g is None:
                        rec[vn] = None
                        continue
                    ct, cp = run(m, g, rpm)
                    rec[vn] = dict(CT=ct, CP=cp, dCT=ct / ref[0] - 1, dCP=cp / ref[1] - 1)
                out[label][f"{m}@{int(rpm)}"] = rec
    # 表：5000 rpm，各模型的 CT、CP 差
    md.append("## 手机几何相对 UIUC 几何的 CT、CP 差（5000 rpm，只换 r/R 0.35–0.85）\n")
    md.append("| 几何 | 替换内容 | 粗略脚本 CT / CP | 第一版 CT / CP | 第二版不标定 CT / CP | 第二版标定后 CT / CP |")
    md.append("|---|---|---|---|---|---|")
    for label, _ in FILES:
        for vn in ("两叶平均", "A 叶", "B 叶", "只换桨叶角", "只换弦长", "APC 设计几何（同段替换）"):
            cells = []
            for m in models:
                v = out[label][f"{m}@5000"][vn]
                cells.append("缺站" if v is None else f"{100 * v['dCT']:+.1f}% / {100 * v['dCP']:+.1f}%")
            md.append(f"| {label} | {vn} | " + " | ".join(cells) + " |")
    md.append("\n## 转速的影响（第二版标定后，两叶平均）\n")
    md.append("| 几何 | 3000 rpm CT / CP | 5000 rpm CT / CP | 6000 rpm CT / CP |")
    md.append("|---|---|---|---|")
    for label, _ in FILES:
        cells = []
        for rpm in (3000, 5000, 6000):
            v = out[label][f"第二版标定后@{rpm}"]["两叶平均"]
            cells.append(f"{100 * v['dCT']:+.1f}% / {100 * v['dCP']:+.1f}%")
        md.append(f"| {label} | " + " | ".join(cells) + " |")
    # 绝对值：UIUC 几何与 APC 设计几何（整支）在各模型下相对 UIUC 实测（apcsp_11x5，最接近 5000 rpm 的实测点）
    meas = min(ap["rows"], key=lambda r: abs(r["rpm"] - 5000))
    st = json.loads((INP / FILES[0][1]).read_text())["stations"]
    g_u = geom(st, "c_R_uiuc", "beta_uiuc")
    g_pe0 = (ap["geom"]["r_R"], ap["geom"]["c_R"], ap["geom"]["beta_deg"])
    md.append(f"\n## 绝对值核对：apcsp_11x5，UIUC 实测 {meas['rpm']:.0f} rpm 时 CT {meas['CT']:.4f}、CP {2 * np.pi * meas['CQ']:.4f}\n")
    md.append("| 模型 | UIUC 几何 CT / CP（相对实测） | APC 设计几何（整支） CT / CP（相对实测） |")
    md.append("|---|---|---|")
    absr = {}
    extra = {}
    fold = next(f for f in cal["folds"] if "apcsp_11x5" in f["held_out"])
    extra["第二版标定后（该桨留出的那一折）"] = (Polar2().with_(**fold["params"]), FULL)
    for m in list(models) + list(extra):
        cells = []
        for g in (g_u, g_pe0):
            if m == "粗略脚本":
                ct, cp, _ = rough_bemt(*g, B=B, D=2 * R, rpm=meas["rpm"])
            else:
                p, opt = models[m] if m in models else extra[m]
                o = solve_one(g[0], g[1], g[2], R, B, meas["rpm"], hub, p, opt)
                ct, cp = o["CT"], o["CP"]
            cells.append(f"{ct:.4f} ({100 * (ct / meas['CT'] - 1):+.1f}%) / {cp:.4f} ({100 * (cp / (2 * np.pi * meas['CQ']) - 1):+.1f}%)")
        absr[m] = cells
        md.append(f"| {m} | " + " | ".join(cells) + " |")
    out["_abs_check"] = dict(meas=meas, rows=absr)
    (HERE / "geom_err.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    (HERE / "geom_err.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
