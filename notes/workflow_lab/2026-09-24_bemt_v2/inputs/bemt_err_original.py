"""几何误差换算成静态叶素动量法的 CT、CP 误差（做法与 DESIGN §13.24 相同：只换 r/R 0.35 到 0.85 的几何，其余站位用 UIUC）。"""
import json, sys, numpy as np
sys.path.insert(0, "notes/workflow_lab/2026-09-21_propscan_image_depth")
src = open("notes/workflow_lab/2026-09-21_propscan_image_depth/bemt_sensitivity.py", encoding="utf-8").read()
# 只取 polar 与 bemt 两个函数
start = src.index("def polar("); end = src.index("ref = None")
ns = {"np": np}; exec(src[start:end], ns)
polar, bemt = ns["polar"], ns["bemt"]

def geom(st, kc, kb):
    rows = [s for s in st if s.get(kc) is not None and s.get(kb) is not None]
    return (np.array([s["r_R"] for s in rows]), np.array([s[kc] for s in rows]), np.array([s[kb] for s in rows]))

def replaced(st, kc, kb):
    """UIUC 几何，只把 0.35 到 0.85 换成 kc/kb。"""
    r_u, c_u, b_u = geom(st, "c_R_uiuc", "beta_uiuc")
    r_m, c_m, b_m = geom(st, kc, kb)
    c, b = c_u.copy(), b_u.copy()
    sel = (r_u >= 0.35 - 1e-9) & (r_u <= 0.85 + 1e-9)
    ok = np.isin(r_u[sel], r_m)
    if not ok.all():
        return None
    c[sel] = np.interp(r_u[sel], r_m, c_m); b[sel] = np.interp(r_u[sel], r_m, b_m)
    return r_u, c, b

for label, path in [("正面 21:01", sys.argv[1]), ("反面 21:09", sys.argv[2]), ("正反合并", sys.argv[3])]:
    d = json.load(open(path)); st = d["stations"]
    ct_u, cp_u, _ = bemt(*geom(st, "c_R_uiuc", "beta_uiuc"))
    ct_p, cp_p, _ = bemt(*replaced(st, "c_R_pe0", "beta_pe0"))
    print(f"== {label}   （UIUC 几何 CT {ct_u:.4f} CP {cp_u:.4f}；APC 设计几何换 0.35–0.85 段：CT {100*(ct_p/ct_u-1):+.1f}% CP {100*(cp_p/cp_u-1):+.1f}%）")
    for name, kc, kb in [("两叶平均", "c_R_recon", "beta_recon"), ("A 叶", "c_R_A_sil", "beta_A_sil"), ("B 叶", "c_R_B_sil", "beta_B_sil")]:
        g = replaced(st, kc, kb)
        if g is None:
            print(f"  {name}: 0.35–0.85 段有缺站"); continue
        CT, CP, _ = bemt(*g)
        print(f"  {name:6s} CT {100*(CT/ct_u-1):+6.1f}%   CP {100*(CP/cp_u-1):+6.1f}%")
    # 只换桨叶角 / 只换弦长
    r_u, c_u, b_u = geom(st, "c_R_uiuc", "beta_uiuc")
    g = replaced(st, "c_R_recon", "beta_recon")
    CT1, CP1, _ = bemt(r_u, c_u, g[2]); CT2, CP2, _ = bemt(r_u, g[1], b_u)
    print(f"  只换桨叶角  CT {100*(CT1/ct_u-1):+6.1f}%   CP {100*(CP1/cp_u-1):+6.1f}%；只换弦长  CT {100*(CT2/ct_u-1):+6.1f}%   CP {100*(CP2/cp_u-1):+6.1f}%")
