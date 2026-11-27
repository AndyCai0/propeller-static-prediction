"""静态（J=0）叶素动量法：同一套翼型极曲线假设下，比较三套几何算出的推力与功率系数。
目的只是量几何误差对叶素动量法结果的影响，不是预测真实性能；翼型极曲线是粗略假设。"""
import json, sys, numpy as np
from pathlib import Path
c = json.load(open(Path.home() / 'Documents/PropScan/sessions/20260921_231715_rear_prop/out/compare.json'))
st = c['stations']
def geom(kc, kb):
    r = np.array([s['r_R'] for s in st if s.get(kc) is not None and s.get(kb) is not None])
    cc = np.array([s[kc] for s in st if s.get(kc) is not None and s.get(kb) is not None])
    bb = np.array([s[kb] for s in st if s.get(kc) is not None and s.get(kb) is not None])
    return r, cc, bb
G = {'量得（23:17）': geom('c_R_recon', 'beta_recon'), 'UIUC 实测几何': geom('c_R_uiuc', 'beta_uiuc'), 'APC 设计几何': geom('c_R_pe0', 'beta_pe0')}
# 量得几何的外段桨叶角换成 UIUC 的，用来看外段误差占多少
r_m, c_m, b_m = G['量得（23:17）']; r_u, c_u, b_u = G['UIUC 实测几何']
b_fix = b_m.copy(); sel = r_m >= 0.725; b_fix[sel] = np.interp(r_m[sel], r_u, b_u)
G['量得，但 r/R≥0.75 的桨叶角换成 UIUC'] = (r_m, c_m, b_fix)
c_fix = c_m.copy(); c_fix[sel] = np.interp(r_m[sel], r_u, c_u)
G['量得，但 r/R≥0.75 的弦长换成 UIUC'] = (r_m, c_fix, b_m)

def polar(alpha_deg):
    # 粗略的低雷诺数薄翼型：升力线斜率 0.1/度，零升迎角 -3°，最大升力 1.1，之后缓慢下降；阻力 0.015 + 0.02 Cl^2，失速后加大
    a0 = -3.0
    cl_lin = 0.1 * (alpha_deg - a0)
    cl = np.where(cl_lin <= 1.1, cl_lin, 1.1 - 0.02 * (cl_lin - 1.1))
    cl = np.maximum(cl, -0.5)
    cd = 0.015 + 0.02 * cl ** 2 + np.where(cl_lin > 1.1, 0.01 * (cl_lin - 1.1) ** 2, 0.0)
    return cl, cd

def bemt(rR, cR, beta_deg, B=2, D=0.2794, rpm=5000, n_el=200):
    R = D / 2; Om = rpm / 60 * 2 * np.pi
    x = np.linspace(0.15, 1.0, n_el + 1); xm = 0.5 * (x[1:] + x[:-1]); dx = x[1:] - x[:-1]
    cc = np.interp(xm, rR, cR, right=0.0) * R          # 叶尖弦长向 0 收
    bb = np.interp(xm, rR, beta_deg)                    # 最后一站之外取最后一站的值
    r = xm * R; dr = dx * R
    vi = 0.1 * Om * r                                    # 初值
    for _ in range(300):
        phi = np.arctan2(vi, Om * r)
        alpha = bb - np.degrees(phi)
        cl, cd = polar(alpha)
        W2 = vi ** 2 + (Om * r) ** 2
        f = B / 2 * (R - r) / np.maximum(r * np.sin(phi), 1e-6)
        F = 2 / np.pi * np.arccos(np.exp(-np.minimum(f, 50)))
        F = np.maximum(F, 0.05)
        dT_be = 0.5 * W2 * B * cc * (cl * np.cos(phi) - cd * np.sin(phi))     # 单位密度
        vi_new = np.sqrt(np.maximum(dT_be / (4 * np.pi * r * F), 0.0))
        vi = 0.7 * vi + 0.3 * vi_new
    T = np.sum(dT_be * dr)
    dQ = 0.5 * W2 * B * cc * (cl * np.sin(phi) + cd * np.cos(phi)) * r
    Q = np.sum(dQ * dr)
    n = rpm / 60
    CT = T / (n ** 2 * D ** 4); CP = Q * Om / (n ** 3 * D ** 5)
    share_outer = np.sum((dT_be * dr)[xm >= 0.75]) / T
    return CT, CP, share_outer

ref = None
print(f"{'几何':44s} {'CT':>7s} {'CP':>7s}  {'CT 相对 UIUC 几何':>16s} {'CP 相对':>8s}  外 25% 的推力占比")
res = {k: bemt(*v) for k, v in G.items()}
ct_u, cp_u, _ = res['UIUC 实测几何']
for k, (CT, CP, sh) in res.items():
    print(f"{k:44s} {CT:7.4f} {CP:7.4f}  {100*(CT/ct_u-1):+15.1f}% {100*(CP/cp_u-1):+7.1f}%  {100*sh:5.0f}%")
# 敏感度：整支桨叶角统一加减 1°
for d in (-1.0, 1.0):
    CT, CP, _ = bemt(r_u, c_u, b_u + d)
    print(f"UIUC 几何，桨叶角整体 {d:+.0f}°：CT {100*(CT/ct_u-1):+.1f}%，CP {100*(CP/cp_u-1):+.1f}%")
