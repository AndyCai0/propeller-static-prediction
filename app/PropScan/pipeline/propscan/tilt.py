"""整桨相对板面的倾斜（2026-10-03 加；Andy 定翻面时用镀铬笔帽架桨，桨只靠毂孔口架在笔帽顶上，可能歪几度）。

桨系（geometry.align_from_hull、tabletop.shift_prop_frame）：X = 板面法向（推力轴，朝上），Z = 展向（A 叶为正），Y = Z × X。
各站位的截面在 Z = ±r 的平面里取，坐标为 (X, Y)；B 叶的 Y 取了反号，两叶同形时截面坐标相同（silhouette.extract_sections）。

两种倾斜：
- 绕弦向（桨毂处的弦大致沿 Y）：一片叶尖高、一片低。同一 r 上两叶弦中点的 X 差 = 2r·tanγ，所以
  γ = atan((X_A − X_B) / 2r)，各站位取中位数。正值是 A 叶尖高。它对桨叶角、弦长只有二阶影响（γ = 6° 时桨叶角约 0.1°），
  主要影响截面取样范围（低的那片叶尖可能落到取样范围以下）和推力轴的方向。
- 绕展向（绕 Z 转 α，X 转向 Y）：一片叶的桨叶角大 α、另一片小 α。按桨系的取法推得 β_A − β_B = −2s·α（见 DESIGN.md §13.36），
  s 是截面里弦线的斜向（沿推力轴随横向增加为 +1），由桨的旋向和哪一面朝上决定，按各站位两叶的弦线取多数。
  两叶本身不同、桨系原点沿展向偏 δ（β_A − β_B ≈ −2δ·dβ/dr，2026-09-24 查明的原因）也会造成两叶角差，
  所以除了原来的“两叶角差之半的中位数”，另按 (β_A − β_B)/2 = −α − δ·dβ/dr 对 r/R 0.3 到 0.9 的站位最小二乘同时求 α 与 δ，
  dβ/dr 取两叶平均桨叶角随 r 的差分。站位少或 dβ/dr 变化太小时两项分不开，只报中位数的那一个。
这两个数只是估计，不能代替真机核对；倾斜估计默认只写进 compare.json 与日志，不改截面。
"""
from __future__ import annotations

import math

import numpy as np


def rotation(about_chord_deg, about_span_deg):
    """桨系里的旋转矩阵 Rp：先绕 Z（展向）转 about_span_deg（X 转向 Y），再绕 Y 转 about_chord_deg（Z 转向 X，A 叶尖抬高）。
    一支在桨系里“摆正”的桨按 Rp 转过之后，就是倾斜 (about_chord, about_span) 的桨。"""
    g, a = math.radians(about_chord_deg), math.radians(about_span_deg)
    Rz = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
    Ry = np.array([[math.cos(g), 0.0, math.sin(g)], [0.0, 1.0, 0.0], [-math.sin(g), 0.0, math.cos(g)]])
    return Ry @ Rz


def rotate_prop_frame(T_pw, R3, pivot_prop):
    """新桨系坐标 p' = R3 (p − pivot) + pivot，p 是原桨系坐标。返回新的 T_prop_from_world。"""
    T = np.eye(4)
    T[:3, :3] = R3
    T[:3, 3] = np.asarray(pivot_prop, float) - R3 @ np.asarray(pivot_prop, float)
    return T @ np.asarray(T_pw, float)


def estimate(rows, r_range=(0.3, 0.9)):
    """由各站位的截面估计倾斜。rows：silhouette.extract_sections 的结果（要有 chord_mid_x_{A,B}_sil）。返回 dict。"""
    out = {"r_R_range": list(r_range)}
    gam, per, signs = [], [], []
    for r in rows:
        if not (r_range[0] <= r["r_R"] <= r_range[1]):
            continue
        xa, xb = r.get("chord_mid_x_A_sil"), r.get("chord_mid_x_B_sil")
        rec = {"r_R": r["r_R"]}
        if xa is not None and xb is not None and r.get("r_mm"):
            g = math.degrees(math.atan2(xa - xb, 2.0 * r["r_mm"]))
            gam.append(g)
            rec.update({"chord_mid_x_A_mm": xa, "chord_mid_x_B_mm": xb, "about_chord_deg": g})
        ba, bb = r.get("beta_deg_A_sil"), r.get("beta_deg_B_sil")
        if ba is not None and bb is not None:
            rec["half_beta_gap_deg"] = 0.5 * (ba - bb)
        for b in ("A", "B"):
            if r.get(f"chord_slope_sign_{b}_sil") is not None:
                signs.append(r[f"chord_slope_sign_{b}_sil"])
        per.append(rec)
    out["stations"] = per
    out["n_chord"] = len(gam)
    out["about_chord_deg"] = float(np.median(gam)) if gam else None
    out["about_chord_spread_deg"] = float(np.median(np.abs(np.array(gam) - np.median(gam)))) if len(gam) >= 3 else None
    half = [p["half_beta_gap_deg"] for p in per if "half_beta_gap_deg" in p]
    sgn = 1 if sum(signs) >= 0 else -1          # 弦线斜向的多数
    out["chord_slope_sign"] = sgn
    # 绕展向：只按两叶角差之半的中位数（含原点偏差、两叶本身不同）
    out["about_span_deg_median"] = float(-sgn * np.median(half)) if half else None
    out["about_span_deg"] = out["about_span_deg_median"]
    out["about_span_rule"] = "median"
    # 绕展向：与原点沿展向的偏差 δ（桨毂在 +Z 一侧为正，mm）一起拟合
    pts = sorted((r["r_mm"], r["r_R"], 0.5 * (r["beta_deg_A_sil"] + r["beta_deg_B_sil"]), 0.5 * (r["beta_deg_A_sil"] - r["beta_deg_B_sil"]))
                 for r in rows if r.get("beta_deg_A_sil") is not None and r.get("beta_deg_B_sil") is not None and r.get("r_mm"))
    if len(pts) >= 5:
        rr = np.array([p[0] for p in pts])
        rR = np.array([p[1] for p in pts])
        bm = np.array([p[2] for p in pts])
        hh = np.array([p[3] for p in pts])
        dbdr = np.gradient(bm, rr)                                 # 度/mm
        sel = (rR >= r_range[0]) & (rR <= r_range[1])
        if sel.sum() >= 5 and np.ptp(dbdr[sel]) > 0.05:
            A = np.stack([-sgn * np.ones(int(sel.sum())), -dbdr[sel]], axis=1)
            sol, *_ = np.linalg.lstsq(A, hh[sel], rcond=None)
            res = hh[sel] - A @ sol
            out["about_span_fit"] = {"alpha_deg": float(sol[0]), "delta_mm": float(sol[1]),
                                     "residual_rms_deg": float(np.sqrt(np.mean(res ** 2))), "n": int(sel.sum())}
    return out


def describe(t):
    """日志用的一句话。"""
    if t is None:
        return "没有估计"
    parts = []
    if t.get("about_chord_deg") is not None:
        parts.append(f"绕弦向 {t['about_chord_deg']:+.2f}°（A 叶尖高为正；{t['n_chord']} 个站位"
                     + (f"，离散 {t['about_chord_spread_deg']:.2f}°" if t.get("about_chord_spread_deg") is not None else "") + "）")
    if t.get("about_span_deg_median") is not None:
        parts.append(f"绕展向 {t['about_span_deg_median']:+.2f}°（两叶角差之半的中位数，按弦线斜向 {t.get('chord_slope_sign', 1):+d} 定正负）")
    f = t.get("about_span_fit")
    if f:
        parts.append(f"与原点偏差一起拟合：绕展向 {f['alpha_deg']:+.2f}°、原点沿展向偏 {f['delta_mm']:+.2f} mm（残差 {f['residual_rms_deg']:.2f}°）")
    return "；".join(parts) if parts else "站位不够，没有估计"
