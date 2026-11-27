"""由 stl_sections.json、stl_twist_check.json、results.json 生成报告用的表格（tables.txt）。不做计算，只整理。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P = lambda v: f"{v * 100:5.1f}%"  # noqa: E731
S = lambda v: f"{v * 100:+5.1f}%"  # noqa: E731


def main():
    L = []
    sec = json.load(open(HERE / "stl_sections.json"))
    tw = json.load(open(HERE / "stl_twist_check.json"))
    L.append(f"STL：顶点 {sec['n_vertices']}、三角面 {sec['n_faces']}；最大半径 {sec['stl_max_radius'] * 1000:.2f} mm（{sec['stl_max_radius_over_R']:.4f}R，R = 114.3 mm）；"
             f"方位角簇数（叶数）{sec['n_blades_found']}；z 范围 {sec['z_range_mm'][0]:.2f} 到 {sec['z_range_mm'][1]:.2f} mm")
    L.append(f"内侧 0.35R 到 0.65R：前缘–后缘连线角 − 压力面直线角 = {tw['offset_le_te_minus_ps_inner']:.2f}°；中弧线直线角 − 前缘–后缘连线角 = {tw['offset_camber_minus_le_te_inner']:.2f}°")
    L.append("")
    L.append("表 X1  表中几何与 STL 截面（STL 角度为局部线性平滑值；压力面、中弧线两种量法已减去内侧的平均差）")
    L.append(f"  {'r/R':>6s} {'表扭转':>6s} {'STL前缘–后缘':>11s} {'逐站值':>6s} {'压力面法':>7s} {'中弧线法':>7s} {'表−STL':>7s} | {'表弦长':>6s} {'STL弦长':>7s} {'弦长差':>7s} | {'螺距(in)':>8s}")
    for c in tw["table_compare"]:
        L.append(f"  {c['r_R']:6.4f} {c['table_twist']:6.2f} {c['le_te_smooth']:11.2f} {c['le_te']:6.2f} {c['ps_plus_offset_smooth']:7.2f} {c['camber_minus_offset_smooth']:7.2f} "
                 f"{c['table_twist'] - c['le_te_smooth']:+7.2f} | {c['table_chord']:6.2f} {c['chord_smooth']:7.2f} {c['table_chord'] / c['chord_smooth'] - 1:+7.1%} | {c['pitch_in']:8.2f}")
    L.append("  螺距 = 2πr·tan(STL 前缘–后缘连线角，平滑)；标称 7 in。")
    L.append("  桨毂附近：r ≤ 9 mm 方位角跨度约 180°（整圆，按 |x| 计），10 mm 起降到 133° 并继续减小，即 r ≈ 10 mm（0.0875R）起分成两叶。")
    r = json.load(open(HERE / "results.json"))
    L.append("")
    m = r["measured"]
    L.append(f"表 X2  XOAR 9x7，{r['main_exp']} 的 {len(m['rpm'])} 个静态点（几何 = STL 核对值；实测按 ρ = 1.2 由推力、扭矩重算）")
    L.append(f"  实测 CT 升幅：首末两点 {S(m['CT_rise']['first_last'])}，按 CT 对 ln(rpm) 的直线拟合 {S(m['CT_rise']['fitted'])}")
    L.append(f"  {'设置':32s} {'CT中位':>7s} {'CT平均':>7s} {'CT带符号':>8s} {'CT范围':>17s} {'CQ中位':>7s} {'CQ平均':>7s} {'CQ带符号':>8s} {'CQ范围':>17s} {'CT升幅(拟合)':>11s} {'≥5000rpm CT/CQ 带符号':>20s}")
    for k, s in r["settings"].items():
        e = s["errors"]; h = s["errors_rpm_ge_5000"]
        L.append(f"  {s['label']:32s} {P(e['CT']['median_abs']):>7s} {P(e['CT']['mean_abs']):>7s} {S(e['CT']['mean_signed']):>8s} {S(e['CT']['min'])} 到 {S(e['CT']['max'])} "
                 f"{P(e['CQ']['median_abs']):>7s} {P(e['CQ']['mean_abs']):>7s} {S(e['CQ']['mean_signed']):>8s} {S(e['CQ']['min'])} 到 {S(e['CQ']['max'])} "
                 f"{S(s['CT_rise']['fitted']):>11s}   {S(h['CT']['mean_signed'])} / {S(h['CQ']['mean_signed'])}")
    L.append("  解处诊断：")
    for k, s in r["settings"].items():
        g = s["diagnostics"]
        L.append(f"    {s['label']:32s} 失速站位比例 {min(g['stalled_fraction_by_rpm']):.2f} 到 {max(g['stalled_fraction_by_rpm']):.2f}；迎角 0.30–0.60R "
                 f"{g['alpha_deg_0.30-0.60'][0]:.1f}° 到 {g['alpha_deg_0.30-0.60'][1]:.1f}°，0.60–0.90R {g['alpha_deg_0.60-0.90'][0]:.1f}° 到 {g['alpha_deg_0.60-0.90'][1]:.1f}°；"
                 f"0.75R 雷诺数 {min(g['Re_075_by_rpm']) / 1e3:.0f} 千到 {max(g['Re_075_by_rpm']) / 1e3:.0f} 千")
    tp = r["table_polar"]
    L.append(f"  自带极曲线：零升迎角 {tp['alpha0_deg']:.2f}°，α0 到 α0+6° 的斜率 {tp['slope_per_rad']:.2f}/rad，cl 峰值 {tp['cl_peak']:.3f}（{tp['alpha_peak_deg']:.0f}°），cd 最小 {tp['cd_min']:.4f}")
    L.append("  各折参数（|误差| 平均，括号内带符号）：")
    for key, fr in r["fold_params"].items():
        L.append(f"    {key}：" + "；".join(f"第 {f['fold'] + 1} 折 CT {P(f['CT_mean_abs'])}（{S(f['CT_mean_signed'])}）CQ {P(f['CQ_mean_abs'])}（{S(f['CQ_mean_signed'])}）" for f in fr))
    L.append("")
    L.append("表 X3  几何敏感性（对 exp_WT；|误差| 平均，括号内带符号）")
    for k, g in r["geometry_sens"].items():
        e = g["errors"]
        L.append(f"  {g['geometry']:10s} {g['setting']:3s} CT {P(e['CT']['mean_abs'])}（{S(e['CT']['mean_signed'])}）  CQ {P(e['CQ']['mean_abs'])}（{S(e['CQ']['mean_signed'])}）  CT 升幅(拟合) {S(g['CT_rise']['fitted'])}")
    L.append("")
    L.append("表 X4  换成其它实测文件（几何 = STL；带符号平均误差 CT / CQ）；实测 CT、CQ 取该文件最高转速的三点平均")
    for fn, v in r["other_exp"].items():
        ct = np.array(v["CT_meas"]); cq = np.array(v["CQ_meas"])
        o = np.argsort([0] * len(ct))
        hi_ct = float(np.mean(ct[-3:])); hi_cq = float(np.nanmean(cq[-3:])) if np.isfinite(cq).any() else float("nan")
        parts = []
        for k, e in v["by_setting"].items():
            parts.append(f"{k} {S(e['CT']['mean_signed'])}" + (f"/{S(e['CQ']['mean_signed'])}" if e["CQ"] else ""))
        L.append(f"  {fn:32s} {v['n']:2d} 点 {v['rpm_range'][0]:.0f}–{v['rpm_range'][1]:.0f} rpm；高转速 CT {hi_ct:.4f} CQ {hi_cq:.5f}；" + "  ".join(parts))
    L.append("")
    L.append("表 X5  数据集自带的计算（只给推力；CT 按 ρ = 1.2 重算，括号内为文件列）")
    for fn, pts in r["dataset_calcs"].items():
        L.append(f"  {fn:20s} " + "，".join(f"{p['rpm']:.0f} rpm {p['CT_rho12']:.4f}（{p['CT_file']:.4f}）" for p in pts[:4]) + (" …" if len(pts) > 4 else ""))
    (HERE / "tables.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
