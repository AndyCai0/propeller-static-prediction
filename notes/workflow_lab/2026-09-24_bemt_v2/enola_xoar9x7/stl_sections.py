"""在 XOAR9x7.stl 上切圆柱截面，量弦长、弦线角，和 XOAR9x7_blade_definition.csv 比较；数叶数、量桨毂。

做法与 enola_ms1101/obj_sections.py 相同（直接调用它的 section、measure、norm_angle）：
  - STL 为二进制、单位米、58,102 个三角面；旋转轴为 z（z 向只有 −7.0 到 +5.6 mm），两片叶沿 ±x。
    读入后按坐标合并重复顶点（二进制 STL 每个三角形各存一份顶点）。
  - 半径 r 处的截面：跨过圆柱面的三角形边按半径线性插值出交点，展开到 (s = rθ, z)。
  - 弦长 = 截面上相距最远两点的距离；弦线角 = 前缘–后缘连线相对旋转平面的角度；压力面直线角作参考。
  - r/R 用数据集直径 0.2286 m（R = 114.3 mm）；另给按 STL 自身最大半径的换算，用来判断表的 r/R 以哪个半径为准。
输出：stl_sections.csv、stl_sections.json、stl_sections.png。
"""
from __future__ import annotations

import csv
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "enola_ms1101"))
from obj_sections import measure, norm_angle, section, unique_edges  # noqa: E402

ROOT = HERE.parents[3] / "notes/datasets/ENOLA/extracted/BBDD/XOAR/XOAR_9x7"
STL = ROOT / "geometry/XOAR9x7.stl"
TABLE = ROOT / "geometry/XOAR9x7_blade_definition.csv"
D = 0.2286
R = D / 2


def load_stl():
    b = STL.read_bytes()
    n = struct.unpack("<I", b[80:84])[0]
    assert len(b) == 84 + 50 * n, "不是二进制 STL"
    dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    T = np.frombuffer(b, dtype=dt, count=n, offset=84)
    Vr = T["v"].reshape(-1, 3).astype(float)
    key = np.round(Vr / 1e-7).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    V = Vr[first]
    F = inv.reshape(-1, 3)
    return V, F


def read_table():
    """表的第 4 行 r/R 写成 "02625"，按 0.2625 读（与相邻行间距 0.0875 一致）。表头 4 列，第 1 行有 5 个值，多出的一列忽略。"""
    rows = []
    for i, line in enumerate(open(TABLE, encoding="utf-8-sig")):
        p = [v.strip() for v in line.strip().split(",")]
        if i == 0 or not p[0]:
            continue
        rr = p[0]
        fixed = rr == "02625"
        r_R = 0.2625 if fixed else float(rr)
        rows.append(dict(r_R=r_R, chord_mm=float(p[1]) * 1000, twist_deg=float(p[2]), fixed_typo=fixed))
    return rows


def main():
    V, F = load_stl()
    E = unique_edges(F)
    rho = np.hypot(V[:, 0], V[:, 1])
    tab = read_table()
    tab_by = {round(t["r_R"], 4): t for t in tab}
    xs = sorted(set([round(x, 4) for x in np.arange(0.15, 0.981, 0.025)] + [t["r_R"] for t in tab if t["r_R"] > 0.1]))
    out = []
    for x in xs:
        r = x * R
        if r >= rho.max():
            continue
        for sign, name in ((+1, "A"), (-1, "B")):
            pts = section(V, E, rho, r, sign)
            if len(pts) < 8:
                continue
            m = measure(pts)
            ang = norm_angle(m["chord_angle_signed_deg"])
            t = tab_by.get(round(x, 4))
            out.append(dict(r_R=x, blade=name, n_pts=m["n_pts"], chord_mm=m["chord_mm"], chord_line_deg=abs(ang), chord_line_signed=ang,
                            ps_line_deg=abs(norm_angle(m["ps_line_deg"])), thickness_mm=m["thickness_mm"], max_camber_pct=m["max_camber_pct"],
                            table_chord_mm=t["chord_mm"] if t else float("nan"), table_twist_deg=t["twist_deg"] if t else float("nan"),
                            pts=pts))
    with open(HERE / "stl_sections.csv", "w", newline="") as f:
        cols = ["r_R", "blade", "n_pts", "chord_mm", "table_chord_mm", "chord_line_deg", "table_twist_deg", "ps_line_deg",
                "max_camber_pct", "thickness_mm", "chord_line_signed"]
        w = csv.writer(f); w.writerow(cols)
        for row in out:
            w.writerow([row[c] if isinstance(row[c], str) else (f"{row[c]:.4f}" if isinstance(row[c], float) else row[c]) for c in cols])
    summ = []
    for x in sorted({r["r_R"] for r in out}):
        rs = [r for r in out if r["r_R"] == x]
        summ.append(dict(r_R=x, n_blades=len(rs), chord_mm_A=rs[0]["chord_mm"], chord_mm_B=rs[-1]["chord_mm"],
                         chord_mm_mean=float(np.mean([r["chord_mm"] for r in rs])),
                         chord_line_deg_A=rs[0]["chord_line_deg"], chord_line_deg_B=rs[-1]["chord_line_deg"],
                         chord_line_deg_mean=float(np.mean([r["chord_line_deg"] for r in rs])),
                         ps_line_deg_mean=float(np.mean([r["ps_line_deg"] for r in rs])),
                         thickness_mm_mean=float(np.mean([r["thickness_mm"] for r in rs])),
                         max_camber_pct_mean=float(np.mean([r["max_camber_pct"] for r in rs])),
                         table_chord_mm=rs[0]["table_chord_mm"], table_twist_deg=rs[0]["table_twist_deg"],
                         signs=sorted({int(np.sign(r["chord_line_signed"])) for r in rs})))
    # 叶数：r > 30 mm 的顶点按方位角成簇
    far = rho > 0.03
    th = np.degrees(np.arctan2(V[far, 1], V[far, 0]))
    h, _ = np.histogram(th, bins=72, range=(-180, 180))
    occ = (h > 0).astype(int)
    n_clusters = int(np.sum((occ == 1) & (np.roll(occ, 1) == 0)))
    # 桨毂：轴向厚度随半径的变化（每 1 mm 一格）
    hub_bins = []
    for r0 in np.arange(0.0, 0.030, 0.001):
        mm = (rho >= r0) & (rho < r0 + 0.001)
        if mm.any():
            hub_bins.append(dict(r_mm=round(r0 * 1000, 1), z_min_mm=float(V[mm, 2].min() * 1000), z_max_mm=float(V[mm, 2].max() * 1000),
                                 theta_span_deg=float(np.ptp(np.degrees(np.arctan2(V[mm, 1], np.abs(V[mm, 0])))))))
    # 中心孔
    hole_r = float(rho.min())
    res = dict(R_used=R, D_used=D, stl_max_radius=float(rho.max()), stl_max_radius_over_R=float(rho.max() / R),
               n_vertices=int(len(V)), n_faces=int(len(F)), n_blades_found=n_clusters, center_hole_radius_mm=hole_r * 1000,
               z_range_mm=[float(V[:, 2].min() * 1000), float(V[:, 2].max() * 1000)], hub_bins=hub_bins, sections=summ,
               table=tab)
    json.dump(res, open(HERE / "stl_sections.json", "w"), indent=1, ensure_ascii=False)
    print(f"STL 顶点 {len(V)}、三角面 {len(F)}；最大半径 {rho.max()*1000:.2f} mm（R 取 {R*1000:.1f} mm，比值 {rho.max()/R:.4f}）；"
          f"叶数 {n_clusters}；中心孔半径 {hole_r*1000:.2f} mm；z {V[:,2].min()*1000:.2f} 到 {V[:,2].max()*1000:.2f} mm")
    print("  r/R   弦长A  弦长B  表弦长 | 弦线角A 弦线角B 表扭转 | 压力面 厚度 弯度% 符号")
    for s in summ:
        print(f"{s['r_R']:.4f} {s['chord_mm_A']:6.2f} {s['chord_mm_B']:6.2f} {s['table_chord_mm']:6.2f} | {s['chord_line_deg_A']:6.2f} "
              f"{s['chord_line_deg_B']:6.2f} {s['table_twist_deg']:6.2f} | {s['ps_line_deg_mean']:6.2f} {s['thickness_mm_mean']:5.2f} "
              f"{s['max_camber_pct_mean']:5.2f} {s['signs']}")
    print("桨毂附近（半径 mm：z 范围，方位角跨度）")
    for hb in hub_bins:
        print(f"  {hb['r_mm']:5.1f}: z {hb['z_min_mm']:6.2f} 到 {hb['z_max_mm']:6.2f}，θ 跨度 {hb['theta_span_deg']:5.1f}°")
    plot(out, tab_by)


def plot(out, tab_by):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    import matplotlib.pyplot as plt
    show = [0.35, 0.5249, 0.6999, 0.7874, 0.8749, 0.9624]
    fig, axs = plt.subplots(2, 3, figsize=(14, 7))
    for ax, x in zip(axs.flat, show):
        for row in out:
            if abs(row["r_R"] - x) < 1e-6:
                P = row["pts"] * 1000; P = P - P.mean(0)
                ax.plot(P[:, 0], P[:, 1], ".", ms=1.5, color="C0" if row["blade"] == "A" else "C1", label=f"叶 {row['blade']}")
                sg = np.sign(row["chord_line_signed"]) or 1
        t = tab_by.get(round(x, 4))
        if t:
            for ang, ls, lab in ((t["twist_deg"], "k--", f"表中扭转 {t['twist_deg']}°"),):
                a = math.radians(ang); L = t["chord_mm"] / 2
                ax.plot([-L * math.cos(a), L * math.cos(a)], [-L * math.sin(a) * sg, L * math.sin(a) * sg], ls, lw=0.8, label=lab)
        ax.set_aspect("equal"); ax.set_title(f"r/R = {x}"); ax.set_xlabel("切向 s (mm)"); ax.set_ylabel("轴向 z (mm)"); ax.legend(fontsize=7)
    fig.suptitle("XOAR 9x7 STL 截面（r/R 以 D = 0.2286 m 计）与表中扭转")
    fig.tight_layout(); fig.savefig(HERE / "stl_sections.png", dpi=130)


if __name__ == "__main__":
    main()
