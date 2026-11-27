"""在 MS1101.obj 上切圆柱截面，量弦长与桨叶角，和 MS110_blade_definition.csv 比较（任务第 1 项）。

做法：
  - OBJ 单位为米；旋转轴为 z（桨盘在 x-y 平面，z 向厚度只有 ±5 mm），两片叶分别沿 +x、−x。
  - 半径 r 处的截面：取所有跨过圆柱面 ρ = r 的三角形边，按 ρ 线性插值得到交点，
    展开到 (s, z)，s = r·θ 为切向弧长（θ 从该叶自身的方向量起），z 为轴向。这是螺旋桨桨叶角的标准定义截面。
  - 弦长：截面上相距最远的两点（前缘、后缘）间的距离。
  - 弦线角：前缘–后缘连线相对旋转平面（s 轴）的角度 = atan(|Δz|/|Δs|)。
  - 压力面切线角：截面凸包上、位于弦线压力面一侧且跨度最大的那条边的角度（相当于"平底线"），作参考。
  - r/R 用数据集给的直径 0.2794 m，R = 0.1397 m；OBJ 的最大半径 0.14014 m，比它大 0.3%。
输出：obj_sections.csv、obj_sections.png、obj_sections.json。
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from load_obj import load

HERE = Path(__file__).resolve().parent
TABLE = HERE.parents[3] / "notes/datasets/ENOLA/extracted/BBDD/T-Motor/MS1101/geometry/MS110_blade_definition.csv"
R = 0.2794 / 2


def read_table():
    rows = list(csv.DictReader(open(TABLE, encoding="utf-8-sig")))
    return {round(float(r["r/R"]), 3): dict(chord_mm=float(r["chord(mm)"]), twist_deg=float(r["twist(deg)"]),
                                           sweep_deg=float(r["Sweep(deg)"])) for r in rows}


def unique_edges(F):
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    E.sort(axis=1)
    return np.unique(E, axis=0)


def section(V, E, rho, r, blade_sign):
    """返回该叶在半径 r 的截面点 (s, z)，单位 m。blade_sign = +1 取 x > 0 的叶，−1 取 x < 0 的叶。"""
    a, b = E[:, 0], E[:, 1]
    da, db = rho[a] - r, rho[b] - r
    m = (da * db < 0)
    a, b, da, db = a[m], b[m], da[m], db[m]
    t = da / (da - db)
    P = V[a] + (V[b] - V[a]) * t[:, None]
    x, y = P[:, 0] * blade_sign, P[:, 1] * blade_sign
    keep = x > 0
    th = np.arctan2(y[keep], x[keep])
    return np.column_stack([r * th, P[keep, 2]])


def measure(pts):
    """弦长、弦线角、压力面直线角、最大弯度。"""
    hull = ConvexHull(pts)
    H = pts[hull.vertices]
    d = np.linalg.norm(H[:, None, :] - H[None, :, :], axis=2)
    i, j = np.unravel_index(np.argmax(d), d.shape)
    p, q = H[i], H[j]
    if p[0] > q[0]:
        p, q = q, p                                  # p 为 s 较小的一端
    chord = float(np.linalg.norm(q - p))
    ang_chord = math.degrees(math.atan2(q[1] - p[1], q[0] - p[0]))   # 带符号：+ 表示沿 s 增大方向 z 增大
    u = (q - p) / chord
    nrm = np.array([-u[1], u[0]])
    xi = (pts - p) @ u / chord                        # 沿弦向 0..1
    eta = (pts - p) @ nrm                             # 垂直弦线的偏移（m）
    # 每个弦向小段取上、下表面点（该段内离弦线最远的正、负两侧）；中弧线 = 两者平均
    bins = np.linspace(0.05, 0.95, 19)
    xc, up_, lo_ = [], [], []
    for a, b in zip(bins[:-1], bins[1:]):
        m = (xi >= a) & (xi < b)
        if m.sum() >= 2:
            xc.append(0.5 * (a + b)); up_.append(eta[m].max()); lo_.append(eta[m].min())
    xc, up_, lo_ = map(np.asarray, (xc, up_, lo_))
    camb = 0.5 * (up_ + lo_)
    camber = float(np.max(np.abs(camb))) if len(camb) else float("nan")
    # 弯度凹的一侧是压力面：中弧线偏向哪一侧，另一侧就是压力面；取压力面各段点做直线拟合（10%–90% 弦长）
    sgn = 1.0 if np.mean(camb) > 0 else -1.0
    ps_eta = lo_ if sgn > 0 else up_
    sel = (xc >= 0.1) & (xc <= 0.9)
    bslope = float(np.polyfit(xc[sel] * chord, ps_eta[sel], 1)[0]) if sel.sum() >= 3 else float("nan")
    dvec = u + bslope * nrm
    ang_ps = math.degrees(math.atan2(dvec[1], dvec[0]))
    return dict(chord_mm=chord * 1000, chord_angle_signed_deg=ang_chord, thickness_mm=float(eta.max() - eta.min()) * 1000,
                ps_line_deg=ang_ps, max_camber_pct=100 * camber / chord, n_pts=int(len(pts)),
                le_te=[p.tolist(), q.tolist()])


def norm_angle(a):
    """把直线角折到 (−90°, 90°]。"""
    while a > 90:
        a -= 180
    while a <= -90:
        a += 180
    return a


def main():
    V, F = load()
    E = unique_edges(F)
    rho = np.hypot(V[:, 0], V[:, 1])
    tab = read_table()
    xs = [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 1.0, 1.003]
    out = []
    sections = {}
    for x in xs:
        r = x * R
        if r >= rho.max():
            continue
        for sign, name in ((+1, "A"), (-1, "B")):
            pts = section(V, E, rho, r, sign)
            if len(pts) < 8:
                continue
            mres = measure(pts)
            chord_ang = norm_angle(mres["chord_angle_signed_deg"])
            row = dict(r_R=x, blade=name, n_pts=mres["n_pts"], chord_mm=mres["chord_mm"], thickness_mm=mres["thickness_mm"],
                       chord_line_deg=abs(chord_ang), chord_line_signed=chord_ang,
                       ps_line_deg=abs(norm_angle(mres["ps_line_deg"])), max_camber_pct=mres["max_camber_pct"])
            t = tab.get(round(x, 3))
            row["table_chord_mm"] = t["chord_mm"] if t else float("nan")
            row["table_twist_deg"] = t["twist_deg"] if t else float("nan")
            out.append(row)
            sections[f"{x:.3f}_{name}"] = pts
    with open(HERE / "obj_sections.csv", "w", newline="") as f:
        cols = ["r_R", "blade", "n_pts", "chord_mm", "table_chord_mm", "chord_line_deg", "table_twist_deg", "ps_line_deg",
                "max_camber_pct", "thickness_mm", "chord_line_signed"]
        w = csv.writer(f)
        w.writerow(cols)
        for row in out:
            w.writerow([row[c] if isinstance(row[c], str) else (f"{row[c]:.4f}" if isinstance(row[c], float) else row[c]) for c in cols])
    # 两叶平均
    summ = []
    for x in sorted({r["r_R"] for r in out}):
        rs = [r for r in out if r["r_R"] == x]
        summ.append(dict(r_R=x, chord_mm_A=rs[0]["chord_mm"], chord_mm_B=rs[-1]["chord_mm"],
                         chord_mm_mean=float(np.mean([r["chord_mm"] for r in rs])),
                         chord_line_deg_A=rs[0]["chord_line_deg"], chord_line_deg_B=rs[-1]["chord_line_deg"],
                         chord_line_deg_mean=float(np.mean([r["chord_line_deg"] for r in rs])),
                         ps_line_deg_mean=float(np.mean([r["ps_line_deg"] for r in rs])),
                         max_camber_pct_mean=float(np.mean([r["max_camber_pct"] for r in rs])),
                         thickness_mm_mean=float(np.mean([r["thickness_mm"] for r in rs])),
                         table_chord_mm=rs[0]["table_chord_mm"], table_twist_deg=rs[0]["table_twist_deg"],
                         signs=sorted({int(np.sign(r["chord_line_signed"])) for r in rs})))
    # 桨毂：中心是一块 z = ±1.51 mm 的平板；取轴向范围开始超出平板 0.05 mm 的半径作为桨叶根部起点
    zmax_plate = float(V[rho < 0.010, 2].max())
    hub_r = None
    hub_bins = []
    for r0 in np.arange(0.005, 0.030, 0.001):
        m = (rho >= r0) & (rho < r0 + 0.001)
        zr = float(V[m, 2].max())
        hub_bins.append(dict(r_mm=round(r0 * 1000, 1), z_min_mm=float(V[m, 2].min()) * 1000, z_max_mm=zr * 1000))
        if hub_r is None and zr > zmax_plate + 5e-5:
            hub_r = float(r0)
    # 叶数：r > 30 mm 的顶点按方位角分成的簇数（两簇相隔 180°）
    far = rho > 0.03
    th = np.degrees(np.arctan2(V[far, 1], V[far, 0]))
    h, _ = np.histogram(th, bins=36, range=(-180, 180))
    occ = (h > 0).astype(int)
    n_clusters = int(np.sum((occ == 1) & (np.roll(occ, 1) == 0)))
    json.dump(dict(R_used=R, obj_max_radius=float(rho.max()), n_blades_found=n_clusters,
                   hub_plate_zmax_mm=zmax_plate * 1000, hub_radius_m=hub_r, hub_r_R=hub_r / R if hub_r else None,
                   hub_bins=hub_bins, sections=summ),
              open(HERE / "obj_sections.json", "w"), indent=1, ensure_ascii=False)
    print(f"OBJ 最大半径 {rho.max():.5f} m（R 用 {R:.5f}）；叶数（方位角簇）{n_clusters}；桨毂平板 z 上限 {zmax_plate*1000:.2f} mm，"
          f"桨叶根部起点 r = {hub_r*1000:.1f} mm（r/R {hub_r/R:.3f}）")
    print(" r/R   弦长A  弦长B  表弦长 | 弦线角A 弦线角B 表扭转 | 压力面线角 弯度% | 厚度  符号")
    for s in summ:
        print(f"{s['r_R']:.3f} {s['chord_mm_A']:6.2f} {s['chord_mm_B']:6.2f} {s['table_chord_mm']:6.2f} | "
              f"{s['chord_line_deg_A']:6.2f} {s['chord_line_deg_B']:6.2f} {s['table_twist_deg']:6.2f} | {s['ps_line_deg_mean']:6.2f} {s['max_camber_pct_mean']:5.2f} | "
              f"{s['thickness_mm_mean']:5.2f} {s['signs']}")
    # 图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 2, figsize=(11, 7))
    for ax, x in zip(axs.flat, [0.2, 0.5, 0.75, 0.95]):
        for name, col in (("A", "C0"), ("B", "C1")):
            k = f"{x:.3f}_{name}"
            if k in sections:
                P = sections[k] * 1000
                P = P - P.mean(0)
                ax.plot(P[:, 0], P[:, 1], ".", ms=1.5, color=col, label=f"叶 {name}")
        t = tab[round(x, 3)]
        ang = math.radians(t["twist_deg"])
        L = t["chord_mm"] / 2
        ax.plot([-L * math.cos(ang), L * math.cos(ang)], [-L * math.sin(ang) * np.sign(summ[0]["signs"][0] or 1),
                                                       L * math.sin(ang) * np.sign(summ[0]["signs"][0] or 1)], "k--", lw=0.8,
                label=f"表中扭转 {t['twist_deg']}°")
        ax.set_aspect("equal"); ax.set_title(f"r/R = {x}"); ax.set_xlabel("切向 s (mm)"); ax.set_ylabel("轴向 z (mm)")
        ax.legend(fontsize=7)
    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS"]
    fig.tight_layout()
    fig.savefig(HERE / "obj_sections.png", dpi=130)


if __name__ == "__main__":
    import matplotlib
    matplotlib.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    main()
