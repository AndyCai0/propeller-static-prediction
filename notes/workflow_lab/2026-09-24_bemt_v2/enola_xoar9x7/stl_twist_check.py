"""外侧扭转核对：在 0.55R 到 0.98R 之间每 0.0125R 切一次截面，用三种量法估计弦线角，再做平滑，
判断表中外侧四站都写 18.44° 是否属实。

外侧桨叶薄（厚 1.5 到 2 mm），STL 网格粗，单个截面上"相距最远两点"定出的前缘–后缘连线会有约 ±1° 的跳动，
所以另给两种用到更多点的量法：
  (1) 前缘–后缘连线（与 stl_sections.py 相同）；
  (2) 中弧线直线拟合：把截面沿 (1) 的弦线分 18 段，每段取上下表面中点，10% 到 90% 弦长之间做最小二乘直线，
      直线角 = (1) 的角度 + 拟合斜率对应的角度。中弧线大致对称时，这条直线与弦线平行；
  (3) 压力面直线角（与 stl_sections.py 相同）+ 内侧 0.35R 到 0.65R 上"(1) − (3)"的平均差。
平滑：对每种量法，在每个站位取 ±0.05R 内的站位做线性回归，取该站位处的回归值（只用 r/R ≤ 0.98 的站位，更外侧取 0.98 处的值）；
  (2)(3) 各减去内侧 0.35R 到 0.65R 上与 (1) 的平均差，使三者在内侧对齐。弦长不平滑。
输出：stl_twist_check.json、stl_twist_check.png。
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "enola_ms1101"))
from obj_sections import measure, norm_angle, section, unique_edges  # noqa: E402
from stl_sections import R, load_stl, read_table  # noqa: E402


def camber_fit_angle(pts, m):
    p, q = np.array(m["le_te"][0]), np.array(m["le_te"][1])
    chord = np.linalg.norm(q - p); u = (q - p) / chord; nrm = np.array([-u[1], u[0]])
    xi = (pts - p) @ u / chord; eta = (pts - p) @ nrm
    bins = np.linspace(0.05, 0.95, 19)
    xc, mid = [], []
    for a, b in zip(bins[:-1], bins[1:]):
        k = (xi >= a) & (xi < b)
        if k.sum() >= 2 and eta[k].max() > eta[k].min():
            xc.append(0.5 * (a + b)); mid.append(0.5 * (eta[k].max() + eta[k].min()))
    xc, mid = np.array(xc), np.array(mid)
    sel = (xc >= 0.1) & (xc <= 0.9)
    slope = np.polyfit(xc[sel] * chord, mid[sel], 1)[0]
    return math.degrees(math.atan(slope))


def main():
    V, F = load_stl()
    E = unique_edges(F)
    rho = np.hypot(V[:, 0], V[:, 1])
    xs = np.round(np.r_[np.arange(0.15, 0.9801, 0.0125), 0.985, 0.99, 0.995], 4)
    rows = []
    for x in xs:
        vals = []
        for sign in (+1, -1):
            pts = section(V, E, rho, x * R, sign)
            m = measure(pts)
            a_signed = norm_angle(m["chord_angle_signed_deg"])
            a1 = abs(a_signed)
            a2 = abs(a_signed + camber_fit_angle(pts, m))     # 中弧线直线在弦线坐标里的角度加到带符号的弦线角上
            vals.append((a1, a2, abs(norm_angle(m["ps_line_deg"])), m["chord_mm"], len(pts)))
        v = np.mean(np.array(vals), axis=0)
        rows.append(dict(r_R=float(x), le_te_deg=float(v[0]), camber_fit_deg=float(v[1]), ps_line_deg=float(v[2]), chord_mm=float(v[3]),
                         n_pts=float(v[4])))
    r = np.array([w["r_R"] for w in rows])
    inner = (r >= 0.35) & (r <= 0.65)
    off = float(np.mean([w["le_te_deg"] - w["ps_line_deg"] for w, k in zip(rows, inner) if k]))
    for w in rows:
        w["ps_plus_offset_deg"] = w["ps_line_deg"] + off

    def smooth(key):
        # ±0.05R 内的站位做线性回归；只用 r/R ≤ 0.98 的站位（更外侧是圆弧叶尖，截面形状变化大），更外侧取 0.98 处的回归值
        y = np.array([w[key] for w in rows]); out = []
        use = r <= 0.98 + 1e-9
        for x in r:
            xe = min(x, 0.98)
            k = use & (np.abs(r - xe) <= 0.05 + 1e-9)
            c = np.polyfit(r[k], y[k], 1); out.append(float(np.polyval(c, xe)))
        return np.array(out)
    for key in ("le_te_deg", "camber_fit_deg", "ps_plus_offset_deg"):
        sm = smooth(key)
        for w, s in zip(rows, sm):
            w[key + "_smooth"] = s
    # 弦长不平滑（逐站量得值本身连续）；字段名保留 _smooth 以便后续统一读取
    for w in rows:
        w["chord_mm_smooth"] = w["chord_mm"]
    # 中弧线直线与前缘–后缘连线在内侧的系统差（中弧线最大弯度不在 50% 弦长处时两者不平行）
    off_c = float(np.mean([w["camber_fit_deg"] - w["le_te_deg"] for w, k in zip(rows, inner) if k]))
    for w in rows:
        w["camber_minus_offset_deg_smooth"] = w["camber_fit_deg_smooth"] - off_c
    # 螺距（按弦线角）：P = 2πr·tanβ（英寸）
    for w in rows:
        w["pitch_in_le_te_smooth"] = 2 * math.pi * w["r_R"] * R * math.tan(math.radians(w["le_te_deg_smooth"])) / 0.0254
    tab = read_table()
    table_cmp = []
    for t in tab:
        if t["r_R"] < 0.3:
            continue
        i = int(np.argmin(np.abs(r - t["r_R"])))
        w = rows[i]
        table_cmp.append(dict(r_R=t["r_R"], table_twist=t["twist_deg"], table_chord=t["chord_mm"], near_r_R=w["r_R"],
                              le_te=w["le_te_deg"], le_te_smooth=w["le_te_deg_smooth"], camber_fit_smooth=w["camber_fit_deg_smooth"],
                              ps_plus_offset_smooth=w["ps_plus_offset_deg_smooth"], camber_minus_offset_smooth=w["camber_minus_offset_deg_smooth"],
                              chord_smooth=w["chord_mm_smooth"],
                              pitch_in=w["pitch_in_le_te_smooth"]))
    json.dump(dict(offset_le_te_minus_ps_inner=off, offset_camber_minus_le_te_inner=off_c, rows=rows, table_compare=table_cmp), open(HERE / "stl_twist_check.json", "w"), indent=1,
              ensure_ascii=False)
    print(f"内侧 0.35–0.65R：前缘–后缘连线角 − 压力面直线角 平均 {off:.2f}°；中弧线直线角 − 前缘–后缘连线角 平均 {off_c:.2f}°")
    print(" r/R    LE-TE  平滑 | 中弧线拟合 平滑 | 压力面+差 平滑 | 弦长 平滑 | 螺距(in)")
    for w in rows:
        print(f"{w['r_R']:.4f} {w['le_te_deg']:6.2f} {w['le_te_deg_smooth']:6.2f} | {w['camber_fit_deg']:6.2f} {w['camber_fit_deg_smooth']:6.2f} | "
              f"{w['ps_plus_offset_deg']:6.2f} {w['ps_plus_offset_deg_smooth']:6.2f} | {w['chord_mm']:6.2f} {w['chord_mm_smooth']:6.2f} | {w['pitch_in_le_te_smooth']:5.2f}")
    print("与表比较")
    for c in table_cmp:
        print(f"  表 r/R {c['r_R']:.4f}：表扭转 {c['table_twist']:6.2f}，STL 平滑 LE-TE {c['le_te_smooth']:6.2f}、中弧线 {c['camber_fit_smooth']:6.2f}、"
              f"压力面+差 {c['ps_plus_offset_smooth']:6.2f}、中弧线−差 {c['camber_minus_offset_smooth']:6.2f}；表弦长 {c['table_chord']:5.2f}，STL 平滑 {c['chord_smooth']:5.2f}；螺距 {c['pitch_in']:.2f} in")
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    ax = axs[0]
    ax.plot(r[r <= 0.98], [w["le_te_deg"] for w in rows if w["r_R"] <= 0.98], "o", ms=3, color="C0", label="前缘–后缘连线（逐站）")
    ax.plot(r, [w["le_te_deg_smooth"] for w in rows], "-", color="C0", label="前缘–后缘连线（平滑）")
    ax.plot(r, [w["camber_minus_offset_deg_smooth"] for w in rows], "-", color="C2", label=f"中弧线直线 − {off_c:.2f}°（平滑）")
    ax.plot(r, [w["ps_plus_offset_deg_smooth"] for w in rows], "-", color="C3", label=f"压力面直线 + {off:.2f}°（平滑）")
    ax.plot([t["r_R"] for t in tab if t["r_R"] > 0.1], [t["twist_deg"] for t in tab if t["r_R"] > 0.1], "ks--", ms=5, label="表中扭转")
    for pin in (6.5, 7.0):
        rr = np.linspace(0.3, 0.98, 50)
        ax.plot(rr, np.degrees(np.arctan(pin * 0.0254 / (2 * np.pi * rr * R))), ":", color="gray")
        ax.text(0.97, math.degrees(math.atan(pin * 0.0254 / (2 * math.pi * 0.97 * R))), f"等螺距 {pin} in", fontsize=7, color="gray", ha="right", va="bottom")
    ax.set_xlabel("r/R"); ax.set_ylabel("弦线角 (°)"); ax.grid(alpha=0.3); ax.legend(fontsize=7)
    ax = axs[1]
    ax.plot(r, [w["chord_mm"] for w in rows], "o", ms=3, color="C0", label="STL 弦长")
    ax.plot([t["r_R"] for t in tab if t["r_R"] > 0.1], [t["chord_mm"] for t in tab if t["r_R"] > 0.1], "ks--", ms=5, label="表中弦长")
    ax.set_xlabel("r/R"); ax.set_ylabel("弦长 (mm)"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle("XOAR 9x7：STL 截面与表的扭转、弦长")
    fig.tight_layout(); fig.savefig(HERE / "stl_twist_check.png", dpi=130)


if __name__ == "__main__":
    main()
