"""核实 PE0 文件里与截面外形有关的列，并检验 APC 的翼型缩放方式。只读 notes/datasets/。

1. THICKNESS RATIO 的含义：逐站核对 MAX-THICK（英寸）= CHORD（英寸）× THICKNESS RATIO，453 个文件全部站位。
2. 76 支桨的翼型标签与过渡站位（文件尾 AIRFOIL1/AIRFOIL2），求解器 40 个站位上的厚度比分布（按系列、r/R 分档）。
3. 缩放方式检验。PE0 没有弯度列，但有两列由截面外形决定：
   ZHIGH（上表面最高点的 Z 坐标）与 CROSS-SECTION（截面积）。
   设前缘分模线在 Z = RAKE，弦线按 TWIST 倾斜、后缘在前缘之后（Z 更低），上表面在弦线的 +Z 一侧，则
     (ZHIGH − RAKE)/c = max_x [ −x·sinβ + yu(x)·cosβ ]，yu 为单位弦长的上表面。
   叶尖弦长趋于 0 处 ZHIGH = RAKE（例如 10x5E 末站位两者都是 −0.3195），说明两列在同一坐标系。
   用 PE0 标签的翼型、过渡段内按半径线性混合坐标，比较三种假设算出的 (ZHIGH − RAKE)/c 与 PE0 值：
     H1 只缩放厚度（中弧线不变）；H2 整体 y 坐标缩放（弯度随厚度同比放大）；H0 不缩放。
   另比较 CROSS-SECTION /（CHORD × MAX-THICK）与混合后翼型的面积 / 厚度（这一项与缩放方式无关，只检验厚度分布形状与混合比例）。
4. PITCH(PRATHER) 与 PITCH(LE-TE) 换算成角度后的差：只作描述，不据此推弯度（Prather 规的接触方式没有定义）。
输出：pe0_audit.json、pe0_station_thickness.csv、pe0_zhigh.csv、pe0_audit.png。
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT))
sys.path.insert(0, str(HERE))
import sections as S  # noqa: E402
from apc_data import load_apc, PE0_ROOT, G18  # noqa: E402
from bemt_v2 import station_grid  # noqa: E402
sys.path.insert(0, str(G18))
from g18lib import parse_pe0  # noqa: E402

AF = {n: S.read_dat(n) for n in ("e63", "clarky", "naca4412")}
AF_INFO = {n: S.max_thickness(xy) for n, xy in AF.items()}


def zhigh_ratio(xy_unit, beta_rad):
    up, lo, _ = S.split(xy_unit)
    return float(np.max(-up[:, 0] * math.sin(beta_rad) + up[:, 1] * math.cos(beta_rad)))


def parting_frame(xy_unit, beta_rad, n_iter=8):
    """分模线模型：模具沿 Z 向开合，前缘、后缘分模线是截面在旋转方向（Y）上的两个极点。
    PE0 的 TWIST 是这两点连线的角度。求弦线角 θ，使两极点连线的角度等于 β；返回 θ − β（度）、
    以前缘极点为基准的 (ZHIGH − RAKE)/c，以及两极点的距离（单位弦长，对应 PE0 的 CHORD）。"""
    x, y = xy_unit[:, 0], xy_unit[:, 1]
    th = beta_rad
    for _ in range(n_iter):
        Y = -(x * math.cos(th) + y * math.sin(th)); Z = -x * math.sin(th) + y * math.cos(th)
        i, j = int(np.argmax(Y)), int(np.argmin(Y))
        gam = math.atan2(Z[i] - Z[j], Y[i] - Y[j])
        th = th + (beta_rad - gam)
    Y = -(x * math.cos(th) + y * math.sin(th)); Z = -x * math.sin(th) + y * math.cos(th)
    i, j = int(np.argmax(Y)), int(np.argmin(Y))
    L = math.hypot(Y[i] - Y[j], Z[i] - Z[j])
    up, _, ile = S.split(xy_unit)
    zu = -up[:, 0] * math.sin(th) + up[:, 1] * math.cos(th)
    return math.degrees(th - beta_rad), float((zu.max() - Z[i]) / L), L


def section_at(labels, station_in, t_target, mode):
    """PE0 标签 → 该站位的单位弦长坐标。mode：H1 只缩放厚度，H2 整体缩放，H0 不缩放。"""
    (s1, a1, _), (s2, a2, _) = labels[0], labels[-1]
    f = float(S.transition_fraction(station_in, s1, s2))
    A, B = AF[S.PE0_NAME[a1]], AF[S.PE0_NAME[a2]]
    xy = S.blend(A, B, f) if a1 != a2 else S.resample(A)
    info = S.max_thickness(xy)
    k = t_target / info["t"]
    if mode == "H1":
        xy = S.scale_thickness(xy, k)
    elif mode == "H2":
        xy = S.scale_all(xy, k)
    return xy, f, info


def main():
    out = {}
    # 1. 全部 453 个文件：MAX-THICK = CHORD × RATIO
    d_abs, d_rel, n_st, n_files = [], [], 0, 0
    for f in sorted(PE0_ROOT.glob("*.PE0")):
        rec = parse_pe0(f)
        if not rec["table"]:
            continue
        n_files += 1
        for t in rec["table"]:
            if t["chord_in"] <= 0.02:
                continue
            n_st += 1
            pred = t["chord_in"] * t["thickness_ratio"]
            d_abs.append(t["max_thick"] - pred); d_rel.append((t["max_thick"] - pred) / t["max_thick"])
    d_abs, d_rel = np.abs(d_abs), np.abs(d_rel)
    out["maxthick_eq_chord_x_ratio"] = dict(files=n_files, stations_chord_gt_0p02in=n_st, max_abs_diff_in=float(d_abs.max()),
                                            p99_abs_diff_in=float(np.quantile(d_abs, 0.99)), max_rel_diff=float(d_rel.max()),
                                            n_abs_diff_gt_1e_4=int((d_abs > 1.0e-4).sum()))
    print("1.", out["maxthick_eq_chord_x_ratio"], flush=True)
    out["airfoil_coords"] = AF_INFO

    # 2. 76 支桨
    props = load_apc()
    st_rows, z_rows, prather = [], [], []
    labels_by_prop = {}
    for p in props:
        rec = parse_pe0(PE0_ROOT / p["pe0_file"])
        labels = S.pe0_airfoils(PE0_ROOT / p["pe0_file"])
        tab = sorted(rec["table"], key=lambda d: d["station_in"])
        R_in = max(d["station_in"] for d in tab)
        rR = np.array([d["station_in"] / R_in for d in tab]); tr = np.array([d["thickness_ratio"] for d in tab])
        labels_by_prop[p["prop"]] = dict(series=p["series"], R_in=R_in,
                                         labels=[dict(station_in=s, r_R=s / R_in, airfoil=a, note=n) for s, a, n in labels])
        g = p["geom"]
        xs, _, _, _ = station_grid(g["r_R"], g["c_R"], g["beta_deg"], g["R"], g["hub_r_R"], 40)
        t_st = np.interp(xs, rR, tr)
        f_st = S.transition_fraction(xs * R_in, labels[0][0], labels[-1][0])
        for j, (x, t, fr) in enumerate(zip(xs, t_st, f_st)):
            st_rows.append(dict(prop=p["prop"], series=p["series"], D_in=p["D_in"], station=j, r_R=round(float(x), 5),
                                thickness_ratio=round(float(t), 5), airfoil1=labels[0][1], airfoil2=labels[-1][1],
                                airfoil2_fraction=round(float(fr), 4)))
        has_rake = "rake" in rec["cols"]
        for d in tab:
            x = d["station_in"] / R_in
            if not (0.15 <= x <= 0.97) or d["chord_in"] <= 0.05:
                continue
            beta = math.radians(d["twist_deg"])
            if d["pitch_lete"] > 0 and d["pitch_prather"] > 0:
                a_le = math.degrees(math.atan(d["pitch_lete"] / (2 * math.pi * d["station_in"])))
                a_pr = math.degrees(math.atan(d["pitch_prather"] / (2 * math.pi * d["station_in"])))
                prather.append((p["series"], x, a_le - a_pr))
            if not has_rake:
                continue
            meas = (d["zhigh"] - d["rake"]) / d["chord_in"]
            row = dict(prop=p["prop"], series=p["series"], r_R=round(x, 4), chord_in=d["chord_in"], twist_deg=d["twist_deg"],
                       thickness_ratio=d["thickness_ratio"], zr_meas=round(meas, 5),
                       area_ratio_meas=round(d["cross_section"] / (d["chord_in"] * d["max_thick"]), 4) if d["max_thick"] > 0 else "")
            for mode in ("H0", "H1", "H2"):
                xy, fr, info = section_at(labels, d["station_in"], d["thickness_ratio"], mode)
                row[f"zr_{mode}"] = round(zhigh_ratio(xy, beta), 5)
                if mode in ("H1", "H2"):
                    dth, zp, L = parting_frame(xy, beta)
                    row[f"zr_{mode}p"] = round(zp, 5)
                    if mode == "H1":
                        row["chord_line_minus_twist_deg_H1"] = round(dth, 4)
            row["airfoil2_fraction"] = round(fr, 4)
            row["area_ratio_blend"] = round(info["area"] / info["t"], 4)
            z_rows.append(row)
    with open(HERE / "pe0_station_thickness.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(st_rows[0])); w.writeheader(); w.writerows(st_rows)
    with open(HERE / "pe0_zhigh.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(z_rows[0])); w.writeheader(); w.writerows(z_rows)
    out["labels"] = labels_by_prop

    # 厚度比分布（求解器站位）
    T = np.array([r["thickness_ratio"] for r in st_rows]); X = np.array([r["r_R"] for r in st_rows])
    SER = np.array([r["series"] for r in st_rows])
    dist = dict(all=dict(min=float(T.min()), max=float(T.max()), p01=float(np.quantile(T, 0.01)), p05=float(np.quantile(T, 0.05)),
                         p50=float(np.median(T)), p95=float(np.quantile(T, 0.95)), p99=float(np.quantile(T, 0.99)),
                         frac_gt_0p24=float((T > 0.24).mean()), frac_gt_0p30=float((T > 0.30).mean()), frac_lt_0p04=float((T < 0.04).mean())))
    for s in sorted(set(SER)):
        m = SER == s
        dist[s] = {}
        for lo, hi in ((0.0, 0.25), (0.25, 0.35), (0.35, 0.45), (0.45, 0.55), (0.55, 0.7), (0.7, 0.85), (0.85, 1.0)):
            mm = m & (X >= lo) & (X < hi)
            if mm.any():
                dist[s][f"{lo:.2f}-{hi:.2f}"] = dict(n=int(mm.sum()), min=float(T[mm].min()), p50=float(np.median(T[mm])), max=float(T[mm].max()))
    out["station_thickness"] = dist
    print("2.", json.dumps(dist["all"]), flush=True)
    for s in sorted(set(SER)):
        print("  ", s, {k: (v["min"], round(v["p50"], 3), v["max"]) for k, v in dist[s].items()})

    # 3. ZHIGH 检验
    zt = {}
    ZM = np.array([r["zr_meas"] for r in z_rows]); ZS = np.array([r["series"] for r in z_rows]); ZX = np.array([r["r_R"] for r in z_rows])
    for mode in ("H0", "H1", "H2", "H1p", "H2p"):
        ZP = np.array([r[f"zr_{mode}"] for r in z_rows])
        e = ZP - ZM
        zt[mode] = dict(all=dict(n=len(e), median_abs=float(np.median(np.abs(e))), median=float(np.median(e)),
                                 p90_abs=float(np.quantile(np.abs(e), 0.9))))
        for s in sorted(set(ZS)):
            for lo, hi in ((0.15, 0.35), (0.35, 0.55), (0.55, 0.75), (0.75, 0.97)):
                m = (ZS == s) & (ZX >= lo) & (ZX < hi)
                if m.any():
                    zt[mode][f"{s} {lo:.2f}-{hi:.2f}"] = dict(n=int(m.sum()), median_err=float(np.median(e[m])),
                                                              median_abs=float(np.median(np.abs(e[m]))),
                                                              median_meas=float(np.median(ZM[m])), median_pred=float(np.median(ZP[m])))
    AM = np.array([r["area_ratio_meas"] for r in z_rows], float); AB = np.array([r["area_ratio_blend"] for r in z_rows])
    zt["area_ratio"] = dict(median_meas=float(np.nanmedian(AM)), median_pred=float(np.median(AB)),
                            median_abs_diff=float(np.nanmedian(np.abs(AM - AB))), p90_abs_diff=float(np.nanquantile(np.abs(AM - AB), 0.9)),
                            by_series={s: dict(meas=float(np.nanmedian(AM[ZS == s])), pred=float(np.median(AB[ZS == s]))) for s in sorted(set(ZS))})
    out["zhigh_test"] = zt
    DT = np.array([r["chord_line_minus_twist_deg_H1"] for r in z_rows])
    zt["chord_line_minus_twist_deg_H1"] = {f"{s} {lo:.2f}-{hi:.2f}": dict(median=float(np.median(DT[(ZS == s) & (ZX >= lo) & (ZX < hi)])),
                                                                          max=float(np.max(DT[(ZS == s) & (ZX >= lo) & (ZX < hi)])))
                                           for s in sorted(set(ZS)) for lo, hi in ((0.15, 0.35), (0.35, 0.55), (0.55, 0.75), (0.75, 0.97))
                                           if ((ZS == s) & (ZX >= lo) & (ZX < hi)).any()}
    print("3. chord-line minus TWIST (deg), H1 sections:", {k: round(v["median"], 3) for k, v in zt["chord_line_minus_twist_deg_H1"].items()})
    for mode in ("H0", "H1", "H2", "H1p", "H2p"):
        print("3.", mode, json.dumps(zt[mode]["all"]))
        for k, v in zt[mode].items():
            if k != "all":
                print("     ", k, f"n={v['n']} meas {v['median_meas']:.4f} pred {v['median_pred']:.4f} err {v['median_err']:+.4f}")
    print("3. area", json.dumps(zt["area_ratio"]))

    # 4. Prather 与 LE-TE 的角度差
    PR = np.array([v[2] for v in prather]); PS = np.array([v[0] for v in prather]); PX = np.array([v[1] for v in prather])
    out["prather_minus_lete_deg"] = {s: {f"{lo:.2f}-{hi:.2f}": float(np.median(-PR[(PS == s) & (PX >= lo) & (PX < hi)]))
                                         for lo, hi in ((0.15, 0.35), (0.35, 0.55), (0.55, 0.75), (0.75, 0.97))
                                         if ((PS == s) & (PX >= lo) & (PX < hi)).any()} for s in sorted(set(PS))}
    print("4.", out["prather_minus_lete_deg"])
    (HERE / "pe0_audit.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))

    # 图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), dpi=130)
    ax = axes[0, 0]
    for s, c in (("Thin Electric", "#2a78d6"), ("Sport", "#eb6834"), ("Slow Flyer", "#1baf7a")):
        m = SER == s
        ax.scatter(X[m], 100 * T[m], s=4, color=c, alpha=0.5, lw=0, label=s)
    for n, c in (("e63", "#444"), ("clarky", "#999"), ("naca4412", "#777")):
        ax.axhline(100 * AF_INFO[n]["t"], color=c, lw=0.8, ls="--")
        ax.text(0.97, 100 * AF_INFO[n]["t"] + 0.3, n, fontsize=7, ha="right")
    ax.set_xlabel("r/R (solver stations)"); ax.set_ylabel("PE0 thickness ratio, %"); ax.set_ylim(0, 45)
    ax.legend(frameon=False, fontsize=7, markerscale=3); ax.grid(alpha=0.25)
    ax.set_title("PE0 thickness ratio at the 40 solver stations, 76 props", fontsize=9)
    ax = axes[1, 0]
    for s, c in (("Thin Electric", "#2a78d6"), ("Sport", "#eb6834"), ("Slow Flyer", "#1baf7a")):
        m = ZS == s
        ax.scatter(ZX[m], AM[m], s=5, color=c, alpha=0.5, lw=0, label=f"{s}: PE0")
        ax.scatter(ZX[m], AB[m], s=3, color="#444", alpha=0.3, lw=0)
    ax.set_ylim(0.5, 1.1); ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=7, markerscale=3)
    ax.set_xlabel("r/R (PE0 stations)"); ax.set_ylabel("CROSS-SECTION / (CHORD x MAX-THICK)")
    ax.set_title("Section area ratio: PE0 (colour) vs labelled airfoils (grey)", fontsize=9)
    LAB = {"H1": "thickness only scaled (camber kept)", "H2": "whole section scaled (camber x k)",
           "H1p": "thickness only, parting-line datum", "H2p": "whole section, parting-line datum"}
    for row, modes in ((0, ("H1", "H2")), (1, ("H1p", "H2p"))):
        for ax, (s, c) in zip(axes[row, 1:], (("Thin Electric", "#2a78d6"), ("Sport", "#eb6834"))):
            m = ZS == s
            for mode, mk, cc in zip(modes, ("o", "x"), (c, "#444")):
                ZP = np.array([r[f"zr_{mode}"] for r in z_rows])
                ax.scatter(ZX[m], 100 * (ZP[m] - ZM[m]), s=6, marker=mk, color=cc, alpha=0.5, lw=0.6, label=LAB[mode])
            ax.axhline(0, color="#444", lw=0.8); ax.grid(alpha=0.25); ax.set_ylim(-8, 20)
            ax.set_xlabel("r/R (PE0 stations)"); ax.set_ylabel("(ZHIGH - RAKE)/chord: predicted - PE0, % chord")
            ax.set_title(f"{s}: upper-surface height check", fontsize=9); ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(HERE / "pe0_audit.png")


if __name__ == "__main__":
    main()
