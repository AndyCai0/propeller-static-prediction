#!/usr/bin/env python3
"""incremental_reconstruct.py 的结果整理：收敛曲线、最终结果与事后一次性算的逐站对照、用时表。

用法：
  incremental_analyse.py <增量输出目录> --batch <reconstruct_tabletop 的输出目录> --out <结果目录> [--label front]
写出：<label>_timeline.csv、<label>_convergence.png、<label>_station_convergence.png、<label>_vs_batch.csv、
<label>_summary.json、<label>_tables.md（REPORT.md 用的表）。
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

BAND = (0.35, 0.85)
C_BLUE, C_ORANGE, C_GREY, C_INK, C_INK2 = "#2a78d6", "#eb6834", "#8a8984", "#0b0b0b", "#52514e"


def load_timeline(d):
    rows = [json.loads(l) for l in open(Path(d) / "timeline.jsonl")]
    inc = [r for r in rows if not r.get("strict")]
    strict = [r for r in rows if r.get("strict")]
    return inc, strict


def stations_of(compare):
    return {f"{s['r_R']:.2f}": s for s in compare["stations"]}


def in_band(key):
    x = float(key)
    return BAND[0] - 1e-9 <= x <= BAND[1] + 1e-9


def settle_time(ts, vals, final, thr, rel=False):
    """最早的时刻：从这一刻起每次输出与最终值之差都小于 thr（rel 时按相对差）。没有值的输出算不满足。"""
    ok = []
    for v in vals:
        if v is None or final is None:
            ok.append(False)
            continue
        d = abs(v - final) / abs(final) if rel else abs(v - final)
        ok.append(d < thr)
    t_settle = None
    for i in range(len(ts) - 1, -1, -1):
        if not ok[i]:
            break
        t_settle = ts[i]
    return t_settle


def fmt(x, nd=4):
    return "" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("inc_dir")
    ap.add_argument("--batch", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="front")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    L = a.label
    inc, strict = load_timeline(a.inc_dir)
    batch = json.loads((Path(a.batch) / "compare.json").read_text())
    fin = json.loads((Path(a.inc_dir) / "final" / "compare.json").read_text())
    strict_c = json.loads((Path(a.inc_dir) / "strict" / "compare.json").read_text()) if (Path(a.inc_dir) / "strict" / "compare.json").exists() else None

    # ---------------- 时间线
    sec = [r for r in inc if r.get("summary")]
    ts = [r["t_capture_s"] for r in sec]
    series = {
        "cR_uiuc_pct": [100 * r["summary"]["cR_uiuc"] if r["summary"]["cR_uiuc"] is not None else None for r in sec],
        "beta_uiuc_deg": [r["summary"]["beta_uiuc"] for r in sec],
        "cR_pe0_pct": [100 * r["summary"]["cR_pe0"] if r["summary"]["cR_pe0"] is not None else None for r in sec],
        "beta_pe0_deg": [r["summary"]["beta_pe0"] for r in sec],
        "n_reliable": [r["summary"]["n_reliable"] for r in sec],
        "diameter_in": [r["summary"]["diameter_in"] for r in sec],
        "n_views": [r["summary"]["n_views"] for r in sec],
    }
    with open(out / f"{L}_timeline.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_capture_s", "n_frames", "stage", "n_board", "inset_mm", "height_used_mm", "support_radius_mm", "n_selected",
                    "n_views_after_filters", "n_new_views", "cR_uiuc_pct", "beta_uiuc_deg", "cR_pe0_pct", "beta_pe0_deg", "n_reliable",
                    "diameter_in", "output_seconds"])
        for r in inc:
            s = r.get("summary") or {}
            w.writerow([r["t_capture_s"], r["n_frames"], r.get("stage"), r.get("n_board"), fmt(r.get("inset_mm")),
                        fmt((r.get("height") or {}).get("used"), 1), fmt(r.get("support_radius_mm"), 1),
                        (r.get("selection") or {}).get("n_selected"), (r.get("views") or {}).get("n_after_filters"),
                        (r.get("views") or {}).get("n_new_or_recomputed"),
                        fmt(100 * s["cR_uiuc"] if s.get("cR_uiuc") is not None else None, 3), fmt(s.get("beta_uiuc"), 3),
                        fmt(100 * s["cR_pe0"] if s.get("cR_pe0") is not None else None, 3), fmt(s.get("beta_pe0"), 3),
                        s.get("n_reliable"), fmt(s.get("diameter_in"), 4), fmt(r["output_seconds"], 1)])
    finals = {k: (v[-1] if v else None) for k, v in series.items()}
    settle = {
        "cR_uiuc_within_0.5pp": settle_time(ts, series["cR_uiuc_pct"], finals["cR_uiuc_pct"], 0.5),
        "beta_uiuc_within_0.2deg": settle_time(ts, series["beta_uiuc_deg"], finals["beta_uiuc_deg"], 0.2),
        "cR_pe0_within_0.5pp": settle_time(ts, series["cR_pe0_pct"], finals["cR_pe0_pct"], 0.5),
        "beta_pe0_within_0.2deg": settle_time(ts, series["beta_pe0_deg"], finals["beta_pe0_deg"], 0.2),
        "diameter_within_0.5pct": settle_time(ts, series["diameter_in"], finals["diameter_in"], 0.005, rel=True),
        "n_reliable_equal": settle_time(ts, series["n_reliable"], finals["n_reliable"], 0.5),
    }
    # 逐站：各站 c/R 相对差、β 差的最大值（r/R 0.35–0.85）
    fst = sec[-1]["summary"]["stations"] if sec else {}
    st_c, st_b = [], []
    for r in sec:
        dc, db = [], []
        for key, v in r["summary"]["stations"].items():
            if not in_band(key):
                continue
            f = fst.get(key, {})
            if v["c_R"] is None or f.get("c_R") is None:
                dc.append(np.inf)
            else:
                dc.append(abs(v["c_R"] - f["c_R"]) / f["c_R"])
            if v["beta"] is None or f.get("beta") is None:
                db.append(np.inf)
            else:
                db.append(abs(v["beta"] - f["beta"]))
        st_c.append(100 * max(dc) if dc else None)
        st_b.append(max(db) if db else None)
    settle["all_stations_cR_within_0.5pct"] = settle_time(ts, st_c, 0.0, 0.5)
    settle["all_stations_beta_within_0.2deg"] = settle_time(ts, st_b, 0.0, 0.2)
    first_frame = next((r["t_capture_s"] for r in sec), None)

    # ---------------- 图：四个量随采集时间
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c9c8c2", "axes.labelcolor": C_INK2, "xtick.color": C_INK2,
                         "ytick.color": C_INK2, "axes.titlecolor": C_INK, "axes.titlesize": 9.5})
    bs = batch["summary"]
    bvals = {"cR_uiuc_pct": 100 * bs["vs_uiuc"]["cR_median_abs_relerr"], "beta_uiuc_deg": bs["vs_uiuc"]["beta_median_abs_diff_deg"],
             "n_reliable": bs["ab_quality"]["n_reliable_stations"], "diameter_in": batch["meta"]["diameter_in"]}
    panels = [("cR_uiuc_pct", "c/R median |rel. error| vs UIUC (%)", 0.5, False),
              ("beta_uiuc_deg", "beta median |diff| vs UIUC (deg)", 0.2, False),
              ("n_reliable", "reliable stations (of 11, r/R 0.35-0.85)", None, False),
              ("diameter_in", "measured diameter (in)", 0.005, True)]
    fig, axes = plt.subplots(4, 1, figsize=(7.2, 8.6), sharex=True, constrained_layout=True)
    for ax, (key, title, thr, rel) in zip(axes, panels):
        vals = np.array([np.nan if v is None else v for v in series[key]], float)
        fv = finals[key]
        if thr is not None and fv is not None:
            half = thr * abs(fv) if rel else thr
            ax.axhspan(fv - half, fv + half, color="#e9e8e3", lw=0, zorder=0)
        if fv is not None:
            ax.axhline(fv, color=C_GREY, lw=1, ls="--", zorder=1)
        ax.plot(ts, vals, "-", color=C_BLUE, lw=2, zorder=2)
        ax.plot(ts, vals, "o", color=C_BLUE, ms=3.5, mec="white", mew=0.8, zorder=3)
        ax.plot([ts[-1]], [bvals[key]], "D", color=C_ORANGE, ms=7, mec="white", mew=1, zorder=4)
        ax.set_title(title, loc="left")
        ax.grid(True, axis="y", color="#ecebe6", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        st = settle.get({"cR_uiuc_pct": "cR_uiuc_within_0.5pp", "beta_uiuc_deg": "beta_uiuc_within_0.2deg",
                         "n_reliable": "n_reliable_equal", "diameter_in": "diameter_within_0.5pct"}[key])
        if st is not None:
            ax.axvline(st, color=C_INK2, lw=0.8, ls=":")
            ax.annotate(f"within band from {st:.0f} s", xy=(st, 1), xycoords=("data", "axes fraction"), xytext=(3, -10),
                        textcoords="offset points", fontsize=8, color=C_INK2)
        if key == "n_reliable":
            ax.set_ylim(-0.5, 11.5)
    axes[-1].set_xlabel("capture time (s)")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=C_BLUE, lw=2, marker="o", ms=4, label="incremental estimate at each output"),
               Line2D([], [], color=C_GREY, lw=1, ls="--", label="incremental final value (shaded: +/-0.5 pp, 0.2 deg, 0.5 %)"),
               Line2D([], [], color=C_ORANGE, lw=0, marker="D", ms=6, label="batch (reconstruct_tabletop.py)")]
    axes[0].legend(handles=handles, loc="upper right", frameon=False, fontsize=7.5)
    fig.suptitle(f"{L}: incremental reconstruction vs capture time", fontsize=10.5, color=C_INK)
    fig.savefig(out / f"{L}_convergence.png", dpi=150)
    plt.close(fig)

    # ---------------- 图：逐站与最终值之差的最大值
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.8), sharex=True, constrained_layout=True)
    for ax, vals, thr, title in ((axes[0], st_c, 0.5, "max over stations r/R 0.35-0.85: |c/R - final| / final (%)"),
                                 (axes[1], st_b, 0.2, "max over stations r/R 0.35-0.85: |beta - final| (deg)")):
        v = np.array([np.nan if (x is None or not np.isfinite(x)) else x for x in vals], float)
        ax.axhline(thr, color=C_GREY, lw=1, ls="--")
        ax.plot(ts, v, "-", color=C_BLUE, lw=2)
        ax.plot(ts, v, "o", color=C_BLUE, ms=3.5, mec="white", mew=0.8)
        ax.set_yscale("log")
        ax.set_title(title, loc="left")
        ax.grid(True, axis="y", color="#ecebe6", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlabel("capture time (s)")
    fig.savefig(out / f"{L}_station_convergence.png", dpi=150)
    plt.close(fig)

    # ---------------- 最终结果与事后一次性算逐站对照
    B = stations_of(batch)

    def compare_rows(C, name):
        rows = []
        for key, b in B.items():
            c = C.get(key, {})
            row = {"r_R": key, "set": name}
            for k_c, k_b, kind in (("c_R_recon", "c_R_recon", "c"), ("beta_recon", "beta_recon", "b"),
                                   ("c_R_A_sil", "c_R_A_sil", "c"), ("c_R_B_sil", "c_R_B_sil", "c"),
                                   ("beta_A_sil", "beta_A_sil", "b"), ("beta_B_sil", "beta_B_sil", "b")):
                vb, vc = b.get(k_b), c.get(k_c)
                row[f"{k_c}_batch"] = vb
                row[f"{k_c}_{name}"] = vc
                if vb is None or vc is None:
                    row[f"d_{k_c}"] = None
                else:
                    row[f"d_{k_c}"] = (vc - vb) / vb * 100 if kind == "c" else vc - vb
            row["reliable_batch"], row[f"reliable_{name}"] = b.get("ab_reliable"), c.get("ab_reliable")
            rows.append(row)
        return rows

    # ---------------- 图：最终结果与事后一次性算的逐站差（两叶平均与单叶）
    F0 = stations_of(fin)
    keys_b = [k for k in B if in_band(k)]
    xr = [float(k) for k in keys_b]
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.4), sharex=True, constrained_layout=True)
    for ax, (kind, ylabel, thr) in zip(axes, (("c", "c/R: incremental - batch (% of batch)", 0.3), ("b", "beta: incremental - batch (deg)", 0.1))):
        ax.axhspan(-thr, thr, color="#e9e8e3", lw=0, zorder=0)
        ax.axhline(0, color=C_GREY, lw=0.8)
        for key, lab, col, mk in (("recon", "mean of blades", C_BLUE, "o"), ("A_sil", "blade A", C_ORANGE, "^"), ("B_sil", "blade B", "#1baf7a", "v")):
            kk = ("c_R_" if kind == "c" else "beta_") + key
            ys = []
            for k in keys_b:
                vb, vc = B[k].get(kk), F0.get(k, {}).get(kk)
                ys.append(np.nan if vb is None or vc is None else ((vc - vb) / vb * 100 if kind == "c" else vc - vb))
            ax.plot(xr, ys, mk + ("-" if key == "recon" else ""), color=col, ms=6 if key == "recon" else 5, lw=2 if key == "recon" else 0,
                    mec="white", mew=0.8, label=lab, zorder=3)
        ax.set_title(ylabel + f"  (shaded: +/-{thr:g})", loc="left")
        ax.grid(True, axis="y", color="#ecebe6", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    axes[-1].set_xlabel("r/R")
    fig.suptitle(f"{L}: final incremental result minus batch, per station", fontsize=10.5, color=C_INK)
    fig.savefig(out / f"{L}_station_diff_vs_batch.png", dpi=150)
    plt.close(fig)

    sets = [("incremental", stations_of(fin))]
    if strict_c:
        sets.append(("strict", stations_of(strict_c)))
    allrows = []
    verdict = {}
    for name, C in sets:
        rows = compare_rows(C, name)
        allrows += rows
        band = [r for r in rows if in_band(r["r_R"])]
        dc = [abs(r["d_c_R_recon"]) for r in band if r["d_c_R_recon"] is not None]
        db = [abs(r["d_beta_recon"]) for r in band if r["d_beta_recon"] is not None]
        dcs = [abs(r[f"d_{k}"]) for r in band for k in ("c_R_A_sil", "c_R_B_sil") if r[f"d_{k}"] is not None]
        dbs = [abs(r[f"d_{k}"]) for r in band for k in ("beta_A_sil", "beta_B_sil") if r[f"d_{k}"] is not None]
        miss = [r["r_R"] for r in band if (r["d_c_R_recon"] is None) != (r[f"c_R_recon_{name}"] is None and r["c_R_recon_batch"] is None)]
        verdict[name] = {"max_abs_dc_pct": max(dc) if dc else None, "max_abs_dbeta_deg": max(db) if db else None,
                         "median_abs_dc_pct": float(np.median(dc)) if dc else None, "median_abs_dbeta_deg": float(np.median(db)) if db else None,
                         "max_abs_dc_blade_pct": max(dcs) if dcs else None, "max_abs_dbeta_blade_deg": max(dbs) if dbs else None,
                         "n_band": len(band), "n_compared": len(dc),
                         "n_over_0.3pct": sum(x > 0.3 for x in dc), "n_over_0.1deg": sum(x > 0.1 for x in db),
                         "pass": bool(dc) and max(dc) <= 0.3 and max(db) <= 0.1 and len(dc) == len(band), "missing_or_extra": miss}
    keys = list(allrows[0].keys()) if allrows else []
    keys = sorted(set(k for r in allrows for k in r), key=lambda k: (k != "r_R", k != "set", k))
    with open(out / f"{L}_vs_batch.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in allrows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})

    # ---------------- 汇总数
    def summ(c):
        s = c["summary"]
        return {"cR_uiuc_pct": 100 * s["vs_uiuc"]["cR_median_abs_relerr"], "beta_uiuc_deg": s["vs_uiuc"]["beta_median_abs_diff_deg"],
                "cR_pe0_pct": 100 * s["vs_pe0"]["cR_median_abs_relerr"], "beta_pe0_deg": s["vs_pe0"]["beta_median_abs_diff_deg"],
                "n_reliable": s["ab_quality"]["n_reliable_stations"], "unreliable_r_R": s["ab_quality"]["unreliable_r_R"],
                "diameter_in": c["meta"]["diameter_in"], "R_measured_mm": c["meta"]["R_measured_mm"],
                "height_mm": c["meta"]["height_above_table_mm"], "support_radius_measured_mm": (c["meta"].get("support") or {}).get("radius_measured_mm"),
                "n_frames_with_pose": c["meta"]["n_frames_with_pose"], "n_frames_fused": c["meta"]["n_frames_fused"],
                "inset_mm": c["meta"]["board_poses"]["marker_edge_inset_mm"], "max_rms_px": c["meta"]["board_poses"]["max_rms_px"],
                "n_board": c["meta"]["board_poses"]["n_board"]}
    summary = {"label": L, "batch": summ(batch), "incremental_final": summ(fin), "strict_final": summ(strict_c) if strict_c else None,
               "settle_times_s": settle, "first_section_output_s": first_frame, "n_outputs": len(inc),
               "n_outputs_with_sections": len(sec), "verdict": verdict,
               "selected_frames_overlap": None}
    # 选中的帧：与事后一次性算比较（tabletop_masks.json 的 index）
    try:
        bi = {r["index"] for r in json.loads((Path(a.batch) / "tabletop_masks.json").read_text())}
        fi = {r["index"] for r in json.loads((Path(a.inc_dir) / "final" / "tabletop_masks.json").read_text())}
        summary["selected_frames_overlap"] = {"batch": len(bi), "incremental": len(fi), "common": len(bi & fi),
                                              "only_batch": sorted(bi - fi)[:40], "only_incremental": sorted(fi - bi)[:40]}
    except Exception as e:
        summary["selected_frames_overlap"] = {"error": str(e)}
    (out / f"{L}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    # ---------------- Markdown 表
    md = []
    md.append(f"### {L}：每次输出的主要数（摘选）\n")
    md.append("| 采集时间 (s) | 帧 | 选用视角 / 过筛后 | 桨高 (mm) | 支撑物半径 (mm) | 直径 (in) | c/R 对 UIUC | β 对 UIUC | 可信站 | 本次用时 (s) |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in inc:
        s = r.get("summary") or {}
        md.append(f"| {r['t_capture_s']:.0f} | {r['n_frames']} | {(r.get('selection') or {}).get('n_selected', '')} / {(r.get('views') or {}).get('n_after_filters', '')} | "
                  f"{fmt((r.get('height') or {}).get('used'), 0)} | {fmt(r.get('support_radius_mm'), 1)} | {fmt(s.get('diameter_in'), 3)} | "
                  + (f"{100 * s['cR_uiuc']:.2f}%" if s.get("cR_uiuc") is not None else "") + " | "
                  + (f"{s['beta_uiuc']:.2f}°" if s.get("beta_uiuc") is not None else "") + f" | {s.get('n_reliable', '')} | {r['output_seconds']:.0f} |")
    md.append("")
    md.append(f"### {L}：最终结果逐站对照（r/R 0.35–0.85；c/R 差为相对差 %，β 差为度）\n")
    head = "| r/R | c/R 事后 | c/R 增量 | 差 | β 事后 | β 增量 | 差 |" + (" c/R 严格 | 差 | β 严格 | 差 |" if strict_c else "")
    md.append(head)
    md.append("|" + "---|" * (head.count("|") - 1))
    S = stations_of(strict_c) if strict_c else {}
    F = stations_of(fin)
    for key, b in B.items():
        if not in_band(key):
            continue
        f, s_ = F.get(key, {}), S.get(key, {})

        def d(v, vb, rel):
            if v is None or vb is None:
                return ""
            return f"{(v - vb) / vb * 100:+.3f}%" if rel else f"{v - vb:+.3f}°"
        line = (f"| {key} | {fmt(b['c_R_recon'])} | {fmt(f.get('c_R_recon'))} | {d(f.get('c_R_recon'), b['c_R_recon'], True)} | "
                f"{fmt(b['beta_recon'], 2)} | {fmt(f.get('beta_recon'), 2)} | {d(f.get('beta_recon'), b['beta_recon'], False)} |")
        if strict_c:
            line += (f" {fmt(s_.get('c_R_recon'))} | {d(s_.get('c_R_recon'), b['c_R_recon'], True)} | {fmt(s_.get('beta_recon'), 2)} | "
                     f"{d(s_.get('beta_recon'), b['beta_recon'], False)} |")
        md.append(line)
    (out / f"{L}_tables.md").write_text("\n".join(md) + "\n")
    print(json.dumps({"settle": settle, "verdict": verdict, "final": summary["incremental_final"], "batch": summary["batch"],
                      "strict": summary["strict_final"], "overlap": summary["selected_frames_overlap"]}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
