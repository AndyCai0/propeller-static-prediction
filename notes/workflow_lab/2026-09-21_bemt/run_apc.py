"""用 APC 官方几何文件（PE0）做叶素动量计算，与 UIUC 静态实测比较。

输入：G18 的型号对应表 mapping_r0.csv（76 支 APC 桨，UIUC 型号 ↔ PE0 文件）、PE0 几何、UIUC 静态实测。
翼型升阻参数：QPROP 文档示例值，事先固定，不按实测调整。不读 APC 的性能文件 PERFILES（那是 APC 自己算的，不是实测）。
输出：apc_rows.csv（逐转速）、apc_props.csv（逐型号）、apc_summary.json、两张图。
"""
from __future__ import annotations

import csv
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
G18 = REPO / "notes/workflow_lab/2026-08-23_G18_apc_geometry_solidity"
PE0_ROOT = REPO / "notes/datasets/APC_official/PE0-FILES_WEB"
UIUC_ROOT = REPO / "notes/datasets/UIUC_propDB/UIUC-propDB"
sys.path.insert(0, str(G18))
from g18lib import parse_pe0  # noqa: E402  只用这个纯函数，不用它里面写死的旧路径

from bemt import Blade, Polar, solve_static  # noqa: E402

IN = 0.0254


def static_rows(prop):
    """UIUC 静态文件：RPM、CT、CP 三列。同型号的 _spec2 等另算一个型号，这里只取与 prop 名完全相同的文件。"""
    rows = []
    for path in sorted(UIUC_ROOT.glob(f"volume-*/data/{prop}_static_*.txt")):
        for ln in path.read_text(errors="ignore").splitlines():
            f = ln.split()
            if len(f) != 3:
                continue
            try:
                rpm, ct, cp = (float(x) for x in f)
            except ValueError:
                continue
            rows.append({"file": path.name, "rpm": rpm, "CT": ct, "CP": cp, "CQ": cp / (2 * math.pi)})
    return rows


def blade_from_pe0(rec, polar):
    t = sorted(rec["table"], key=lambda d: d["station_in"])
    R_in = max(d["station_in"] for d in t)
    r = np.array([d["station_in"] / R_in for d in t])
    c = np.array([d["chord_in"] / R_in for d in t])
    b = np.array([d["twist_deg"] for d in t])
    return Blade(r_R=r, c_R=c, beta_deg=b, R=R_in * IN, B=int(rec["blades"] or 2),
                 hub_r_R=(rec["hubrad_in"] or 0.0) / R_in, polar=polar)


def main():
    polar = Polar()
    mapping = [m for m in csv.DictReader(open(G18 / "mapping_r0.csv")) if m["status"] == "matched"]
    out_rows, per_prop = [], []
    for m in mapping:
        rec = parse_pe0(PE0_ROOT / m["pe0_file"])
        blade = blade_from_pe0(rec, polar)
        rows = static_rows(m["prop"])
        if not rows:
            continue
        errs_t, errs_q, stalled = [], [], []
        for r in rows:
            res = solve_static(blade, r["rpm"])
            ok = [s for s in res.stations if s["converged"]]
            frac = sum(1 for s in ok if s["cl"] >= polar.CLmax - 1e-9) / max(len(ok), 1)
            re75 = min(ok, key=lambda s: abs(s["r"] / blade.R - 0.75))["Re"] if ok else float("nan")
            out_rows.append({"prop": m["prop"], "series": m["series_name_uiuc"], "pe0_file": m["pe0_file"],
                             "D_in": m["D_in"], "P_in": m["P_in"], "file": r["file"], "rpm": r["rpm"],
                             "CT_meas": r["CT"], "CQ_meas": r["CQ"], "CT_bemt": res.CT, "CQ_bemt": res.CQ,
                             "CT_relerr": res.CT / r["CT"] - 1, "CQ_relerr": res.CQ / r["CQ"] - 1,
                             "n_converged": len(ok), "stalled_fraction": frac, "Re_075": re75})
            errs_t.append(res.CT / r["CT"] - 1)
            errs_q.append(res.CQ / r["CQ"] - 1)
            stalled.append(frac)
        per_prop.append({"prop": m["prop"], "series": m["series_name_uiuc"], "D_in": float(m["D_in"]),
                         "P_in": float(m["P_in"]), "n_rows": len(rows),
                         "CT_MAPE": float(np.mean(np.abs(errs_t))), "CT_bias": float(np.mean(errs_t)),
                         "CQ_MAPE": float(np.mean(np.abs(errs_q))), "CQ_bias": float(np.mean(errs_q)),
                         "stalled_fraction": float(np.mean(stalled))})

    def write(path, rows):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write(HERE / "apc_rows.csv", out_rows)
    write(HERE / "apc_props.csv", per_prop)

    def summarise(items):
        return {"n_props": len(items),
                "CT_MAPE_median": statistics.median(p["CT_MAPE"] for p in items),
                "CT_MAPE_mean": statistics.fmean(p["CT_MAPE"] for p in items),
                "CT_bias_median": statistics.median(p["CT_bias"] for p in items),
                "CQ_MAPE_median": statistics.median(p["CQ_MAPE"] for p in items),
                "CQ_MAPE_mean": statistics.fmean(p["CQ_MAPE"] for p in items),
                "CQ_bias_median": statistics.median(p["CQ_bias"] for p in items),
                "stalled_fraction_median": statistics.median(p["stalled_fraction"] for p in items)}

    by_series = defaultdict(list)
    for p in per_prop:
        by_series[p["series"]].append(p)
    summary = {"polar": polar.__dict__, "n_rows": len(out_rows), "all": summarise(per_prop),
               "by_series": {k: summarise(v) for k, v in sorted(by_series.items())},
               "rank_correlation": {}}
    # 型号之间的排序是否算对：每支桨取各转速的中位数，算 Spearman 秩相关
    from scipy.stats import spearmanr
    med = defaultdict(lambda: defaultdict(list))
    for r in out_rows:
        for k in ("CT_meas", "CT_bemt", "CQ_meas", "CQ_bemt"):
            med[r["prop"]][k].append(r[k])
    props = sorted(med)
    for tgt in ("CT", "CQ"):
        a = [statistics.median(med[p][f"{tgt}_meas"]) for p in props]
        b = [statistics.median(med[p][f"{tgt}_bemt"]) for p in props]
        rho, _ = spearmanr(a, b)
        summary["rank_correlation"][tgt] = float(rho)
    (HERE / "apc_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"Thin Electric": "#1f5fbf", "Sport": "#c8571d", "Slow Flyer": "#2a9d4b"}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), dpi=150)
    for ax, tgt in zip(axes, ("CT", "CQ")):
        for s, c in colors.items():
            xs = [statistics.median(med[p["prop"]][f"{tgt}_meas"]) for p in per_prop if p["series"] == s]
            ys = [statistics.median(med[p["prop"]][f"{tgt}_bemt"]) for p in per_prop if p["series"] == s]
            ax.scatter(xs, ys, s=18, color=c, label=s, alpha=0.85)
        lim = [0, max(ax.get_xlim()[1], ax.get_ylim()[1])]
        ax.plot(lim, lim, color="#888", lw=0.8)
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel(f"{tgt} measured (UIUC static, median over RPM)")
        ax.set_ylabel(f"{tgt} BEMT from APC PE0 geometry")
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "apc_scatter.png")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
