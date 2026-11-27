"""几何精度汇总（期末报告第 5 章 5.1 用）：新版几何（10-25 现行默认“不合格标记板帧不补帧”）与旧版本几何并列。

口径（notes/workflow_lab/2026-09-13_iphone_geometry_validation/PLAN.md §6）：r/R 0.35–0.85 共 11 站；
c/R 中位绝对相对误差 |c_手机/c_参照 − 1|，β 中位绝对差 |β_手机 − β_参照|；参照分 UIUC 实测几何、PE0（APC 设计几何）两列。
另给带符号中位（手机减参照）与可信站数（compare.json summary.ab_quality.n_reliable_stations，带内）。
逐站值自己从 stations 的 c_R_recon、beta_recon、c_R_uiuc、beta_uiuc、c_R_pe0、beta_pe0 算，并与 summary 里现成的 vs_uiuc、vs_pe0 中位比对。
输出：geom_precision.json，表打印到标准输出（tables.md 由 run.py 汇总时一并写入）。
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
V2IN = HERE.parent / "2026-09-24_bemt_v2/inputs"
RR = Path("~/Documents/PropScan/results/rerun_1025")

ROWS = [  # (桨, 采集, 版本, 文件)
    ("11x5", "9-23 正面", "9-24 输入（单面）", V2IN / "front3_20260923_210107_compare.json"),
    ("11x5", "9-23 反面", "9-24 输入（单面）", V2IN / "back4_20260923_210941_compare.json"),
    ("11x5", "两面合并", "9-24 合并版", V2IN / "merge_fb_compare.json"),
    ("11x5", "9-23 正面", "10-25 重算补帧版", RR / "11x5_front_210107/compare.json"),
    ("11x5", "9-23 反面", "10-25 重算补帧版", RR / "11x5_back_210941/compare.json"),
    ("11x5", "两面合并", "10-25 重算补帧版", RR / "merge_11x5_py/compare.json"),
    ("11x5", "9-23 正面", "10-25 不补帧（现行默认）", HERE / "inputs/after_s0923a_compare.json"),
    ("11x5", "9-23 反面", "10-25 不补帧（现行默认）", HERE / "inputs/after_s0923b_compare.json"),
    ("11x5", "两面合并", "10-25 不补帧（现行默认）", HERE / "merged_11x5_compare.json"),
    ("11x9", "10-04 反面", "10-04 流水线版", V2IN / "recon_20261004_180946_11x9_compare.json"),
    ("11x9", "10-04 反面", "10-25 重算补帧版", RR / "11x9_1004_180946/compare.json"),
    ("11x9", "10-04 反面", "10-25 不补帧（现行默认）", HERE / "inputs/after_s1004_compare.json"),
]
BAND = (0.35, 0.85)


def stats(st, ref):
    band = [s for s in st if BAND[0] - 1e-9 <= s["r_R"] <= BAND[1] + 1e-9
            and s.get("c_R_recon") is not None and s.get(f"c_R_{ref}") is not None]
    dc = np.array([s["c_R_recon"] / s[f"c_R_{ref}"] - 1 for s in band])
    db = np.array([s["beta_recon"] - s[f"beta_{ref}"] for s in band])
    return dict(n=len(band), c_abs=float(np.median(np.abs(dc))), c_signed=float(np.median(dc)), c_max=float(np.max(np.abs(dc))),
                b_abs=float(np.median(np.abs(db))), b_signed=float(np.median(db)), b_max=float(np.max(np.abs(db))))


def main():
    out = []
    for prop, cap, ver, f in ROWS:
        c = json.loads(Path(f).read_text())
        st = c["stations"]
        u, p = stats(st, "uiuc"), stats(st, "pe0")
        sm = c["summary"]
        chk = dict(uiuc_c=sm["vs_uiuc"]["cR_median_abs_relerr"], uiuc_b=sm["vs_uiuc"]["beta_median_abs_diff_deg"],
                   pe0_c=sm["vs_pe0"]["cR_median_abs_relerr"], pe0_b=sm["vs_pe0"]["beta_median_abs_diff_deg"])
        diff = max(abs(u["c_abs"] - chk["uiuc_c"]), abs(p["c_abs"] - chk["pe0_c"])) * 100, max(abs(u["b_abs"] - chk["uiuc_b"]), abs(p["b_abs"] - chk["pe0_b"]))
        abq = sm.get("ab_quality", {})
        out.append(dict(prop=prop, capture=cap, version=ver, file=str(f), uiuc=u, pe0=p, summary_check=chk,
                        max_diff_vs_summary=dict(c_pct_points=diff[0], b_deg=diff[1]),
                        n_reliable=abq.get("n_reliable_stations"), n_band=abq.get("n_stations"), unreliable_r_R=abq.get("unreliable_r_R"),
                        r_R_all=[s["r_R"] for s in st if s.get("c_R_recon") is not None and s.get("beta_recon") is not None]))
    (HERE / "geom_precision.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    lines = ["| 桨 | 采集 | 几何版本 | c/R 对 UIUC：中位绝对 / 带符号 | β 对 UIUC：中位绝对 / 带符号 | c/R 对 PE0：中位绝对 / 带符号 | β 对 PE0：中位绝对 / 带符号 | 可信站（带内） |",
             "|---|---|---|---|---|---|---|---|"]
    for r in out:
        u, p = r["uiuc"], r["pe0"]
        rel = f"{r['n_reliable']}/{r['n_band']}" if r["n_reliable"] is not None else "无"
        lines.append(f"| {r['prop']} | {r['capture']} | {r['version']} | {100*u['c_abs']:.2f}% / {100*u['c_signed']:+.2f}% | {u['b_abs']:.2f}° / {u['b_signed']:+.2f}° | "
                     f"{100*p['c_abs']:.2f}% / {100*p['c_signed']:+.2f}% | {p['b_abs']:.2f}° / {p['b_signed']:+.2f}° | {rel} |")
    print("\n".join(lines))
    print("\n与 summary 现成字段的最大差：", max(r["max_diff_vs_summary"]["c_pct_points"] for r in out), "个百分点，",
          max(r["max_diff_vs_summary"]["b_deg"] for r in out), "度")
    return out, lines


if __name__ == "__main__":
    main()
