#!/usr/bin/env python3
"""把同一支桨的几次桌面模式结果（例如正面朝上、反面朝上各一次）合并成一份。

为什么要合并：桌面模式每次只看得到桨朝上的一面，且桨放得不平时一叶桨叶角偏大、另一叶偏小。
正反各扫一次后，每个站位最多有四个量测值（两次 × 两叶）。这里取它们的中位数；同时给出四个值的极差，作为重复性的参考。
弦长与桨叶角都是绝对值，桨翻过来之后不变，所以可以直接合并。

用法：merge_tabletop.py <out_dir_1> <out_dir_2> [...] --out <dir> [--ref-pe0 f] [--ref-uiuc f]
每个 out_dir 是 reconstruct_tabletop.py 的输出目录（里面有 sections.csv 与 compare.json）。
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from propscan import refs as RF  # noqa: E402
from propscan import report as RP  # noqa: E402


def read_sections(path):
    rows = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            def num(k):
                v = r.get(k, "")
                return float(v) if v not in ("", None) else None
            rec = {k: num(k) for k in ("c_R_A_sil", "c_R_B_sil", "beta_deg_A_sil", "beta_deg_B_sil")}
            for blade in ("A", "B"):
                for prefix in ("open", "reliable"):
                    k = f"{prefix}_{blade}_sil"
                    if k in r:
                        rec[k] = r[k].strip().lower() in ("true", "1") if r[k] else None
            quality = RP.blade_uncertainty(rec)
            pair_present = quality["c_R_ab_gap"] is not None and quality["beta_ab_gap_deg"] is not None
            # 新版 CSV 保存了未舍入数值算出的诊断，旧版则从两叶列重算。
            for k in ("beta_ab_gap_deg", "c_R_ab_gap"):
                if k in r:
                    quality[k] = num(k)
            if "ab_reliable" in r:
                # 角差临界处不能让原值列的六位有效数字舍入推翻已保存的判定。
                quality["ab_reliable"] = (
                    pair_present and r["ab_reliable"].strip().lower() in ("true", "1")
                    and quality["c_R_ab_gap"] is not None and quality["beta_ab_gap_deg"] is not None
                    and quality["beta_ab_gap_deg"] <= RP.LINE_BETA
                    and all(rec.get(f"open_{b}_sil") is False for b in ("A", "B"))
                    and all(bool(rec[k]) for b in ("A", "B") if (k := f"reliable_{b}_sil") in rec))
            rows[round(float(r["r_R"]), 2)] = {"cA": num("c_R_A_sil"), "cB": num("c_R_B_sil"),
                                               "bA": num("beta_deg_A_sil"), "bB": num("beta_deg_B_sil"),
                                               "openA": r.get("open_A_sil") == "True", "openB": r.get("open_B_sil") == "True",
                                               **quality}
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dirs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref-pe0", default=None)
    ap.add_argument("--ref-uiuc", default=None)
    args = ap.parse_args(argv)
    if len(args.out_dirs) < 2:
        print("至少要两个结果目录")
        return 2
    runs = [read_sections(Path(d) / "sections.csv") for d in args.out_dirs]
    metas = [json.loads((Path(d) / "compare.json").read_text()).get("meta", {}) for d in args.out_dirs]
    stations = sorted(set().union(*[set(r.keys()) for r in runs]))
    rows = []
    for s in stations:
        cs, bs = [], []
        for run in runs:
            v = run.get(s)
            if not v:
                continue
            for c, b, op in ((v["cA"], v["bA"], v["openA"]), (v["cB"], v["bB"], v["openB"])):
                if c is not None and b is not None and not op:
                    cs.append(c)
                    bs.append(b)
        rec = {"r_R": s, "r_mm": None, "c_R": None, "beta_deg": None, "n_points_A": 0, "n_points_B": 0,
               "c_R_sil": statistics.median(cs) if cs else None, "beta_deg_sil": statistics.median(bs) if bs else None,
               "n_values": len(cs),
               "c_R_range": (max(cs) - min(cs)) if len(cs) > 1 else None,
               "beta_range_deg": (max(bs) - min(bs)) if len(bs) > 1 else None}
        quality_rows = [run[s] for run in runs if s in run]
        for k in ("beta_ab_gap_deg", "c_R_ab_gap"):
            gaps = [v[k] for v in quality_rows if v[k] is not None]
            rec[k] = max(gaps) if gaps else None
        rec["ab_reliable"] = len(quality_rows) == len(runs) and all(v["ab_reliable"] for v in quality_rows)
        rec["ab_gap_source"] = "max_across_runs"
        rows.append(rec)
    RP.apply_primary(rows, "silhouette")
    pe0_path = args.ref_pe0 or next((m.get("ref_pe0") for m in metas if m.get("ref_pe0")), None)
    uiuc_path = args.ref_uiuc or next((m.get("ref_uiuc") for m in metas if m.get("ref_uiuc")), None)
    pe0 = RF.load_pe0(pe0_path) if pe0_path else None
    uiuc = RF.load_uiuc(uiuc_path) if uiuc_path else None
    comp = RP.build_compare(rows, pe0, uiuc)
    for st, r in zip(comp["stations"], rows):
        st.update({"n_values": r["n_values"], "c_R_range": r["c_R_range"], "beta_range_deg": r["beta_range_deg"]})
    comp["meta"] = {"mode": "tabletop_merged", "prop_model": metas[0].get("prop_model"), "sources": [str(d) for d in args.out_dirs],
                    "source_sessions": [m.get("session_id") for m in metas], "ref_pe0": pe0_path, "ref_uiuc": uiuc_path,
                    "R_mm": metas[0].get("R_mm"), "primary": "silhouette"}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    RP.write_json(out / "compare.json", comp)
    RP.write_plots(out, comp, title=f"{metas[0].get('prop_model', '')} / tabletop merged ({len(runs)} scans)")
    with open(out / "sections_merged.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["r_R", "c_R", "beta_deg", "n_values", "c_R_range", "beta_range_deg",
                    "beta_ab_gap_deg", "c_R_ab_gap", "ab_reliable", "ab_gap_source"])
        for r in rows:
            w.writerow([r["r_R"]] + ["" if r[k] is None else (f"{r[k]:.6g}" if isinstance(r[k], float) else r[k])
                                    for k in ("c_R_sil", "beta_deg_sil", "n_values", "c_R_range", "beta_range_deg",
                                              "beta_ab_gap_deg", "c_R_ab_gap", "ab_reliable", "ab_gap_source")])
    for name in ("uiuc", "pe0"):
        for suffix, label in (("", "全部站位，主结果"), ("_reliable", "仅可信站位，参考")):
            v = comp["summary"][f"vs_{name}{suffix}"]
            c = v["cR_median_abs_relerr"]
            b = v["beta_median_abs_diff_deg"]
            ct = f"{100 * c:.2f}%" if c is not None else "无值"
            bt = f"{b:.2f}°" if b is not None else "无值"
            print(f"合并 {len(runs)} 次扫描 vs {name.upper()}（{label}，r/R 0.35–0.85）: "
                  f"c/R 中位相对误差 {ct}，beta 中位差 {bt}（{v['n_stations']} 站）")
    q = comp["summary"]["ab_quality"]
    print(f"可信 {q['n_reliable_stations']}/{q['n_stations']} 站；不可信 r/R：{q['unreliable_r_R']}")
    print(f"输出在 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
