"""整理两支桨的逐站桨叶角与参照，供期末版图 3-5（桨叶角误差）用。2026-10-25。

11x5 Sport：9-23 正反两次采集，10-11 现行流水线重建（~/Documents/PropScan/recon3d/.../final），
  用 tools/merge_tabletop.py 合并，结果存 merge_11x5_final_compare.json；正、反单面逐站取各自 final/compare.json。
11x9：10-04 反面一次采集，10-04 流水线重建并按 11x9 参照重比的 compare.json（2026-09-24_bemt_v2/inputs/）。
输出 beta_table.json。
"""
import json, numpy as np
from pathlib import Path
here = Path(__file__).parent
root = here.parents[2]
out = {}
# 11x5
m = json.load(open(here / "merge_11x5_final_compare.json"))
sides = {"front": "~/Documents/PropScan/recon3d/20260923_210107_rear_APC_11_5/final/compare.json",
         "back": "~/Documents/PropScan/recon3d/20260923_210941_rear_APC_11_5/final/compare.json"}
rows = []
for st in m["stations"]:
    rows.append({"r_R": st["r_R"], "beta_merged": st["beta_recon"], "beta_uiuc": st["beta_uiuc"], "beta_pe0": st["beta_pe0"],
                 "reliable": st["ab_reliable"], "beta_range_deg": st.get("beta_range_deg")})
for k, f in sides.items():
    d = json.load(open(f))
    by = {s["r_R"]: s["beta_recon"] for s in d["stations"]}
    for r in rows:
        r[f"beta_{k}"] = by.get(r["r_R"])
out["11x5"] = {"rows": rows, "summary_vs_uiuc": m["summary"]["vs_uiuc"], "summary_vs_pe0": m["summary"]["vs_pe0"],
               "blade_A_vs_B": m["summary"]["blade_A_vs_B"], "pe0_vs_uiuc": m["summary"]["pe0_vs_uiuc"],
               "sides": {k: json.load(open(f))["summary"]["vs_uiuc"] for k, f in sides.items()}}
# 11x9：10-04 反面一次采集，10-04 当日流水线重建、按 11x9 参照重比（工作记录 10-04 条）。
# 10-10 用 10-10 流水线重算得 vs UIUC β 0.73°、可信 8/11；10-11 可信帧规则后 vs PE0 0.85°。这两次重算只有汇总数字，没有保存逐站文件，
# 所以逐站图用 10-04 的文件；10-10 00:34 那次修正后的逐站文件同样没有保存，不画。
n9 = json.load(open(root / "notes/workflow_lab/2026-09-24_bemt_v2/inputs/recon_20261004_180946_11x9_compare.json"))
out["11x9_1004"] = {"rows": [{"r_R": s["r_R"], "beta_mean": s["beta_recon"], "beta_A": s.get("beta_A_sil"), "beta_B": s.get("beta_B_sil"),
                              "beta_uiuc": s["beta_uiuc"], "beta_pe0": s["beta_pe0"], "reliable": s["ab_reliable"]} for s in n9["stations"]],
                    "summary_vs_uiuc": n9["summary"]["vs_uiuc"], "summary_vs_pe0": n9["summary"]["vs_pe0"],
                    "blade_A_vs_B": n9["summary"]["blade_A_vs_B"], "pe0_vs_uiuc": n9["summary"]["pe0_vs_uiuc"],
                    "n_reliable": n9["summary"]["ab_quality"]["n_reliable_stations"]}
json.dump(out, open(here / "beta_table.json", "w"), ensure_ascii=False, indent=1)
print("11x5 合并 vs UIUC β 中位 %.2f° 最大 %.2f°" % (out["11x5"]["summary_vs_uiuc"]["beta_median_abs_diff_deg"], out["11x5"]["summary_vs_uiuc"]["beta_max_abs_diff_deg"]))
print("11x5 sides", {k: round(v["beta_median_abs_diff_deg"], 2) for k, v in out["11x5"]["sides"].items()})
print("11x9 10-04 vs UIUC β 中位 %.2f° 最大 %.2f°；vs PE0 %.2f°；可信 %d/11" % (n9["summary"]["vs_uiuc"]["beta_median_abs_diff_deg"], n9["summary"]["vs_uiuc"]["beta_max_abs_diff_deg"], n9["summary"]["vs_pe0"]["beta_median_abs_diff_deg"], n9["summary"]["ab_quality"]["n_reliable_stations"]))
