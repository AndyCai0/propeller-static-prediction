"""第 1 步：只读已有结果。各标定组留出集 CT 偏差与直径的相关系数、按直径分档的平均偏差。输出 step1_existing.json。"""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P = HERE.parent
BINS = (("D<=10", lambda d: d <= 10), ("11-12", lambda d: (d > 10) & (d < 13)), ("D>=13", lambda d: d >= 13))
out = {}
v1 = list(csv.DictReader(open(P.parent / "2026-09-21_bemt/apc_props.csv")))
sets = {"v1_as_is": (v1, "CT_bias", "CQ_bias", "CT_MAPE", "CQ_MAPE")}
for cfg in ("v2_4p", "v2_2p", "v1_4p", "v2L_4p", "v2R_4p"):
    sets[cfg] = (list(csv.DictReader(open(P / f"calib_{cfg}_props.csv"))), "CT_bias_heldout", "CQ_bias_heldout",
                 "CT_MAPE_heldout", "CQ_MAPE_heldout")
for name, (rows, kb, kq, km, kqm) in sets.items():
    D = np.array([float(r["D_in"]) for r in rows]); b = np.array([float(r[kb]) for r in rows])
    bq = np.array([float(r[kq]) for r in rows])
    o = dict(n=len(rows), CT_mape_median=float(np.median([float(r[km]) for r in rows])),
             CQ_mape_median=float(np.median([float(r[kqm]) for r in rows])),
             CT_bias_median=float(np.median(b)), CQ_bias_median=float(np.median(bq)),
             corr_CTbias_D=float(np.corrcoef(b, D)[0, 1]), corr_CQbias_D=float(np.corrcoef(bq, D)[0, 1]),
             bins_CT_bias_mean={k: float(b[f(D)].mean()) for k, f in BINS},
             bins_CT_bias_median={k: float(np.median(b[f(D)])) for k, f in BINS},
             bins_n={k: int(f(D).sum()) for k, f in BINS},
             corr_CTbias_D_excl_4in=float(np.corrcoef(b[D > 5], D[D > 5])[0, 1]))
    if name != "v1_as_is":
        j = json.loads((P / f"calib_{name}.json").read_text())
        o["corr_CTbias_D_from_json"] = j["held_out_bias_structure"]["CT"]["corr_with_D"]
        o["params"] = j["params"]
    out[name] = o
    print(f"{name:9s} CT {100*o['CT_mape_median']:.1f}% CQ {100*o['CQ_mape_median']:.1f}%  r(CT偏,D) {o['corr_CTbias_D']:+.3f}  "
          f"(去掉 4.2 英寸 {o['corr_CTbias_D_excl_4in']:+.3f})  档均值 ≤10 {100*o['bins_CT_bias_mean']['D<=10']:+.1f}% 11-12 {100*o['bins_CT_bias_mean']['11-12']:+.1f}% ≥13 {100*o['bins_CT_bias_mean']['D>=13']:+.1f}%"
          f"  档中位 {100*o['bins_CT_bias_median']['D<=10']:+.1f} {100*o['bins_CT_bias_median']['11-12']:+.1f} {100*o['bins_CT_bias_median']['D>=13']:+.1f}")
(HERE / "step1_existing.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
