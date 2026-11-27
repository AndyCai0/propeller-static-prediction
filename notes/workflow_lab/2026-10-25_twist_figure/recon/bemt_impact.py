"""10-25：这次重算测得的几何误差对叶素动量结果的影响。基准 UIUC 实测几何；把 r/R 0.35–0.85 的站位换成手机测得值（只换桨叶角 / 弦长与桨叶角都换），其余站位用 UIUC。
第二版程序、标定后全样本参数、最接近 5000 rpm 的实测转速。"""
import json, math, sys
import numpy as np
B2 = "notes/workflow_lab/2026-09-24_bemt_v2"; sys.path.insert(0, B2)
from apc_data import load_apc
from bemt_v2 import FULL, Polar2, solve_one
R = "notes/workflow_lab/2026-10-25_twist_figure/recon/"
cal = json.load(open(B2 + "/calib_v2_4p.json")); p = Polar2().with_(**cal["full_fit"]["params"])
props = {q["prop"]: q for q in load_apc()}
cases = [("apcsp_11x5", "11x5 两面合并", "merge_11x5_py_compare.json"), ("apcsp_11x9", "11x9 10-04", "11x9_1004_180946_compare.json"), ("apcsp_11x9", "11x9 10-10 00:34", "11x9_1010_003416_compare.json")]
out = {}
for key, name, f in cases:
    ap = props[key]; g = ap["geom"]; hub, Rm, B = g["hub_r_R"], g["R"], 2
    st = [s for s in json.load(open(R + f))["stations"] if s.get("beta_uiuc") is not None and s.get("c_R_uiuc") is not None]
    r = np.array([s["r_R"] for s in st]); cu = np.array([s["c_R_uiuc"] for s in st]); bu = np.array([s["beta_uiuc"] for s in st])
    cm = np.array([s["c_R_recon"] if s.get("c_R_recon") else np.nan for s in st]); bm = np.array([s["beta_recon"] if s.get("beta_recon") else np.nan for s in st])
    sel = (r >= 0.35 - 1e-9) & (r <= 0.85 + 1e-9) & np.isfinite(cm) & np.isfinite(bm)
    c_b, b_b = cu.copy(), bu.copy(); b_b[sel] = bm[sel]
    c_c, b_c = cu.copy(), bu.copy(); c_c[sel] = cm[sel]; b_c[sel] = bm[sel]
    meas = {m["rpm"]: m for m in ap["rows"]}; rpm = min(meas, key=lambda x: abs(x - 5000)); m = meas[rpm]
    def run(c, b): o = solve_one(r, c, b, Rm, B, rpm, hub, p, FULL); return o["CT"], o["CP"]
    ct0, cp0 = run(cu, bu); ct1, cp1 = run(c_b, b_b); ct2, cp2 = run(c_c, b_c)
    db = float(np.median(bm[sel] - bu[sel])); dc = float(np.median((cm[sel] - cu[sel]) / cu[sel]))
    print(f"{name}  {rpm:.0f} rpm  实测 CT {m['CT']:.4f} CP {m['CQ']*2*math.pi:.4f}；UIUC 几何 CT {ct0:.4f} CP {cp0:.4f}")
    print(f"   带内中位：β 差 {db:+.2f}°，弦长相对差 {dc:+.1%}")
    print(f"   只换桨叶角：CT {100*(ct1/ct0-1):+.1f}%  CP {100*(cp1/cp0-1):+.1f}%")
    print(f"   弦长与桨叶角都换：CT {100*(ct2/ct0-1):+.1f}%  CP {100*(cp2/cp0-1):+.1f}%")
    out[name] = dict(rpm=rpm, CT_meas=m["CT"], CP_meas=m["CQ"]*2*math.pi, uiuc=[ct0, cp0], beta_only=[ct1, cp1], both=[ct2, cp2], dbeta_med=db, dc_med=dc)
json.dump(out, open(R + "bemt_impact.json", "w"), ensure_ascii=False, indent=1)
