"""10-08：用 10-04 重建几何（APC 11x9）看叶素动量对桨叶角与翼型零升力系数的敏感性，5022 rpm，第二版标定后全样本参数。"""
import json, sys, math
import numpy as np
sys.path.insert(0, "notes/workflow_lab/2026-09-24_bemt_v2")
from apc_data import load_apc
from bemt_v2 import FULL, Polar2, solve_one
S = "<scratch>/9a8496bc-d357-4aa7-916d-0eba4efa8b54/scratchpad"
st = json.load(open("notes/workflow_lab/2026-09-24_bemt_v2/inputs/recon_20261004_180946_11x9_compare.json"))["stations"]
ap = {p["prop"]: p for p in load_apc()}["apcsp_11x9"]; hub = ap["geom"]["hub_r_R"]; R = ap["geom"]["R"]; B = 2
rows = [s for s in st if s.get("c_R_recon") is not None and s.get("beta_recon") is not None]
r = np.array([s["r_R"] for s in rows]); c = np.array([s["c_R_recon"] for s in rows]); b = np.array([s["beta_recon"] for s in rows])
cal = json.load(open("notes/workflow_lab/2026-09-24_bemt_v2/calib_v2_4p.json")); p = Polar2().with_(**cal["full_fit"]["params"])
meas = {m["rpm"]: m for m in ap["rows"]}; rpm = min(meas, key=lambda x: abs(x - 5022)); m = meas[rpm]
def run(bb, pp): o = solve_one(r, c, bb, R, B, rpm, hub, pp, FULL); return o["CT"], o["CP"]
ct0, cp0 = run(b, p)
print(f"rpm {rpm}：实测 CT {m['CT']:.4f} CP {m['CQ']*2*math.pi:.4f}；基准 CT {ct0:.4f} CP {cp0:.4f}；CL0 {p.CL0:.3f}")
print("情形            ΔCT%   ΔCP%")
for d in (0.86, -0.86, 1, -1, 2, -2, 5, -5):
    ct, cp = run(b + d, p); print(f"β {d:+.2f}°      {100*(ct/ct0-1):+6.1f} {100*(cp/cp0-1):+6.1f}")
for d in (0.05, -0.05, 0.10, -0.10, 0.15, -0.15):
    ct, cp = run(b, p.with_(CL0=p.CL0 + d)); print(f"CL0 {d:+.2f}       {100*(ct/ct0-1):+6.1f} {100*(cp/cp0-1):+6.1f}")
