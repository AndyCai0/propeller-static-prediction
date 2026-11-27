"""tiploss.py 的自检（求解器层面；标定层面的自检在 compare_selfcheck.py）。输出 selfcheck_tip.json，屏幕输出由外壳写进 selfcheck_tip.log。

1. TBatch + PolarT（prandtl，k = 1）与 bemt_v2.Batch + Polar2 在全部 1,167 行上逐位相同：
   v2_4p 的 full_fit 与 5 折参数（翼型不替换）；all5_q 的 full_fit 与 5 折参数（relift.patched()）；
   求解设置两种：评估用（找根网格 48、二分 40）与标定用（32、36）；比较 CT、CQ、stalled_fraction、converged，另比较 detail 输出。
2. k = 1 时 "chord"（e = 0）与 "prandtl" 逐位相同；"shen" 在 g = 1e8 时 F1 = 1，与 "prandtl" 逐位相同。
3. "none" 且关掉叶根损失时，与 bemt_v2.Batch 在 Options(tip_loss=False) 下逐位相同。
4. k = 1e6 时与 "none" 的差（应很小）；k 由 0.25 到 4 时 CT 单调（叶尖损失越弱推力越大，失速区可能例外，只记录）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(P)); sys.path.insert(0, str(P / "re_lift"))
from apc_data import load_apc  # noqa: E402
from bemt_v2 import FULL, Batch, Polar2  # noqa: E402
from relift import PolarR, patched  # noqa: E402
import tiploss  # noqa: E402
from tiploss import PolarT, TBatch  # noqa: E402

props = load_apc()
cases = [dict(**p["geom"], rpm=r["rpm"]) for p in props for r in p["rows"]]
b0 = Batch(cases); b1 = TBatch(cases)
tiploss.set_tip_cr_ref(np.median([tiploss.tip_chord_ratio(p["geom"]["r_R"], p["geom"]["c_R"]) for p in props]))
V2 = json.loads((P / "calib_v2_4p.json").read_text())
Q = json.loads((P / "re_lift" / "calib_all5_q.json").read_text())
res, n_fail = [], 0


def check(name, ok, detail=""):
    global n_fail
    n_fail += 0 if ok else 1
    s = f"[{'通过' if ok else '失败'}] {name}  {detail}"
    print(s, flush=True); res.append(dict(name=name, ok=bool(ok), detail=detail))


def same(o0, o1, keys=("CT", "CQ", "stalled_fraction", "converged")):
    return all(np.array_equal(o0[k], o1[k]) for k in keys)


KW = (dict(), dict(n_grid=32, n_bisect=36))
for base, J, relift in (("v2_4p", V2, False), ("all5_q", Q, True)):
    sets = [("full_fit", J["full_fit"]["params"])] + [(f"第 {f['fold'] + 1} 折", f["params"]) for f in J["folds"]]
    for lab, par in sets:
        for kw in KW:
            if relift:
                with patched():
                    o0 = b0.solve(PolarR(**Polar2().as_dict()).with_(**par), FULL, **kw)
                    o1 = b1.solve(PolarT(**Polar2().as_dict()).with_(**par, tip_k=1.0), FULL, **kw)
            else:
                o0 = b0.solve(Polar2().with_(**par), FULL, **kw)
                o1 = b1.solve(PolarT(**Polar2().as_dict()).with_(**par, tip_k=1.0), FULL, **kw)
            check(f"{base} {lab} {kw or '评估设置'}：TBatch（prandtl，k = 1）与 bemt_v2.Batch 逐位相同", same(o0, o1))
# detail 输出
par = V2["full_fit"]["params"]
o0 = b0.solve(Polar2().with_(**par), FULL, detail=True)
o1 = b1.solve(PolarT(**Polar2().as_dict()).with_(**par), FULL, detail=True)
keys = ("phi", "dT_dr", "dQ_dr", "F", "alpha", "W", "Re", "cl", "cd", "v", "u", "residual")
check("detail 输出（φ、dT/dr、F、迎角、W、Re、cl、cd 等 12 项）逐位相同", all(np.array_equal(o0[k], o1[k]) for k in keys))
# 默认参数
o0 = b0.solve(Polar2(), FULL); o1 = b1.solve(PolarT(), FULL)
check("默认参数：TBatch 与 bemt_v2.Batch 逐位相同", same(o0, o1))

# 2. chord e = 0、shen g = 1e8
pp = PolarT(**Polar2().as_dict()).with_(**par)
oP = b1.solve(pp, FULL)
oC = b1.solve(pp.with_(tip_model="chord", tip_e=0.0), FULL)
check("chord（e = 0）与 prandtl 逐位相同", same(oP, oC))
oS = b1.solve(pp.with_(tip_model="shen", tip_g=1e8), FULL)
check("shen（g = 1e8，F1 = 1）与 prandtl 逐位相同", same(oP, oS))
with patched():
    pq = PolarT(**Polar2().as_dict()).with_(**Q["full_fit"]["params"])
    a = b1.solve(pq, FULL); c = b1.solve(pq.with_(tip_model="chord", tip_e=0.0), FULL); s_ = b1.solve(pq.with_(tip_model="shen", tip_g=1e8), FULL)
check("all5_q 参数下 chord（e = 0）、shen（g = 1e8）与 prandtl 逐位相同", same(a, c) and same(a, s_))

# 3. none + 关叶根 = bemt_v2 tip_loss=False
opt_nohub = FULL.with_(hub_loss=False)
o0 = b0.solve(Polar2().with_(**par), FULL.with_(tip_loss=False))
o1 = b1.solve(pp.with_(tip_model="none"), opt_nohub)
check("none + 关叶根损失 与 bemt_v2 Options(tip_loss=False) 逐位相同", same(o0, o1))

# 4. k 很大 ≈ none；CT 随 k 的变化
oN = b1.solve(pp.with_(tip_model="none"), FULL)
oK = b1.solve(pp.with_(tip_k=1e6), FULL)
d = float(np.max(np.abs(oK["CT"] / oN["CT"] - 1)))
check("k = 1e6 与 none 接近（CT 最大相对差 < 1e-3）", d < 1e-3, f"最大相对差 {d:.2e}")
ks = [0.25, 0.5, 1.0, 2.0, 4.0]
ct = np.array([b1.solve(pp.with_(tip_k=k), FULL)["CT"] for k in ks])
mono = np.all(np.diff(ct, axis=0) >= -1e-12, axis=0)
rat = ct / oN["CT"][None, :]
info = {f"k={k}": dict(CT_over_none_median=float(np.median(rat[i])), min=float(rat[i].min()), max=float(rat[i].max())) for i, k in enumerate(ks)}
check("CT 随 k 单调不减的行占比（只记录）", True, f"{mono.mean():.3f}；CT/CT(none)：" +
      "；".join(f"{k}: 中位 {v['CT_over_none_median']:.4f}（{v['min']:.4f} 到 {v['max']:.4f}）" for k, v in info.items()))
for g in (0.1, 0.3, 1.0, 3.0):
    r_ = b1.solve(pp.with_(tip_model="shen", tip_g=g), FULL)["CT"] / oN["CT"]
    info[f"shen_g={g}"] = dict(CT_over_none_median=float(np.median(r_)), min=float(r_.min()), max=float(r_.max()))
    check(f"shen g = {g} 的 CT/CT(none)（只记录）", True, f"中位 {np.median(r_):.4f}（{r_.min():.4f} 到 {r_.max():.4f}）")
out = dict(n_fail=n_fail, checks=res, magnitude=info, tip_cr_ref=tiploss.TIP_CR_REF)
(HERE / "selfcheck_tip.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(f"失败 {n_fail} 项")
