"""relift.py 的自检：只用内部一致性，不读实测性能。输出写到 selftest_output.txt。"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import bemt_v2  # noqa: E402
from bemt_v2 import FULL, V1, Batch, Polar2  # noqa: E402
from apc_data import load_apc  # noqa: E402
from relift import PolarR, clcd_relift, lift_line, patched  # noqa: E402

CAL = json.load(open(HERE.parent / "calib_v2_4p.json"))
FULL_FIT = CAL["full_fit"]["params"]
lines = []
n_fail = 0


def check(name, ok, detail=""):
    global n_fail
    n_fail += 0 if ok else 1
    s = f"[{'通过' if ok else '失败'}] {name}  {detail}"
    print(s, flush=True); lines.append(s)


rng = np.random.default_rng(1)
N = 20000
alpha = rng.uniform(-0.4, 1.4, N); Re = 10 ** rng.uniform(3.3, 5.7, N); mach = rng.uniform(0, 0.6, N)
c_r = rng.uniform(0.02, 0.6, N); x = rng.uniform(0.15, 1.0, N)

# 1. 新参数为 0 时与 bemt_v2.clcd 逐位相同
for opt, on in ((FULL, "FULL"), (V1, "V1"), (FULL.with_(delay_rmax=0.85), "FULL, delay_rmax 0.85")):
    for pp, pn in ((Polar2(), "默认参数"), (Polar2().with_(**FULL_FIT), "full_fit")):
        a = bemt_v2.clcd(pp, opt, alpha, Re, mach, c_r, x)
        b = clcd_relift(PolarR(**pp.as_dict()), opt, alpha, Re, mach, c_r, x)
        same = all(np.array_equal(u, v) for u, v in zip(a, b))
        check(f"新参数为 0 与 bemt_v2.clcd 逐位相同（{on}，{pn}）", same)

# 2. 雷诺数 = REref 时，任意新参数都不改变 cl、cd
pp = PolarR(**Polar2().with_(**FULL_FIT).as_dict()).with_(re_m=0.4, re_q=-1.5)
Rr = np.full(N, pp.REref)
a = bemt_v2.clcd(Polar2().with_(**FULL_FIT), FULL, alpha, Rr, mach, c_r, x)
b = clcd_relift(pp, FULL, alpha, Rr, mach, c_r, x)
d = max(float(np.max(np.abs(u - v))) for u, v in zip(a[:2], b[:2]))
check("Re = REref 时 re_m、re_q 不起作用", d < 1e-12, f"最大差 {d:.1e}")

# 3. 零升迎角与斜率的定义
cla, a0 = lift_line(pp, np.array([pp.REref * math.e, 3.0e4, 5e3, 1e6]))
exp_cla = pp.CL_a * np.array([math.e ** 0.4, (3e4 / 7e4) ** 0.4, (1e4 / 7e4) ** 0.4, (3e5 / 7e4) ** 0.4])
exp_a0 = -pp.CL0 / pp.CL_a + math.radians(-1.5) * np.log(np.array([math.e, 3e4 / 7e4, 1e4 / 7e4, 3e5 / 7e4]))
check("CL_a(Re)、α0(Re) 与公式一致，Re 截在 1 万到 30 万", np.allclose(cla, exp_cla, rtol=1e-12) and np.allclose(a0, exp_a0, rtol=1e-12))

# 4. 线性升力为 0 的迎角 = α0(Re)
Rt = np.array([1.5e4, 4e4, 1.2e5])
_, a0t = lift_line(pp, Rt)
cl0, _, _ = clcd_relift(pp, V1, a0t, Rt, np.zeros(3), np.full(3, 0.05))
check("迎角 = α0(Re) 时 cl = 0", np.max(np.abs(cl0)) < 1e-12, f"最大 |cl| {np.max(np.abs(cl0)):.1e}")

# 5. 方向：re_m > 0 或 re_q < 0 时，低雷诺数同一迎角的升力降低、高雷诺数升高（附着流段）
aa = np.full(2, math.radians(3.0)); RR = np.array([2e4, 2e5])
base = clcd_relift(PolarR(**Polar2().as_dict()), V1, aa, RR, np.zeros(2), np.full(2, 0.05))[0]
for kw in (dict(re_m=0.3), dict(re_q=-1.0)):
    cl = clcd_relift(PolarR(**Polar2().as_dict()).with_(**kw), V1, aa, RR, np.zeros(2), np.full(2, 0.05))[0]
    check(f"{kw}：Re 2 万升力降低、20 万升高", cl[0] < base[0] and cl[1] > base[1], f"{base.round(4)} → {cl.round(4)}")

# 6. Viterna 在失速点连续（雷诺数变化的升力线下）
pv = PolarR(**Polar2().with_(**FULL_FIT).as_dict()).with_(re_m=0.4, re_q=-1.5)
opt_nd = FULL.with_(stall_delay=False)
worst = 0.0
for R_ in (1.2e4, 3e4, 7e4, 1.5e5, 4e5):
    for M_ in (0.0, 0.3):
        cla, a0 = lift_line(pv, np.array([R_]))
        clmax = np.clip(pv.CLmax * (R_ / pv.REref) ** pv.clmax_re_k, pv.clmax_floor, pv.clmax_ceil)
        bpg = math.sqrt(1 - M_ ** 2)
        a_s = float(a0[0] + clmax * bpg / cla[0])
        e = 1e-9
        lo_ = clcd_relift(pv, opt_nd, np.array([a_s - e]), np.array([R_]), np.array([M_]), np.array([0.1]))
        hi_ = clcd_relift(pv, opt_nd, np.array([a_s + e]), np.array([R_]), np.array([M_]), np.array([0.1]))
        worst = max(worst, abs(float(lo_[0][0] - hi_[0][0])), abs(float(lo_[1][0] - hi_[1][0])))
check("Viterna 在 α_s 两侧 cl、cd 连续（5 个 Re × 2 个 M）", worst < 1e-6, f"最大跳变 {worst:.1e}")

# 7. 整批 APC：新参数为 0 时 CT、CQ 与未替换时逐位相同；给极端参数时所有站位都找到根
props = load_apc()
cases = [dict(**p["geom"], rpm=r["rpm"]) for p in props for r in p["rows"]]
bt = Batch(cases)
pf = Polar2().with_(**FULL_FIT)
t0 = time.time(); o0 = bt.solve(pf, FULL); t1 = time.time()
with patched():
    o1 = bt.solve(PolarR(**pf.as_dict()), FULL)
check("1,167 行 APC：替换后新参数为 0，CT、CQ 逐位相同", np.array_equal(o0["CT"], o1["CT"]) and np.array_equal(o0["CQ"], o1["CQ"]),
      f"（单次全批求解 {t1 - t0:.1f} 秒）")
check("替换已恢复", bemt_v2.clcd is not clcd_relift)
for kw in (dict(re_m=1.0, re_q=-4.0), dict(re_m=1.0, re_q=2.0), dict(re_m=-0.3, re_q=-4.0), dict(re_m=-0.3, re_q=2.0), dict(re_m=0.4, re_q=-1.2)):
    with patched():
        o = bt.solve(PolarR(**pf.as_dict()).with_(**kw), FULL, detail=True)
    conv = float(o["converged"].mean())
    res = float(np.nanmax(np.abs(np.where(o["converged"], o["residual"], 0.0))))
    check(f"1,167 行 × 40 站位，{kw}：全部站位找到根", conv == 1.0, f"找到根的比例 {conv:.5f}，解处残差最大 {res:.1e}")

# 8. 找根网格加倍、二分加次数，结果不变（新参数取 re_m 0.4、re_q −1.2）
with patched():
    pa = PolarR(**pf.as_dict()).with_(re_m=0.4, re_q=-1.2)
    oa = bt.solve(pa, FULL); ob = bt.solve(pa, FULL, n_grid=96, n_bisect=50)
dct = float(np.max(np.abs(oa["CT"] / ob["CT"] - 1))); dcq = float(np.max(np.abs(oa["CQ"] / ob["CQ"] - 1)))
check("找根网格 48 → 96、二分 40 → 50：CT、CQ 不变", max(dct, dcq) < 1e-6, f"最大相对差 CT {dct:.1e}、CQ {dcq:.1e}")

lines.append(f"失败 {n_fail} 项")
(HERE / "selftest_output.txt").write_text("\n".join(lines) + "\n")
print(f"失败 {n_fail} 项")
