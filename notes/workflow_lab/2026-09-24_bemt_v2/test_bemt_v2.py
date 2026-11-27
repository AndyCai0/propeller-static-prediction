"""第二版自检：与第一版一致、收敛、单调性、解析解、各新项的基本性质。只用解析解、内部一致性和第一版的计算结果，
不读任何实测性能（与第一版逐行比较用的是第一版的计算值 CT_bemt、CQ_bemt，不是实测列）。
运行：python test_bemt_v2.py
"""
import math
import sys

import numpy as np

from apc_data import V1_DIR, load_apc, v1_stored_rows
from bemt_v2 import FULL, MU, RHO, V1, Batch, Options, Polar2, clcd, solve_one

sys.path.insert(0, str(V1_DIR))
import bemt as v1  # noqa: E402

checks = []


def check(name, ok, detail=""):
    checks.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + ("  " + detail if detail else ""))


props = load_apc()
cases = [dict(**p["geom"], rpm=r["rpm"]) for p in props for r in p["rows"]]
batch = Batch(cases)

# 1. 关掉全部新项 = 第一版：与第一版写下的 1,167 行逐行比较
o = batch.solve(Polar2(), V1)
st = v1_stored_rows()
ct1 = np.array([float(r["CT_bemt"]) for r in st]); cq1 = np.array([float(r["CQ_bemt"]) for r in st])
dct, dcq = np.abs(o["CT"] / ct1 - 1), np.abs(o["CQ"] / cq1 - 1)
n_same = int(((dct < 1e-6) & (dcq < 1e-6)).sum())
check("关掉新项时与第一版逐行一致：相对差 <1e-6 的行 ≥ 95%，其余 CT 差 <0.1%、CQ 差 <1%",
      n_same >= 0.95 * len(ct1) and dct.max() < 1e-3 and dcq.max() < 1e-2,
      f"{n_same}/{len(ct1)} 行 <1e-6；最大 CT {dct.max():.1e}、CQ {dcq.max():.1e}")
# 与第一版求解器现算一支桨（全部转速）
p0 = props[0]
bl = v1.Blade(r_R=p0["geom"]["r_R"], c_R=p0["geom"]["c_R"], beta_deg=p0["geom"]["beta_deg"], R=p0["geom"]["R"],
              B=p0["geom"]["B"], hub_r_R=p0["geom"]["hub_r_R"])
worst = 0.0
for r in p0["rows"][:4]:
    a = v1.solve_static(bl, r["rpm"]); b = solve_one(**p0["geom"], rpm=r["rpm"])
    worst = max(worst, abs(a.CT / b["CT"] - 1), abs(a.CQ / b["CQ"] - 1))
check(f"与第一版求解器现算一致（{p0['prop']}，4 个转速）", worst < 1e-6, f"最大相对差 {worst:.1e}")

# 2. 收敛：第二版全部新项开时，全部站位找到根，解处残差为零，动量与叶素给出同一推力、扭矩
of = batch.solve(Polar2(), FULL, detail=True)
check("全部新项开：1,167 行 × 40 站位全部找到根", of["converged"].all(), f"{of['converged'].mean() * 100:.2f}%")
check("解处残差 |sin²φ − σ′cn/4F| < 1e-9", np.abs(of["residual"]).max() < 1e-9, f"最大 {np.abs(of['residual']).max():.1e}")
mT = 4 * math.pi * RHO * of["r"] * of["F"] * of["v"] ** 2
mQ = 4 * math.pi * RHO * of["r"] ** 2 * of["F"] * of["v"] * of["u"]
sel = of["dT_dr"] > 1e-3 * of["dT_dr"].max()
et = np.abs(mT[sel] / of["dT_dr"][sel] - 1).max()
eq = np.abs(mQ[sel] / of["dQ_dr"][sel] - 1).max()
check("解处动量与叶素推力一致（相对差 <1e-6）", et < 1e-6, f"{et:.1e}")
check("解处动量与叶素扭矩一致（相对差 <2e-2，W 只做 3 次代入）", eq < 2e-2, f"{eq:.1e}")
# 数值收敛：站位数、网格、内部代入次数加倍，结果变化小
sub = Batch(cases[::40]); sub80 = Batch(cases[::40], n_stations=80)
base = sub.solve(Polar2(), FULL)
fine = sub.solve(Polar2(), FULL, n_grid=96, n_bisect=50)
more = sub.solve(Polar2(), FULL.with_(n_inner=8))
s80 = sub80.solve(Polar2(), FULL)
d_grid = max(np.abs(fine["CT"] / base["CT"] - 1).max(), np.abs(fine["CQ"] / base["CQ"] - 1).max())
d_in = max(np.abs(more["CT"] / base["CT"] - 1).max(), np.abs(more["CQ"] / base["CQ"] - 1).max())
d_st = max(np.abs(s80["CT"] / base["CT"] - 1).max(), np.abs(s80["CQ"] / base["CQ"] - 1).max())
check("找根网格加倍，CT、CQ 变化 <0.1%", d_grid < 1e-3, f"{d_grid:.1e}")
check("内部代入 3 → 8 次，CT、CQ 变化 <0.5%", d_in < 5e-3, f"{d_in:.1e}")
check("站位 40 → 80，CT、CQ 变化 <1%", d_st < 1e-2, f"{d_st:.1e}")

# 3. 解析解（第一版的第 1 项）：理想扭转、线性升力、无阻力、无叶尖损失。全部新项开也应不变（不失速）
a = 5.8
lin = Polar2(CL0=0.0, CL_a=a, CLmin=-9, CLmax=9, CD0=0.0, CD2u=0.0, CD2l=0.0, CLCD0=0.0, REexp=0.0, clmax_ceil=99)
R, B, cR = 0.15, 2, 0.08
th_tip = math.radians(4.0)
xs = np.linspace(0.2, 1.0, 81)
sigma = B * cR / math.pi
lam_ref = sigma * a / 16 * (math.sqrt(1 + 32 * th_tip / (sigma * a)) - 1)
CT_ref = 2 * lam_ref ** 2 * (1.0 - 0.2 ** 2) * math.pi ** 3 / 4
for name, opt in (("第一版行为", V1), ("全部新项开", FULL)):
    bb = Batch([dict(r_R=xs, c_R=np.full_like(xs, cR), beta_deg=np.degrees(th_tip / xs), R=R, B=B, rpm=1500)], 80)
    # 与第一版测试相同：积分区间 0.2–1.0
    from bemt_v2 import station_grid
    x2, c2, b2, w2 = station_grid(xs, np.full_like(xs, cR), np.degrees(th_tip / xs), R, 0.0, 80, r_lo=0.2, r_hi=1.0)
    bb.r[0] = x2 * R; bb.c[0] = c2; bb.beta[0] = b2; bb.w[0] = w2
    bb.sigma_p = bb.B * bb.c / (2 * math.pi * bb.r); bb.c_r = bb.c / bb.r
    res = bb.solve(lin, opt.with_(tip_loss=False), detail=True)
    lam = res["v"][0] / (bb.omega[0, 0] * R)
    mid = (x2 > 0.45) & (x2 < 0.95)
    check(f"理想扭转解析解（{name}）：入流比偏差 <2%，CT 偏差 <3%",
          np.abs(lam[mid] / lam_ref - 1).max() < 0.02 and abs(res["CT"][0] / CT_ref - 1) < 0.03,
          f"λ 最大偏差 {100 * np.abs(lam[mid] / lam_ref - 1).max():.2f}%，CT {res['CT'][0]:.5f} 对 {CT_ref:.5f}")

# 4. 各新项的性质
p = Polar2()
al = np.radians(np.linspace(-5, 60, 2000))
Re = np.full_like(al, 5e4); M = np.zeros_like(al); cr = np.full_like(al, 0.2)
cl_v, cd_v, stl = clcd(p, Options(viterna=True), al, Re, M, cr)
a_s = (p.CLmax - p.CL0) / p.CL_a
eps = 1e-7
l1, d1, _ = clcd(p, Options(viterna=True), np.array([a_s - eps, a_s + eps]), np.array([5e4, 5e4]), np.zeros(2), np.array([0.2, 0.2]))
check("Viterna：失速迎角两侧升力、阻力连续", abs(l1[1] - l1[0]) < 1e-5 and abs(d1[1] - d1[0]) < 1e-5,
      f"Δcl {abs(l1[1] - l1[0]):.1e}，Δcd {abs(d1[1] - d1[0]):.1e}")
l9, d9, _ = clcd(p, Options(viterna=True), np.radians([89.0]), np.array([5e4]), np.zeros(1), np.array([0.2]))
check("Viterna：接近 90° 时 cl → 0、cd → CDmax", abs(l9[0]) < 0.1 and abs(d9[0] - p.CDmax) < 0.05, f"cl {l9[0]:.3f}，cd {d9[0]:.3f}")
l_old, d_old, _ = clcd(p, V1, al, Re, M, cr)
l_sd, _, _ = clcd(p, Options(stall_delay=True), al, Re, M, cr)
l_sd0, _, _ = clcd(p.with_(snel_a=0.0), Options(stall_delay=True), al, Re, M, cr)
check("Snel：系数为 0 时与不修正相同；系数 3 时失速后升力只升不降、不超过线性升力",
      np.allclose(l_sd0, l_old) and (l_sd >= l_old - 1e-12).all() and (l_sd <= (p.CL0 + p.CL_a * al) + 1e-12).all())
c_lo, _, _ = clcd(p, Options(re_clmax=True), np.radians([30.0]), np.array([2e4]), np.zeros(1), np.array([0.2]))
c_hi, _, _ = clcd(p, Options(re_clmax=True), np.radians([30.0]), np.array([2e5]), np.zeros(1), np.array([0.2]))
c_k0, _, _ = clcd(p.with_(clmax_re_k=0.0), Options(re_clmax=True), al, Re, M, cr)
check("CLmax(Re)：雷诺数高则失速升力高；k = 0 时与不修正相同", c_hi[0] > c_lo[0] and np.allclose(c_k0, l_old),
      f"Re 2e4 → 2e5：cl {c_lo[0]:.3f} → {c_hi[0]:.3f}")

# 失速延迟只用于内侧：delay_rmax = 0.85 时，r/R > 0.85 的站位与不加失速延迟相同
ob = Batch(cases[::40])
d_in = ob.solve(Polar2(), FULL.with_(delay_rmax=0.85), detail=True)
d_no = ob.solve(Polar2(), FULL.with_(stall_delay=False), detail=True)
outer = ob.x > 0.85
check("失速延迟限于 r/R ≤ 0.85 时，外侧站位的 cl 与不加延迟相同", np.allclose(d_in["cl"][outer], d_no["cl"][outer]))

# 5. 单调性（全部新项开，桨 = 数据集第一支与一支低螺距桨）
g = props[0]["geom"]; rpm = 5000.0
def ct_cq(pp=Polar2(), opt=FULL, dbeta=0.0, gg=g):
    r = solve_one(gg["r_R"], gg["c_R"], np.asarray(gg["beta_deg"]) + dbeta, gg["R"], gg["B"], rpm, gg["hub_r_R"], pp, opt)
    return r["CT"], r["CQ"]
vals = [ct_cq(Polar2(CLmax=x))[0] for x in (0.9, 1.1, 1.3, 1.5)]
check("CLmax 增大，CT 不减", all(np.diff(vals) >= -1e-9), " → ".join(f"{v:.4f}" for v in vals))
vals = [ct_cq(Polar2(CD0=x))[1] for x in (0.01, 0.02, 0.03, 0.05)]
check("CD0 增大，CQ 增大", all(np.diff(vals) > 0), " → ".join(f"{v:.5f}" for v in vals))
vals = [ct_cq(Polar2(CDmax=x))[1] for x in (1.0, 1.5, 2.0, 2.5)]
check("CDmax 增大，CQ 不减", all(np.diff(vals) >= -1e-9), " → ".join(f"{v:.5f}" for v in vals))
vals = [ct_cq(Polar2(snel_a=x))[0] for x in (0.0, 1.0, 3.0, 6.0)]
check("Snel 系数增大，CT 不减", all(np.diff(vals) >= -1e-9), " → ".join(f"{v:.4f}" for v in vals))
low = min(props, key=lambda q: q["P_in"] / q["D_in"])
a0, a3 = ct_cq(gg=low["geom"]), ct_cq(gg=low["geom"], dbeta=3.0)
check(f"低螺距桨（{low['prop']}）桨叶角加 3°：CT、CQ 都上升", a3[0] > a0[0] and a3[1] > a0[1],
      f"CT {a0[0]:.4f} → {a3[0]:.4f}，CQ {a0[1]:.5f} → {a3[1]:.5f}")
t_on, t_off = ct_cq(), ct_cq(opt=FULL.with_(tip_loss=False, hub_loss=False))
check("叶尖损失使 CT 下降", t_on[0] < t_off[0], f"{t_off[0]:.4f} → {t_on[0]:.4f}")

print("BEMT V2 SELFTEST", "PASS" if all(checks) else "FAIL", f"（{sum(checks)}/{len(checks)}）")
