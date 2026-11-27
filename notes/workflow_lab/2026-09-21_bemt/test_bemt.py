"""叶素动量求解器的自检。只用解析解和内部一致性，不读任何实测性能。
运行：python test_bemt.py
"""
import math

import numpy as np

import bemt
from bemt import Blade, Polar, solve_static, solve_station

checks = []


def check(name, ok, detail=""):
    checks.append(ok)
    print(("PASS " if ok else "FAIL ") + name + ("  " + detail if detail else ""))


# 1. 解析解：等弦长、理想扭转 θ = θ_tip/x、cl = a·α、无阻力、无叶尖损失。
#    小角度下入流比沿半径均匀：λ = (σa/16)[√(1 + 32θ_tip/(σa)) − 1]（Leishman，悬停叶素动量理论）。
a = 5.8
lin = Polar(CL0=0.0, CL_a=a, CLmin=-9, CLmax=9, CD0=0.0, CD2u=0.0, CD2l=0.0, CLCD0=0.0, REexp=0.0)
R, B, cR = 0.15, 2, 0.08
theta_tip = math.radians(4.0)
xs = np.linspace(0.2, 1.0, 81)
blade = Blade(r_R=xs, c_R=np.full_like(xs, cR), beta_deg=np.degrees(theta_tip / xs), R=R, B=B, polar=lin)
sigma = B * cR * R / (math.pi * R)
lam_ref = sigma * a / 16 * (math.sqrt(1 + 32 * theta_tip / (sigma * a)) - 1)
omega = 1500 * 2 * math.pi / 60
worst = 0.0
for x in (0.5, 0.7, 0.9):
    s = solve_station(blade, x * R, cR * R, theta_tip / x, omega, tip_loss=False)
    lam = s["v"] / (omega * R)
    worst = max(worst, abs(lam / lam_ref - 1))
check("理想扭转：入流比与解析解一致（0.5R、0.7R、0.9R，容差 2%）", worst < 0.02, f"最大偏差 {100 * worst:.2f}%，λ_ref = {lam_ref:.5f}")
res = solve_static(blade, 1500, n_stations=80, r_lo=0.2, r_hi=1.0, tip_loss=False)
CT_h = 2 * lam_ref ** 2 * (1.0 ** 2 - 0.2 ** 2)
CT_ref = CT_h * math.pi ** 3 / 4
check("理想扭转：推力系数与解析解一致（容差 3%）", abs(res.CT / CT_ref - 1) < 0.03, f"BEMT {res.CT:.5f}，解析 {CT_ref:.5f}")

# 2. 解处动量与叶素两种算法给出同一个推力和扭矩
real = Blade(r_R=xs, c_R=0.18 - 0.1 * xs, beta_deg=np.degrees(np.arctan(0.7 / (math.pi * xs))), R=0.127, B=2, hub_r_R=0.08)
om = 6000 * 2 * math.pi / 60
worst_t = worst_q = 0.0
for x in (0.3, 0.5, 0.75, 0.95):
    c = float(np.interp(x, xs, real.c_R)) * real.R
    b = math.radians(float(np.interp(x, xs, real.beta_deg)))
    s = solve_station(real, x * real.R, c, b, om)
    mT = 4 * math.pi * bemt.RHO * s["r"] * s["F"] * s["v"] ** 2
    mQ = 4 * math.pi * bemt.RHO * s["r"] ** 2 * s["F"] * s["v"] * s["u"]
    worst_t = max(worst_t, abs(mT / s["dT_dr"] - 1))
    worst_q = max(worst_q, abs(mQ / s["dQ_dr"] - 1))
check("解处动量与叶素的推力一致", worst_t < 1e-6, f"{worst_t:.2e}")
check("解处动量与叶素的扭矩一致", worst_q < 1e-3, f"{worst_q:.2e}")

# 3. 关掉雷诺数修正后，系数不随转速变（马赫数影响很小）
flat = Polar(REexp=0.0)
b2 = Blade(r_R=real.r_R, c_R=real.c_R, beta_deg=real.beta_deg, R=real.R, B=2, hub_r_R=0.08, polar=flat)
r1, r2 = solve_static(b2, 2000), solve_static(b2, 4000)
check("无雷诺数修正时 CT 不随转速变（容差 1%）", abs(r2.CT / r1.CT - 1) < 0.01, f"{r1.CT:.5f} → {r2.CT:.5f}")

# 4. 方向性：叶尖损失使推力下降；三叶推力高于两叶；加大桨叶角推力上升
with_tip, no_tip = solve_static(real, 6000), solve_static(real, 6000, tip_loss=False)
check("叶尖损失使 CT 下降", with_tip.CT < no_tip.CT, f"{no_tip.CT:.4f} → {with_tip.CT:.4f}")
b3 = Blade(r_R=real.r_R, c_R=real.c_R, beta_deg=real.beta_deg, R=real.R, B=3, hub_r_R=0.08)
check("三叶 CT 高于两叶", solve_static(b3, 6000).CT > with_tip.CT)
# 螺距比 0.7 的示例桨在静态下 40 个站位里有 33 个已经失速（cl 被截在 CLmax），再加桨叶角推力不升、只有扭矩升，
# 这是失速截断的正常表现。方向性检查改用螺距比 0.4、多数站位未失速的桨。
low = Blade(r_R=xs, c_R=0.18 - 0.1 * xs, beta_deg=np.degrees(np.arctan(0.4 / (math.pi * xs))), R=0.127, B=2, hub_r_R=0.08)
low3 = Blade(r_R=xs, c_R=0.18 - 0.1 * xs, beta_deg=low.beta_deg + 3.0, R=0.127, B=2, hub_r_R=0.08)
r_low, r_low3 = solve_static(low, 6000), solve_static(low3, 6000)
check("低螺距桨：桨叶角加 3° 后 CT 与 CQ 都上升", r_low3.CT > r_low.CT and r_low3.CQ > r_low.CQ,
      f"CT {r_low.CT:.4f} → {r_low3.CT:.4f}，CQ {r_low.CQ:.5f} → {r_low3.CQ:.5f}")
bp = Blade(r_R=real.r_R, c_R=real.c_R, beta_deg=real.beta_deg + 3.0, R=real.R, B=2, hub_r_R=0.08)
check("高螺距桨（多数站位失速）：桨叶角加 3° 后 CQ 上升", solve_static(bp, 6000).CQ > with_tip.CQ)

# 5. 全部站位收敛，数值在常见范围内
conv = all(s["converged"] for s in with_tip.stations)
check("示例桨全部站位收敛", conv)
check("示例桨的 CT、CP 在常见范围内（CT 0.05–0.20，CP 0.02–0.12）", 0.05 < with_tip.CT < 0.20 and 0.02 < with_tip.CP < 0.12,
      f"CT {with_tip.CT:.4f}，CP {with_tip.CP:.4f}")

print("BEMT SELFTEST", "PASS" if all(checks) else "FAIL", f"（{sum(checks)}/{len(checks)}）")
