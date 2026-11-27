"""叶素动量方法（静态工况，V = 0）：由弦长分布、桨叶角分布、叶片数、直径、转速算推力系数与扭矩系数。

推导（静态，单位：SI）。每个半径 r 上有两个未知量：桨盘处的轴向诱导速度 v 与切向诱导速度 u。
  动量：  dT = 4πρ r F v² dr                 （流过圆环的质量流量 2πr dr ρ v，远尾流速度 2v；F 为叶尖、叶根损失系数）
          dQ = 4πρ r² F v u dr                （远尾流切向速度 2u）
  叶素：  W² = v² + (Ωr − u)²，φ = atan2(v, Ωr − u)，α = β − φ
          dT = ½ρW² B c (cl cosφ − cd sinφ) dr = ½ρW² B c cn dr
          dQ = ½ρW² B c (cl sinφ + cd cosφ) r dr = ½ρW² B c ct r dr
  令 σ' = Bc/(2πr)，两式分别相等并用 v = W sinφ 消去 v、u，得到只含 φ 的方程：
          sin²φ = σ' cn / (4F)                  …… 残差 R(φ) = sin²φ − σ' cn/(4F)
          u/W = σ' ct / (4F sinφ)，W = Ωr / (cosφ + u/W)
  在 (0, β − α₀) 内 R 由负变正（α₀ 为零升力迎角），用 Brent 法求根。cl、cd 依赖雷诺数 Re = ρWc/μ，
  W 又依赖 ct，所以每次残差计算内部对 W 做两次代入。

翼型升阻模型采用 QPROP 的参数化形式（Drela，qprop_doc.txt，2026-09-21 从 MIT 网站核对）：
  cl = (CL0 + CL_a·α)/√(1−M²)，截断在 [CLmin, CLmax]
  cd = [CD0 + CD2·(cl − CLCD0)²]·(Re/REref)^REexp，cl > CLCD0 用 CD2u，否则 CD2l
  失速（cl 被截断）时 cd 另加 2·sin²(α − aCD0)，aCD0 = (CLCD0 − CL0)/CL_a
默认参数是 QPROP 文档里示例桨文件（Graupner CAM 6x3）的数值，事先固定，没有按任何实测结果调整。

系数定义与 UIUC 一致：CT = T/(ρ n² D⁴)，CQ = Q/(ρ n² D⁵)，CP = 2π CQ，n 为每秒转数。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq

RHO = 1.225          # kg/m³，海平面标准大气
MU = 1.81e-5         # Pa·s
A_SOUND = 340.3      # m/s


@dataclass(frozen=True)
class Polar:
    """QPROP 形式的翼型升阻参数。默认值 = qprop_doc.txt 的示例桨文件。"""
    CL0: float = 0.50
    CL_a: float = 5.8
    CLmin: float = -0.3
    CLmax: float = 1.2
    CD0: float = 0.028
    CD2u: float = 0.050
    CD2l: float = 0.020
    CLCD0: float = 0.5
    REref: float = 70000.0
    REexp: float = -0.7

    def clcd(self, alpha, Re, mach=0.0):
        beta_pg = math.sqrt(max(1.0 - min(mach, 0.9) ** 2, 0.19))
        cl_lin = (self.CL0 + self.CL_a * alpha) / beta_pg
        cl = min(max(cl_lin, self.CLmin), self.CLmax)
        stalled = cl != cl_lin
        cd2 = self.CD2u if cl > self.CLCD0 else self.CD2l
        cd = (self.CD0 + cd2 * (cl - self.CLCD0) ** 2) * (max(Re, 1e3) / self.REref) ** self.REexp
        if stalled:
            a_cd0 = (self.CLCD0 - self.CL0) / self.CL_a
            cd += 2.0 * math.sin(alpha - a_cd0) ** 2
        return cl, cd

    @property
    def alpha_zero_lift(self):
        return -self.CL0 / self.CL_a


@dataclass
class Blade:
    r_R: np.ndarray            # 站位 r/R
    c_R: np.ndarray            # 弦长比 c/R
    beta_deg: np.ndarray       # 桨叶角，度，弦线（前后缘连线）相对旋转平面
    R: float                   # 半径，m
    B: int = 2                 # 叶片数
    hub_r_R: float = 0.0       # 桨毂半径比，用于叶根损失；0 表示不计
    polar: Polar = field(default_factory=Polar)


@dataclass
class Result:
    CT: float
    CQ: float
    CP: float
    T: float
    Q: float
    stations: list


def _prandtl(B, r, R, r_hub, phi):
    s = max(abs(math.sin(phi)), 1e-6)
    f_tip = B / 2.0 * (R - r) / (r * s)
    F = 2.0 / math.pi * math.acos(min(1.0, math.exp(-f_tip)))
    if r_hub > 0 and r > r_hub:
        f_hub = B / 2.0 * (r - r_hub) / (r_hub * s)
        F *= 2.0 / math.pi * math.acos(min(1.0, math.exp(-f_hub)))
    return max(F, 1e-4)


def solve_station(blade: Blade, r, c, beta, omega, rho=RHO, mu=MU, tip_loss=True):
    """单个站位的解。返回 dict（phi、alpha、cl、cd、Re、W、v、u、dT_dr、dQ_dr、converged）。"""
    R, B, polar = blade.R, blade.B, blade.polar
    sigma_p = B * c / (2.0 * math.pi * r)
    r_hub = blade.hub_r_R * R

    def state(phi):
        F = _prandtl(B, r, R, r_hub, phi) if tip_loss else 1.0
        alpha = beta - phi
        W = omega * r / max(math.cos(phi), 1e-6)          # 初值：不计切向诱导
        cl = cd = ct = cn = 0.0
        for _ in range(3):
            Re = rho * W * c / mu
            cl, cd = polar.clcd(alpha, Re, W / A_SOUND)
            cn = cl * math.cos(phi) - cd * math.sin(phi)
            ct = cl * math.sin(phi) + cd * math.cos(phi)
            u_over_W = sigma_p * ct / (4.0 * F * max(math.sin(phi), 1e-6))
            W = omega * r / max(math.cos(phi) + u_over_W, 1e-6)
        return F, alpha, W, Re, cl, cd, cn, ct

    def residual(phi):
        F, _, _, _, _, _, cn, _ = state(phi)
        return math.sin(phi) ** 2 - sigma_p * cn / (4.0 * F)

    lo = 1e-4
    hi = min(beta - polar.alpha_zero_lift, math.radians(89.0))
    out = {"r": r, "c": c, "beta": beta, "converged": False, "dT_dr": 0.0, "dQ_dr": 0.0}
    if hi <= lo:
        return out
    flo, fhi = residual(lo), residual(hi)
    if flo * fhi > 0:
        # 没有变号：在区间内取样找变号点（失速截断会使残差不单调）
        grid = np.linspace(lo, hi, 60)
        vals = [residual(p) for p in grid]
        idx = [i for i in range(len(grid) - 1) if vals[i] * vals[i + 1] <= 0]
        if not idx:
            return out
        lo, hi = grid[idx[0]], grid[idx[0] + 1]
    phi = brentq(residual, lo, hi, xtol=1e-10, maxiter=200)
    F, alpha, W, Re, cl, cd, cn, ct = state(phi)
    q = 0.5 * rho * W * W * B * c
    out.update({"converged": True, "phi": phi, "alpha": alpha, "F": F, "W": W, "Re": Re, "cl": cl, "cd": cd,
                "v": W * math.sin(phi), "u": omega * r - W * math.cos(phi),
                "dT_dr": q * cn, "dQ_dr": q * ct * r})
    return out


def solve_static(blade: Blade, rpm, n_stations=40, r_lo=None, r_hi=0.995, rho=RHO, mu=MU, tip_loss=True) -> Result:
    """静态工况。站位在 [r_lo, r_hi]·R 内按余弦分布加密两端，几何线性插值；沿半径用梯形法积分。

    r_lo 缺省取几何表的最小站位与 0.15 的较大者：更靠内是桨毂过渡段，不是翼型。
    """
    omega = rpm * 2.0 * math.pi / 60.0
    n = rpm / 60.0
    D = 2.0 * blade.R
    rr = np.asarray(blade.r_R, float)
    lo = max(float(rr.min()), 0.15, blade.hub_r_R + 0.02) if r_lo is None else r_lo
    hi = min(float(rr.max()), r_hi)
    th = np.linspace(0.0, math.pi, n_stations)
    xs = lo + (hi - lo) * 0.5 * (1.0 - np.cos(th))
    cs = np.interp(xs, rr, blade.c_R) * blade.R
    bs = np.radians(np.interp(xs, rr, blade.beta_deg))
    st = [solve_station(blade, x * blade.R, c, b, omega, rho, mu, tip_loss) for x, c, b in zip(xs, cs, bs)]
    dT = np.array([s["dT_dr"] for s in st])
    dQ = np.array([s["dQ_dr"] for s in st])
    rs = xs * blade.R
    T = float(np.trapz(dT, rs))
    Q = float(np.trapz(dQ, rs))
    CT = T / (rho * n * n * D ** 4)
    CQ = Q / (rho * n * n * D ** 5)
    return Result(CT=CT, CQ=CQ, CP=2.0 * math.pi * CQ, T=T, Q=Q, stations=st)
