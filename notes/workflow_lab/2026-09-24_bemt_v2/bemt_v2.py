"""叶素动量方法第二版（静态工况，V = 0）。在第一版 `2026-09-21_bemt/bemt.py` 的基础上：

  求解方程不变：每个站位只含入流角 φ 的一个方程 sin²φ = σ′·cn/(4F)，σ′ = Bc/(2πr)；
  cl、cd 依赖雷诺数与马赫数，W 依赖切向诱导，每次残差计算内部对 W 做 n_inner 次代入（第一版是 3 次）。
  改成对所有站位、所有转速一起算（numpy 向量化）：先在 (1e-4, β − α₀) 上取 n_grid 个点找第一个变号区间，
  再二分 n_bisect 次。第一版在两端变号时用 Brent 法、不变号时才取网格，两者只在一个站位有多个根时可能取到不同的根。

每项修正都有开关（Options），便于逐项看贡献：
  (a) tangential   切向诱导速度。第一版已有；关掉时 u = 0、W = Ωr/cosφ。
  (b) viterna      失速后升阻力按 Viterna–Corrigan 外推（Viterna & Corrigan 1982，NASA CP-2230；出处按文献备忘，公式为通行写法，未核对原文）：
                   α > α_s 时 CL = A1·sin2α + A2·cos²α/sinα，CD = B1·sin²α + B2·cosα，
                   B1 = CDmax，A1 = B1/2，A2 = (CL_s − CDmax·sinα_s·cosα_s)·sinα_s/cos²α_s，
                   B2 = (CD_s − CDmax·sin²α_s)/cosα_s。α_s 取线性升力达到 CLmax 的迎角，CL_s = CLmax，
                   CD_s = 该处的剖面阻力，因此在 α_s 处升力、阻力都连续。CDmax 默认 2.0，即平板在 90° 的阻力，
                   与第一版失速阻力项 2·sin²(α − α_CD0) 里的 2 相同。
                   关掉时沿用第一版：cl 截在 CLmax，cd 另加 CDmax·sin²(α − α_CD0)。
  (c) stall_delay  旋转失速延迟，Snel 形式（Snel, Houwink & Bosschers 1994，ECN-C--93-052；未核对原文）：
                   cl_3D = cl_2D + f·(cl_lin − cl_2D)，f = min(a·(c/r)ⁿ, 1)，a = 3、n = 2，只改升力。
                   cl_lin 是线性升力线在同一迎角的值（Snel 原文用势流升力 2π(α − α₀)，这里用本模型自己的升力线斜率）。
                   选 Snel 而不选 Corrigan–Schillings 的理由：Snel 只需要局部 c/r，一个系数，容易单独开关和标定；
                   Corrigan–Schillings 要先定失速延迟角与分离点的压力梯度参数 K，并需要翼型的失速迎角数据，
                   这批桨没有逐截面的翼型资料。Snel 原本针对风力机（c/r 小），螺旋桨内侧 c/r 可到 0.5，
                   所以 f 截在 1，即最多恢复到线性升力。可选只用于内侧站位（delay_rmax，例如 0.85，
                   McCrink 与 Gregory 的做法；Breton 2008 比较六种延迟模型，发现普遍高估失速区载荷、叶尖尤甚）。
  (d) re_clmax     CLmax 随站位雷诺数变化：CLmax(Re) = CLmax·(Re/REref)^k，k 默认 0.1，并截在 [0.6, 2.0]。
                   k 是本次假设的量级，参照低雷诺数翼型风洞数据里 CLmax 随雷诺数上升的一般趋势，没有逐篇核对具体数字。
                   剖面阻力随雷诺数的关系第一版已有（QPROP 形式，整条阻力曲线乘 (Re/REref)^REexp，REexp = −0.7），
                   第二版沿用，不另加。
  (e) tip_loss / hub_loss  Prandtl 叶尖损失，毂损失（第一版在桨毂半径 > 0 时就计入）。

翼型参数默认值 = 第一版（QPROP 文档示例桨的数值）。Options() 的默认值 = 第一版的行为（a、e 开，b、c、d 关）。
系数定义与 UIUC 一致：CT = T/(ρn²D⁴)，CQ = Q/(ρn²D⁵)，CP = 2π·CQ。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace, asdict

import numpy as np

RHO = 1.225
MU = 1.81e-5
A_SOUND = 340.3


@dataclass(frozen=True)
class Polar2:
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
    CDmax: float = 2.0          # 失速后阻力上限（第一版失速阻力项里的 2；Viterna 的 CDmax）
    snel_a: float = 3.0
    snel_n: float = 2.0
    clmax_re_k: float = 0.1
    clmax_floor: float = 0.6
    clmax_ceil: float = 2.0

    def with_(self, **kw):
        return replace(self, **kw)

    def as_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class Options:
    tangential: bool = True
    tip_loss: bool = True
    hub_loss: bool = True
    viterna: bool = False
    stall_delay: bool = False
    re_clmax: bool = False
    delay_rmax: float = 1.0     # 失速延迟只用于 r/R ≤ delay_rmax 的站位；1.0 = 全部站位（默认）
    n_inner: int = 3

    def with_(self, **kw):
        return replace(self, **kw)


V1 = Options()                                                     # 第一版的行为
FULL = Options(viterna=True, stall_delay=True, re_clmax=True)      # 第二版全部新项


def clcd(p: Polar2, opt: Options, alpha, Re, mach, c_r, x=None):
    """向量化的升阻力。返回 cl、cd、是否失速（线性升力超出 [CLmin, CLmax] 的站位）。"""
    bpg = np.sqrt(np.maximum(1.0 - np.minimum(mach, 0.9) ** 2, 0.19))
    Reg = np.maximum(Re, 1e3)
    if opt.re_clmax:
        clmax = np.clip(p.CLmax * (Reg / p.REref) ** p.clmax_re_k, p.clmax_floor, p.clmax_ceil)
    else:
        clmax = p.CLmax
    cl_lin = (p.CL0 + p.CL_a * alpha) / bpg
    cl = np.minimum(np.maximum(cl_lin, p.CLmin), clmax)
    hi = cl_lin > clmax
    lo = cl_lin < p.CLmin
    cd2 = np.where(cl > p.CLCD0, p.CD2u, p.CD2l)
    cd = (p.CD0 + cd2 * (cl - p.CLCD0) ** 2) * (Reg / p.REref) ** p.REexp
    a_cd0 = (p.CLCD0 - p.CL0) / p.CL_a
    if not opt.viterna:
        cd = cd + np.where(hi | lo, p.CDmax * np.sin(alpha - a_cd0) ** 2, 0.0)
    else:
        cd = cd + np.where(lo, p.CDmax * np.sin(alpha - a_cd0) ** 2, 0.0)
        a_s = np.maximum((clmax * bpg - p.CL0) / p.CL_a, math.radians(1.0))
        sa, ca = np.sin(a_s), np.cos(a_s)
        A2 = (clmax - p.CDmax * sa * ca) * sa / ca ** 2
        B2 = (cd - p.CDmax * sa ** 2) / ca          # cd 此处 = 截在 CLmax 的剖面阻力 = CD_s
        aa = np.clip(alpha, a_s, math.radians(89.0))
        cl_v = 0.5 * p.CDmax * np.sin(2.0 * aa) + A2 * np.cos(aa) ** 2 / np.sin(aa)
        cd_v = p.CDmax * np.sin(aa) ** 2 + B2 * np.cos(aa)
        cl = np.where(hi, cl_v, cl)
        cd = np.where(hi, cd_v, cd)
    if opt.stall_delay:
        f = np.minimum(p.snel_a * c_r ** p.snel_n, 1.0)
        if x is not None and opt.delay_rmax < 1.0:
            f = np.where(x <= opt.delay_rmax, f, 0.0)
        cl = np.where(hi, cl + f * (cl_lin - cl), cl)
    return cl, cd, hi | lo


def station_grid(r_R, c_R, beta_deg, R, hub_r_R=0.0, n_stations=40, r_lo=None, r_hi=0.995):
    """与第一版 solve_static 相同的站位（余弦加密两端）与梯形积分权重。返回 xs、c（m）、β（rad）、权重（m）。"""
    rr = np.asarray(r_R, float)
    lo = max(float(rr.min()), 0.15, hub_r_R + 0.02) if r_lo is None else r_lo
    hi = min(float(rr.max()), r_hi)
    th = np.linspace(0.0, math.pi, n_stations)
    xs = lo + (hi - lo) * 0.5 * (1.0 - np.cos(th))
    cs = np.interp(xs, rr, c_R) * R
    bs = np.radians(np.interp(xs, rr, beta_deg))
    rs = xs * R
    w = np.zeros_like(rs)
    d = np.diff(rs)
    w[:-1] += 0.5 * d
    w[1:] += 0.5 * d
    return xs, cs, bs, w


class Batch:
    """一批（几何, 转速）工况，全部站位一起求解。cases: dict(r_R, c_R, beta_deg, R, B, hub_r_R, rpm)。"""

    def __init__(self, cases, n_stations=40):
        K, S = len(cases), n_stations
        self.K, self.S = K, S
        self.r = np.zeros((K, S)); self.c = np.zeros((K, S)); self.beta = np.zeros((K, S)); self.w = np.zeros((K, S))
        self.omega = np.zeros((K, 1)); self.R = np.zeros((K, 1)); self.B = np.zeros((K, 1)); self.rhub = np.zeros((K, 1))
        self.n = np.zeros(K); self.D = np.zeros(K)
        for k, cs in enumerate(cases):
            xs, cc, bb, w = station_grid(cs["r_R"], cs["c_R"], cs["beta_deg"], cs["R"], cs.get("hub_r_R", 0.0), S)
            self.r[k] = xs * cs["R"]; self.c[k] = cc; self.beta[k] = bb; self.w[k] = w
            self.omega[k] = cs["rpm"] * 2 * math.pi / 60; self.R[k] = cs["R"]; self.B[k] = cs["B"]
            self.rhub[k] = cs.get("hub_r_R", 0.0) * cs["R"]
            self.n[k] = cs["rpm"] / 60; self.D[k] = 2 * cs["R"]
        self.sigma_p = self.B * self.c / (2 * math.pi * self.r)
        self.c_r = self.c / self.r
        self.x = self.r / self.R

    def _F(self, phi, opt):
        if not opt.tip_loss:
            return np.ones_like(phi)
        s = np.maximum(np.abs(np.sin(phi)), 1e-6)
        f_tip = self.B / 2.0 * (self.R - self.r) / (self.r * s)
        F = 2.0 / math.pi * np.arccos(np.minimum(1.0, np.exp(-f_tip)))
        if opt.hub_loss:
            has = (self.rhub > 0) & (self.r > self.rhub)
            rh = np.where(self.rhub > 0, self.rhub, 1.0)
            f_hub = self.B / 2.0 * (self.r - rh) / (rh * s)
            F = F * np.where(has, 2.0 / math.pi * np.arccos(np.minimum(1.0, np.exp(-np.abs(f_hub)))), 1.0)
        return np.maximum(F, 1e-4)

    def _state(self, phi, p, opt, rho, mu):
        F = self._F(phi, opt)
        alpha = self.beta - phi
        cph, sph = np.cos(phi), np.sin(phi)
        W = self.omega * self.r / np.maximum(cph, 1e-6)
        n_it = opt.n_inner if opt.tangential else 1
        for _ in range(n_it):
            Re = rho * W * self.c / mu
            cl, cd, stl = clcd(p, opt, alpha, Re, W / A_SOUND, self.c_r, self.x)
            cn = cl * cph - cd * sph
            ct = cl * sph + cd * cph
            if opt.tangential:
                uW = self.sigma_p * ct / (4.0 * F * np.maximum(sph, 1e-6))
                W = self.omega * self.r / np.maximum(cph + uW, 1e-6)
        return dict(F=F, alpha=alpha, W=W, Re=Re, cl=cl, cd=cd, cn=cn, ct=ct, stalled=stl)

    def _res(self, phi, p, opt, rho, mu):
        s = self._state(phi, p, opt, rho, mu)
        return np.sin(phi) ** 2 - self.sigma_p * s["cn"] / (4.0 * s["F"])

    def solve(self, p: Polar2 = Polar2(), opt: Options = V1, rho=RHO, mu=MU, n_grid=48, n_bisect=40, detail=False):
        lo0 = np.full_like(self.r, 1e-4)
        hi0 = np.minimum(self.beta + p.CL0 / p.CL_a, math.radians(89.0))
        valid = hi0 > lo0
        hi0 = np.where(valid, hi0, lo0 + 1e-3)
        # 找第一个变号区间
        blo = np.full_like(self.r, np.nan); bhi = np.full_like(self.r, np.nan); flo_b = np.full_like(self.r, np.nan)
        found = np.zeros(self.r.shape, bool)
        t_prev = 0.0
        f_prev = self._res(lo0, p, opt, rho, mu)
        for g in range(1, n_grid):
            t = g / (n_grid - 1)
            phi = lo0 + (hi0 - lo0) * t
            f = self._res(phi, p, opt, rho, mu)
            new = (~found) & (f_prev * f <= 0)
            blo = np.where(new, lo0 + (hi0 - lo0) * t_prev, blo)
            bhi = np.where(new, phi, bhi)
            flo_b = np.where(new, f_prev, flo_b)
            found |= new
            f_prev, t_prev = f, t
        ok = found & valid
        a = np.where(ok, blo, 0.1); b = np.where(ok, bhi, 0.2); fa = np.where(ok, flo_b, -1.0)
        for _ in range(n_bisect):
            m = 0.5 * (a + b)
            fm = self._res(m, p, opt, rho, mu)
            same = np.sign(fm) == np.sign(fa)
            a = np.where(same, m, a); fa = np.where(same, fm, fa)
            b = np.where(same, b, m)
        phi = 0.5 * (a + b)
        s = self._state(phi, p, opt, rho, mu)
        q = 0.5 * rho * s["W"] ** 2 * self.B * self.c
        dT = np.where(ok, q * s["cn"], 0.0)
        dQ = np.where(ok, q * s["ct"] * self.r, 0.0)
        T = (dT * self.w).sum(axis=1)
        Q = (dQ * self.w).sum(axis=1)
        CT = T / (rho * self.n ** 2 * self.D ** 4)
        CQ = Q / (rho * self.n ** 2 * self.D ** 5)
        out = dict(CT=CT, CQ=CQ, CP=2 * math.pi * CQ, T=T, Q=Q, converged=ok,
                   stalled_fraction=(s["stalled"] & ok).sum(axis=1) / np.maximum(ok.sum(axis=1), 1))
        if detail:
            out.update(phi=phi, dT_dr=dT, dQ_dr=dQ, r=self.r, **{k: s[k] for k in ("F", "alpha", "W", "Re", "cl", "cd")})
            out["v"] = s["W"] * np.sin(phi)
            out["u"] = self.omega * self.r - s["W"] * np.cos(phi)
            out["residual"] = self._res(phi, p, opt, rho, mu)
        return out


def solve_one(r_R, c_R, beta_deg, R, B, rpm, hub_r_R=0.0, p=Polar2(), opt=V1, n_stations=40, detail=False):
    b = Batch([dict(r_R=r_R, c_R=c_R, beta_deg=beta_deg, R=R, B=B, hub_r_R=hub_r_R, rpm=rpm)], n_stations)
    out = b.solve(p, opt, detail=detail)
    return {k: (v[0] if isinstance(v, np.ndarray) and v.ndim >= 1 else v) for k, v in out.items()}
