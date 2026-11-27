"""叶尖损失的几种做法，接在 bemt_v2.Batch 上（不改 bemt_v2.py）。

TBatch 继承 bemt_v2.Batch，只重写 _state：翼型仍按模块名调用 bemt_v2.clcd，所以 relift.patched() 的临时替换照样有效。
叶尖损失的做法与系数放在翼型参数对象里（PolarT，继承 relift.PolarR），这样标定程序可以像标别的翼型参数一样标 k、g。

做法（PolarT.tip_model）：
  "prandtl"  现行做法（bemt_v2.Batch._F）：F = (2/π)·arccos(exp(−k·f))，f = (B/2)·(R − r)/(r·|sin φ|)。
             k = tip_k，默认 1。k = 1 时运算顺序与 bemt_v2 完全相同（乘 1.0 在浮点下不改变数值），结果逐位相同。
             k < 1 叶尖损失更强，k > 1 更弱，k → ∞ 即不计叶尖损失。
  "none"     不计叶尖损失：叶尖因子取 1。叶根（桨毂）损失照旧保留。
             注意 bemt_v2.Options(tip_loss=False) 会把叶尖、叶根两项一起关掉，这里只关叶尖。
  "shen"     Shen、Mikkelsen、Sørensen、Bak 2005 年的修正（Wind Energy 8:457–475；公式按通行写法，未经库内卡片核对）：
             动量方程里仍用 Prandtl 的 F（k = tip_k，默认 1）；叶素的法向、切向力系数再乘 F1：
               F1 = (2/π)·arccos(exp(−g·f))，f 同上；原文 g = exp[−0.125·(B·λ − 21)] + 0.1，λ 为叶尖速比 ΩR/U∞。
             静态时 U∞ = 0、λ 无穷大，原式给 g = 0.1（本程序 tip_g 的"原式"取值）；另一种做法是把 g 作为标定参数。
             原文动量方程里的 (1 − aF) 项需要来流速度，静态无法使用，未采用；这里只用 F1 乘升阻力这一部分。
             于是站位方程为 sin²φ = σ′·F1·cn/(4F)，推力、扭矩按 F1·cn、F1·ct 积分，切向诱导也用 F1·ct。
  "chord"    按叶尖弦长调整 Prandtl 指数（本次自拟，不是文献公式）：
             F = (2/π)·arccos(exp(−k·(ρc)^(−e)·f))，ρc = 本桨叶尖弦长比 / 76 支的中位数，e = tip_e（标定）。
             叶尖弦长比取 c(0.95R)/R，在 Batch 构造时由几何算出，逐工况一个值（tip_cr 数组）。
             e > 0 表示叶尖弦长（相对半径）越大、叶尖损失越强。
             没有用 c(0.95R)/c(0.75R)：第 1 步看到薄电动 34 支的这个比值只在 0.563 到 0.576 之间，叶尖平面形状几乎不随直径变；
             随直径变的是整片桨叶的弦长与半径之比（c(0.75R)/R 从 8 英寸的 0.159 降到 14 英寸以上的 0.108），c(0.95R)/R 同样。
叶根损失：与 bemt_v2._F 相同，F 再乘叶根因子，最后截在 1e-4 以上。
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "re_lift"))
import bemt_v2  # noqa: E402
from bemt_v2 import Batch  # noqa: E402
from relift import PolarR  # noqa: E402

TIP_CR_REF = None   # 76 支叶尖弦长比的中位数，由 set_tip_cr_ref() 设定（"chord" 做法用）


@dataclass(frozen=True)
class PolarT(PolarR):
    tip_model: str = "prandtl"
    tip_k: float = 1.0
    tip_g: float = 1.0
    tip_e: float = 0.0


def set_tip_cr_ref(v):
    global TIP_CR_REF
    TIP_CR_REF = float(v)


def tip_chord_ratio(r_R, c_R, x_tip=0.95):
    """叶尖弦长与半径之比 c(0.95R)/R（c_R 已是 c/R）。"""
    return float(np.interp(x_tip, r_R, c_R))


class TBatch(Batch):
    """与 bemt_v2.Batch 相同，另记每个工况的叶尖弦长比（"chord" 做法用）。"""

    def __init__(self, cases, n_stations=40):
        super().__init__(cases, n_stations)
        self.tip_cr = np.array([[tip_chord_ratio(cs["r_R"], cs["c_R"])] for cs in cases])

    def _hub(self, F, s, opt):
        if opt.hub_loss:
            has = (self.rhub > 0) & (self.r > self.rhub)
            rh = np.where(self.rhub > 0, self.rhub, 1.0)
            f_hub = self.B / 2.0 * (self.r - rh) / (rh * s)
            F = F * np.where(has, 2.0 / math.pi * np.arccos(np.minimum(1.0, np.exp(-np.abs(f_hub)))), 1.0)
        return F

    def _F_var(self, phi, p, opt):
        """动量方程里的 F。p 没有 tip_model 字段时按 "prandtl"、k = 1 处理（即 bemt_v2._F）。"""
        if not opt.tip_loss:
            return np.ones_like(phi)
        model = getattr(p, "tip_model", "prandtl")
        s = np.maximum(np.abs(np.sin(phi)), 1e-6)
        if model == "none":
            F = np.ones_like(phi)
        else:
            f_tip = self.B / 2.0 * (self.R - self.r) / (self.r * s)
            f_tip = f_tip * getattr(p, "tip_k", 1.0)
            if model == "chord":
                f_tip = f_tip * (self.tip_cr / TIP_CR_REF) ** (-p.tip_e)
            F = 2.0 / math.pi * np.arccos(np.minimum(1.0, np.exp(-f_tip)))
        F = self._hub(F, s, opt)
        return np.maximum(F, 1e-4)

    def _F1(self, phi, p):
        s = np.maximum(np.abs(np.sin(phi)), 1e-6)
        f_tip = self.B / 2.0 * (self.R - self.r) / (self.r * s)
        return 2.0 / math.pi * np.arccos(np.minimum(1.0, np.exp(-p.tip_g * f_tip)))

    def _state(self, phi, p, opt, rho, mu):
        F = self._F_var(phi, p, opt)
        F1 = self._F1(phi, p) if getattr(p, "tip_model", "prandtl") == "shen" else None
        alpha = self.beta - phi
        cph, sph = np.cos(phi), np.sin(phi)
        W = self.omega * self.r / np.maximum(cph, 1e-6)
        n_it = opt.n_inner if opt.tangential else 1
        for _ in range(n_it):
            Re = rho * W * self.c / mu
            cl, cd, stl = bemt_v2.clcd(p, opt, alpha, Re, W / bemt_v2.A_SOUND, self.c_r, self.x)
            cn = cl * cph - cd * sph
            ct = cl * sph + cd * cph
            if F1 is not None:
                cn = F1 * cn
                ct = F1 * ct
            if opt.tangential:
                uW = self.sigma_p * ct / (4.0 * F * np.maximum(sph, 1e-6))
                W = self.omega * self.r / np.maximum(cph + uW, 1e-6)
        out = dict(F=F, alpha=alpha, W=W, Re=Re, cl=cl, cd=cd, cn=cn, ct=ct, stalled=stl)
        if F1 is not None:
            out["F1"] = F1
        return out
