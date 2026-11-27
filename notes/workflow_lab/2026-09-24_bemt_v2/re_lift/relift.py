"""附着流升力随雷诺数变化的翼型模型（在 bemt_v2.clcd 的基础上只改线性升力线）。

不改 bemt_v2.py：用上下文管理器 patched() 临时把 bemt_v2.clcd 换成 clcd_relift，退出时恢复。
Batch._state 在运行时按模块名查找 clcd，所以替换有效（与 enola_ms1101/run_ms1101.py 的做法相同）。

形式（两个新参数，都可以单独置 0）：
    Re* = clip(Re, re_lo, re_hi)，默认截在 1 万到 30 万
    升力线斜率  CL_a(Re) = CL_a · (Re*/REref)^re_m
    零升迎角    α0(Re)   = α0_ref + re_q · ln(Re*/REref)，α0_ref = −CL0/CL_a，re_q 单位为度
    线性升力    cl_lin   = CL_a(Re) · (α − α0(Re)) / √(1 − M²)
  re_m = re_q = 0 时与 bemt_v2.clcd 完全相同（test_relift.py 核对）。
  只标 re_m：零升迎角不变，整条附着流升力线按 (Re/REref)^re_m 缩放。
  只标 re_q：斜率不变，零升迎角随 ln Re 平移（re_q < 0 表示雷诺数越高零升迎角越负、同一迎角升力越大）。
与 bemt_v2.clcd 一致地改动的地方：
  - Viterna 的失速迎角 α_s = α0(Re) + CLmax(Re)·√(1−M²)/CL_a(Re)，即线性升力达到 CLmax 的迎角，失速点仍连续；
  - 负失速阻力项里的 α_CD0 = α0(Re) + CLCD0/CL_a(Re)；
  - Snel 的 cl_lin 用同一条随雷诺数变化的升力线。
  其余（CLmax 随雷诺数、剖面阻力及其雷诺数修正、马赫数修正、Viterna、Snel）与 bemt_v2.clcd 相同。

量级参考（不用于标定）：ENOLA MS1101 数据集极曲线在 0.50R、0.95R 两站，Re 3 万 → 7 万时
  斜率 6.3 → 8.3、5.8 → 7.6 每弧度，对应 re_m ≈ 0.32；零升迎角 −1.2° → −2.1°、−0.7° → −1.8°，对应 re_q ≈ −1.0 到 −1.2 度；
  0.75R、迎角 4° 时 cl 0.580 → 0.825（整条线缩放的等效指数约 0.42）。这些极曲线的生成方法数据集没有说明。
"""
from __future__ import annotations

import math
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import bemt_v2  # noqa: E402
from bemt_v2 import Polar2  # noqa: E402


@dataclass(frozen=True)
class PolarR(Polar2):
    re_m: float = 0.0      # 升力线斜率的雷诺数指数
    re_q: float = 0.0      # 零升迎角随 ln(Re/REref) 的变化（度）
    re_lo: float = 1.0e4   # 代入前把 Re 截在 [re_lo, re_hi]
    re_hi: float = 3.0e5


def lift_line(p, Re):
    """返回 (CL_a(Re), α0(Re)[rad])。p 可以是 Polar2（没有新参数时按 0 处理）。"""
    m = getattr(p, "re_m", 0.0); q = getattr(p, "re_q", 0.0)
    a0_ref = -p.CL0 / p.CL_a
    if m == 0.0 and q == 0.0:
        return p.CL_a, a0_ref
    lnr = np.log(np.clip(Re, getattr(p, "re_lo", 1e4), getattr(p, "re_hi", 3e5)) / p.REref)
    cla = p.CL_a * np.exp(m * lnr)
    a0 = a0_ref + math.radians(q) * lnr
    return cla, a0


def clcd_relift(p, opt, alpha, Re, mach, c_r, x=None):
    """与 bemt_v2.clcd 相同的接口与返回值；线性升力线随雷诺数变化。"""
    bpg = np.sqrt(np.maximum(1.0 - np.minimum(mach, 0.9) ** 2, 0.19))
    Reg = np.maximum(Re, 1e3)
    if opt.re_clmax:
        clmax = np.clip(p.CLmax * (Reg / p.REref) ** p.clmax_re_k, p.clmax_floor, p.clmax_ceil)
    else:
        clmax = p.CLmax
    cla, a0 = lift_line(p, Re)
    same = np.ndim(cla) == 0 and np.ndim(a0) == 0      # 新参数为 0：以下三处按 bemt_v2.clcd 原式计算，结果逐位相同
    cl_lin = (p.CL0 + p.CL_a * alpha) / bpg if same else cla * (alpha - a0) / bpg
    cl = np.minimum(np.maximum(cl_lin, p.CLmin), clmax)
    hi = cl_lin > clmax
    lo = cl_lin < p.CLmin
    cd2 = np.where(cl > p.CLCD0, p.CD2u, p.CD2l)
    cd = (p.CD0 + cd2 * (cl - p.CLCD0) ** 2) * (Reg / p.REref) ** p.REexp
    a_cd0 = (p.CLCD0 - p.CL0) / p.CL_a if same else a0 + p.CLCD0 / cla
    if not opt.viterna:
        cd = cd + np.where(hi | lo, p.CDmax * np.sin(alpha - a_cd0) ** 2, 0.0)
    else:
        cd = cd + np.where(lo, p.CDmax * np.sin(alpha - a_cd0) ** 2, 0.0)
        a_s = np.maximum((clmax * bpg - p.CL0) / p.CL_a if same else a0 + clmax * bpg / cla, math.radians(1.0))
        sa, ca = np.sin(a_s), np.cos(a_s)
        A2 = (clmax - p.CDmax * sa * ca) * sa / ca ** 2
        B2 = (cd - p.CDmax * sa ** 2) / ca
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


@contextmanager
def patched():
    """在 with 块内让 bemt_v2.Batch 使用 clcd_relift。"""
    orig = bemt_v2.clcd
    bemt_v2.clcd = clcd_relift
    try:
        yield
    finally:
        bemt_v2.clcd = orig
