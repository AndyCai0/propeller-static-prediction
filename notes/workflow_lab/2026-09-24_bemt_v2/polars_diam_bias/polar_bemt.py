"""把 NeuralFoil 升阻力表接进第二版求解器。不改 bemt_v2.py：运行时把 bemt_v2.clcd 换成本文件的 clcd_tab。

接法（与 bemt_v2.clcd 的结构一一对应）：
  1. 翼型选择：站位 r/R ≤ e63_rmax 用 E63，> e63_rmax 用 Clark Y，边界两侧各 blend/2 的范围内按 r/R 线性混合
     （cl、cd 分别按权重相加）。e63_rmax = 0 即全部 Clark Y。另可按系列指定哪些桨用 E63（tag_batch）。
  2. 雷诺数：站位雷诺数 Re = ρWc/μ（与原来相同）。在 16 个雷诺数（1 万到 50 万）的表之间按 ln Re 线性插值，
     超出范围时取端点。迎角方向在 0.25° 的网格上线性插值。
  3. 失速点 α_s：每个翼型、每个雷诺数取 2° 到 20° 之间第一个局部最大升力点（之后 5° 内升力至少下降 0.03），
     找不到就取 20°。α_s 也按 ln Re 插值；失速点的 CL_s、CD_s 在插值后的 α_s 处现查表，保证失速点连续。
     anchor_deg > 0 时改为所有雷诺数都在这个迎角接外推（敏感性对照）。
  4. 失速前（α ≤ α_s）：cl = cl_scale·cl_表/β_PG，cd = cd_scale·cd_表。β_PG = √(1 − M²)，与原来一样只作用于升力。
     阻力的雷诺数关系直接来自表，原来的 (Re/REref)^REexp 不再使用；CLmax 随雷诺数的开关 re_clmax 也不再起作用。
  5. 失速后（α > α_s）：Viterna 外推，公式与 bemt_v2.clcd 完全相同，以 (α_s, CL_s, CD_s) 为起点，CDmax 同原参数。
  6. Snel 失速延迟（opt.stall_delay）：只在 α > α_s 时加 f·(cl_lin − cl)，f = min(a·(c/r)ⁿ, 1)，
     cl_lin = CL_s + 2π·cl_scale/β_PG·(α − α_s)，即从失速点按势流斜率 2π 延伸的线性升力。
     在 α_s 处为 0，连续。原来用本模型升力线斜率 5.8/弧度，Snel 原文用 2π，这里用 2π。
  7. dalpha_deg（默认 0）：整条极曲线沿迎角平移，失速点、Viterna、Snel 都跟着平移。只在探索性的标定组里使用。
  8. 负迎角：表的下限是 −15°，更小的迎角取 −15° 的值，阻力另加 CDmax·sin²(α + 15°)。
Polar2 实例（不是 TabPolar）仍走原来的 clcd，便于在同一进程里对照。
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import bemt_v2  # noqa: E402
from bemt_v2 import Polar2  # noqa: E402

_CLCD_ORIG = bemt_v2.clcd
AIRFOILS = ("e63", "clarky")


@dataclass(frozen=True)
class TabPolar(Polar2):
    cl_scale: float = 1.0
    cd_scale: float = 1.0
    e63_rmax: float = 0.5       # r/R ≤ 此值用 E63；0 = 全部 Clark Y
    blend: float = 0.1          # 边界两侧线性混合的总宽度（r/R）
    anchor_deg: float = -1.0    # > 0：所有雷诺数都在这个迎角接 Viterna
    dalpha_deg: float = 0.0     # 整条极曲线沿迎角平移：cl(α) = cl_表(α + dalpha)，即零升迎角变小 dalpha（探索性参数）
    # 求解器用 CL0/CL_a 定找根区间上界 φ < β − α₀；表里的零升迎角可到 −8°，这里把上界放宽到 β + 10°
    CL0: float = 5.8 * math.radians(10.0)


class Tables:
    def __init__(self, n_crit=9.0):
        tag = "" if n_crit == 9.0 else f"_ncrit{n_crit:g}"
        rows = list(csv.DictReader(open(HERE / f"polar_table{tag}.csv")))
        self.re = np.array(sorted({int(r["Re"]) for r in rows}), float)
        self.adeg = np.array(sorted({float(r["alpha_deg"]) for r in rows}))
        self.logre = np.log(self.re)
        self.a_lo, self.da = self.adeg[0], self.adeg[1] - self.adeg[0]
        NR, NA = len(self.re), len(self.adeg)
        self.cl, self.cd, self.as_deg = {}, {}, {}
        for af in AIRFOILS:
            cl = np.zeros((NR, NA)); cd = np.zeros((NR, NA))
            ri = {v: i for i, v in enumerate(self.re)}; ai = {v: i for i, v in enumerate(self.adeg)}
            for r in rows:
                if r["airfoil"] != af:
                    continue
                i, j = ri[int(r["Re"])], ai[float(r["alpha_deg"])]
                cl[i, j] = float(r["cl"]); cd[i, j] = float(r["cd"])
            self.cl[af], self.cd[af] = cl, cd
            self.flat_cl = getattr(self, "flat_cl", {}); self.flat_cd = getattr(self, "flat_cd", {})
            self.flat_cl[af], self.flat_cd[af] = cl.ravel(), cd.ravel()
            self.as_deg[af] = np.array([stall_angle(self.adeg, cl[i]) for i in range(NR)])


def stall_angle(adeg, cl, lo=2.0, hi=20.0, drop=0.03, window=5.0):
    """2° 到 20° 之间第一个局部最大升力点：之后 window（5°）内升力至少下降 drop（0.03）。0.03 用来排除 Clark Y 在 3 万时 0.02 的小起伏；5° 的窗口让高雷诺数下缓慢的后缘失速也能被找到。找不到返回 hi。"""
    idx = np.flatnonzero((adeg >= lo) & (adeg <= hi))
    for j in idx:
        if j == 0 or j + 1 >= len(cl):
            continue
        if cl[j] >= cl[j - 1] and cl[j] >= cl[j + 1]:
            k = np.flatnonzero((adeg > adeg[j]) & (adeg <= adeg[j] + window))
            if len(k) and cl[j] - cl[k].min() >= drop:
                return float(adeg[j])
    return float(hi)


_T = {}


def tables(n_crit=9.0):
    if n_crit not in _T:
        _T[n_crit] = Tables(n_crit)
    return _T[n_crit]


N_CRIT = [9.0]   # 当前使用的表（可在脚本里改成 [5.0] 等）


class XArr(np.ndarray):
    """带每支桨 E63 适用标记的 r/R 数组（挂在 Batch.x 上，clcd_tab 读取）。"""


def tag_batch(batch, e63_ok):
    """e63_ok：长度 K 的布尔数组，False 的桨全部用 Clark Y。"""
    v = np.asarray(batch.x).view(XArr)
    v.e63_ok = np.asarray(e63_ok, bool)[:, None]
    batch.x = v
    return batch


def _lookup(T, af, j, w, adeg):
    """在 (ln Re, α) 上双线性插值，返回 cl、cd。j、w：雷诺数方向的下标与权重。"""
    NA = len(T.adeg)
    ia = (adeg - T.a_lo) / T.da
    i = np.clip(np.floor(ia).astype(np.intp), 0, NA - 2)
    u = np.clip(ia - i, 0.0, 1.0)
    b = j * NA + i
    w00 = (1 - w) * (1 - u); w01 = (1 - w) * u; w10 = w * (1 - u); w11 = w * u
    out = []
    for F in (T.flat_cl[af], T.flat_cd[af]):
        out.append(w00 * F.take(b) + w01 * F.take(b + 1) + w10 * F.take(b + NA) + w11 * F.take(b + NA + 1))
    return out


def _one_airfoil(T, af, p, opt, alpha, j, w, bpg, c_r, x):
    adeg = np.degrees(alpha)
    if p.anchor_deg > 0:
        as_deg = np.full_like(adeg, p.anchor_deg)
    else:
        as_deg = (1 - w) * T.as_deg[af][j] + w * T.as_deg[af][j + 1]
    a_s = np.radians(as_deg)
    ad_pre = np.clip(np.minimum(adeg, as_deg), T.adeg[0], T.adeg[-1])
    cl, cd = _lookup(T, af, j, w, ad_pre)
    cl = p.cl_scale * cl / bpg
    cd = p.cd_scale * cd
    lo = adeg < T.adeg[0]
    cd = cd + np.where(lo, p.CDmax * np.sin(alpha - math.radians(T.adeg[0])) ** 2, 0.0)
    hi = alpha > a_s
    cls, cds = _lookup(T, af, j, w, as_deg)
    cls = p.cl_scale * cls / bpg
    cds = p.cd_scale * cds
    if opt.viterna:
        sa, ca = np.sin(a_s), np.cos(a_s)
        A2 = (cls - p.CDmax * sa * ca) * sa / ca ** 2
        B2 = (cds - p.CDmax * sa ** 2) / ca
        aa = np.clip(alpha, a_s, math.radians(89.0))
        cl_v = 0.5 * p.CDmax * np.sin(2.0 * aa) + A2 * np.cos(aa) ** 2 / np.sin(aa)
        cd_v = p.CDmax * np.sin(aa) ** 2 + B2 * np.cos(aa)
    else:   # 不外推：失速后升力保持 CL_s，阻力加平板项（与第一版关掉 Viterna 时的做法相同）
        cl_v = cls
        cd_v = cds + p.CDmax * np.sin(alpha - a_s) ** 2
    cl = np.where(hi, cl_v, cl)
    cd = np.where(hi, cd_v, cd)
    if opt.stall_delay:
        f = np.minimum(p.snel_a * c_r ** p.snel_n, 1.0)
        if x is not None and opt.delay_rmax < 1.0:
            f = np.where(np.asarray(x) <= opt.delay_rmax, f, 0.0)
        cl_lin = cls + 2.0 * math.pi * p.cl_scale / bpg * (alpha - a_s)
        cl = np.where(hi, cl + f * np.maximum(cl_lin - cl, 0.0), cl)
    return cl, cd, hi


def clcd_tab(p, opt, alpha, Re, mach, c_r, x=None):
    if not isinstance(p, TabPolar):
        return _CLCD_ORIG(p, opt, alpha, Re, mach, c_r, x)
    T = tables(N_CRIT[0])
    bpg = np.sqrt(np.maximum(1.0 - np.minimum(mach, 0.9) ** 2, 0.19))
    jf = np.interp(np.log(np.maximum(Re, 1.0)), T.logre, np.arange(len(T.re), dtype=float))   # 超出范围取端点
    j = np.minimum(jf.astype(np.intp), len(T.re) - 2)
    w = jf - j
    xr = np.asarray(x) if x is not None else np.zeros_like(alpha)
    if p.e63_rmax <= 0:
        wE = np.zeros_like(alpha)
    else:
        h = max(p.blend, 1e-9) / 2
        wE = np.clip((p.e63_rmax + h - xr) / (2 * h), 0.0, 1.0) * np.ones_like(alpha)
    ok = getattr(x, "e63_ok", None)
    if ok is not None:
        wE = np.where(ok, wE, 0.0)
    out_cl = np.zeros_like(alpha); out_cd = np.zeros_like(alpha); out_st = np.zeros(alpha.shape, bool)
    for af, wt in (("e63", wE), ("clarky", 1.0 - wE)):
        if not np.any(wt > 0):
            continue
        cl, cd, st = _one_airfoil(T, af, p, opt, alpha + math.radians(p.dalpha_deg), j, w, bpg, c_r, x)
        out_cl = out_cl + wt * cl
        out_cd = out_cd + wt * cd
        out_st = out_st | (st & (wt > 0.5))
    return out_cl, out_cd, out_st


def install():
    bemt_v2.clcd = clcd_tab


install()
