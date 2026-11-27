"""把"按厚度比网格"的升阻力表接进第二版求解器。不改 bemt_v2.py、不改 ../polars_diam_bias/polar_bemt.py。

与上一轮 polar_bemt.clcd_tab 的关系：结构逐项相同（失速前查表、失速后 Viterna、Snel 失速延迟、负迎角、马赫数只作用于升力），
只把查表从（ln Re、迎角）两维改为（厚度比、ln Re、迎角）三维：
  - 每个站位的厚度比固定（来自 PE0，见 sections_for_batch），先算出它在该翼型厚度网格里的下标 jt 与权重 wt；
  - 查表值 = (1 − wt)·[厚度点 jt 上的（ln Re、迎角）双线性值] + wt·[厚度点 jt+1 上的同样值]，双线性部分的写法与上一轮逐字相同；
  - 失速点 α_s 也按（厚度、ln Re）双线性插值，失速点的 CL_s、CD_s 在插值后的 α_s 处重新三线性查表，保证失速点连续；
  - 厚度超出网格时取端点（网格 0.04 到 0.40，76 支桨的站位厚度 0.0425 到 0.396，都在网格内）。
wt = 0 时结果与上一轮两维查表逐位相同（1.0·x + 0.0·y = x），这是"上一轮配置用新代码重算"自检的依据。

翼型分配（每个站位对三种中弧线的权重，在 sections_for_batch 里按配置算好，挂在 Batch.x 上）：
  split50  内侧 E63、外侧 Clark Y，边界 r/R 0.5，两侧共 0.1 的范围内线性混合（与上一轮 split50 相同的公式）；
  clarky   全部 Clark Y；
  pe0      按 PE0 文件尾的翼型标签：Sport 全部 Clark Y；薄电动、慢飞从 AIRFOIL1 站位到 AIRFOIL2 站位由 E63 线性过渡到 APC12（NACA 4412），
           两个标签相同（6 支慢飞桨都是 E63、E63）则全部 E63。过渡段按升阻力线性混合，不是按坐标混合（interp_check.py 检查了差别）。
厚度来源：pe0 = 各站 PE0 THICKNESS RATIO（按 r/R 线性插值到求解器站位）；native = 每种翼型用自己的原厚度（上一轮的做法，用于自检）。
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "polars_diam_bias"
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(PREV)); sys.path.insert(0, str(HERE))
import bemt_v2  # noqa: E402
import polar_bemt as pb  # noqa: E402  上一轮：导入时已把 bemt_v2.clcd 换成 clcd_tab
from bemt_v2 import Polar2  # noqa: E402
import sections as S  # noqa: E402

FAMS = ("e63", "clarky", "naca4412")


@dataclass(frozen=True)
class TPolar(Polar2):
    cl_scale: float = 1.0
    cd_scale: float = 1.0
    CL0: float = 5.8 * math.radians(10.0)   # 只用于定找根区间上界 φ < β + 10°，与上一轮 TabPolar 相同


class Tables3:
    def __init__(self, n_crit=9.0):
        z = np.load(HERE / f"polar3_ncrit{n_crit:g}.npz")
        self.re = z["re"]; self.adeg = z["alpha"]
        self.logre = np.log(self.re)
        self.a_lo, self.da = self.adeg[0], self.adeg[1] - self.adeg[0]
        self.NR, self.NA = len(self.re), len(self.adeg)
        self.t, self.t_native, self.flat_cl, self.flat_cd, self.as_deg = {}, {}, {}, {}, {}
        for f in FAMS:
            self.t[f] = z[f"{f}_t"]; self.t_native[f] = float(z[f"{f}_t_native"])
            cl, cd = z[f"{f}_cl"], z[f"{f}_cd"]
            self.flat_cl[f] = np.ascontiguousarray(cl).ravel(); self.flat_cd[f] = np.ascontiguousarray(cd).ravel()
            self.as_deg[f] = np.array([[pb.stall_angle(self.adeg, cl[it, i]) for i in range(self.NR)] for it in range(len(self.t[f]))])


_T = {}


def tables(n_crit=9.0):
    if n_crit not in _T:
        _T[n_crit] = Tables3(n_crit)
    return _T[n_crit]


N_CRIT = [9.0]


class XArr(np.ndarray):
    """挂在 Batch.x 上：sec = dict(fam → (权重 K×S, 厚度 K×S 或 None 表示原厚度))。"""


def t_index(T, fam, t):
    """厚度 → 网格下标与权重。t 为 None 时取原厚度所在网格点、权重 0。"""
    g = T.t[fam]
    if t is None:
        it = int(np.flatnonzero(g == T.t_native[fam])[0])
        if it == len(g) - 1:
            return np.full((1, 1), it - 1, np.intp), np.ones((1, 1))
        return np.full((1, 1), it, np.intp), np.zeros((1, 1))
    tf = np.interp(t, g, np.arange(len(g), dtype=float))
    jt = np.minimum(tf.astype(np.intp), len(g) - 2)
    return jt, tf - jt


def _lookup3(T, fam, jt, wt, j, w, adeg):
    """三线性查表 → cl、cd。厚度点 jt 上的（ln Re、迎角）双线性部分与 polar_bemt._lookup 的写法逐字相同，
    下标与权重只算一次，cl、cd 共用。"""
    NA, NR = T.NA, T.NR
    ia = (adeg - T.a_lo) / T.da
    i = np.clip(np.floor(ia).astype(np.intp), 0, NA - 2)
    u = np.clip(ia - i, 0.0, 1.0)
    b0 = jt * (NR * NA) + j * NA + i
    b1 = b0 + NR * NA
    w00 = (1 - w) * (1 - u); w01 = (1 - w) * u; w10 = w * (1 - u); w11 = w * u
    out = []
    for F in (T.flat_cl[fam], T.flat_cd[fam]):
        v0 = w00 * F.take(b0) + w01 * F.take(b0 + 1) + w10 * F.take(b0 + NA) + w11 * F.take(b0 + NA + 1)
        v1 = w00 * F.take(b1) + w01 * F.take(b1 + 1) + w10 * F.take(b1 + NA) + w11 * F.take(b1 + NA + 1)
        out.append((1 - wt) * v0 + wt * v1)
    return out


def _one(T, fam, jt, wt, p, opt, alpha, j, w, bpg, c_r, x):
    adeg = np.degrees(alpha)
    AS = T.as_deg[fam]
    as0 = (1 - w) * AS[jt, j] + w * AS[jt, j + 1]
    as1 = (1 - w) * AS[jt + 1, j] + w * AS[jt + 1, j + 1]
    as_deg = (1 - wt) * as0 + wt * as1
    a_s = np.radians(as_deg)
    ad_pre = np.clip(np.minimum(adeg, as_deg), T.adeg[0], T.adeg[-1])
    cl, cd = _lookup3(T, fam, jt, wt, j, w, ad_pre)
    cl = p.cl_scale * cl / bpg
    cd = p.cd_scale * cd
    lo = adeg < T.adeg[0]
    cd = cd + np.where(lo, p.CDmax * np.sin(alpha - math.radians(T.adeg[0])) ** 2, 0.0)
    hi = alpha > a_s
    cls, cds = _lookup3(T, fam, jt, wt, j, w, as_deg)
    cls = p.cl_scale * cls / bpg
    cds = p.cd_scale * cds
    if opt.viterna:
        sa, ca = np.sin(a_s), np.cos(a_s)
        A2 = (cls - p.CDmax * sa * ca) * sa / ca ** 2
        B2 = (cds - p.CDmax * sa ** 2) / ca
        aa = np.clip(alpha, a_s, math.radians(89.0))
        cl_v = 0.5 * p.CDmax * np.sin(2.0 * aa) + A2 * np.cos(aa) ** 2 / np.sin(aa)
        cd_v = p.CDmax * np.sin(aa) ** 2 + B2 * np.cos(aa)
    else:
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


def clcd_t(p, opt, alpha, Re, mach, c_r, x=None):
    if not isinstance(p, TPolar):
        return pb.clcd_tab(p, opt, alpha, Re, mach, c_r, x)     # TabPolar → 上一轮；Polar2 → 第二版原样
    T = tables(N_CRIT[0])
    bpg = np.sqrt(np.maximum(1.0 - np.minimum(mach, 0.9) ** 2, 0.19))
    jf = np.interp(np.log(np.maximum(Re, 1.0)), T.logre, np.arange(len(T.re), dtype=float))
    j = np.minimum(jf.astype(np.intp), len(T.re) - 2)
    w = jf - j
    sec = x.sec
    out_cl = np.zeros_like(alpha); out_cd = np.zeros_like(alpha); out_st = np.zeros(alpha.shape, bool)
    for fam in FAMS:
        if fam not in sec:
            continue
        wt_f, jt, wt = sec[fam]
        if not np.any(wt_f > 0):
            continue
        cl, cd, st = _one(T, fam, jt, wt, p, opt, alpha, j, w, bpg, c_r, x)
        out_cl = out_cl + wt_f * cl
        out_cd = out_cd + wt_f * cd
        out_st = out_st | (st & (wt_f > 0.5))
    return out_cl, out_cd, out_st


# ---------------- 站位的翼型权重与厚度 ----------------
def family_weights(scheme, xr, labels_per_row=None, R_in_per_row=None, e63_rmax=0.5, blend=0.1):
    """返回 dict(fam → K×S 权重)。split50 的公式与 polar_bemt.clcd_tab 逐字相同，e63、clarky 的顺序也相同。"""
    one = np.ones_like(xr)
    if scheme == "split50":
        h = max(blend, 1e-9) / 2
        wE = np.clip((e63_rmax + h - xr) / (2 * h), 0.0, 1.0) * one
        return {"e63": wE, "clarky": 1.0 - wE}
    if scheme == "clarky":
        return {"e63": np.zeros_like(xr), "clarky": 1.0 - np.zeros_like(xr)}
    if scheme == "pe0":
        W = {f: np.zeros_like(xr) for f in FAMS}
        for k, (labels, R_in) in enumerate(zip(labels_per_row, R_in_per_row)):
            (s1, a1, _), (s2, a2, _) = labels[0], labels[-1]
            fa, fb = S.PE0_NAME[a1], S.PE0_NAME[a2]
            if fa == fb:
                W[fa][k] = 1.0
            else:
                f2 = S.transition_fraction(xr[k] * R_in, s1, s2)
                W[fa][k] = 1.0 - f2; W[fb][k] = f2
        return W
    raise ValueError(scheme)


def sections_for_batch(batch, props, pid, scheme, thickness="pe0", n_crit=None, pe0_thick=None):
    """给 calibrate.Data 的 Batch 挂上各站位的翼型权重与厚度。pe0_thick：prop 名 → (r/R 数组, 厚度比数组)。"""
    T = tables(N_CRIT[0] if n_crit is None else n_crit)
    xr = np.asarray(batch.x)
    labels = [props[i]["labels"] for i in pid] if scheme == "pe0" else None
    Rin = [props[i]["R_in"] for i in pid] if scheme == "pe0" else None
    W = family_weights(scheme, xr, labels, Rin)
    if thickness == "pe0":
        t = np.zeros_like(xr)
        for k, i in enumerate(pid):
            rr, tt = pe0_thick[props[i]["prop"]]
            t[k] = np.interp(xr[k], rr, tt)
    sec = {}
    for fam, wf in W.items():
        if thickness == "pe0":
            jt, wt = t_index(T, fam, t)
        else:
            jt, wt = t_index(T, fam, None)
        sec[fam] = (wf, jt, wt)
    v = xr.view(XArr)
    v.sec = sec
    v.t_station = t if thickness == "pe0" else None
    batch.x = v
    return batch


def install():
    bemt_v2.clcd = clcd_t


install()
