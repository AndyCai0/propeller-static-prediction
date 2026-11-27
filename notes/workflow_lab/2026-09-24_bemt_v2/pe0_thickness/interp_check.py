"""厚度方向线性插值的误差检查（n_crit 9 与 5）。

(a) 极曲线：选若干厚度（网格点正中间，线性插值最差的位置；再加几支桨实际站位的厚度），用 NeuralFoil 直接算，
    与相邻两个网格点的表线性插值比较。范围：雷诺数 1.5 万到 15 万（站位雷诺数中位 2.7 万、95 分位 8.4 万），迎角 −5° 到 15°。
    报 cl 差的中位与最大、cd 相对差的中位与最大、按上一轮规则找到的失速点差。
(b) 求解器：4 支桨（薄电动 10x5、14x12，Sport 10x7，慢飞 10x4.7），为该桨 40 个站位的实际厚度逐一直接生成升阻力表
    （每个站位的厚度正好落在网格点上，不再插值），与用标准网格插值的结果比较全部转速的 CT、CQ。配置 T1、T3，
    参数取不标定（1、1、2.0）和一组典型标定值（1.1、1.2、2.5）。
(c) T3 过渡段：E63 → NACA 4412 的过渡段里，求解器按升阻力线性混合；与"先按坐标混合、再缩放厚度、再算极曲线"比较。
输出 interp_check.json、interp_check.log（屏幕输出）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import calib_t as C  # noqa: E402
import polar_bemt_t as pt  # noqa: E402
import polars_t as P  # noqa: E402
import sections as S  # noqa: E402
import calibrate  # noqa: E402
from bemt_v2 import FULL  # noqa: E402

RE = np.array(P.RE_GRID); AD = P.ALPHA_DEG
RE_M = (RE >= 15e3) & (RE <= 150e3)
A_M = (AD >= -5) & (AD <= 15)


def interp_table(T, fam, t):
    g = T.t[fam]
    tf = float(np.interp(t, g, np.arange(len(g), dtype=float)))
    jt = min(int(tf), len(g) - 2); wt = tf - jt
    NRA = T.NR * T.NA
    cl = (1 - wt) * T.flat_cl[fam][jt * NRA:(jt + 1) * NRA] + wt * T.flat_cl[fam][(jt + 1) * NRA:(jt + 2) * NRA]
    cd = (1 - wt) * T.flat_cd[fam][jt * NRA:(jt + 1) * NRA] + wt * T.flat_cd[fam][(jt + 1) * NRA:(jt + 2) * NRA]
    return cl.reshape(T.NR, T.NA), cd.reshape(T.NR, T.NA), g[jt], g[jt + 1]


def direct(fam, t, nc):
    xy, k, ta = P.scaled_coords(fam, float(t))
    cl, cd, cm, cf = P.run_one(xy, nc)
    return P.rnd(cl, 5), P.rnd(cd, 6), P.rnd(cf, 3)


def cmp_polar(cl_a, cd_a, cl_b, cd_b):
    d = np.abs(cl_a - cl_b)[np.ix_(RE_M, A_M)]
    r = (np.abs(cd_a - cd_b) / cd_b)[np.ix_(RE_M, A_M)]
    sa = np.array([pt.pb.stall_angle(AD, cl_a[i]) - pt.pb.stall_angle(AD, cl_b[i]) for i in np.flatnonzero(RE_M)])
    return dict(dcl_median=float(np.median(d)), dcl_p90=float(np.quantile(d, 0.9)), dcl_max=float(d.max()),
                dcd_rel_median=float(np.median(r)), dcd_rel_p90=float(np.quantile(r, 0.9)), dcd_rel_max=float(r.max()),
                stall_deg_abs_max=float(np.abs(sa).max()), stall_deg_n_diff=int((np.abs(sa) > 0.26).sum()))


class ExactTables(pt.Tables3):
    """网格 = 给定的厚度列表（每个都直接用 NeuralFoil 算）。"""

    def __init__(self, base, grids, nc):
        self.re, self.adeg, self.logre = base.re, base.adeg, base.logre
        self.a_lo, self.da, self.NR, self.NA = base.a_lo, base.da, base.NR, base.NA
        self.t, self.t_native, self.flat_cl, self.flat_cd, self.as_deg = {}, {}, {}, {}, {}
        for f in pt.FAMS:
            if f not in grids:
                self.t[f], self.t_native[f] = base.t[f], base.t_native[f]
                self.flat_cl[f], self.flat_cd[f], self.as_deg[f] = base.flat_cl[f], base.flat_cd[f], base.as_deg[f]
                continue
            g = np.unique(np.asarray(grids[f], float))
            if len(g) == 1:
                g = np.array([g[0], g[0] + 1e-4])
            cls, cds = [], []
            for t in g:
                cl, cd, _ = direct(f, t, nc)
                cls.append(cl); cds.append(cd)
            CL, CD = np.array(cls), np.array(cds)
            self.t[f] = g; self.t_native[f] = base.t_native[f]
            self.flat_cl[f], self.flat_cd[f] = CL.ravel(), CD.ravel()
            self.as_deg[f] = np.array([[pt.pb.stall_angle(self.adeg, CL[it, i]) for i in range(self.NR)] for it in range(len(g))])


def main():
    out = {}
    props, folds, thick = C.load()
    byname = {p["prop"]: p for p in props}
    for nc in (9.0, 5.0):
        T = pt.tables(nc)
        # (a)
        res_a = []
        mids = [0.045, 0.055, 0.07, 0.09, 0.11, 0.13, 0.15, 0.17, 0.19, 0.21, 0.23, 0.255, 0.285, 0.325]
        for fam in ("e63", "clarky", "naca4412"):
            for t in mids:
                cl_d, cd_d, cf = direct(fam, t, nc)
                cl_i, cd_i, lo, hi = interp_table(T, fam, t)
                r = cmp_polar(cl_i, cd_i, cl_d, cd_d)
                r.update(airfoil=fam, t=t, nodes=[float(lo), float(hi)], conf_median=float(np.median(cf[np.ix_(RE_M, A_M)])))
                res_a.append(r)
        out[f"a_ncrit{nc:g}"] = res_a
        print(f"(a) n_crit {nc:g}")
        for r in res_a:
            print(f"   {r['airfoil']:<9} t {r['t']:.3f} [{r['nodes'][0]:.3f},{r['nodes'][1]:.3f}] |dcl| 中位 {r['dcl_median']:.3f} 90% {r['dcl_p90']:.3f} 最大 {r['dcl_max']:.3f}"
                  f" | cd 相对 中位 {100*r['dcd_rel_median']:.1f}% 90% {100*r['dcd_rel_p90']:.1f}% | 失速点差最大 {r['stall_deg_abs_max']:.2f}° | 可信度中位 {r['conf_median']:.2f}", flush=True)
        # (b)
        res_b = {}
        for name in ("apce_10x5", "apce_14x12", "apcsp_10x7", "apcsf_10x4.7"):
            if name not in byname:
                name = [p["prop"] for p in props if p["prop"].startswith(name.split("_")[0] + "_")][0]
            p = byname[name]
            for cfg in ("T1_n9", "T3_n9") if nc == 9.0 else ("T1_n5", "T3_n5"):
                pt.N_CRIT[0] = nc
                d_std = C.make_data([p], cfg, thick)
                t_st = np.asarray(d_std.batch.x.t_station).ravel()
                grids = {f: t_st for f in d_std.batch.x.sec if np.any(d_std.batch.x.sec[f][0] > 0)}
                key = ("exact", name, cfg)
                pt._T[key] = ExactTables(T, grids, nc)
                d_ex = C.make_data([p], cfg, thick)
                pt.N_CRIT[0] = key
                pt.sections_for_batch(d_ex.batch, [p], d_ex.pid, C.CONFIGS[cfg][0], "pe0", key, thick)
                ok_nodes = all(np.all((d_ex.batch.x.sec[f][2] == 0) | (d_ex.batch.x.sec[f][2] == 1)) for f in grids)
                rr = {}
                for lab, pol in (("uncal", pt.TPolar()), ("cal", pt.TPolar(cl_scale=1.1, cd_scale=1.2, CDmax=2.5))):
                    pt.N_CRIT[0] = key
                    oe = d_ex.predict(pol, FULL)
                    pt.N_CRIT[0] = nc
                    os_ = d_std.predict(pol, FULL)
                    dct = os_["CT"] / oe["CT"] - 1; dcq = os_["CQ"] / oe["CQ"] - 1
                    rr[lab] = dict(CT_rel_mean=float(np.mean(dct)), CT_rel_absmax=float(np.max(np.abs(dct))),
                                   CQ_rel_mean=float(np.mean(dcq)), CQ_rel_absmax=float(np.max(np.abs(dcq))), n_rows=int(len(dct)))
                res_b[f"{name} {cfg}"] = dict(stations_on_nodes=bool(ok_nodes), **rr)
                pt.N_CRIT[0] = nc
                print(f"(b) {name} {cfg} 站位落在网格点 {ok_nodes} | 不标定 CT 插值/直接 −1 平均 {100*rr['uncal']['CT_rel_mean']:+.2f}% 最大 {100*rr['uncal']['CT_rel_absmax']:.2f}%"
                      f" CQ {100*rr['uncal']['CQ_rel_mean']:+.2f}% 最大 {100*rr['uncal']['CQ_rel_absmax']:.2f}% | 标定值 CT {100*rr['cal']['CT_rel_mean']:+.2f}% 最大 {100*rr['cal']['CT_rel_absmax']:.2f}%"
                      f" CQ {100*rr['cal']['CQ_rel_mean']:+.2f}%", flush=True)
                del pt._T[key]
        out[f"b_ncrit{nc:g}"] = res_b
        # (c)
        res_c = []
        E, N = S.read_dat("e63"), S.read_dat("naca4412")
        for f2 in (0.25, 0.5, 0.75):
            for t in (0.10, 0.12, 0.15):
                xy = S.blend(E, N, f2)
                k = t / S.max_thickness(xy)["t"]
                for _ in range(3):
                    k = k * t / S.max_thickness(S.scale_thickness(S.blend(E, N, f2), k))["t"]
                xy = S.scale_thickness(xy, k)
                cl, cd, cm, cf = P.run_one(xy, nc)
                cl, cd = P.rnd(cl, 5), P.rnd(cd, 6)
                cle, cde, _, _ = interp_table(T, "e63", t); cln, cdn, _, _ = interp_table(T, "naca4412", t)
                clb, cdb = (1 - f2) * cle + f2 * cln, (1 - f2) * cde + f2 * cdn
                r = cmp_polar(clb, cdb, cl, cd)
                r.update(f2=f2, t=t)
                res_c.append(r)
                print(f"(c) n_crit {nc:g} 过渡比例 {f2} 厚度 {t}: |dcl| 中位 {r['dcl_median']:.3f} 90% {r['dcl_p90']:.3f} 最大 {r['dcl_max']:.3f} | cd 相对中位 {100*r['dcd_rel_median']:.1f}%", flush=True)
        out[f"c_ncrit{nc:g}"] = res_c
    (HERE / "interp_check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
