"""叶素动量第二版在 ENOLA XOAR 9x7（SLA 打印件）上的检验：第二支非 APC 桨。XOAR 不参与任何标定。

设置（Options 一律 = bemt_v2.FULL，与 APC 标定时相同）：
  (a) 未标定 Polar2()
  (b) 第二版 calib_v2_4p.json 的 full_fit
  (r) 附着流升力随雷诺数变化（re_lift/relift.py），参数取 re_lift/calib_<配置>.json 的 full_fit；配置名由命令行给出
  (c0) 数据集自带极曲线（一条，不分雷诺数），不加 Snel；(c1) 加 Snel（a = 3、n = 2）。表里的值不再乘阻力的雷诺数修正，
       不做压缩性修正；做法与 enola_ms1101/run_ms1101.py 的 (c) 相同，用上下文管理器临时替换 bemt_v2.clcd。
几何：主结果用 STL 核对后的几何（xoar_data.geometry("stl")）；另算 stl_ps、stl_camber、table、table_fix、stl_trunc 作敏感性。
实测：主结果用 XOAR9x7_exp_WT.csv；各材料文件作对照。误差 = 预测/实测 − 1。
输出：results.json、results_rows.csv、ct_cq_vs_rpm.png。
用法：python run_xoar.py <re_lift 配置名>
"""
from __future__ import annotations

import csv
import json
import math
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "re_lift"))
import bemt_v2  # noqa: E402
from bemt_v2 import FULL, Batch, Polar2  # noqa: E402
from relift import PolarR, patched  # noqa: E402
from xoar_data import AC_FILES, MAIN_EXP, RHO, WT_FILES, TablePolar1, geometry, static_rows  # noqa: E402

MU = 1.81e-5
CAL = json.load(open(HERE.parent / "calib_v2_4p.json"))
P_B = Polar2().with_(**CAL["full_fit"]["params"])
P_B_FOLDS = [Polar2().with_(**f["params"]) for f in CAL["folds"]]
P_BRACKET = Polar2(CL0=0.81)          # 表极曲线时只用于找根区间上限 φ < β + 8°；表的零升迎角约 −5.1°


@contextmanager
def patched_fn(fn):
    orig = bemt_v2.clcd
    bemt_v2.clcd = fn
    try:
        yield
    finally:
        bemt_v2.clcd = orig


def make_table_clcd(tp: TablePolar1, snel=False):
    def clcd_table(p, opt, alpha, Re, mach, c_r, x=None):
        a_deg = np.degrees(alpha)
        cl, cd, cll = tp.eval(a_deg)
        stalled = a_deg > tp.a_peak
        if snel:
            f = np.minimum(3.0 * c_r ** 2.0, 1.0)
            cl = np.where(cll > 0, cl + f * np.maximum(cll - cl, 0.0), cl)
        return cl, np.maximum(cd, 0.003), stalled
    return clcd_table


def solve(geom, rows, setting, P_R=None, P_R_FOLDS=None, tp=None, detail=False, polar=None):
    b = Batch([dict(**geom, rpm=r["rpm"]) for r in rows])
    if setting == "a":
        out = b.solve(Polar2(), FULL, rho=RHO, mu=MU, detail=detail)
    elif setting == "b":
        out = b.solve(polar or P_B, FULL, rho=RHO, mu=MU, detail=detail)
    elif setting == "r":
        with patched():
            out = b.solve(polar or P_R, FULL, rho=RHO, mu=MU, detail=detail)
    else:
        with patched_fn(make_table_clcd(tp, snel=(setting == "c1"))):
            out = b.solve(P_BRACKET, FULL, rho=RHO, mu=MU, detail=detail)
    out["batch"] = b
    return out


def errors(out, rows, mask=None):
    ct = np.array([r["CT"] for r in rows]); cq = np.array([r["CQ"] for r in rows])
    et = np.asarray(out["CT"]) / ct - 1; eq = np.asarray(out["CQ"]) / cq - 1
    if mask is not None:
        et, eq = et[mask], eq[mask]

    def s(e):
        e = e[np.isfinite(e)]
        if len(e) == 0:
            return None
        return dict(median_abs=float(np.median(np.abs(e))), mean_abs=float(np.mean(np.abs(e))), mean_signed=float(np.mean(e)),
                    min=float(e.min()), max=float(e.max()), n=int(len(e)))
    return dict(CT=s(et), CQ=s(eq)), et, eq


def rise(rpm, ct):
    """CT 从最低到最高转速的升幅：(1) 首末两点；(2) CT 对 ln(rpm) 的直线拟合在两端的比值。"""
    o = np.argsort(rpm); r_, c_ = np.asarray(rpm)[o], np.asarray(ct)[o]
    k, b0 = np.polyfit(np.log(r_), c_, 1)
    return dict(first_last=float(c_[-1] / c_[0] - 1), fitted=float((k * np.log(r_[-1]) + b0) / (k * np.log(r_[0]) + b0) - 1))


def diag(out):
    b = out["batch"]; a = np.degrees(out["alpha"]); Re = out["Re"]; x = b.x
    d = dict(converged_fraction=float(out["converged"].mean()))
    for lo, hi, name in ((0.15, 0.3, "0.15-0.30"), (0.3, 0.6, "0.30-0.60"), (0.6, 0.9, "0.60-0.90"), (0.9, 1.0, "0.90-1.00")):
        m = (x >= lo) & (x < hi)
        d[f"alpha_deg_{name}"] = [float(np.nanmin(a[m])), float(np.nanmax(a[m]))]
    i75 = np.argmin(np.abs(x[0] - 0.75))
    d["Re_075_by_rpm"] = [float(v) for v in Re[:, i75]]
    d["alpha_075_by_rpm"] = [float(v) for v in a[:, i75]]
    d["stalled_fraction_by_rpm"] = [float(v) for v in out["stalled_fraction"]]
    return d


def main(cfg):
    rc = json.load(open(HERE.parent / "re_lift" / f"calib_{cfg}.json"))
    P_R = PolarR(**Polar2().as_dict()).with_(**rc["full_fit"]["params"])
    P_R_FOLDS = [PolarR(**Polar2().as_dict()).with_(**f["params"]) for f in rc["folds"]]
    rows = static_rows(MAIN_EXP)
    rpm = np.array([r["rpm"] for r in rows])
    tp = TablePolar1()
    g = geometry("stl")
    res = dict(relift_config=cfg, relift_params=rc["full_fit"]["params"], v2_params=CAL["full_fit"]["params"], rho=RHO, mu=MU,
               D=0.2286, B=2, hub_r_R=g["hub_r_R"], table_polar=tp.describe(), main_exp=MAIN_EXP, settings={}, geometry_sens={},
               other_exp={}, fold_params={})
    res["measured"] = dict(rpm=rpm.tolist(), CT=[r["CT"] for r in rows], CQ=[r["CQ"] for r in rows], CT_rise=rise(rpm, [r["CT"] for r in rows]))
    labels = {"a": "(a) 未标定 Polar2()", "b": "(b) 第二版 full_fit", "r": f"(r) 升力随雷诺数 {cfg} full_fit",
              "c0": "(c0) 自带极曲线，不加 Snel", "c1": "(c1) 自带极曲线，加 Snel"}
    outs = {}
    for key in ("a", "b", "r", "c0", "c1"):
        out = solve(g, rows, key, P_R=P_R, tp=tp, detail=True)
        outs[key] = out
        e, et, eq = errors(out, rows)
        e_hi, _, _ = errors(out, rows, mask=rpm >= 5000)
        res["settings"][key] = dict(label=labels[key], errors=e, errors_rpm_ge_5000=e_hi, CT=out["CT"].tolist(), CQ=out["CQ"].tolist(),
                                    CT_err=et.tolist(), CQ_err=eq.tolist(), CT_rise=rise(rpm, out["CT"]), diagnostics=diag(out))
        print(f"{labels[key]:34s} CT |误差| 中位 {e['CT']['median_abs']*100:5.1f}% 平均 {e['CT']['mean_abs']*100:5.1f}% 带符号 {e['CT']['mean_signed']*100:+6.1f}%"
              f" | CQ 中位 {e['CQ']['median_abs']*100:5.1f}% 平均 {e['CQ']['mean_abs']*100:5.1f}% 带符号 {e['CQ']['mean_signed']*100:+6.1f}%"
              f" | CT 升幅 {res['settings'][key]['CT_rise']['first_last']*100:+5.1f}%")
    print(f"实测 CT 升幅：首末 {res['measured']['CT_rise']['first_last']*100:+.1f}%，拟合 {res['measured']['CT_rise']['fitted']*100:+.1f}%")
    # 各折参数
    for key, plist in (("b", P_B_FOLDS), ("r", P_R_FOLDS)):
        fr = []
        for k, pk in enumerate(plist):
            e, _, _ = errors(solve(g, rows, key, polar=pk), rows)
            fr.append(dict(fold=k, CT_mean_abs=e["CT"]["mean_abs"], CT_mean_signed=e["CT"]["mean_signed"],
                           CQ_mean_abs=e["CQ"]["mean_abs"], CQ_mean_signed=e["CQ"]["mean_signed"]))
        res["fold_params"][key] = fr
    # 几何敏感性
    for kind in ("stl_ps", "stl_camber", "table", "table_fix", "stl_trunc"):
        gk = geometry(kind)
        for key in ("b", "r", "c0"):
            out = solve(gk, rows, key, P_R=P_R, tp=tp)
            e, _, _ = errors(out, rows)
            res["geometry_sens"][f"{kind}_{key}"] = dict(geometry=kind, setting=key, errors=e, CT_rise=rise(rpm, out["CT"]))
            print(f"  几何 {kind:10s} {key:3s} CT 平均 {e['CT']['mean_abs']*100:5.1f}% ({e['CT']['mean_signed']*100:+6.1f}%)  "
                  f"CQ 平均 {e['CQ']['mean_abs']*100:5.1f}% ({e['CQ']['mean_signed']*100:+6.1f}%)")
    # 其它实测文件
    for fn in WT_FILES + AC_FILES + ["XOAR9x7_exp.csv"]:
        rr = static_rows(fn)
        rp = np.array([r["rpm"] for r in rr])
        ent = dict(n=len(rr), rpm_range=[float(rp.min()), float(rp.max())], CT_meas=[r["CT"] for r in rr], CQ_meas=[r["CQ"] for r in rr],
                   CT_rise=rise(rp, [r["CT"] for r in rr]) if len(rr) > 2 else None, by_setting={})
        for key in ("a", "b", "r", "c0"):
            e, _, _ = errors(solve(g, rr, key, P_R=P_R, tp=tp), rr)
            ent["by_setting"][key] = e
        res["other_exp"][fn] = ent
        print(f"  实测 {fn:32s} " + "  ".join(f"{k}: CT {v['CT']['mean_signed']*100:+6.1f}%"
                                                + (f" CQ {v['CQ']['mean_signed']*100:+6.1f}%" if v['CQ'] else "") for k, v in ent["by_setting"].items()))
    # 数据集自带的计算（只有推力）
    root = Path(__file__).resolve().parents[4] / "notes/datasets/ENOLA/extracted/BBDD/XOAR/XOAR_9x7/results"
    ds = {}
    for fn in ("XOAR9x7_bemt.csv", "XOAR9x7_mrf.csv", "XOAR9x7_urans.csv", "XOAR9x7_des.csv"):
        pts = []
        for x in csv.DictReader(open(root / fn, encoding="utf-8-sig")):
            if x["V"].strip() == "0" and x["RPM"].strip() != "NaN":
                n = float(x["RPM"]) / 60
                pts.append(dict(rpm=float(x["RPM"]), T=float(x["THRUST"]), CT_rho12=float(x["THRUST"]) / (RHO * n ** 2 * 0.2286 ** 4),
                                CT_file=float(x["CT"])))
        ds[fn] = pts
    res["dataset_calcs"] = ds
    (HERE / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    with open(HERE / "results_rows.csv", "w", newline="") as f:
        w = csv.writer(f)
        hdr = ["rpm", "T_N", "Q_Nm", "CT_meas", "CQ_meas"]
        for k in ("a", "b", "r", "c0", "c1"):
            hdr += [f"CT_{k}", f"CT_err_{k}", f"CQ_{k}", f"CQ_err_{k}"]
        hdr += ["Re_075_r", "alpha_075_deg_r"]
        w.writerow(hdr)
        for i, r in enumerate(rows):
            line = [int(r["rpm"]), r["T"], r["Q"], f"{r['CT']:.5f}", f"{r['CQ']:.6f}"]
            for k in ("a", "b", "r", "c0", "c1"):
                s = res["settings"][k]
                line += [f"{s['CT'][i]:.5f}", f"{s['CT_err'][i]:+.4f}", f"{s['CQ'][i]:.6f}", f"{s['CQ_err'][i]:+.4f}"]
            line += [f"{res['settings']['r']['diagnostics']['Re_075_by_rpm'][i]:.0f}", f"{res['settings']['r']['diagnostics']['alpha_075_by_rpm'][i]:.2f}"]
            w.writerow(line)
    plot(rows, outs, labels)


def plot(rows, outs, labels):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    import matplotlib.pyplot as plt
    rpm = np.array([r["rpm"] for r in rows]); o = np.argsort(rpm)
    meas = {"CT": np.array([r["CT"] for r in rows]), "CQ": np.array([r["CQ"] for r in rows])}
    sty = {"a": ("C7", "--"), "b": ("C0", "-"), "r": ("C1", "-"), "c0": ("C2", "-"), "c1": ("C3", ":")}
    fig, axs = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for j, key in enumerate(("CT", "CQ")):
        ax = axs[0, j]
        ax.plot(rpm[o], meas[key][o], "ko", ms=4, label="实测 exp_WT（ρ = 1.2 重算）")
        for fn, mk in (("XOAR9x7_exp_ABS_WT.csv", "^"), ("XOAR9x7_exp_PA12_WT.csv", "v"), ("XOAR9x7_exp_Resin_WT.csv", "s"),
                       ("XOAR9x7_exp_ResinRigid_WT.csv", "D")):
            rr = static_rows(fn); rp = np.array([r["rpm"] for r in rr]); oo = np.argsort(rp)
            ax.plot(rp[oo], np.array([r[key] for r in rr])[oo], mk, color="0.6", ms=3, label=fn.replace("XOAR9x7_exp_", "").replace(".csv", ""))
        for k, (c, ls) in sty.items():
            ax.plot(rpm[o], np.asarray(outs[k][key])[o], color=c, ls=ls, label=labels[k])
        ax.set_ylabel(key); ax.grid(alpha=0.3); ax.legend(fontsize=7)
        ax = axs[1, j]
        for k, (c, ls) in sty.items():
            ax.plot(rpm[o], (np.asarray(outs[k][key]) / meas[key] - 1)[o] * 100, color=c, ls=ls, marker=".", label=labels[k])
        ax.axhline(0, color="k", lw=0.6); ax.set_ylabel(f"{key} 相对 exp_WT 的误差 (%)"); ax.set_xlabel("转速 (rpm)"); ax.grid(alpha=0.3)
    fig.suptitle("XOAR 9x7 静态：叶素动量预测与 ENOLA 实测（几何取 STL 核对值）")
    fig.tight_layout(); fig.savefig(HERE / "ct_cq_vs_rpm.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1])
