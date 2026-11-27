"""用 ENOLA T-Motor MS1101 对叶素动量第二版做 APC 以外的独立检验（任务第 2 项）。

不改 bemt_v2.py：翼型换成数据集极曲线时，用 monkeypatch 临时替换 bemt_v2.clcd（Batch._state 在运行时按模块名查找它），
算完即恢复。其余求解流程（站位、切向诱导、叶尖与叶根损失、找根）完全用 bemt_v2.Batch。

三种翼型设置，Options 一律 = bemt_v2.FULL（与 REPORT §5 标定时相同：切向诱导、叶尖叶根损失、Viterna、Snel、CLmax 随雷诺数）：
  (a) 未标定 Polar2()
  (b) calib_v2_4p.json 的 full_fit 四个参数（另算 5 折各自参数的范围）
  (c) 数据集极曲线（ms1101_data.TablePolar）。失速后的值直接取表，不再做 Viterna；
      c0 不加 Snel；c1 加 Snel（a = 3、n = 2，与程序相同，f = min(3(c/r)², 1)），
      cl_3D = cl_表 + f·max(cl_lin − cl_表, 0)，只在 cl_lin > 0 处；cl_lin 见 ms1101_data 的说明。
      表里的数据不再乘阻力的雷诺数修正；主结果不做压缩性修正（敏感性里给出 cl 除以 √(1−M²) 的结果）。
误差：逐转速相对误差 = 预测/实测 − 1；汇总给 21 点 |误差| 的中位与平均、带符号平均。
  单支桨的"21 点 |误差| 平均"与 APC 汇总里每支桨的误差是同一种量；APC 的 6.8% / 7.5% 是 76 支桨这个量的中位。
输出：results.json、results_rows.csv、ct_cq_vs_rpm.png、spanwise_5088rpm.png。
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
sys.path.insert(0, str(HERE.parent))
import bemt_v2  # noqa: E402
from bemt_v2 import FULL, Batch, Polar2  # noqa: E402

from ms1101_data import RHO, TablePolar, geometry, static_rows  # noqa: E402

MU = 1.81e-5
CAL = json.load(open(HERE.parent / "calib_v2_4p.json"))
P_FULL = Polar2().with_(**CAL["full_fit"]["params"])
P_FOLDS = [Polar2().with_(**f["params"]) for f in CAL["folds"]]
P_BRACKET = Polar2(CL0=0.81)     # 只用于找根区间上限 φ < β + 8°；表的零升迎角在 −3.4° 到 +0.6° 之间
APC_HELD = dict(CT=CAL["cv_held_out"]["CT"], CQ=CAL["cv_held_out"]["CQ"])


@contextmanager
def patched_clcd(fn):
    orig = bemt_v2.clcd
    bemt_v2.clcd = fn
    try:
        yield
    finally:
        bemt_v2.clcd = orig


def make_table_clcd(tp: TablePolar, snel=False, pg=False, snel_a=3.0, snel_n=2.0):
    def clcd_table(p, opt, alpha, Re, mach, c_r, x=None):
        a_deg = np.degrees(alpha)
        cl, cd, cll, apk, _ = tp.eval(a_deg, Re, x)
        if pg:
            bpg = np.sqrt(np.maximum(1.0 - np.minimum(mach, 0.9) ** 2, 0.19))
            cl = cl / bpg; cll = cll / bpg
        stalled = a_deg > apk
        if snel:
            f = np.minimum(snel_a * c_r ** snel_n, 1.0)
            cl = np.where(cll > 0, cl + f * np.maximum(cll - cl, 0.0), cl)
        return cl, cd, stalled
    return clcd_table


def solve(geom, rows, polar="a", tp=None, snel=False, pg=False, n_grid=48, detail=False):
    cases = [dict(**geom, rpm=r["rpm"]) for r in rows]
    b = Batch(cases)
    if polar in ("a", "b") or isinstance(polar, Polar2):
        p = {"a": Polar2(), "b": P_FULL}.get(polar, polar) if not isinstance(polar, Polar2) else polar
        out = b.solve(p, FULL, rho=RHO, mu=MU, n_grid=n_grid, detail=detail)
    else:
        with patched_clcd(make_table_clcd(tp, snel=snel, pg=pg)):
            out = b.solve(P_BRACKET, FULL, rho=RHO, mu=MU, n_grid=n_grid, detail=detail)
    out["batch"] = b
    return out


def count_roots(b: Batch, p, opt, fn=None, n=400):
    """在找根区间上细分 n 点，数每个站位残差的变号次数（>1 说明有多个根）。"""
    lo0 = np.full_like(b.r, 1e-4)
    hi0 = np.minimum(b.beta + p.CL0 / p.CL_a, math.radians(89.0))
    ctx = patched_clcd(fn) if fn else None
    if ctx:
        ctx.__enter__()
    try:
        prev = b._res(lo0, p, opt, RHO, MU)
        cnt = np.zeros(b.r.shape, int)
        for g in range(1, n):
            f = b._res(lo0 + (hi0 - lo0) * g / (n - 1), p, opt, RHO, MU)
            cnt += (prev * f <= 0)
            prev = f
    finally:
        if ctx:
            ctx.__exit__(None, None, None)
    return cnt


def errors(pred, rows, key_ct="CT", key_cq="CQ", mask=None):
    ct = np.array([r[key_ct] for r in rows]); cq = np.array([r[key_cq] for r in rows])
    et = np.asarray(pred["CT"]) / ct - 1; eq = np.asarray(pred["CQ"]) / cq - 1
    if mask is not None:
        et, eq = et[mask], eq[mask]

    def s(e):
        return dict(median_abs=float(np.median(np.abs(e))), mean_abs=float(np.mean(np.abs(e))),
                    mean_signed=float(np.mean(e)), min=float(e.min()), max=float(e.max()), n=int(len(e)))
    return dict(CT=s(et), CQ=s(eq)), et, eq


def diag(out, tp=None, geom=None):
    """解处各站迎角、雷诺数范围；表极曲线时超出雷诺数范围的比例、明显低于线性升力的比例。"""
    b = out["batch"]
    a = np.degrees(out["alpha"]); Re = out["Re"]; x = b.x
    d = dict(converged_fraction=float(out["converged"].mean()))
    for lo, hi, name in ((0.15, 0.3, "0.15-0.30"), (0.3, 0.6, "0.30-0.60"), (0.6, 0.9, "0.60-0.90"), (0.9, 1.0, "0.90-1.00")):
        m = (x >= lo) & (x < hi)
        d[f"alpha_deg_{name}"] = [float(np.nanmin(a[m])), float(np.nanmax(a[m]))]
        d[f"Re_{name}"] = [float(np.nanmin(Re[m])), float(np.nanmax(Re[m]))]
    i75 = np.argmin(np.abs(x[0] - 0.75))
    d["Re_075_by_rpm"] = [float(v) for v in Re[:, i75]]
    d["alpha_075_by_rpm"] = [float(v) for v in a[:, i75]]
    d["stalled_fraction_by_rpm"] = [float(v) for v in out["stalled_fraction"]]
    if tp is not None:
        cl, cd, cll, apk, clamped = tp.eval(a, Re, x)
        d["Re_outside_table_fraction"] = float(clamped.mean())
        d["Re_outside_table_fraction_by_rpm"] = [float(v) for v in clamped.mean(axis=1)]
        d["cl_below_85pct_linear_fraction"] = float(((cll > 0) & (cl < 0.85 * cll)).mean())
        d["alpha_above_table_peak_fraction"] = float((a > apk).mean())
    return d


def main():
    rows = static_rows()
    rpm = np.array([r["rpm"] for r in rows])
    g_obj, g_tab = geometry("obj"), geometry("table")
    tp = TablePolar("borrow")
    res = dict(rho=RHO, mu=MU, D=0.2794, B=2, hub_r_R=g_obj["hub_r_R"], options=FULL.__dict__,
               calib_full_fit=CAL["full_fit"]["params"], apc_held_out=APC_HELD,
               table_polar=tp.describe(), settings={}, sensitivity={})
    main_settings = [("a", "(a) 未标定 Polar2()", dict(polar="a")),
                     ("b", "(b) APC 标定 full_fit", dict(polar="b")),
                     ("c0", "(c0) 数据集极曲线，不加 Snel", dict(polar="table", tp=tp, snel=False)),
                     ("c1", "(c1) 数据集极曲线，加 Snel", dict(polar="table", tp=tp, snel=True))]
    table_rows = {k: {} for k, _, _ in main_settings}
    outs = {}
    for key, label, kw in main_settings:
        out = solve(g_obj, rows, detail=True, **kw)
        outs[key] = out
        e, et, eq = errors(out, rows)
        e_hi, _, _ = errors(out, rows, mask=rpm >= 3000)
        e_no2770, _, _ = errors(out, rows, mask=rpm != 2770)
        e_file, _, _ = errors(out, rows, key_ct="CT_file", key_cq="CQ_file")
        res["settings"][key] = dict(label=label, errors=e, errors_rpm_ge_3000=e_hi, errors_without_2770=e_no2770,
                                    errors_vs_file_columns=e_file,
                                    CT=[float(v) for v in out["CT"]], CQ=[float(v) for v in out["CQ"]],
                                    CT_err=[float(v) for v in et], CQ_err=[float(v) for v in eq],
                                    diagnostics=diag(out, tp if key.startswith("c") else None))
        table_rows[key] = dict(CT=out["CT"], CQ=out["CQ"], et=et, eq=eq)
        print(f"{label:28s} CT |误差| 中位 {e['CT']['median_abs']*100:5.1f}% 平均 {e['CT']['mean_abs']*100:5.1f}% 带符号 {e['CT']['mean_signed']*100:+5.1f}%"
              f" | CQ 中位 {e['CQ']['median_abs']*100:5.1f}% 平均 {e['CQ']['mean_abs']*100:5.1f}% 带符号 {e['CQ']['mean_signed']*100:+5.1f}%")
    # (b) 各折参数
    fold_res = []
    for k, pf in enumerate(P_FOLDS):
        out = solve(g_obj, rows, polar=pf)
        e, _, _ = errors(out, rows)
        fold_res.append(dict(fold=k, CT_mean_abs=e["CT"]["mean_abs"], CT_mean_signed=e["CT"]["mean_signed"],
                             CQ_mean_abs=e["CQ"]["mean_abs"], CQ_mean_signed=e["CQ"]["mean_signed"],
                             CT_median_abs=e["CT"]["median_abs"], CQ_median_abs=e["CQ"]["median_abs"]))
    res["settings"]["b"]["fold_params_results"] = fold_res
    # 敏感性
    sens = res["sensitivity"]

    def add(name, label, out):
        e, _, _ = errors(out, rows)
        sens[name] = dict(label=label, errors=e, CT=[float(v) for v in out["CT"]], CQ=[float(v) for v in out["CQ"]])
        print(f"  敏感性 {label:40s} CT 平均 {e['CT']['mean_abs']*100:5.1f}% ({e['CT']['mean_signed']*100:+5.1f}%)"
              f"  CQ 平均 {e['CQ']['mean_abs']*100:5.1f}% ({e['CQ']['mean_signed']*100:+5.1f}%)")

    for key, label, kw in main_settings:
        add(f"{key}_tip_table", f"{label}；几何只用表、截在 0.95R", solve(g_tab, rows, **kw))
    for key in ("b", "c0"):
        kw = dict(main_settings[[k for k, _, _ in main_settings].index(key)][2])
        add(f"{key}_hub0", f"{key}：桨毂半径取 0（不计叶根损失）", solve(dict(g_obj, hub_r_R=0.0), rows, **kw))
    for re75 in ("fixed", "skip"):
        tpx = TablePolar(re75)
        for sn in (False, True):
            add(f"c{int(sn)}_re75_{re75}", f"c{int(sn)}：0.75R 雷诺数处理 = {re75}", solve(g_obj, rows, polar="table", tp=tpx, snel=sn))
    for sn in (False, True):
        add(f"c{int(sn)}_pg", f"c{int(sn)}：cl 除以 √(1−M²)", solve(g_obj, rows, polar="table", tp=tp, snel=sn, pg=True))
        add(f"c{int(sn)}_grid200", f"c{int(sn)}：找根网格 48 → 200", solve(g_obj, rows, polar="table", tp=tp, snel=sn, n_grid=200))
    # 桨叶角整体加 Δβ：看 CT 的差额能否用几何（桨距）解释——加桨距会同时抬高 CT 和 CQ
    for db in (1.0, 2.0, 3.0):
        g_d = dict(g_obj, beta_deg=g_obj["beta_deg"] + db)
        add(f"c0_beta+{db:.0f}", f"c0：桨叶角整体 +{db:.0f}°", solve(g_d, rows, polar="table", tp=tp, snel=False))
        add(f"b_beta+{db:.0f}", f"(b)：桨叶角整体 +{db:.0f}°", solve(g_d, rows, polar="b"))
    add("a_grid200", "(a)：找根网格 48 → 200", solve(g_obj, rows, polar="a", n_grid=200))
    add("b_grid200", "(b)：找根网格 48 → 200", solve(g_obj, rows, polar="b", n_grid=200))
    # 多根检查
    roots = {}
    for key, fn, p in (("a", None, Polar2()), ("b", None, P_FULL),
                       ("c0", make_table_clcd(tp, snel=False), P_BRACKET), ("c1", make_table_clcd(tp, snel=True), P_BRACKET)):
        cnt = count_roots(outs[key]["batch"], p, FULL, fn)
        roots[key] = dict(stations_with_multiple_roots=int((cnt > 1).sum()), stations_total=int(cnt.size),
                          stations_without_root=int((cnt == 0).sum()))
    res["multiple_root_check"] = roots
    print("多根检查", roots)
    # 数据集自带 CFD 与实测的比较（背景）
    res["dataset_cfd_vs_exp"] = cfd_vs_exp(rows)
    # 悬停品质因数 FM = CT^1.5 / (√2 · CP)，CP = 2π·CQ：同样扭矩下推力多大
    fm = lambda ct, cq: np.asarray(ct) ** 1.5 / (math.sqrt(2) * 2 * math.pi * np.asarray(cq))  # noqa: E731
    res["figure_of_merit"] = dict(rpm=[float(v) for v in rpm],
                                  measured=[float(v) for v in fm([r["CT"] for r in rows], [r["CQ"] for r in rows])],
                                  **{k: [float(v) for v in fm(outs[k]["CT"], outs[k]["CQ"])] for k in outs})
    for c in res["dataset_cfd_vs_exp"]:
        n = c["rpm"] / 60
        ct = c["T_cfd"] / (RHO * n ** 2 * 0.2794 ** 4); cq = c["Q_cfd"] / (RHO * n ** 2 * 0.2794 ** 5)
        c["FM_cfd_rho1.2"] = float(fm(ct, cq))
    # 写文件
    (HERE / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    with open(HERE / "results_rows.csv", "w", newline="") as f:
        w = csv.writer(f)
        hdr = ["rpm", "T_N", "Q_Nm", "CT_meas", "CQ_meas", "CT_file", "CQ_file_CP_over_2pi", "rho_from_CT_col", "rho_from_CP_col"]
        for k, _, _ in main_settings:
            hdr += [f"CT_{k}", f"CT_err_{k}", f"CQ_{k}", f"CQ_err_{k}"]
        hdr += ["Re_075_c0", "alpha_075_deg_c0"]
        w.writerow(hdr)
        for i, r in enumerate(rows):
            line = [int(r["rpm"]), r["T"], r["Q"], f"{r['CT']:.5f}", f"{r['CQ']:.6f}", r["CT_file"], f"{r['CQ_file']:.6f}",
                    f"{r['rho_from_CT']:.4f}", f"{r['rho_from_CP']:.4f}"]
            for k, _, _ in main_settings:
                t = table_rows[k]
                line += [f"{t['CT'][i]:.5f}", f"{t['et'][i]:+.4f}", f"{t['CQ'][i]:.6f}", f"{t['eq'][i]:+.4f}"]
            line += [f"{res['settings']['c0']['diagnostics']['Re_075_by_rpm'][i]:.0f}",
                     f"{res['settings']['c0']['diagnostics']['alpha_075_by_rpm'][i]:.2f}"]
            w.writerow(line)
    plots(rows, outs, tp)


def cfd_vs_exp(rows):
    """数据集自带 CFD 的静态点与实测比较：实测推力、扭矩按 CT、CQ 随转速线性插值（不用 2770 rpm 那一行），只比实测转速范围内的点。
    CFD 用的空气密度不明，比较的是牛、牛·米的原值。"""
    root = Path(__file__).resolve().parents[4] / "notes/datasets/ENOLA/extracted/BBDD/T-Motor/MS1101/results"
    ok = sorted([r for r in rows if r["rpm"] != 2770], key=lambda r: r["rpm"])
    rp = np.array([r["rpm"] for r in ok]); ct = np.array([r["CT"] for r in ok]); cq = np.array([r["CQ"] for r in ok])
    out = []
    for fn in ("MS1101_Fluent_vbm.csv", "MS1101_Fluent_mrf.csv", "MS1101_Fluent_urans.csv", "MS1101_OF_mrf.csv",
               "MS1101_StarCCM_rans_vbm.csv"):
        for x in csv.DictReader(open(root / fn, encoding="utf-8-sig")):
            V = float(x["V[m/s]"])
            if V > 0.11:
                continue
            n_rpm = float(x["RPM"])
            if n_rpm < rp.min() or n_rpm > rp.max():
                continue
            n = n_rpm / 60
            T_m = np.interp(n_rpm, rp, ct) * RHO * n ** 2 * 0.2794 ** 4
            Q_m = np.interp(n_rpm, rp, cq) * RHO * n ** 2 * 0.2794 ** 5
            out.append(dict(file=fn, rpm=n_rpm, T_cfd=float(x["THRUST[N]"]), Q_cfd=abs(float(x["TORQUE[Nm]"])),
                            T_exp=float(T_m), Q_exp=float(Q_m), T_ratio=float(x["THRUST[N]"]) / T_m,
                            Q_ratio=abs(float(x["TORQUE[Nm]"])) / Q_m))
    return out


def plots(rows, outs, tp):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    import matplotlib.pyplot as plt
    rpm = np.array([r["rpm"] for r in rows]); o = np.argsort(rpm)
    ct = np.array([r["CT"] for r in rows]); cq = np.array([r["CQ"] for r in rows])
    sty = {"a": ("C7", "--", "(a) 未标定"), "b": ("C0", "-", "(b) APC 标定"), "c0": ("C2", "-", "(c0) 自带极曲线"),
           "c1": ("C3", ":", "(c1) 自带极曲线 + Snel")}
    fig, axs = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for j, (meas, key, name) in enumerate(((ct, "CT", "CT"), (cq, "CQ", "CQ"))):
        ax = axs[0, j]
        ax.plot(rpm[o], meas[o], "ko", ms=4, label="实测（ρ = 1.2 重算）")
        for k, (c, ls, lab) in sty.items():
            ax.plot(rpm[o], np.asarray(outs[k][key])[o], color=c, ls=ls, label=lab)
        ax.set_ylabel(name); ax.grid(alpha=0.3); ax.legend(fontsize=8)
        ax = axs[1, j]
        for k, (c, ls, lab) in sty.items():
            ax.plot(rpm[o], (np.asarray(outs[k][key]) / meas - 1)[o] * 100, color=c, ls=ls, marker=".", label=lab)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_ylabel(f"{name} 相对误差 (%)"); ax.set_xlabel("转速 (rpm)"); ax.grid(alpha=0.3)
    fig.suptitle("T-Motor MS1101 静态：叶素动量第二版预测与 ENOLA 实测")
    fig.tight_layout(); fig.savefig(HERE / "ct_cq_vs_rpm.png", dpi=130); plt.close(fig)
    # 沿半径分布（5088 rpm）
    i = int(np.argmin(np.abs(rpm - 5088)))
    fig, axs = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for k, (c, ls, lab) in sty.items():
        out = outs[k]; x = out["batch"].x[i]
        axs[0, 0].plot(x, np.degrees(out["alpha"][i]), color=c, ls=ls, label=lab)
        axs[0, 1].plot(x, out["cl"][i], color=c, ls=ls, label=lab)
        axs[1, 0].plot(x, out["cd"][i], color=c, ls=ls, label=lab)
        axs[1, 1].plot(x, out["dT_dr"][i], color=c, ls=ls, label=lab)
    for ax, t in zip(axs.flat, ("迎角 α (°)", "cl", "cd", "dT/dr (N/m)")):
        ax.set_ylabel(t); ax.grid(alpha=0.3)
    axs[1, 0].set_xlabel("r/R"); axs[1, 1].set_xlabel("r/R"); axs[0, 0].legend(fontsize=8)
    fig.suptitle(f"沿半径分布，{int(rpm[i])} rpm")
    fig.tight_layout(); fig.savefig(HERE / "spanwise_5088rpm.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
