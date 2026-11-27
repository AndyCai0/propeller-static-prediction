"""在 76 支 APC 桨（APC PE0 几何 + UIUC 静态实测）上标定翼型参数，按桨分组 5 折交叉验证。

目标函数：每支桨内对各转速取 [ln(CT预测/CT实测)]² + [ln(CQ预测/CQ实测)]² 的平均，再对桨等权平均。
  用对数误差：偏高、偏低对称，CT 与 CQ 量级不同也能直接相加；每支桨等权，转速点多的桨不占更大比重，
  与误差汇总的算法（先桨内平均、再对桨汇总）一致。
拟合时每支桨取至多 6 个均匀分布的转速点以省时间；评估一律用全部 1,167 行。
优化：Nelder–Mead（带边界），从第一版的默认值出发。

用法：python calibrate.py <配置名>，配置见 CONFIGS。结果写到 calib_<配置名>.json 与 calib_<配置名>_props.csv。
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from apc_data import load_apc
from bemt_v2 import FULL, V1, Batch, Polar2

HERE = Path(__file__).resolve().parent

# 参数：名称、下限、上限、初始单纯形步长
PAR = {"CLmax": (0.7, 2.0, 0.15), "CD0": (0.005, 0.08, 0.008), "CL0": (0.1, 0.9, 0.1), "CDmax": (0.5, 2.5, -0.5),
       "snel_a": (0.0, 6.0, 1.0), "REexp": (-1.0, 0.0, 0.2), "clmax_re_k": (0.0, 0.6, 0.1)}
CONFIGS = {
    "v2_4p": dict(opt=FULL, params=["CLmax", "CD0", "CL0", "CDmax"]),     # 第二版全部新项 + 4 参数（主结果）
    "v2_2p": dict(opt=FULL, params=["CLmax", "CD0"]),                      # 第二版 + 2 参数（看参数多了是否过拟合）
    "v1_4p": dict(opt=V1, params=["CLmax", "CD0", "CL0", "CDmax"]),       # 第一版物理 + 同样 4 参数（看新物理项在标定后还剩多少作用）
    # 文献备忘（2026-09-23）建议的参数组：CLmax、失速延迟强度、失速后阻力、阻力的雷诺数指数；失速延迟只用到 r/R 0.85
    "v2L_4p": dict(opt=FULL.with_(delay_rmax=0.85), params=["CLmax", "snel_a", "CDmax", "REexp"]),
    # 看过 v2_4p 留出结果后加的（开发阶段）：留出集 CT 偏差与直径强相关，CDmax 顶在上限 2.5；
    # 改为标定 CLmax 随雷诺数变化的指数 k，CDmax 固定为平板值 2.0
    "v2R_4p": dict(opt=FULL, params=["CLmax", "CD0", "CL0", "clmax_re_k"]),
}
N_FOLDS = 5
SEED = 2026
FIT_ROWS_PER_PROP = 6
SOLVE_KW_FIT = dict(n_grid=32, n_bisect=36)


def make_folds(props):
    """按系列分层、固定种子的 5 折：每折约 15 支桨，三个系列在各折里比例相近。"""
    rng = np.random.default_rng(SEED)
    fold = {}
    k = 0
    for series in sorted({p["series"] for p in props}):
        names = sorted(p["prop"] for p in props if p["series"] == series)
        rng.shuffle(names)
        for n in names:
            fold[n] = k % N_FOLDS
            k += 1
    return fold


class Data:
    def __init__(self, props, rows_per_prop=None):
        self.props = props
        cases, self.pid, meas = [], [], []
        for i, p in enumerate(props):
            rows = p["rows"]
            if rows_per_prop and len(rows) > rows_per_prop:
                idx = np.unique(np.round(np.linspace(0, len(rows) - 1, rows_per_prop)).astype(int))
                rows = [rows[j] for j in idx]
            for r in rows:
                cases.append(dict(**p["geom"], rpm=r["rpm"]))
                self.pid.append(i)
                meas.append((r["CT"], r["CQ"]))
        self.pid = np.array(self.pid)
        self.meas = np.array(meas)
        self.batch = Batch(cases)
        self.n_props = len(props)
        self.counts = np.bincount(self.pid, minlength=self.n_props)

    def predict(self, polar, opt, **kw):
        o = self.batch.solve(polar, opt, **kw)
        return o

    def per_prop_mean(self, x):
        return np.bincount(self.pid, weights=x, minlength=self.n_props) / self.counts

    def objective(self, polar, opt, **kw):
        o = self.predict(polar, opt, **kw)
        lt = np.log(np.maximum(o["CT"], 1e-6) / self.meas[:, 0])
        lq = np.log(np.maximum(o["CQ"], 1e-7) / self.meas[:, 1])
        return float(np.mean(self.per_prop_mean(lt ** 2 + lq ** 2)))

    def prop_errors(self, polar, opt):
        o = self.predict(polar, opt)
        et = o["CT"] / self.meas[:, 0] - 1
        eq = o["CQ"] / self.meas[:, 1] - 1
        return dict(CT_MAPE=self.per_prop_mean(np.abs(et)), CT_bias=self.per_prop_mean(et),
                    CQ_MAPE=self.per_prop_mean(np.abs(eq)), CQ_bias=self.per_prop_mean(eq),
                    stalled=self.per_prop_mean(o["stalled_fraction"]),
                    rows=dict(CT=o["CT"], CQ=o["CQ"]))


def summarise(err):
    out = {}
    for k in ("CT", "CQ"):
        m, b = np.asarray(err[f"{k}_MAPE"]), np.asarray(err[f"{k}_bias"])
        out[k] = dict(median=float(np.median(m)), mean=float(np.mean(m)), p10=float(np.quantile(m, 0.1)),
                      p50=float(np.quantile(m, 0.5)), p90=float(np.quantile(m, 0.9)),
                      bias_median=float(np.median(b)), bias_mean=float(np.mean(b)),
                      n_within_10pct=int((m <= 0.10).sum()), n=int(len(m)))
    if "stalled" in err:
        out["stalled_fraction_median"] = float(np.median(err["stalled"]))
    return out


def fit(data: Data, opt, names, start: Polar2 = Polar2(), maxfev=200, log=None):
    lo = np.array([PAR[n][0] for n in names]); hi = np.array([PAR[n][1] for n in names])
    x0 = np.array([getattr(start, n) for n in names])
    simplex = [x0]
    for j, n in enumerate(names):
        x = x0.copy(); x[j] += PAR[n][2]; simplex.append(np.clip(x, lo, hi))
    nfev = [0]

    def f(x):
        x = np.clip(x, lo, hi)
        nfev[0] += 1
        return data.objective(start.with_(**dict(zip(names, map(float, x)))), opt, **SOLVE_KW_FIT)

    res = minimize(f, x0, method="Nelder-Mead", bounds=list(zip(lo, hi)),
                   options=dict(initial_simplex=np.array(simplex), maxfev=maxfev, xatol=1e-3, fatol=1e-6))
    x = np.clip(res.x, lo, hi)
    if log:
        log(f"    fit: J {f(x0):.5f} → {res.fun:.5f}，{nfev[0]} 次，{dict(zip(names, np.round(x, 4)))}")
    return start.with_(**dict(zip(names, map(float, x)))), float(res.fun), nfev[0]


def main(cfg_name):
    cfg = CONFIGS[cfg_name]
    opt, names = cfg["opt"], cfg["params"]
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)  # noqa: E731
    props = load_apc()
    folds = make_folds(props)
    full_eval = Data(props)
    result = dict(config=cfg_name, params=names, options=opt.__dict__, seed=SEED, n_folds=N_FOLDS,
                  fit_rows_per_prop=FIT_ROWS_PER_PROP, bounds={n: PAR[n][:2] for n in names},
                  prop_fold={p["prop"]: folds[p["prop"]] for p in props})
    # 不标定（默认参数）
    e0 = full_eval.prop_errors(Polar2(), opt)
    result["uncalibrated"] = summarise(e0)
    # 全部 76 支一起标定：样本内
    log(f"{cfg_name}: 全部 76 支一起标定")
    p_all, j_all, nf = fit(Data(props, FIT_ROWS_PER_PROP), opt, names, log=log)
    e_all = full_eval.prop_errors(p_all, opt)
    result["full_fit"] = dict(params={n: getattr(p_all, n) for n in names}, J_fit=j_all, nfev=nf,
                              in_sample=summarise(e_all))
    # 5 折
    held = {k: np.zeros(len(props)) for k in ("CT_MAPE", "CT_bias", "CQ_MAPE", "CQ_bias", "stalled")}
    train_summ, fold_params = [], []
    for k in range(N_FOLDS):
        tr = [p for p in props if folds[p["prop"]] != k]
        te_idx = [i for i, p in enumerate(props) if folds[p["prop"]] == k]
        log(f"{cfg_name}: 第 {k + 1} 折，训练 {len(tr)} 支、留出 {len(te_idx)} 支")
        pk, jk, nf = fit(Data(tr, FIT_ROWS_PER_PROP), opt, names, log=log)
        fold_params.append(dict(fold=k, params={n: getattr(pk, n) for n in names}, J_fit=jk, nfev=nf,
                                held_out=[props[i]["prop"] for i in te_idx]))
        ek = full_eval.prop_errors(pk, opt)
        for key in held:
            held[key][te_idx] = ek[key][te_idx]
        tr_idx = [i for i, p in enumerate(props) if folds[p["prop"]] != k]
        train_summ.append(summarise({key: ek[key][tr_idx] for key in held}))
    result["folds"] = fold_params
    result["cv_held_out"] = summarise(held)
    result["cv_train_mean"] = {t: {m: float(np.mean([s[t][m] for s in train_summ])) for m in ("median", "mean", "p10", "p50", "p90", "bias_median")}
                               for t in ("CT", "CQ")}
    # 系统偏差：留出集偏差与螺距比、直径、系列的关系
    pd_ = np.array([p["P_in"] / p["D_in"] for p in props]); D = np.array([p["D_in"] for p in props])
    ser = np.array([p["series"] for p in props])
    result["held_out_bias_structure"] = {
        t: dict(corr_with_P_over_D=float(np.corrcoef(held[f"{t}_bias"], pd_)[0, 1]),
                corr_with_D=float(np.corrcoef(held[f"{t}_bias"], D)[0, 1]),
                by_series={s: dict(n=int((ser == s).sum()), bias_median=float(np.median(held[f"{t}_bias"][ser == s])),
                                   MAPE_median=float(np.median(held[f"{t}_MAPE"][ser == s]))) for s in sorted(set(ser))})
        for t in ("CT", "CQ")}
    (HERE / f"calib_{cfg_name}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    with open(HERE / f"calib_{cfg_name}_props.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prop", "series", "D_in", "P_in", "fold", "CT_MAPE_uncal", "CQ_MAPE_uncal", "CT_MAPE_insample", "CQ_MAPE_insample",
                    "CT_MAPE_heldout", "CT_bias_heldout", "CQ_MAPE_heldout", "CQ_bias_heldout", "stalled_frac_heldout"])
        for i, p in enumerate(props):
            w.writerow([p["prop"], p["series"], p["D_in"], p["P_in"], folds[p["prop"]],
                        f"{e0['CT_MAPE'][i]:.5f}", f"{e0['CQ_MAPE'][i]:.5f}", f"{e_all['CT_MAPE'][i]:.5f}", f"{e_all['CQ_MAPE'][i]:.5f}",
                        f"{held['CT_MAPE'][i]:.5f}", f"{held['CT_bias'][i]:.5f}", f"{held['CQ_MAPE'][i]:.5f}", f"{held['CQ_bias'][i]:.5f}",
                        f"{held['stalled'][i]:.3f}"])
    log("完成")
    print(json.dumps({k: result[k] for k in ("uncalibrated", "full_fit", "cv_held_out", "cv_train_mean")}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1])
