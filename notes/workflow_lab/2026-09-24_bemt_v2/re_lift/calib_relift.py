"""附着流升力随雷诺数变化（relift.py）在 76 支 APC 桨上的 5 折标定。

与 calibrate.py（第二版 v2_4p）相同的部分，直接调用它的函数：
  - 数据：apc_data.load_apc()，76 支 APC 桨（APC PE0 几何 + UIUC 静态实测）；
  - 分折：calibrate.make_folds（按系列分层、种子 2026），运行时核对与 calib_v2_4p.json 的留出名单完全一致；
  - 目标函数：calibrate.Data.objective，每支桨内对各转速取 [ln(CT预测/CT实测)]² + [ln(CQ预测/CQ实测)]² 的平均，再对桨等权；
  - 标定时每支桨至多 6 个转速点（456 行），评估用全部 1,167 行；求解设置 SOLVE_KW_FIT（找根网格 32、二分 36）；
  - Options = bemt_v2.FULL（切向诱导、叶尖叶根损失、Viterna、Snel、CLmax 随雷诺数，全部开）；
  - 优化：Nelder–Mead，带边界，四个原参数的边界与初始单纯形步长取 calibrate.PAR。
不同的部分：
  - 翼型换成 relift.clcd_relift（运行期间临时替换 bemt_v2.clcd），新参数 re_m、re_q 的边界见 PAR_NEW；
  - 起点：各折从 calib_v2_4p.json 里该折自己的四个参数出发（新参数取 0），全样本从 full_fit 出发。
    该折的四个参数只用该折训练桨标定，所以留出桨不会经由起点进入标定。calibrate.py 是从第一版默认值出发。
  - "固定四个参数"的组：全样本固定为 full_fit；各折固定为该折自己的四个参数（不是 full_fit，
    因为 full_fit 用过全部 76 支桨，各折若固定为 full_fit，留出桨的实测会经由固定参数进入标定）。
  - 最多函数计算次数：1 到 2 个参数 200 次（与 calibrate.py 相同），5 到 6 个参数 300 次。
  - all6_qR 是补充组：在 all5_q 的基础上再标阻力的雷诺数指数 REexp（边界与步长取 calibrate.PAR），看过其它组结果后加的。
  - 输出的参数里多记 REexp（除 all6_qR 外都是第二版的 −0.7）。
用法：python calib_relift.py <配置名>；配置见 CONFIGS。输出 calib_<配置名>.json、calib_<配置名>_props.csv、calib_<配置名>.log。
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import calibrate  # noqa: E402
from apc_data import load_apc  # noqa: E402
from bemt_v2 import FULL, Polar2  # noqa: E402
from calibrate import SOLVE_KW_FIT, FIT_ROWS_PER_PROP, Data, make_folds, summarise  # noqa: E402
from relift import PolarR, patched  # noqa: E402

CAL = json.load(open(HERE.parent / "calib_v2_4p.json"))
FOUR = ["CLmax", "CD0", "CL0", "CDmax"]
PAR_NEW = {"re_m": (-0.3, 1.0, 0.15), "re_q": (-4.0, 2.0, -0.5)}
PAR = {**{k: calibrate.PAR[k] for k in FOUR + ["REexp"]}, **PAR_NEW}

CONFIGS = {
    # 对照：第二版 v2_4p 原参数，不标定，只按同一套评估重算，用来核对本程序能复现 6.8% / 7.5% / −0.73
    "base_v2_4p": dict(params=[]),
    # (ii) 四个参数固定，只标新参数
    "fix_mq": dict(params=["re_m", "re_q"]),
    "fix_m": dict(params=["re_m"]),
    "fix_q": dict(params=["re_q"]),
    # (i) 四个参数与新参数一起标
    "all6_mq": dict(params=FOUR + ["re_m", "re_q"]),
    "all5_m": dict(params=FOUR + ["re_m"]),
    "all5_q": dict(params=FOUR + ["re_q"]),
    # 补充（看过以上结果后加的）：再放开阻力的雷诺数指数 REexp（原固定 −0.7），看 MS1101 的 CQ 随转速趋势与直径偏差
    "all6_qR": dict(params=FOUR + ["re_q", "REexp"]),
}
BINS = (("D<=10", lambda d: d <= 10), ("D11-12", lambda d: (d > 10) & (d < 13)), ("D>=13", lambda d: d >= 13))


def start_polar(four: dict) -> PolarR:
    return PolarR(**Polar2().with_(**four).as_dict())


def fit(data: Data, names, start: PolarR, maxfev, log):
    if not names:
        return start, data.objective(start, FULL, **SOLVE_KW_FIT), 0, False
    lo = np.array([PAR[n][0] for n in names]); hi = np.array([PAR[n][1] for n in names])
    x0 = np.array([getattr(start, n) for n in names])
    simplex = [x0]
    for j, n in enumerate(names):
        x = x0.copy(); x[j] += PAR[n][2]; simplex.append(np.clip(x, lo, hi))
    nfev = [0]

    def f(x):
        x = np.clip(x, lo, hi)
        nfev[0] += 1
        return data.objective(start.with_(**dict(zip(names, map(float, x)))), FULL, **SOLVE_KW_FIT)

    j0 = f(x0)
    res = minimize(f, x0, method="Nelder-Mead", bounds=list(zip(lo, hi)),
                   options=dict(initial_simplex=np.array(simplex), maxfev=maxfev, xatol=1e-3, fatol=1e-6))
    x = np.clip(res.x, lo, hi)
    hit = nfev[0] >= maxfev
    log(f"    fit: J {j0:.5f} → {res.fun:.5f}，{nfev[0]} 次{'（到达上限）' if hit else ''}，{dict(zip(names, np.round(x, 4)))}")
    return start.with_(**dict(zip(names, map(float, x)))), float(res.fun), nfev[0], hit


def structure(props, held):
    D = np.array([p["D_in"] for p in props]); pd_ = np.array([p["P_in"] / p["D_in"] for p in props])
    ser = np.array([p["series"] for p in props])
    out = {}
    for t in ("CT", "CQ"):
        b = held[f"{t}_bias"]
        out[t] = dict(corr_with_D=float(np.corrcoef(b, D)[0, 1]), corr_with_lnD=float(np.corrcoef(b, np.log(D))[0, 1]),
                      corr_with_P_over_D=float(np.corrcoef(b, pd_)[0, 1]),
                      bins={name: dict(n=int(fn(D).sum()), bias_mean=float(b[fn(D)].mean()), bias_median=float(np.median(b[fn(D)])),
                                       MAPE_mean=float(held[f"{t}_MAPE"][fn(D)].mean()))
                            for name, fn in BINS},
                      series={s: dict(n=int((ser == s).sum()), bias_median=float(np.median(b[ser == s])),
                                      MAPE_median=float(np.median(held[f"{t}_MAPE"][ser == s]))) for s in sorted(set(ser))},
                      corr_with_D_within_series={s: float(np.corrcoef(b[ser == s], D[ser == s])[0, 1]) for s in sorted(set(ser))})
    return out


def rpm_rise(props, full_eval, ct_rows):
    """每支桨 CT 从最低到最高转速的升幅（实测与留出集预测）。"""
    meas, pred = [], []
    for i, p in enumerate(props):
        idx = np.where(full_eval.pid == i)[0]
        rp = np.array([r["rpm"] for r in p["rows"]])
        lo, hi = idx[np.argmin(rp)], idx[np.argmax(rp)]
        meas.append(full_eval.meas[hi, 0] / full_eval.meas[lo, 0] - 1)
        pred.append(ct_rows[hi] / ct_rows[lo] - 1)
    meas, pred = np.array(meas), np.array(pred)
    return dict(measured_median=float(np.median(meas)), predicted_median=float(np.median(pred)),
                diff_median=float(np.median(pred - meas)), diff_mean=float(np.mean(pred - meas)),
                corr=float(np.corrcoef(meas, pred)[0, 1]), per_prop_measured=meas.tolist(), per_prop_predicted=pred.tolist())


def main(cfg_name):
    names = CONFIGS[cfg_name]["params"]
    new_only = all(n in PAR_NEW for n in names)
    maxfev = 200 if len(names) <= 2 else 300
    t0 = time.time()
    logf = open(HERE / f"calib_{cfg_name}.log", "w")

    def log(s):
        line = f"[{time.time() - t0:6.0f}s] {s}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    props = load_apc()
    folds = make_folds(props)
    ref = {n: f["fold"] for f in CAL["folds"] for n in f["held_out"]}
    assert {p["prop"]: folds[p["prop"]] for p in props} == ref, "分折与 calib_v2_4p.json 的留出名单不一致"
    log(f"{cfg_name}：参数 {names}；分折与 calib_v2_4p.json 一致；最多 {maxfev} 次函数计算")
    full_eval = Data(props)
    result = dict(config=cfg_name, params=names, fixed_four=new_only, options=FULL.__dict__, seed=calibrate.SEED,
                  n_folds=calibrate.N_FOLDS, fit_rows_per_prop=FIT_ROWS_PER_PROP, maxfev=maxfev,
                  bounds={n: PAR[n][:2] for n in names}, re_clip=[PolarR().re_lo, PolarR().re_hi],
                  start="各折：该折 v2_4p 参数 + 新参数 0；全样本：full_fit + 新参数 0")
    with patched():
        # 全样本
        p_all, j_all, nf, hit = fit(Data(props, FIT_ROWS_PER_PROP), names, start_polar(CAL["full_fit"]["params"]), maxfev, log)
        e_all = full_eval.prop_errors(p_all, FULL)
        conv_all = float(full_eval.batch.solve(p_all, FULL)["converged"].mean())
        result["full_fit"] = dict(params={n: getattr(p_all, n) for n in FOUR + ["re_m", "re_q", "REexp"]}, J_fit=j_all, nfev=nf, hit_maxfev=hit,
                                  converged_fraction=conv_all, in_sample=summarise(e_all))
        log(f"全样本：J {j_all:.5f}；样本内 CT 中位 {result['full_fit']['in_sample']['CT']['median']:.4f}、CQ 中位 {result['full_fit']['in_sample']['CQ']['median']:.4f}")
        # 5 折
        held = {k: np.zeros(len(props)) for k in ("CT_MAPE", "CT_bias", "CQ_MAPE", "CQ_bias", "stalled")}
        ct_rows = np.zeros(len(full_eval.pid)); cq_rows = np.zeros(len(full_eval.pid))
        fold_res, train_summ = [], []
        for k in range(calibrate.N_FOLDS):
            tr = [p for p in props if folds[p["prop"]] != k]
            te_idx = [i for i, p in enumerate(props) if folds[p["prop"]] == k]
            tr_idx = [i for i, p in enumerate(props) if folds[p["prop"]] != k]
            four_k = CAL["folds"][k]["params"]
            log(f"第 {k + 1} 折：训练 {len(tr)} 支、留出 {len(te_idx)} 支；起点四参数 {dict((n, round(v, 4)) for n, v in four_k.items())}")
            pk, jk, nf, hit = fit(Data(tr, FIT_ROWS_PER_PROP), names, start_polar(four_k), maxfev, log)
            ek = full_eval.prop_errors(pk, FULL)
            for key in held:
                held[key][te_idx] = ek[key][te_idx]
            rows_te = np.isin(full_eval.pid, te_idx)
            ct_rows[rows_te] = ek["rows"]["CT"][rows_te]; cq_rows[rows_te] = ek["rows"]["CQ"][rows_te]
            train_summ.append(summarise({key: ek[key][tr_idx] for key in held}))
            fold_res.append(dict(fold=k, params={n: getattr(pk, n) for n in FOUR + ["re_m", "re_q", "REexp"]}, J_fit=jk, nfev=nf,
                                 hit_maxfev=hit, held_out=[props[i]["prop"] for i in te_idx]))
    result["folds"] = fold_res
    result["cv_held_out"] = summarise(held)
    result["cv_train_mean"] = {t: {m: float(np.mean([s[t][m] for s in train_summ])) for m in ("median", "mean", "p90", "bias_median")}
                               for t in ("CT", "CQ")}
    result["held_out_bias_structure"] = structure(props, held)
    result["held_out_ct_rise_with_rpm"] = rpm_rise(props, full_eval, ct_rows)
    (HERE / f"calib_{cfg_name}.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    with open(HERE / f"calib_{cfg_name}_props.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prop", "series", "D_in", "P_in", "fold", "CT_MAPE_insample", "CQ_MAPE_insample", "CT_MAPE_heldout", "CT_bias_heldout",
                    "CQ_MAPE_heldout", "CQ_bias_heldout", "stalled_frac_heldout", "CT_rise_meas", "CT_rise_pred_heldout"])
        rr = result["held_out_ct_rise_with_rpm"]
        for i, p in enumerate(props):
            w.writerow([p["prop"], p["series"], p["D_in"], p["P_in"], folds[p["prop"]], f"{e_all['CT_MAPE'][i]:.5f}", f"{e_all['CQ_MAPE'][i]:.5f}",
                        f"{held['CT_MAPE'][i]:.5f}", f"{held['CT_bias'][i]:.5f}", f"{held['CQ_MAPE'][i]:.5f}", f"{held['CQ_bias'][i]:.5f}",
                        f"{held['stalled'][i]:.3f}", f"{rr['per_prop_measured'][i]:.4f}", f"{rr['per_prop_predicted'][i]:.4f}"])
    s = result["cv_held_out"]; b = result["held_out_bias_structure"]["CT"]
    log(f"留出集：CT 中位 {s['CT']['median']:.4f} 平均 {s['CT']['mean']:.4f} 偏差中位 {s['CT']['bias_median']:+.4f}；"
        f"CQ 中位 {s['CQ']['median']:.4f} 平均 {s['CQ']['mean']:.4f} 偏差中位 {s['CQ']['bias_median']:+.4f}；"
        f"CT 偏差与直径相关 {b['corr_with_D']:+.3f}；分档平均偏差 " +
        "、".join(f"{k} {v['bias_mean']:+.4f}" for k, v in b["bins"].items()))
    log("完成")
    logf.close()


if __name__ == "__main__":
    main(sys.argv[1])
