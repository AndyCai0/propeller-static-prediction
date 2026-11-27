"""按 PE0 厚度缩放翼型后的标定：与上一轮 ../polars_diam_bias/calib_tab.py 相同的做法，便于直接比较。
  - 相同的按桨分组 5 折（calibrate.make_folds，种子 2026；evalkit.load 核对与 calib_v2_4p.json 的留出名单逐支一致）；
  - 相同的目标函数与优化器（calibrate.fit：Nelder–Mead，每支桨至多 6 个转速点拟合，评估用全部 1,167 行）；
  - 相同的三个参数与边界：cl_scale 0.6 到 1.5，cd_scale 0.3 到 3.0，CDmax 0.5 到 2.5；起点 1、1、2.0；最多 150 次函数计算。
另把各折留出桨的逐行预测写进 calib_t_<配置>_rows.csv，供桨内随转速的分析（rpm_trend_t.py）使用。

配置：
  prev_split50  自检：上一轮主配置（E63 内侧 / Clark Y 外侧，边界 0.5，各用原厚度，n_crit 9），用本目录的三维查表代码重算，
                应与 ../polars_diam_bias/calib_tab_split50.json 相同；
  T1_n9、T1_n5  E63 中弧线（r/R ≤ 0.5）+ Clark Y 中弧线（外侧），分配与上一轮相同，厚度按 PE0；
  T2_n9、T2_n5  全部 Clark Y 中弧线，厚度按 PE0；
  T3_n9、T3_n5  按 PE0 文件尾的翼型标签（Sport 为 Clark Y；薄电动、慢飞由 E63 过渡到 APC12 = NACA 4412，或全部 E63），厚度按 PE0。
用法：python calib_t.py <配置名> [maxfev]
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
PREV = PARENT / "polars_diam_bias"
sys.path.insert(0, str(PARENT)); sys.path.insert(0, str(PREV)); sys.path.insert(0, str(HERE))
import evalkit as ek  # noqa: E402  上一轮（导入时装上 clcd_tab）
import polar_bemt_t as pt  # noqa: E402  本目录（再装上 clcd_t）
import calibrate  # noqa: E402
import sections as S  # noqa: E402
from bemt_v2 import FULL  # noqa: E402
from apc_data import PE0_ROOT, G18  # noqa: E402
sys.path.insert(0, str(G18))
from g18lib import parse_pe0  # noqa: E402

calibrate.PAR.update({"cl_scale": (0.6, 1.5, 0.1), "cd_scale": (0.3, 3.0, 0.3)})
NAMES = ["cl_scale", "cd_scale", "CDmax"]
CONFIGS = {   # 名称: (翼型分配, 厚度来源, n_crit)
    "prev_split50": ("split50", "native", 9.0),
    "T1_n9": ("split50", "pe0", 9.0), "T1_n5": ("split50", "pe0", 5.0),
    "T2_n9": ("clarky", "pe0", 9.0), "T2_n5": ("clarky", "pe0", 5.0),
    "T3_n9": ("pe0", "pe0", 9.0), "T3_n5": ("pe0", "pe0", 5.0),
}


def load():
    """76 支桨 + 每支桨的 PE0 厚度比（r/R, t）、翼型标签、半径（英寸）。"""
    props, folds = ek.load()
    thick = {}
    for p in props:
        rec = parse_pe0(PE0_ROOT / p["pe0_file"])
        tab = sorted(rec["table"], key=lambda d: d["station_in"])
        R_in = max(d["station_in"] for d in tab)
        thick[p["prop"]] = (np.array([d["station_in"] / R_in for d in tab]), np.array([d["thickness_ratio"] for d in tab]))
        p["labels"] = S.pe0_airfoils(PE0_ROOT / p["pe0_file"])
        p["R_in"] = R_in
    return props, folds, thick


def make_data(props, cfg, thick, rows_per_prop=None):
    scheme, tsrc, nc = CONFIGS[cfg]
    d = calibrate.Data(props, rows_per_prop)
    pt.sections_for_batch(d.batch, props, d.pid, scheme, tsrc, nc, thick)
    return d


def main(cfg, maxfev=150):
    scheme, tsrc, nc = CONFIGS[cfg]
    pt.N_CRIT[0] = nc
    opt = FULL
    start = pt.TPolar()
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)  # noqa: E731
    props, folds, thick = load()
    full_eval = make_data(props, cfg, thick)
    res = dict(config=cfg, scheme=scheme, thickness=tsrc, n_crit=nc, params=NAMES, bounds={n: calibrate.PAR[n][:2] for n in NAMES},
               start=start.as_dict(), options=opt.__dict__, maxfev=maxfev, fit_rows_per_prop=calibrate.FIT_ROWS_PER_PROP,
               solve_kw_fit=calibrate.SOLVE_KW_FIT)
    e0, s0, st0 = ek.evaluate(full_eval, props, start, opt)
    res["uncalibrated"] = dict(summary=s0, structure=st0)
    log(f"{cfg}: 不标定 CT {100 * s0['CT']['median']:.1f}% CQ {100 * s0['CQ']['median']:.1f}% r(D) {st0['CT']['corr_with_D']:+.2f}")
    log(f"{cfg}: 全部 76 支一起标定")
    p_all, j_all, nf = calibrate.fit(make_data(props, cfg, thick, calibrate.FIT_ROWS_PER_PROP), opt, NAMES, start, maxfev, log)
    e_all, s_all, st_all = ek.evaluate(full_eval, props, p_all, opt)
    res["full_fit"] = dict(params={n: getattr(p_all, n) for n in NAMES}, J_fit=j_all, nfev=nf, in_sample=s_all, structure=st_all)
    held = {k: np.zeros(len(props)) for k in ("CT_MAPE", "CT_bias", "CQ_MAPE", "CQ_bias", "stalled")}
    rows_ct = np.zeros(len(full_eval.pid)); rows_cq = np.zeros(len(full_eval.pid)); rows_fold = np.zeros(len(full_eval.pid), int)
    fold_params = []
    for k in range(calibrate.N_FOLDS):
        tr = [p for p in props if folds[p["prop"]] != k]
        te = [i for i, p in enumerate(props) if folds[p["prop"]] == k]
        log(f"{cfg}: 第 {k + 1} 折，训练 {len(tr)} 支、留出 {len(te)} 支")
        pk, jk, nf = calibrate.fit(make_data(tr, cfg, thick, calibrate.FIT_ROWS_PER_PROP), opt, NAMES, start, maxfev, log)
        fold_params.append(dict(fold=k, params={n: getattr(pk, n) for n in NAMES}, J_fit=jk, nfev=nf,
                                held_out=[props[i]["prop"] for i in te]))
        ek_ = full_eval.prop_errors(pk, opt)
        for key in held:
            held[key][te] = ek_[key][te]
        m = np.isin(full_eval.pid, te)
        rows_ct[m] = ek_["rows"]["CT"][m]; rows_cq[m] = ek_["rows"]["CQ"][m]; rows_fold[m] = k
    res["folds"] = fold_params
    res["cv_held_out"] = calibrate.summarise(held)
    res["held_out_structure"] = ek.structure(props, held["CT_bias"], held["CQ_bias"], held["CT_MAPE"], held["CQ_MAPE"])
    (HERE / f"calib_t_{cfg}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    with open(HERE / f"calib_t_{cfg}_props.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prop", "series", "D_in", "P_in", "fold", "CT_bias_uncal", "CQ_bias_uncal", "CT_MAPE_uncal", "CQ_MAPE_uncal",
                    "CT_bias_heldout", "CQ_bias_heldout", "CT_MAPE_heldout", "CQ_MAPE_heldout", "stalled_frac_heldout"])
        for i, p in enumerate(props):
            w.writerow([p["prop"], p["series"], p["D_in"], p["P_in"], folds[p["prop"]]]
                       + [f"{e0[k][i]:.5f}" for k in ("CT_bias", "CQ_bias", "CT_MAPE", "CQ_MAPE")]
                       + [f"{held[k][i]:.5f}" for k in ("CT_bias", "CQ_bias", "CT_MAPE", "CQ_MAPE")] + [f"{held['stalled'][i]:.3f}"])
    rpm = np.concatenate([[r["rpm"] for r in p["rows"]] for p in props])
    with open(HERE / f"calib_t_{cfg}_rows.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prop", "D_in", "fold", "rpm", "CT_meas", "CQ_meas", "CT_pred_heldout", "CQ_pred_heldout"])
        for r in range(len(full_eval.pid)):
            i = full_eval.pid[r]
            w.writerow([props[i]["prop"], props[i]["D_in"], rows_fold[r], rpm[r], f"{full_eval.meas[r, 0]:.6g}", f"{full_eval.meas[r, 1]:.6g}",
                        f"{rows_ct[r]:.8g}", f"{rows_cq[r]:.8g}"])
    log("完成")
    print(ek.fmt_row(f"{cfg} 留出集", res["held_out_structure"]))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 150)
