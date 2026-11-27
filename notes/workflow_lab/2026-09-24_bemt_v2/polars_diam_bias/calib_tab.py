"""第 4(b) 步：极曲线模型只标定 3 个参数（升力整体缩放 cl_scale、阻力整体缩放 cd_scale、失速后阻力上限 CDmax），
与第二版相同的按桨分组 5 折（calibrate.make_folds，种子 2026，已核对与 calib_v2_4p.json 的留出名单一致）、
相同的目标函数与优化器（calibrate.fit：Nelder–Mead，每支桨至多 6 个转速点拟合，评估用全部 1,167 行）。
参数边界：cl_scale 0.6 到 1.5，cd_scale 0.3 到 3.0，CDmax 0.5 到 2.5（与第二版标定相同的上限）。
用法：python calib_tab.py <配置名> [maxfev]。输出 calib_tab_<配置名>.json、calib_tab_<配置名>_props.csv。
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evalkit as ek  # noqa: E402
import polar_bemt as pb  # noqa: E402
import calibrate  # noqa: E402
from bemt_v2 import FULL  # noqa: E402

calibrate.PAR.update({"cl_scale": (0.6, 1.5, 0.1), "cd_scale": (0.3, 3.0, 0.3), "dalpha_deg": (-4.0, 4.0, 1.0)})
NAMES_DEFAULT = ["cl_scale", "cd_scale", "CDmax"]
CONFIGS = {
    "split50": ("all", pb.TabPolar(e63_rmax=0.5)),      # 主结果：内侧 E63、外侧 Clark Y，边界 0.5
    "clarky": ("all", pb.TabPolar(e63_rmax=0.0)),       # 对照：全部 Clark Y
    "series50": ("series", pb.TabPolar(e63_rmax=0.5)),  # 薄电动、慢飞按 split50，Sport 全部 Clark Y
    "split50_ncrit5": ("all", pb.TabPolar(e63_rmax=0.5), 5.0),   # 敏感性：n_crit = 5 的表
    # 探索性（看过 split50 留出结果后加的）：split50 标定后 CT 偏差转为随螺距比变化（r = +0.48），
    # 改标定升力缩放、阻力缩放、极曲线迎角平移，CDmax 固定为 split50 标定值所在的上限 2.5
    "split50_da": ("all", pb.TabPolar(e63_rmax=0.5, CDmax=2.5), 9.0, ["cl_scale", "cd_scale", "dalpha_deg"]),
}


def main(cfg, maxfev=200):
    scheme, start = CONFIGS[cfg][:2]
    pb.N_CRIT[0] = CONFIGS[cfg][2] if len(CONFIGS[cfg]) > 2 else 9.0
    NAMES = CONFIGS[cfg][3] if len(CONFIGS[cfg]) > 3 else NAMES_DEFAULT
    opt = FULL
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)  # noqa: E731
    props, folds = ek.load()
    full_eval = ek.make_data(props, scheme)
    res = dict(config=cfg, scheme=scheme, n_crit=pb.N_CRIT[0], params=NAMES, bounds={n: calibrate.PAR[n][:2] for n in NAMES},
               start=start.as_dict(), options=opt.__dict__, maxfev=maxfev, fit_rows_per_prop=calibrate.FIT_ROWS_PER_PROP,
               solve_kw_fit=calibrate.SOLVE_KW_FIT)
    e0, s0, st0 = ek.evaluate(full_eval, props, start, opt)
    res["uncalibrated"] = dict(summary=s0, structure=st0)
    log(f"{cfg}: 全部 76 支一起标定")
    p_all, j_all, nf = calibrate.fit(ek.make_data(props, scheme, calibrate.FIT_ROWS_PER_PROP), opt, NAMES, start, maxfev, log)
    e_all, s_all, st_all = ek.evaluate(full_eval, props, p_all, opt)
    res["full_fit"] = dict(params={n: getattr(p_all, n) for n in NAMES}, J_fit=j_all, nfev=nf, in_sample=s_all, structure=st_all)
    held = {k: np.zeros(len(props)) for k in ("CT_MAPE", "CT_bias", "CQ_MAPE", "CQ_bias", "stalled")}
    fold_params = []
    for k in range(calibrate.N_FOLDS):
        tr = [p for p in props if folds[p["prop"]] != k]
        te = [i for i, p in enumerate(props) if folds[p["prop"]] == k]
        log(f"{cfg}: 第 {k + 1} 折，训练 {len(tr)} 支、留出 {len(te)} 支")
        pk, jk, nf = calibrate.fit(ek.make_data(tr, scheme, calibrate.FIT_ROWS_PER_PROP), opt, NAMES, start, maxfev, log)
        fold_params.append(dict(fold=k, params={n: getattr(pk, n) for n in NAMES}, J_fit=jk, nfev=nf,
                                held_out=[props[i]["prop"] for i in te]))
        ek_ = full_eval.prop_errors(pk, opt)
        for key in held:
            held[key][te] = ek_[key][te]
    res["folds"] = fold_params
    res["cv_held_out"] = calibrate.summarise(held)
    res["held_out_structure"] = ek.structure(props, held["CT_bias"], held["CQ_bias"], held["CT_MAPE"], held["CQ_MAPE"])
    (HERE / f"calib_tab_{cfg}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    with open(HERE / f"calib_tab_{cfg}_props.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prop", "series", "D_in", "P_in", "fold", "CT_bias_uncal", "CQ_bias_uncal", "CT_MAPE_uncal", "CQ_MAPE_uncal",
                    "CT_bias_heldout", "CQ_bias_heldout", "CT_MAPE_heldout", "CQ_MAPE_heldout", "stalled_frac_heldout"])
        for i, p in enumerate(props):
            w.writerow([p["prop"], p["series"], p["D_in"], p["P_in"], folds[p["prop"]]]
                       + [f"{e0[k][i]:.5f}" for k in ("CT_bias", "CQ_bias", "CT_MAPE", "CQ_MAPE")]
                       + [f"{held[k][i]:.5f}" for k in ("CT_bias", "CQ_bias", "CT_MAPE", "CQ_MAPE")] + [f"{held['stalled'][i]:.3f}"])
    log("完成")
    print(ek.fmt_row(f"{cfg} 留出集", res["held_out_structure"]))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 200)
