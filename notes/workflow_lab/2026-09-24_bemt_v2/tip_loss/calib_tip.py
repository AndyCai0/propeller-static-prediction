"""叶尖损失各做法在 76 支 APC 桨上的 5 折标定，两种基础：第二版 v2_4p 与 all5_q。

直接调用已有程序的函数，不复制：
  - 数据、分折、目标函数、误差汇总：apc_data.load_apc、calibrate.make_folds、calibrate.Data、calibrate.summarise；
    分折运行时核对与 calib_v2_4p.json 的留出名单完全一致；
  - 第二版基础的拟合：calibrate.fit（与 calibrate.py 相同：从第一版默认值出发，Nelder–Mead，带边界）；
  - all5_q 基础的拟合：re_lift/calib_relift.fit（与 calib_relift.py 相同：各折从 calib_v2_4p.json 该折四个参数出发，q 从 0 出发，
    全样本从 full_fit 出发；翼型为 relift.clcd_relift，运行期间临时替换 bemt_v2.clcd）；
  - 偏差结构与桨内 CT 升幅：calib_relift.structure、calib_relift.rpm_rise。
与原程序不同的只有两处：
  - 求解器换成 tiploss.TBatch（运行时把 calibrate.Batch 指向它；TBatch 在 prandtl、k = 1 时与 bemt_v2.Batch 逐位相同，见 selfcheck_tip.py）；
  - 新参数 tip_k、tip_g、tip_e 的边界与初始单纯形步长加进两个程序的 PAR 字典（只在本进程内存里加，文件不改）。
最多函数计算次数：第二版基础 4 个参数 200 次（与 calibrate.py 相同），5 个参数 300 次；all5_q 基础一律 300 次（与 calib_relift.py 相同）。
  补充配置 *_m900 把上限放宽到 900 次，其余相同。
用法：python calib_tip.py <配置名>；配置见 CONFIGS。输出 calib_<配置>.json、_props.csv、_rows.csv、.log。
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(P)); sys.path.insert(0, str(P / "re_lift"))
import calibrate  # noqa: E402
import calib_relift  # noqa: E402
from apc_data import load_apc  # noqa: E402
from bemt_v2 import FULL, Polar2  # noqa: E402
from relift import patched  # noqa: E402
import tiploss  # noqa: E402
from tiploss import PolarT, TBatch  # noqa: E402

calibrate.Batch = TBatch                     # calibrate.Data 在构造时按模块名查找 Batch
TIP_PAR = {"tip_k": (0.05, 10.0, 0.5), "tip_g": (0.02, 20.0, 1.0), "tip_e": (-4.0, 4.0, 0.5)}
calibrate.PAR.update(TIP_PAR)
calib_relift.PAR.update(TIP_PAR)
FOUR = ["CLmax", "CD0", "CL0", "CDmax"]
CAL = json.loads((P / "calib_v2_4p.json").read_text())

# 配置：base（v2 或 q）、叶尖做法、固定的叶尖系数、标定参数
CONFIGS = {
    "v2_P":      dict(base="v2", tip=dict(tip_model="prandtl"), params=FOUR),                  # 自检：应与 calib_v2_4p.json 相同
    "v2_none":   dict(base="v2", tip=dict(tip_model="none"), params=FOUR),
    "v2_k":      dict(base="v2", tip=dict(tip_model="prandtl"), params=FOUR + ["tip_k"]),
    "v2_shenG":  dict(base="v2", tip=dict(tip_model="shen", tip_g=1.0), params=FOUR + ["tip_g"]),
    "v2_shen01": dict(base="v2", tip=dict(tip_model="shen", tip_g=0.1), params=FOUR),
    "v2_chord":  dict(base="v2", tip=dict(tip_model="chord", tip_e=0.0), params=FOUR + ["tip_e"]),
    "q_P":       dict(base="q", tip=dict(tip_model="prandtl"), params=FOUR + ["re_q"]),          # 自检：应与 calib_all5_q.json 相同
    "q_none":    dict(base="q", tip=dict(tip_model="none"), params=FOUR + ["re_q"]),
    "q_k":       dict(base="q", tip=dict(tip_model="prandtl"), params=FOUR + ["re_q", "tip_k"]),
    "q_shenG":   dict(base="q", tip=dict(tip_model="shen", tip_g=1.0), params=FOUR + ["re_q", "tip_g"]),
    "q_shen01":  dict(base="q", tip=dict(tip_model="shen", tip_g=0.1), params=FOUR + ["re_q"]),
    "q_chord":   dict(base="q", tip=dict(tip_model="chord", tip_e=0.0), params=FOUR + ["re_q", "tip_e"]),
    # 补充（看过 v2_k 结果后加的）：k 配置 300 次全部到达上限，放宽到 900 次看结果是否改变
    "v2_k_m900": dict(base="v2", tip=dict(tip_model="prandtl"), params=FOUR + ["tip_k"], maxfev=900),
    "q_k_m900":  dict(base="q", tip=dict(tip_model="prandtl"), params=FOUR + ["re_q", "tip_k"], maxfev=900),
}
RECORD = FOUR + ["re_m", "re_q", "REexp", "tip_model", "tip_k", "tip_g", "tip_e"]


def rec(p):
    return {n: getattr(p, n) for n in RECORD}


def main(cfg_name):
    cfg = CONFIGS[cfg_name]
    names, base = cfg["params"], cfg["base"]
    maxfev = cfg.get("maxfev") or ((200 if len(names) <= 4 else 300) if base == "v2" else 300)
    t0 = time.time()
    logf = open(HERE / f"calib_{cfg_name}.log", "w")

    def log(s):
        line = f"[{time.time() - t0:6.0f}s] {s}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    props = load_apc()
    folds = calibrate.make_folds(props)
    ref = {n: f["fold"] for f in CAL["folds"] for n in f["held_out"]}
    assert {p["prop"]: folds[p["prop"]] for p in props} == ref, "分折与 calib_v2_4p.json 的留出名单不一致"
    tiploss.set_tip_cr_ref(np.median([tiploss.tip_chord_ratio(p["geom"]["r_R"], p["geom"]["c_R"]) for p in props]))
    log(f"{cfg_name}：基础 {base}，叶尖 {cfg['tip']}，参数 {names}，最多 {maxfev} 次；分折与 calib_v2_4p.json 一致；叶尖弦长比参考值 {tiploss.TIP_CR_REF:.5f}")
    full_eval = calibrate.Data(props)
    assert isinstance(full_eval.batch, TBatch)
    result = dict(config=cfg_name, base=base, tip=cfg["tip"], params=names, options=FULL.__dict__, seed=calibrate.SEED,
                  n_folds=calibrate.N_FOLDS, fit_rows_per_prop=calibrate.FIT_ROWS_PER_PROP, maxfev=maxfev,
                  bounds={n: (calibrate.PAR if base == "v2" else calib_relift.PAR)[n][:2] for n in names},
                  tip_cr_ref=tiploss.TIP_CR_REF,
                  start=("默认参数（与 calibrate.py 相同）" if base == "v2" else "各折：该折 v2_4p 参数 + q 0；全样本：full_fit + q 0（与 calib_relift.py 相同）")
                  + "；叶尖系数起点 " + json.dumps(cfg["tip"], ensure_ascii=False))
    p0 = PolarT(**Polar2().as_dict()).with_(**cfg["tip"])

    def start_for(four):
        return p0.with_(**four) if four else p0

    ctx = patched() if base == "q" else None
    if ctx:
        ctx.__enter__()
    try:
        if base == "v2":
            e0 = full_eval.prop_errors(p0, FULL)
            result["uncalibrated"] = calibrate.summarise(e0)

        def do_fit(data, four):
            if base == "v2":
                pk, jk, nf = calibrate.fit(data, FULL, names, start=start_for(None), maxfev=maxfev, log=log)
                return pk, jk, nf, nf > maxfev          # calibrate.fit 在写日志时多算一次 f(x0)，计入 nf
            return calib_relift.fit(data, names, start_for(four), maxfev, log)

        log("全部 76 支一起标定")
        p_all, j_all, nf, hit = do_fit(calibrate.Data(props, calibrate.FIT_ROWS_PER_PROP), CAL["full_fit"]["params"])
        e_all = full_eval.prop_errors(p_all, FULL)
        result["full_fit"] = dict(params=rec(p_all), J_fit=j_all, nfev=nf, hit_maxfev=hit, in_sample=calibrate.summarise(e_all))
        held = {k: np.zeros(len(props)) for k in ("CT_MAPE", "CT_bias", "CQ_MAPE", "CQ_bias", "stalled")}
        ct_rows = np.zeros(len(full_eval.pid)); cq_rows = np.zeros(len(full_eval.pid))
        fold_res, train_summ = [], []
        for k in range(calibrate.N_FOLDS):
            tr = [p for p in props if folds[p["prop"]] != k]
            te_idx = [i for i, p in enumerate(props) if folds[p["prop"]] == k]
            tr_idx = [i for i, p in enumerate(props) if folds[p["prop"]] != k]
            log(f"第 {k + 1} 折：训练 {len(tr)} 支、留出 {len(te_idx)} 支")
            pk, jk, nf, hit = do_fit(calibrate.Data(tr, calibrate.FIT_ROWS_PER_PROP), CAL["folds"][k]["params"])
            ek = full_eval.prop_errors(pk, FULL)
            for key in held:
                held[key][te_idx] = ek[key][te_idx]
            rows_te = np.isin(full_eval.pid, te_idx)
            ct_rows[rows_te] = ek["rows"]["CT"][rows_te]; cq_rows[rows_te] = ek["rows"]["CQ"][rows_te]
            train_summ.append(calibrate.summarise({key: ek[key][tr_idx] for key in held}))
            fold_res.append(dict(fold=k, params=rec(pk), J_fit=jk, nfev=nf, hit_maxfev=hit, held_out=[props[i]["prop"] for i in te_idx]))
    finally:
        if ctx:
            ctx.__exit__(None, None, None)
    result["folds"] = fold_res
    result["cv_held_out"] = calibrate.summarise(held)
    result["cv_train_mean"] = {t: {m: float(np.mean([s[t][m] for s in train_summ])) for m in ("median", "mean", "p10", "p50", "p90", "bias_median")}
                               for t in ("CT", "CQ")}
    result["held_out_bias_structure"] = calib_relift.structure(props, held)
    result["held_out_ct_rise_with_rpm"] = calib_relift.rpm_rise(props, full_eval, ct_rows)
    (HERE / f"calib_{cfg_name}.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    with open(HERE / f"calib_{cfg_name}_props.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prop", "series", "D_in", "P_in", "fold", "CT_MAPE_insample", "CQ_MAPE_insample", "CT_MAPE_heldout", "CT_bias_heldout",
                    "CQ_MAPE_heldout", "CQ_bias_heldout", "stalled_frac_heldout"])
        for i, p in enumerate(props):
            w.writerow([p["prop"], p["series"], p["D_in"], p["P_in"], folds[p["prop"]], f"{e_all['CT_MAPE'][i]:.5f}", f"{e_all['CQ_MAPE'][i]:.5f}",
                        f"{held['CT_MAPE'][i]:.5f}", f"{held['CT_bias'][i]:.5f}", f"{held['CQ_MAPE'][i]:.5f}", f"{held['CQ_bias'][i]:.5f}",
                        f"{held['stalled'][i]:.3f}"])
    with open(HERE / f"calib_{cfg_name}_rows.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prop", "rpm", "CT_meas", "CQ_meas", "CT_pred_heldout", "CQ_pred_heldout"])
        rpm = np.concatenate([[r["rpm"] for r in p["rows"]] for p in props])
        for j in range(len(full_eval.pid)):
            w.writerow([props[full_eval.pid[j]]["prop"], repr(float(rpm[j])), f"{full_eval.meas[j, 0]:.6g}", f"{full_eval.meas[j, 1]:.6g}",
                        repr(float(ct_rows[j])), repr(float(cq_rows[j]))])
    s = result["cv_held_out"]; b = result["held_out_bias_structure"]["CT"]
    log(f"留出集：CT 中位 {s['CT']['median']:.4f} 平均 {s['CT']['mean']:.4f} 偏差中位 {s['CT']['bias_median']:+.4f}；"
        f"CQ 中位 {s['CQ']['median']:.4f} 平均 {s['CQ']['mean']:.4f}；CT 偏差与直径相关 {b['corr_with_D']:+.3f}，"
        f"薄电动内 {b['corr_with_D_within_series']['Thin Electric']:+.3f}；分档平均偏差 " +
        "、".join(f"{k} {v['bias_mean']:+.4f}" for k, v in b["bins"].items()))
    log("完成")
    logf.close()


if __name__ == "__main__":
    main(sys.argv[1])
