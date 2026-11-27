"""补标定 S0、S1、S3、S4（9-24 没有的配置）。设置与 2026-09-24_bemt_v2/calibrate.py 相同：
  四参数 CLmax、CD0、CL0、CDmax（边界与初始单纯形步长取 calibrate.PAR）；标定时每桨至多 6 个转速点（calibrate.FIT_ROWS_PER_PROP），
  求解设置 calibrate.SOLVE_KW_FIT；按系列分层 5 折、种子 2026（calibrate.make_folds）；Nelder–Mead 带边界（calibrate.fit）；
  起点为该配置的默认翼型参数（S0、S1 是 REexp = 0 的默认值，S3、S4 是第一版默认值）。
不同：maxfev = 300（简报要求；calibrate.py 默认 200，9-24 的 v1_4p、v2_4p 用的是 200）。每次标定记下函数计算次数，
  若都不超过 200，则与用 200 的结果完全相同（Nelder–Mead 是确定性的，在达到容差时停止）。
不调用 calibrate.main()（它会写进 9-24 目录）。输出本目录 calib_<配置>.json 与 calib_<配置>.log。
用法：python calib_steps.py S3 S4 S0 S1
"""
from __future__ import annotations

import json
import sys
import time

from common import HERE, STEP, CAL_PARAMS, Data, load_apc, make_folds
from calibrate import fit, FIT_ROWS_PER_PROP, N_FOLDS, SEED, PAR

MAXFEV = 300


def run(cfg):
    name, desc, base, opt, relift = STEP[cfg]
    assert not relift
    t0 = time.time()
    logf = open(HERE / f"calib_{cfg}.log", "w")

    def log(s):
        line = f"[{time.time() - t0:6.0f}s] {s}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    props = load_apc()
    folds = make_folds(props)
    log(f"{cfg}（{desc}）：Options {opt.__dict__}；基准 REexp {base.REexp}；参数 {CAL_PARAMS}；maxfev {MAXFEV}")
    res = dict(config=cfg, description=desc, options=opt.__dict__, base_polar=base.as_dict(), params=CAL_PARAMS,
               bounds={n: PAR[n][:2] for n in CAL_PARAMS}, seed=SEED, n_folds=N_FOLDS, fit_rows_per_prop=FIT_ROWS_PER_PROP,
               maxfev=MAXFEV, prop_fold={p["prop"]: folds[p["prop"]] for p in props})
    p_all, j_all, nf = fit(Data(props, FIT_ROWS_PER_PROP), opt, CAL_PARAMS, start=base, maxfev=MAXFEV, log=log)
    res["full_fit"] = dict(params={n: getattr(p_all, n) for n in CAL_PARAMS}, J_fit=j_all, nfev=nf, hit_maxfev=nf >= MAXFEV)
    res["folds"] = []
    for k in range(N_FOLDS):
        tr = [p for p in props if folds[p["prop"]] != k]
        held = [p["prop"] for p in props if folds[p["prop"]] == k]
        log(f"{cfg}：第 {k + 1} 折，训练 {len(tr)} 支、留出 {len(held)} 支")
        pk, jk, nf = fit(Data(tr, FIT_ROWS_PER_PROP), opt, CAL_PARAMS, start=base, maxfev=MAXFEV, log=log)
        res["folds"].append(dict(fold=k, params={n: getattr(pk, n) for n in CAL_PARAMS}, J_fit=jk, nfev=nf,
                                 hit_maxfev=nf >= MAXFEV, held_out=held))
    res["wall_seconds"] = time.time() - t0
    (HERE / f"calib_{cfg}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    log(f"{cfg} 完成，用时 {res['wall_seconds']:.0f} 秒；函数计算次数 全样本 {res['full_fit']['nfev']}，各折 {[f['nfev'] for f in res['folds']]}")
    logf.close()


if __name__ == "__main__":
    for c in sys.argv[1:]:
        run(c)
