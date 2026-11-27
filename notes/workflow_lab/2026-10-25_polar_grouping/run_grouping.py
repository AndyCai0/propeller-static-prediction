"""极曲线参数分组标定比较：同一叶素动量程序（9-24 第二版）、同一 117 支 UIUC 两叶桨（10-13 几何分层实验的 T2 全实测几何）、
同一折划分（按系列分层、种子 2026 的 5 折），只换"哪些桨一起标定 4 个翼型参数"，比留出集误差。

主比较（同一折划分，逐支留出）：
  pooled  一组参数：每折用全部训练桨标定（与 10-13 T2 相同）。
  series  按系列：每折内每个系列（名字前缀，如 apce、gwsdd）用训练折里本系列的桨单独标定；训练支数不足 MIN_TRAIN 的系列退回 pooled 参数。
  brand   按品牌：同上，系列合并到品牌（apc、gws、graupner、master_airscrew、da、kyosho…）。
  nn      按几何最近邻：对每支留出桨，在训练折里按标准化几何距离（18 站 c/R、18 站 β、ln D）取 K 支最近的桨单独标定。
分组标定一律从该折 pooled 参数出发（Nelder-Mead 起点），pooled 从默认参数出发，与 10-13 相同。

附加比较（"新系列"情形，不按折，整个系列留出）：
  pooled_loso  对每个系列，用其余全部系列标定，评该系列。
  nn_loso      对每支桨，在其它系列的桨里取 K 支最近邻标定。
每折整体参数存 pooled_folds.json 供各方法共用。用法：python3 run_grouping.py [method ...]；环境变量 QUICK=1 只走代码路径；SAME_MODEL_EXCLUDE=1 把留出桨同型号的其它样品（_specN）排除出它的训练集（输出带 _samemodel）；LOSO_WARM=1 让 nn_loso 从 pooled_loso 该系列参数出发（输出带 _warm）。输出 results_<method>.json、props_<method>.csv。
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
T = REPO / "notes/workflow_lab/2026-10-13_geom_tiers"
V2 = REPO / "notes/workflow_lab/2026-09-24_bemt_v2"
sys.path.insert(0, str(V2)); sys.path.insert(0, str(T))
from bemt_v2 import FULL, Polar2  # noqa: E402
from calibrate import Data, fit, summarise, FIT_ROWS_PER_PROP, N_FOLDS  # noqa: E402
from run_tiers import load_uiuc, make_folds, geom_for, stats, PARAMS  # noqa: E402

QUICK = os.environ.get("QUICK") == "1"
MIN_TRAIN = 4          # 系列/品牌单独标定所需的最少训练支数
K_NN = int(os.environ.get("K_NN", "12"))
SAME_MODEL_EXCLUDE = os.environ.get("SAME_MODEL_EXCLUDE") == "1"   # 复核后加：留出桨的同型号其它样品（_specN）不进它的训练集
LOSO_WARM = os.environ.get("LOSO_WARM") == "1"                     # 复核后加：nn_loso 从 pooled_loso 该系列的参数出发，而不是默认参数
import re as _re
def model_of(name):
    return _re.sub(r"_spec\d+$", "", name)
BRAND = {"apc29ff": "apc", "apce": "apc", "apcff": "apc", "apcsf": "apc", "apcsp": "apc",
         "gwsdd": "gws", "gwssf": "gws", "grcp": "graupner", "grcsp": "graupner", "grsn": "graupner",
         "ma": "master_airscrew", "mas": "master_airscrew", "mae": "master_airscrew", "magf": "master_airscrew",
         "da4002": "da", "da4022": "da", "da4052": "da", "kyosho": "kyosho", "mi": "mi", "pl": "pl", "ef": "ef", "kpf": "kpf", "vp": "vp"}


def feats(p):
    return np.concatenate([p["c_R"], p["beta"], [np.log(p["D_in"])]])


def nn_indices(test_p, pool, k):
    """标准化几何距离：三块（c/R 18 站、β 18 站、ln D）各按训练集逐维标准差标准化，块内取均方，三块等权。"""
    F = np.array([feats(q) for q in pool]); f = feats(test_p)
    sd = F.std(axis=0) + 1e-9
    z = (F - f) / sd
    d2 = z[:, :18].__pow__(2).mean(1) + z[:, 18:36].__pow__(2).mean(1) + z[:, 36] ** 2
    order = np.argsort(d2)[:k]
    return order, np.sqrt(d2[order])


def errors_with(params, props_geom):
    return Data(props_geom).prop_errors(params, FULL)


def run_method(method, props, folds, log):
    n = len(props)
    held = {k: np.zeros(n) for k in ("CT_MAPE", "CT_bias", "CQ_MAPE", "CQ_bias", "stalled")}
    source = [""] * n; par_used = [None] * n; nn_dist = [None] * n
    fits = []
    G = [dict(p, geom=geom_for(p, "meas", "meas", None)) for p in props]
    fold_ids = range(1 if QUICK else N_FOLDS)
    for k in fold_ids:
        tr = [i for i in range(n) if folds[props[i]["prop"]] != k]
        te = [i for i in range(n) if folds[props[i]["prop"]] == k]
        if QUICK:
            te = te[:3]
        log(f"{method}: 第 {k + 1} 折，训练 {len(tr)} 支、留出 {len(te)} 支")
        cache = HERE / "pooled_folds.json"
        cached = json.loads(cache.read_text()) if cache.exists() and not QUICK else {}
        if str(k) in cached:
            c = cached[str(k)]; pooled = Polar2().with_(**c["params"]); J, nf, sec = c["J"], c["nfev"], 0.0
            log(f"    第 {k + 1} 折整体参数取自缓存 {c['params']}")
        else:
            t0 = time.time()
            pooled, J, nf = fit(Data([G[i] for i in tr], FIT_ROWS_PER_PROP), FULL, PARAMS, log=log)
            sec = round(time.time() - t0, 1)
            if not QUICK:
                cached[str(k)] = dict(params={m: getattr(pooled, m) for m in PARAMS}, J=J, nfev=nf, n_train=len(tr)); cache.write_text(json.dumps(cached, indent=1))
        fits.append(dict(fold=k, group="pooled", n_train=len(tr), params={m: getattr(pooled, m) for m in PARAMS}, J=J, nfev=nf, sec=sec))
        if method == "pooled":
            e = errors_with(pooled, [G[i] for i in te])
            for key in held: held[key][te] = e[key]
            for i in te: source[i] = "pooled"; par_used[i] = fits[-1]["params"]
            continue
        if method in ("series", "brand"):
            key_of = (lambda p: p["family"]) if method == "series" else (lambda p: BRAND[p["family"]])
            for g in sorted({key_of(props[i]) for i in te}):
                te_g = [i for i in te if key_of(props[i]) == g]
                tr_g = [i for i in tr if key_of(props[i]) == g]
                if len(tr_g) >= MIN_TRAIN:
                    t0 = time.time()
                    pg, Jg, nfg = fit(Data([G[i] for i in tr_g], FIT_ROWS_PER_PROP), FULL, PARAMS, start=pooled, log=log)
                    fits.append(dict(fold=k, group=g, n_train=len(tr_g), params={m: getattr(pg, m) for m in PARAMS}, J=Jg, nfev=nfg, sec=round(time.time() - t0, 1)))
                    src = g
                else:
                    pg, src = pooled, f"pooled(fallback,{g}:{len(tr_g)})"
                for i in te_g:
                    pi, si = pg, src
                    if SAME_MODEL_EXCLUDE and src == g:
                        tr_i = [j for j in tr_g if model_of(props[j]["prop"]) != model_of(props[i]["prop"])]
                        if len(tr_i) < len(tr_g):
                            pi, Ji, nfi = fit(Data([G[j] for j in tr_i], FIT_ROWS_PER_PROP), FULL, PARAMS, start=pooled, log=None)
                            fits.append(dict(fold=k, group=f"{g}-{props[i]['prop']}", n_train=len(tr_i), params={m: getattr(pi, m) for m in PARAMS}, J=Ji, nfev=nfi))
                            si = f"{g}(excl_same_model:{len(tr_g) - len(tr_i)})"
                            log(f"    {props[i]['prop']}: 排除同型号 {len(tr_g) - len(tr_i)} 支后单独重标")
                    e = errors_with(pi, [G[i]])
                    for key in held: held[key][i] = e[key][0]
                    source[i] = si; par_used[i] = {m: getattr(pi, m) for m in PARAMS}
            continue
        if method == "nn":
            for i in te:
                pool = [j for j in tr if not (SAME_MODEL_EXCLUDE and model_of(props[j]["prop"]) == model_of(props[i]["prop"]))]
                order, dist = nn_indices(props[i], [props[j] for j in pool], K_NN)
                tr_nn = [pool[j] for j in order]
                t0 = time.time()
                pg, Jg, nfg = fit(Data([G[j] for j in tr_nn], FIT_ROWS_PER_PROP), FULL, PARAMS, start=pooled, log=None)
                fits.append(dict(fold=k, group=f"nn:{props[i]['prop']}", n_train=len(tr_nn), params={m: getattr(pg, m) for m in PARAMS}, J=Jg, nfev=nfg,
                                 sec=round(time.time() - t0, 1), neighbours=[props[j]["prop"] for j in tr_nn], dist=[round(float(x), 3) for x in dist]))
                e = errors_with(pg, [G[i]])
                for key in held: held[key][i] = e[key][0]
                same = sum(props[j]["family"] == props[i]["family"] for j in tr_nn)
                source[i] = f"nn{K_NN}(same_series={same})"; par_used[i] = fits[-1]["params"]; nn_dist[i] = round(float(dist.mean()), 3)
                log(f"    {props[i]['prop']}: {same}/{K_NN} 同系列，{fits[-1]['sec']} s，CT {e['CT_MAPE'][0]:.3f} CQ {e['CQ_MAPE'][0]:.3f}")
            continue
        raise ValueError(method)
    done = [i for i in range(n) if source[i]]
    return finish(method, props, folds, held, source, par_used, nn_dist, fits, done)


def run_loso(method, props, folds, log):
    """不按折：整个系列留出。pooled_loso 每系列一次标定；nn_loso 每支桨在其它系列里取最近邻。"""
    n = len(props)
    held = {k: np.zeros(n) for k in ("CT_MAPE", "CT_bias", "CQ_MAPE", "CQ_bias", "stalled")}
    source = [""] * n; par_used = [None] * n; nn_dist = [None] * n; fits = []
    G = [dict(p, geom=geom_for(p, "meas", "meas", None)) for p in props]
    fams = sorted({p["family"] for p in props})
    if QUICK: fams = fams[:1]
    for fam in fams:
        te = [i for i in range(n) if props[i]["family"] == fam]
        tr = [i for i in range(n) if props[i]["family"] != fam]
        if QUICK: te = te[:2]
        if method == "pooled_loso":
            t0 = time.time()
            pg, Jg, nfg = fit(Data([G[i] for i in tr], FIT_ROWS_PER_PROP), FULL, PARAMS, log=log)
            fits.append(dict(group=f"loso:{fam}", n_train=len(tr), params={m: getattr(pg, m) for m in PARAMS}, J=Jg, nfev=nfg, sec=round(time.time() - t0, 1)))
            e = errors_with(pg, [G[i] for i in te])
            for key in held: held[key][te] = e[key]
            for i in te: source[i] = f"loso:{fam}"; par_used[i] = fits[-1]["params"]
            log(f"{method}: 留出系列 {fam}（{len(te)} 支）CT 中位 {np.median(e['CT_MAPE']):.3f} CQ {np.median(e['CQ_MAPE']):.3f}，{fits[-1]['sec']} s")
        elif method == "nn_loso":
            for i in te:
                order, dist = nn_indices(props[i], [props[j] for j in tr], K_NN)
                tr_nn = [tr[j] for j in order]
                t0 = time.time()
                start = Polar2()
                if LOSO_WARM:
                    pl = json.loads((HERE / "results_pooled_loso.json").read_text())
                    start = Polar2().with_(**next(f["params"] for f in pl["fits"] if f["group"] == f"loso:{fam}"))
                pg, Jg, nfg = fit(Data([G[j] for j in tr_nn], FIT_ROWS_PER_PROP), FULL, PARAMS, start=start, log=None)
                fits.append(dict(group=f"nn_loso:{props[i]['prop']}", n_train=len(tr_nn), params={m: getattr(pg, m) for m in PARAMS}, J=Jg, nfev=nfg,
                                 sec=round(time.time() - t0, 1), neighbours=[props[j]["prop"] for j in tr_nn], dist=[round(float(x), 3) for x in dist]))
                e = errors_with(pg, [G[i]])
                for key in held: held[key][i] = e[key][0]
                source[i] = f"nn{K_NN}_other_series"; par_used[i] = fits[-1]["params"]; nn_dist[i] = round(float(dist.mean()), 3)
                log(f"    {props[i]['prop']}: {fits[-1]['sec']} s，CT {e['CT_MAPE'][0]:.3f} CQ {e['CQ_MAPE'][0]:.3f}")
        else:
            raise ValueError(method)
    done = [i for i in range(n) if source[i]]
    return finish(method, props, folds, held, source, par_used, nn_dist, fits, done)


def finish(method, props, folds, held, source, par_used, nn_dist, fits, done):
    h = {k: v[done] for k, v in held.items()}
    P = [props[i] for i in done]
    fam = np.array([p["family"] for p in P]); D = np.array([p["D_in"] for p in P])
    by_series = {}
    for f in sorted(set(fam)):
        m = fam == f
        if m.sum() >= 3:
            by_series[f] = dict(n=int(m.sum()), CT_median=float(np.median(h["CT_MAPE"][m])), CQ_median=float(np.median(h["CQ_MAPE"][m])),
                                CT_bias_median=float(np.median(h["CT_bias"][m])))
    res = dict(method=method, K_NN=K_NN if method.startswith("nn") else None, MIN_TRAIN=MIN_TRAIN, n_props=len(done), params=PARAMS,
               held_out=summarise(h), held_out_stats={k: stats(h[f"{k}_MAPE"]) for k in ("CT", "CQ")},
               bias_stats={k: stats(h[f"{k}_bias"]) for k in ("CT", "CQ")},
               bias_corr_D={k: float(np.corrcoef(h[f"{k}_bias"], D)[0, 1]) for k in ("CT", "CQ")},
               by_series=by_series, n_fallback=int(sum("fallback" in source[i] for i in done)), fits=fits)
    tag = f"{method}_k{K_NN}" if method.startswith("nn") and K_NN != 12 else method   # K 不是 12 时另存，不覆盖主结果
    if SAME_MODEL_EXCLUDE: tag += "_samemodel"
    if LOSO_WARM and method == "nn_loso": tag += "_warm"
    (HERE / f"results_{tag}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    with open(HERE / f"props_{tag}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prop", "family", "D_in", "P_in", "fold", "source", "nn_mean_dist", "CT_MAPE", "CT_bias", "CQ_MAPE", "CQ_bias", "stalled"] + PARAMS)
        for i in done:
            p = props[i]
            w.writerow([p["prop"], p["family"], p["D_in"], p["P_in"], folds[p["prop"]], source[i], nn_dist[i],
                        f"{held['CT_MAPE'][i]:.5f}", f"{held['CT_bias'][i]:.5f}", f"{held['CQ_MAPE'][i]:.5f}", f"{held['CQ_bias'][i]:.5f}",
                        f"{held['stalled'][i]:.3f}"] + [f"{par_used[i][m]:.4f}" for m in PARAMS])
    return res


def main(argv):
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)  # noqa: E731
    props = load_uiuc(); folds = make_folds(props)
    ref = json.loads((T / "props_list.json").read_text())
    assert [p["prop"] for p in props] == [r["prop"] for r in ref] and all(folds[r["prop"]] == r["fold"] for r in ref), "折划分与 10-13 不一致"
    log(f"桨 {len(props)} 支，折划分与 10-13 逐支相同；K_NN={K_NN} MIN_TRAIN={MIN_TRAIN} QUICK={QUICK}")
    todo = argv or ["pooled", "series", "brand", "nn", "pooled_loso", "nn_loso"]
    for m in todo:
        r = run_loso(m, props, folds, log) if m.endswith("_loso") else run_method(m, props, folds, log)
        log(f"{m} 完成（{r['n_props']} 支）：留出 CT 中位 {r['held_out']['CT']['median']:.4f}，CQ 中位 {r['held_out']['CQ']['median']:.4f}，退回 {r['n_fallback']} 支")
    log("全部完成")


if __name__ == "__main__":
    main(sys.argv[1:])
