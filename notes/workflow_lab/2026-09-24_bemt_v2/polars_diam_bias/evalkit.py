"""评估用的公共函数：读 76 支桨、复用 calibrate.py 的分折与误差算法、算偏差结构（与直径的相关、按直径分档）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT))
import polar_bemt  # noqa: E402,F401  先装上 clcd_tab
import calibrate  # noqa: E402
from apc_data import load_apc  # noqa: E402

BINS = (("D<=10", lambda d: d <= 10), ("11-12", lambda d: (d > 10) & (d < 13)), ("D>=13", lambda d: d >= 13))
E63_SERIES = ("Thin Electric", "Slow Flyer")   # APC 说明里写明内侧用 E63 的系列；Sport 没写，按全部 Clark Y 假设


def load():
    props = load_apc()
    folds = calibrate.make_folds(props)
    ref = {n: f["fold"] for f in json.loads((PARENT / "calib_v2_4p.json").read_text())["folds"] for n in f["held_out"]}
    assert {p["prop"]: folds[p["prop"]] for p in props} == ref, "分折与 calib_v2_4p.json 的留出名单不一致"
    return props, folds


def make_data(props, scheme="all", rows_per_prop=None):
    """scheme：'all' = 每支桨都按 e63_rmax 分内外侧；'series' = 只有薄电动、慢飞系列用 E63，Sport 全部 Clark Y。"""
    d = calibrate.Data(props, rows_per_prop)
    if scheme == "series":
        ok = np.array([props[i]["series"] in E63_SERIES for i in d.pid])
        polar_bemt.tag_batch(d.batch, ok)
    return d


def structure(props, ct_bias, cq_bias, ct_mape=None, cq_mape=None):
    D = np.array([p["D_in"] for p in props]); pd_ = np.array([p["P_in"] / p["D_in"] for p in props])
    ser = np.array([p["series"] for p in props])
    out = {}
    for t, b, m in (("CT", np.asarray(ct_bias), ct_mape), ("CQ", np.asarray(cq_bias), cq_mape)):
        o = dict(corr_with_D=float(np.corrcoef(b, D)[0, 1]), corr_with_P_over_D=float(np.corrcoef(b, pd_)[0, 1]),
                 corr_with_logD=float(np.corrcoef(b, np.log(D))[0, 1]))
        o["bins"] = {name: dict(n=int(f(D).sum()), bias_mean=float(b[f(D)].mean()), bias_median=float(np.median(b[f(D)])))
                     for name, f in BINS}
        o["series"] = {s: dict(n=int((ser == s).sum()), bias_median=float(np.median(b[ser == s])),
                               bias_mean=float(b[ser == s].mean())) for s in sorted(set(ser))}
        # 系列内的直径相关（直径与系列在这批桨里高度重合：13 英寸以上 19 支里 18 支是薄电动）
        o["corr_with_D_within_series"] = {s: float(np.corrcoef(b[ser == s], D[ser == s])[0, 1]) for s in sorted(set(ser))}
        if m is not None:
            o["mape_median"] = float(np.median(m)); o["mape_p90"] = float(np.quantile(m, 0.9))
            o["bias_median"] = float(np.median(b))
        out[t] = o
    return out


def evaluate(data, props, polar, opt):
    e = data.prop_errors(polar, opt)
    s = calibrate.summarise(e)
    st = structure(props, e["CT_bias"], e["CQ_bias"], e["CT_MAPE"], e["CQ_MAPE"])
    return e, s, st


def fmt_row(label, st):
    c, q = st["CT"], st["CQ"]
    b = c["bins"]
    return (f"{label:<34} CT {100*c['mape_median']:5.1f}% 偏 {100*c['bias_median']:+5.1f}% | CQ {100*q['mape_median']:5.1f}% 偏 {100*q['bias_median']:+5.1f}%"
            f" | r(CT偏,D) {c['corr_with_D']:+.2f} | 档 {100*b['D<=10']['bias_mean']:+5.1f} {100*b['11-12']['bias_mean']:+5.1f} {100*b['D>=13']['bias_mean']:+5.1f}")
