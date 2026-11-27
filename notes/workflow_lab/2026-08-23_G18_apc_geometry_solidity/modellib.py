#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r2–r3 共用：对数线性单一模型（OLS）+ 按尺寸格分组的五折折外预测 + 配对统计。PREREG §2 r2/r3。
本文件不使用任何 LLM。"""
import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path

import numpy as np

import g18lib as L

HERE = Path(__file__).resolve().parent
med = statistics.median


def load_population():
    """→ rows_all, props_all(dict prop→meta), pe0_feat(prop→dict), meas_feat(prop→dict)"""
    rows, props, meta = L.load_rows()
    r0 = json.loads((HERE / "out_r0_mapping.json").read_text())
    matched = {m["prop"]: m for m in r0["matched"]}
    feats = {}
    with open(HERE / "pe0_features.csv") as fh:
        for r in csv.DictReader(fh):
            feats[r["prop"]] = r
    props_all = {p["prop"]: p for p in props if p["prop"] in matched}
    rows_all = [r for r in rows if r["prop"] in props_all]
    pe0_feat = {}
    meas_feat = {}
    for p, r in feats.items():
        pe0_feat[p] = {k[4:]: float(r[k]) for k in r if k.startswith("pe0_") and r[k] not in ("", "None") and k not in ("pe0_file",)}
        if r["has_uiuc_geom"] == "True":
            meas_feat[p] = {k[5:]: float(r[k]) for k in r if k.startswith("meas_") and r[k] not in ("", "None")}
    return rows_all, props_all, pe0_feat, meas_feat


def base_features(r):
    D, P, n = r["diameter_in"], r["pitch_in"], r["n_rps"]
    return [1.0, math.log(D), math.log(P), P / D, math.log10(n * D * D)]


def make_folds(props_subset):
    """props_subset: list of prop meta dicts（已排序）→ {prop: fold}, loads, cells"""
    cells = [L.size_cell(p["diameter_in"], p["pitch_in"]) for p in props_subset]
    f, load = L.grouped_folds(cells, k=5, seed=31337)
    return {p["prop"]: fi for p, fi in zip(props_subset, f)}, load, cells


def g15_fold_agreement(fold_map):
    g15 = {}
    with open(L.G15_FOLDS) as fh:
        for r in csv.DictReader(fh):
            g15[r["prop"]] = int(r["fold"])
    common = [p for p in fold_map if p in g15]
    same = sum(1 for p in common if fold_map[p] == g15[p])
    return {"n_common_with_g15_folds": len(common), "n_same_fold_index": same}


def run_arm(rows, props_subset, fold_map, zfn, targets=("ct", "cq")):
    """zfn(prop) → list of extra feature values（可为空 list）。
    返回 {target: {prop: median |%err| over out-of-fold rows}}, row-level predictions, coef on full data."""
    out = {t: {} for t in targets}
    preds = []
    coefs = {}
    props_set = set(p["prop"] for p in props_subset)
    rows = [r for r in rows if r["prop"] in props_set]
    X = np.array([base_features(r) + zfn(r["prop"]) for r in rows], float)
    folds = np.array([fold_map[r["prop"]] for r in rows])
    for t in targets:
        y = np.log(np.array([r[t] for r in rows], float))
        yhat = np.full(len(rows), np.nan)
        for k in sorted(set(folds.tolist())):
            tr = folds != k
            te = folds == k
            pred, _ = L.ols_fit_predict(X[tr], y[tr], X[te])
            yhat[te] = pred
        assert not np.isnan(yhat).any()
        err = (np.exp(yhat) - np.exp(y)) / np.exp(y) * 100.0
        per = {}
        for i, r in enumerate(rows):
            per.setdefault(r["prop"], []).append(abs(err[i]))
        out[t] = {p: float(np.median(v)) for p, v in per.items()}
        for i, r in enumerate(rows):
            preds.append({"prop": r["prop"], "family": r["family"], "rpm": r["rpm"], "target": t,
                          "actual": r[t], "pred": float(np.exp(yhat[i])), "pct_err": float(err[i]), "fold": int(folds[i])})
        _, beta = L.ols_fit_predict(X, y, X[:1])
        coefs[t] = beta.tolist()
    return out, preds, coefs


def summarise(per_prop_arm, per_prop_base=None):
    """per_prop_arm: {prop: medabs%err}；与基线臂同一批桨配对。"""
    props = sorted(per_prop_arm)
    v = np.array([per_prop_arm[p] for p in props])
    s = {"n_props": len(props), "median_over_props": float(np.median(v)),
         "p25": float(np.percentile(v, 25)), "p75": float(np.percentile(v, 75)),
         "p90": float(np.percentile(v, 90)), "max": float(v.max()), "mean": float(v.mean())}
    if per_prop_base is not None:
        d = np.array([per_prop_arm[p] - per_prop_base[p] for p in props])
        lo, hi = L.boot_ci_median(d)
        s.update({"paired_diff_median_pp": float(np.median(d)), "paired_diff_mean_pp": float(d.mean()),
                  "boot95_lo": lo, "boot95_hi": hi, "wilcoxon_p": L.wilcoxon_p(d),
                  "wins": int((d < 0).sum()), "losses": int((d > 0).sum()), "ties": int((d == 0).sum()),
                  "mde_pp": L.mde_pp(d)})
    return s


def by_family(per_prop_arm, fam_of):
    out = {}
    for fam in sorted(set(fam_of.values())):
        v = [per_prop_arm[p] for p in per_prop_arm if fam_of[p] == fam]
        if v:
            out[fam] = {"n": len(v), "median": float(np.median(v))}
    return out
