"""标定层面的自检：本目录用 TBatch 重新标定的现行 Prandtl 配置，与已有结果逐项比较。
  v2_P ↔ ../calib_v2_4p.json 与 ../calib_v2_4p_props.csv（calibrate.py 的输出）
  q_P  ↔ ../re_lift/calib_all5_q.json 与 ../re_lift/calib_all5_q_props.csv（calib_relift.py 的输出）
比较：不标定结果（只 v2）、76 支一起标定的参数、目标函数、函数计算次数、样本内汇总；5 折各折的参数、目标函数、次数、留出名单；
留出集汇总、训练集平均、偏差结构；逐桨表里的共有列（按字符串比较）；
另由 calib_<配置>_rows.csv 算桨内 d lnCT / d ln rpm 与桨内离散的中位，与 ../polars_diam_bias/rpm_trend.json（v2_4p）、
../re_lift/within_prop.json（all5_q）比较（这两个文件的数是由各折参数重算的，同样的定义）。
输出 selfcheck_calib.json。"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P = HERE.parent
out, n_diff = {}, 0


def cmp(tag, a, b, path=""):
    """递归比较；数值要求完全相等。返回差异列表。"""
    diffs = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in set(a) & set(b):
            diffs += cmp(tag, a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append(f"{path} 长度 {len(a)} ≠ {len(b)}")
        for i, (u, v) in enumerate(zip(a, b)):
            diffs += cmp(tag, u, v, f"{path}[{i}]")
    elif a != b:
        diffs.append(f"{path}: {a!r} ≠ {b!r}")
    return diffs


def csv_cols(f1, f2, cols):
    r1 = {r["prop"]: r for r in csv.DictReader(open(f1))}; r2 = {r["prop"]: r for r in csv.DictReader(open(f2))}
    assert set(r1) == set(r2)
    return [f"{p}.{c}: {r1[p][c]} ≠ {r2[p][c]}" for p in r1 for c in cols if r1[p][c] != r2[p][c]]


def within(rows_csv):
    rows = list(csv.DictReader(open(rows_csv)))
    sp, sc = [], []
    for p in dict.fromkeys(r["prop"] for r in rows):
        rr = [r for r in rows if r["prop"] == p]
        x = np.log([float(r["rpm"]) for r in rr]); ct = np.array([float(r["CT_pred_heldout"]) for r in rr])
        e = ct / np.array([float(r["CT_meas"]) for r in rr]) - 1
        sp.append(np.polyfit(x, np.log(ct), 1)[0]); sc.append(np.mean(np.abs(e - e.mean())))
    return float(np.median(sp)), float(np.median(sc))


FOUR = ["CLmax", "CD0", "CL0", "CDmax"]
# ---- v2_P
new = json.loads((HERE / "calib_v2_P.json").read_text()); old = json.loads((P / "calib_v2_4p.json").read_text())
d = []
d += cmp("v2", new["uncalibrated"], old["uncalibrated"], "uncalibrated")
d += cmp("v2", {k: new["full_fit"]["params"][k] for k in FOUR}, old["full_fit"]["params"], "full_fit.params")
d += cmp("v2", [new["full_fit"][k] for k in ("J_fit", "nfev")], [old["full_fit"][k] for k in ("J_fit", "nfev")], "full_fit.J/nfev")
d += cmp("v2", new["full_fit"]["in_sample"], old["full_fit"]["in_sample"], "full_fit.in_sample")
for fn, fo in zip(new["folds"], old["folds"]):
    d += cmp("v2", {k: fn["params"][k] for k in FOUR}, fo["params"], f"fold{fo['fold']}.params")
    d += cmp("v2", [fn["J_fit"], fn["nfev"], fn["held_out"]], [fo["J_fit"], fo["nfev"], fo["held_out"]], f"fold{fo['fold']}.J/nfev/held_out")
d += cmp("v2", new["cv_held_out"], old["cv_held_out"], "cv_held_out")
d += cmp("v2", new["cv_train_mean"], old["cv_train_mean"], "cv_train_mean")
for t in ("CT", "CQ"):
    hn, ho = new["held_out_bias_structure"][t], old["held_out_bias_structure"][t]
    d += cmp("v2", [hn["corr_with_D"], hn["corr_with_P_over_D"]], [ho["corr_with_D"], ho["corr_with_P_over_D"]], f"structure.{t}.corr")
    d += cmp("v2", {s: dict(n=v["n"], bias_median=v["bias_median"], MAPE_median=v["MAPE_median"]) for s, v in hn["series"].items()},
             ho["by_series"], f"structure.{t}.series")
d += csv_cols(HERE / "calib_v2_P_props.csv", P / "calib_v2_4p_props.csv",
              ["series", "D_in", "P_in", "fold", "CT_MAPE_insample", "CQ_MAPE_insample", "CT_MAPE_heldout", "CT_bias_heldout",
               "CQ_MAPE_heldout", "CQ_bias_heldout", "stalled_frac_heldout"])
rt = json.loads((P / "polars_diam_bias" / "rpm_trend.json").read_text())["v2_4p"]
s_, c_ = within(HERE / "calib_v2_P_rows.csv")
out["v2_P"] = dict(n_diff=len(d), diffs=d[:50], within_slope_median=s_, within_slope_median_rpm_trend_json=rt["dlnCT_dlnrpm_predicted_median"],
                   within_scatter_median=c_, within_scatter_median_rpm_trend_json=rt["CT_within_prop_scatter_median"])
print(f"v2_P 与 calib_v2_4p.json、_props.csv：差异 {len(d)} 处；桨内斜率中位 {s_:.15f} 对 rpm_trend.json {rt['dlnCT_dlnrpm_predicted_median']:.15f}；"
      f"离散 {c_:.15f} 对 {rt['CT_within_prop_scatter_median']:.15f}")
for x in d[:20]:
    print("   ", x)
n_diff += len(d)

# ---- q_P
f = HERE / "calib_q_P.json"
if f.exists():
    new = json.loads(f.read_text()); old = json.loads((P / "re_lift" / "calib_all5_q.json").read_text())
    K = FOUR + ["re_m", "re_q", "REexp"]
    d = []
    d += cmp("q", {k: new["full_fit"]["params"][k] for k in K}, old["full_fit"]["params"], "full_fit.params")
    d += cmp("q", [new["full_fit"][k] for k in ("J_fit", "nfev", "hit_maxfev")], [old["full_fit"][k] for k in ("J_fit", "nfev", "hit_maxfev")], "full_fit.J/nfev")
    d += cmp("q", new["full_fit"]["in_sample"], old["full_fit"]["in_sample"], "full_fit.in_sample")
    for fn, fo in zip(new["folds"], old["folds"]):
        d += cmp("q", {k: fn["params"][k] for k in K}, fo["params"], f"fold{fo['fold']}.params")
        d += cmp("q", [fn[k] for k in ("J_fit", "nfev", "hit_maxfev", "held_out")], [fo[k] for k in ("J_fit", "nfev", "hit_maxfev", "held_out")],
                 f"fold{fo['fold']}.J/nfev/held_out")
    d += cmp("q", new["cv_held_out"], old["cv_held_out"], "cv_held_out")
    d += cmp("q", {t: {m: new["cv_train_mean"][t][m] for m in old["cv_train_mean"][t]} for t in ("CT", "CQ")}, old["cv_train_mean"], "cv_train_mean")
    d += cmp("q", new["held_out_bias_structure"], old["held_out_bias_structure"], "structure")
    d += cmp("q", new["held_out_ct_rise_with_rpm"], old["held_out_ct_rise_with_rpm"], "ct_rise")
    d += csv_cols(HERE / "calib_q_P_props.csv", P / "re_lift" / "calib_all5_q_props.csv",
                  ["series", "D_in", "P_in", "fold", "CT_MAPE_insample", "CQ_MAPE_insample", "CT_MAPE_heldout", "CT_bias_heldout",
                   "CQ_MAPE_heldout", "CQ_bias_heldout", "stalled_frac_heldout"])
    wp = json.loads((P / "re_lift" / "within_prop.json").read_text())["configs"]["all5_q"]
    s_, c_ = within(HERE / "calib_q_P_rows.csv")
    out["q_P"] = dict(n_diff=len(d), diffs=d[:50], within_slope_median=s_, within_slope_median_within_prop_json=wp["pred_slope_median"],
                      within_scatter_median=c_, within_scatter_median_within_prop_json=wp["within_scatter_median"])
    print(f"q_P 与 calib_all5_q.json、_props.csv：差异 {len(d)} 处；桨内斜率中位 {s_:.15f} 对 within_prop.json {wp['pred_slope_median']:.15f}；"
          f"离散 {c_:.15f} 对 {wp['within_scatter_median']:.15f}")
    for x in d[:20]:
        print("   ", x)
    n_diff += len(d)
out["n_diff_total"] = n_diff
(HERE / "selfcheck_calib.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
