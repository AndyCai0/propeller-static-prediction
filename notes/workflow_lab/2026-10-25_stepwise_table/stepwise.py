"""逐步加修正的汇总表（S0 → S6），同一批 76 支 APC 桨（APC PE0 几何 + UIUC 静态实测，1,167 行），
另在 10-13 几何分层实验的 117 支 UIUC 实测几何桨（T2 档）上算不标定列。

不标定列：默认翼型参数（QPROP 示例桨，S0、S1 的 REexp 取 0），每个配置算一遍全部行。
标定列（5 折留出）：用各折标定出的参数重算该折留出桨的全部行，拼成 76 支的留出预测，再算误差与诊断量。
  S2 ← 2026-09-24_bemt_v2/calib_v1_4p.json；S5 ← calib_v2_4p.json；S6 ← re_lift/calib_all5_q.json；
  S0、S1、S3、S4 ← 本目录 calib_S*.json（calib_steps.py）。
  对 9-24 的三份，重算的逐桨留出误差与其 *_props.csv 逐桨比较（核对重算无误）。
输出：result.json、props_apc76.csv、props_uiuc117.csv（长表），以及每个配置一份逐桨文件
  props_<S>_uncal.csv、props_<S>_cal.csv（76 支 APC）、props117_<S>_uncal.csv（117 支 UIUC）。表与图由 make_tables.py 生成。
"""
from __future__ import annotations

import csv
import json

import numpy as np

from common import (HERE, V2, RELIFT, STEPS, STEP, CAL_PARAMS, Data, load_apc, make_folds, predict, rpm_rows,
                    per_prop, summary, Polar2, PolarR)

CAL_SRC = {"S0": HERE / "calib_S0.json", "S1": HERE / "calib_S1.json", "S2": V2 / "calib_v1_4p.json",
           "S3": HERE / "calib_S3.json", "S4": HERE / "calib_S4.json", "S5": V2 / "calib_v2_4p.json",
           "S6": RELIFT / "calib_all5_q.json"}
CAL_CSV = {"S2": V2 / "calib_v1_4p_props.csv", "S5": V2 / "calib_v2_4p_props.csv", "S6": RELIFT / "calib_all5_q_props.csv"}


def heldout_rows(data, props, step, cal):
    name, desc, base, opt, relift = STEP[step]
    ct = np.full(len(data.pid), np.nan); cq = np.full(len(data.pid), np.nan)
    for fp in cal["folds"]:
        pol = base.with_(**fp["params"])
        o = predict(data, pol, opt, relift)
        held = set(fp["held_out"])
        m = np.array([props[i]["prop"] in held for i in data.pid])
        ct[m] = o["CT"][m]; cq[m] = o["CQ"][m]
    assert not np.isnan(ct).any()
    return ct, cq


def check_against_csv(step, props, pp):
    rows = {r["prop"]: r for r in csv.DictReader(open(CAL_CSV[step]))}
    d = {}
    for key, col in (("CT_MAPE", "CT_MAPE_heldout"), ("CT_bias", "CT_bias_heldout"), ("CQ_MAPE", "CQ_MAPE_heldout"), ("CQ_bias", "CQ_bias_heldout")):
        d[key] = float(max(abs(pp[key][i] - float(rows[p["prop"]][col])) for i, p in enumerate(props)))
    return d


def write_props(fname, props, pp, group_key):
    """逐桨文件：每桨先在它全部转速点上平均（|相对误差| 与带符号误差），一行一桨。"""
    with open(HERE / fname, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["prop", group_key, "D_in", "P_in", "CT_MAPE", "CQ_MAPE", "CT_bias", "CQ_bias", "dlnCT_dlnrpm_pred", "dlnCT_dlnrpm_meas"])
        for i, p in enumerate(props):
            w.writerow([p["prop"], p[group_key], p["D_in"], p["P_in"]] +
                       [f"{pp[k][i]:.5f}" for k in ("CT_MAPE", "CQ_MAPE", "CT_bias", "CQ_bias", "slope_pred", "slope_meas")])


def options_of(step):
    _, _, base, opt, relift = STEP[step]
    return dict(options=opt.__dict__, REexp=base.REexp, relift=relift)


def main():
    out = dict(steps=[dict(step=s[0], description=s[1], **options_of(s[0])) for s in STEPS], apc76={}, uiuc117={})
    # ---- 76 支 APC ----
    props = load_apc()
    data = Data(props)
    rpm = rpm_rows(props)
    D = np.array([p["D_in"] for p in props])
    folds = make_folds(props)
    long_rows = []
    for name, desc, base, opt, relift in STEPS:
        rec = {}
        o = predict(data, base, opt, relift)
        pp = per_prop(data, rpm, o["CT"], o["CQ"])
        rec["uncal"] = summary(pp, D)
        write_props(f"props_{name}_uncal.csv", props, pp, "series")
        rec["uncal"]["converged_fraction"] = float(o["converged"].mean())
        rec["uncal"]["stalled_fraction_median"] = float(np.median(data.per_prop_mean(o["stalled_fraction"])))
        for i, p in enumerate(props):
            long_rows.append([p["prop"], p["series"], p["D_in"], p["P_in"], folds[p["prop"]], name, "uncal"] +
                             [f"{pp[k][i]:.5f}" for k in ("CT_MAPE", "CT_bias", "CQ_MAPE", "CQ_bias", "slope_pred", "slope_meas")])
        f = CAL_SRC[name]
        if f.exists():
            cal = json.loads(f.read_text())
            # 分折核对：各折留出名单与 make_folds 一致
            assert all(folds[n] == fp["fold"] for fp in cal["folds"] for n in fp["held_out"]), name
            ct, cq = heldout_rows(data, props, name, cal)
            ppc = per_prop(data, rpm, ct, cq)
            rec["cal"] = summary(ppc, D)
            write_props(f"props_{name}_cal.csv", props, ppc, "series")
            rec["cal"]["source"] = str(f.relative_to(HERE.parents[2]))
            rec["cal"]["source_options"] = cal["options"]
            rec["cal"]["calib_params"] = cal["params"]
            keys = list(cal["full_fit"]["params"].keys())
            rec["cal"]["full_fit_params"] = {k: cal["full_fit"]["params"][k] for k in keys}
            rec["cal"]["full_fit_J"] = cal["full_fit"].get("J_fit")
            rec["cal"]["fold_params_range"] = {k: [min(fp["params"][k] for fp in cal["folds"]), max(fp["params"][k] for fp in cal["folds"])] for k in keys}
            rec["cal"]["nfev"] = dict(full=cal["full_fit"]["nfev"], folds=[fp["nfev"] for fp in cal["folds"]])
            rec["cal"]["maxfev"] = cal.get("maxfev", 200)
            if name in CAL_CSV:
                rec["cal"]["max_abs_diff_vs_stored_csv"] = check_against_csv(name, props, ppc)
            for i, p in enumerate(props):
                long_rows.append([p["prop"], p["series"], p["D_in"], p["P_in"], folds[p["prop"]], name, "cv_heldout"] +
                                 [f"{ppc[k][i]:.5f}" for k in ("CT_MAPE", "CT_bias", "CQ_MAPE", "CQ_bias", "slope_pred", "slope_meas")])
        out["apc76"][name] = rec
        print(name, json.dumps({k: (round(v["CT"]["median"] * 100, 2), round(v["CQ"]["median"] * 100, 2)) for k, v in rec.items()}), flush=True)
    with open(HERE / "props_apc76.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["prop", "series", "D_in", "P_in", "fold", "step", "calibration", "CT_MAPE", "CT_bias", "CQ_MAPE", "CQ_bias",
                    "dlnCT_dlnrpm_pred", "dlnCT_dlnrpm_meas"])
        w.writerows(long_rows)
    # ---- 117 支 UIUC 实测几何（T2）----
    import run_tiers
    up = run_tiers.load_uiuc()
    up = [dict(p, geom=run_tiers.geom_for(p, "meas", "meas", None)) for p in up]
    udata = Data(up)
    urpm = rpm_rows(up)
    uD = np.array([p["D_in"] for p in up])
    rows2 = []
    for name, desc, base, opt, relift in STEPS[:6]:
        o = predict(udata, base, opt, relift)
        pp = per_prop(udata, urpm, o["CT"], o["CQ"])
        out["uiuc117"][name] = dict(uncal=summary(pp, uD))
        write_props(f"props117_{name}_uncal.csv", up, pp, "family")
        out["uiuc117"][name]["uncal"]["converged_fraction"] = float(o["converged"].mean())
        for i, p in enumerate(up):
            rows2.append([p["prop"], p["family"], p["D_in"], p["P_in"], name, "uncal"] +
                         [f"{pp[k][i]:.5f}" for k in ("CT_MAPE", "CT_bias", "CQ_MAPE", "CQ_bias", "slope_pred", "slope_meas")])
        print("117", name, round(out["uiuc117"][name]["uncal"]["CT"]["median"] * 100, 2), round(out["uiuc117"][name]["uncal"]["CQ"]["median"] * 100, 2), flush=True)
    out["uiuc117_n_props"] = len(up); out["uiuc117_n_rows"] = int(len(urpm))
    t2 = json.loads((run_tiers.HERE / "results_T2.json").read_text())
    out["uiuc117_check_vs_results_T2"] = dict(CT=t2["uncalibrated"]["CT"]["median"], CQ=t2["uncalibrated"]["CQ"]["median"])
    with open(HERE / "props_uiuc117.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["prop", "family", "D_in", "P_in", "step", "calibration", "CT_MAPE", "CT_bias", "CQ_MAPE", "CQ_bias",
                    "dlnCT_dlnrpm_pred", "dlnCT_dlnrpm_meas"])
        w.writerows(rows2)
    (HERE / "result.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
