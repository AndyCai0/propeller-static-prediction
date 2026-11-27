"""同一支桨内 CT 随转速的变化（2026-09-24 补充的汇报量）。只用已有标定结果，不再标定。

对每个配置：用 calib_<配置>.json 里各折的参数重算该折留出桨的全部实测行（1,167 行），得到留出集逐行预测，然后每支桨算
  - 预测的 d lnCT / d ln rpm：np.polyfit(ln rpm, ln CT预测, 1) 的斜率；实测的同样对 ln CT实测 算；
  - 桨内误差离散：mean|e − ē|，e 为各行 CT 相对误差，ē 为该桨的平均；
  - 桨间 |偏差|：|ē|；
  - CT 相对误差对 ln rpm 的斜率（转速变 e 倍时误差变几个百分点）。
报 76 支桨的中位数。定义与 polars_diam_bias/rpm_trend.py 相同（其报告：实测 +0.12，第二版 v2_4p 预测 +0.07、离散 1.7%）。
判断标准（补充）：预测斜率中位数应在 +0.07 到 +0.20 之间，超出说明雷诺数敏感度过强。
另对 MS1101（21 点）与 XOAR 9x7（exp_WT 20 点）算实测与各设置的斜率。
输出 within_prop.json、within_prop_props.csv。
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from apc_data import load_apc  # noqa: E402
from bemt_v2 import FULL, Polar2  # noqa: E402
from calibrate import Data  # noqa: E402
from relift import PolarR, patched  # noqa: E402

CONFIGS = ["base_v2_4p", "fix_m", "fix_q", "fix_mq", "all5_q", "all6_mq", "all6_qR"]


def slope(x, y):
    return float(np.polyfit(x, y, 1)[0]) if np.ptp(x) > 0 else float("nan")


def main():
    props = load_apc()
    data = Data(props)
    rpm = np.concatenate([[r["rpm"] for r in p["rows"]] for p in props])
    D = np.array([p["D_in"] for p in props])
    sl_meas = np.array([slope(np.log(rpm[data.pid == i]), np.log(data.meas[data.pid == i, 0])) for i in range(len(props))])
    out = dict(measured_slope_median=float(np.nanmedian(sl_meas)),
               measured_slope_by_Dbin={n: float(np.nanmedian(sl_meas[m])) for n, m in (("D<=10", D <= 10), ("D11-12", (D > 10) & (D < 13)), ("D>=13", D >= 13))},
               configs={})
    per = {}
    for cfg in CONFIGS:
        f = HERE / f"calib_{cfg}.json"
        if not f.exists():
            continue
        j = json.load(open(f))
        ct = np.zeros(len(data.pid))
        with patched():
            for fp in j["folds"]:
                o = data.predict(PolarR(**Polar2().as_dict()).with_(**fp["params"]), FULL)
                held = set(fp["held_out"])
                m = np.array([props[i]["prop"] in held for i in data.pid])
                ct[m] = o["CT"][m]
        e = ct / data.meas[:, 0] - 1
        sp, sc, ab, se = [], [], [], []
        for i in range(len(props)):
            m = data.pid == i
            x = np.log(rpm[m])
            sp.append(slope(x, np.log(ct[m]))); se.append(slope(x, e[m]))
            b = e[m].mean(); ab.append(abs(b)); sc.append(float(np.mean(np.abs(e[m] - b))))
        sp, sc, ab, se = map(np.array, (sp, sc, ab, se))
        out["configs"][cfg] = dict(pred_slope_median=float(np.nanmedian(sp)),
                                   pred_slope_by_Dbin={n: float(np.nanmedian(sp[m])) for n, m in (("D<=10", D <= 10), ("D11-12", (D > 10) & (D < 13)), ("D>=13", D >= 13))},
                                   within_scatter_median=float(np.median(sc)), abs_bias_median=float(np.median(ab)),
                                   err_slope_per_lnrpm_median=float(np.nanmedian(se)),
                                   corr_pred_meas_slope=float(np.corrcoef(sp[~np.isnan(sp)], sl_meas[~np.isnan(sp)])[0, 1]),
                                   in_range_007_020=bool(0.07 <= np.nanmedian(sp) <= 0.20))
        per[cfg] = (sp, sc)
        c = out["configs"][cfg]
        print(f"{cfg:11s} 预测斜率中位 {c['pred_slope_median']:+.3f}（实测 {out['measured_slope_median']:+.3f}）分档 "
              f"{', '.join(f'{v:+.2f}' for v in c['pred_slope_by_Dbin'].values())}；桨内离散中位 {c['within_scatter_median']*100:.1f}%；"
              f"桨间|偏差|中位 {c['abs_bias_median']*100:.1f}%；误差对 ln rpm 斜率中位 {c['err_slope_per_lnrpm_median']*100:+.1f} 个百分点；"
              f"斜率逐桨相关 {c['corr_pred_meas_slope']:+.2f}", flush=True)
    print(f"实测斜率分档：{out['measured_slope_by_Dbin']}")
    # MS1101 与 XOAR
    ms = json.load(open(HERE / "ms1101_relift.json"))
    x = np.log(ms["rpm"])
    out["MS1101"] = dict(measured=slope(x, np.log(ms["CT_meas"])),
                         settings={k: slope(x, np.log(s["CT_pred"])) for k, s in ms["settings"].items()})
    xr = json.load(open(HERE.parent / "enola_xoar9x7/results.json"))
    x = np.log(xr["measured"]["rpm"])
    out["XOAR9x7_exp_WT"] = dict(measured=slope(x, np.log(xr["measured"]["CT"])),
                                 settings={k: slope(x, np.log(s["CT"])) for k, s in xr["settings"].items()},
                                 relift_config=xr["relift_config"])
    print("MS1101 斜率：", {k: round(v, 3) for k, v in [("实测", out["MS1101"]["measured"])] + list(out["MS1101"]["settings"].items())})
    print("XOAR 斜率：", {k: round(v, 3) for k, v in [("实测", out["XOAR9x7_exp_WT"]["measured"])] + list(out["XOAR9x7_exp_WT"]["settings"].items())})
    (HERE / "within_prop.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    with open(HERE / "within_prop_props.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prop", "series", "D_in", "dlnCT_dlnrpm_measured"] + [f"{c}_{k}" for c in per for k in ("dlnCT_dlnrpm_pred", "within_scatter")])
        for i, p in enumerate(props):
            w.writerow([p["prop"], p["series"], p["D_in"], f"{sl_meas[i]:.4f}"] + [f"{v[k][i]:.4f}" for c, v in per.items() for k in (0, 1)])


if __name__ == "__main__":
    main()
