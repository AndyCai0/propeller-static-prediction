"""诊断（样本内，不是留出集）：把零升迎角的雷诺数系数 q 加大、阻力雷诺数指数 REexp 放松，看 CT 偏差随直径的相关能不能消失、代价多大。

其余参数取 calib_all5_q.json 的 full_fit；对 q ∈ {0, −1, 全样本值, −3, −4, −5}、REexp ∈ {−0.7（第二版）, −0.4} 各算一遍全部 1,167 行。
报：目标函数 J（全部行；与标定时用 456 行的 J 不完全相同）、CT/CQ 误差中位、每支桨 CT 偏差与直径的相关、分档平均偏差、桨内 CT 升幅中位、
桨内 d lnCT / d ln rpm 中位与桨内误差离散中位（定义同 within_prop.py）。
输出：diag_q_scan.json。
"""
from __future__ import annotations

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


def main():
    props = load_apc()
    data = Data(props)
    D = np.array([p["D_in"] for p in props])
    base = PolarR(**Polar2().as_dict()).with_(**json.load(open(HERE / "calib_all5_q.json"))["full_fit"]["params"])
    q_fit = base.re_q
    lo_hi = []
    for i, p in enumerate(props):
        idx = np.where(data.pid == i)[0]; rp = np.array([r["rpm"] for r in p["rows"]])
        lo_hi.append((idx[np.argmin(rp)], idx[np.argmax(rp)]))
    lo_hi = np.array(lo_hi)
    rise_meas = data.meas[lo_hi[:, 1], 0] / data.meas[lo_hi[:, 0], 0] - 1
    out = []
    with patched():
        for rex in (-0.7, -0.4):
            for q in (0.0, -1.0, q_fit, -3.0, -4.0, -5.0):
                p = base.with_(re_q=q, REexp=rex)
                J = data.objective(p, FULL)
                e = data.prop_errors(p, FULL)
                ct = e["rows"]["CT"]
                rise = ct[lo_hi[:, 1]] / ct[lo_hi[:, 0]] - 1
                b = e["CT_bias"]
                rpm = np.concatenate([[r["rpm"] for r in pp["rows"]] for pp in props])
                sp = np.array([np.polyfit(np.log(rpm[data.pid == i]), np.log(ct[data.pid == i]), 1)[0] for i in range(len(props))])
                er = ct / data.meas[:, 0] - 1
                sc = np.array([np.mean(np.abs(er[data.pid == i] - er[data.pid == i].mean())) for i in range(len(props))])
                row = dict(REexp=rex, re_q=q, J_all_rows=J, CT_MAPE_median=float(np.median(e["CT_MAPE"])), CQ_MAPE_median=float(np.median(e["CQ_MAPE"])),
                           CT_bias_median=float(np.median(b)), CQ_bias_median=float(np.median(e["CQ_bias"])),
                           corr_CT_bias_D=float(np.corrcoef(b, D)[0, 1]), corr_CQ_bias_D=float(np.corrcoef(e["CQ_bias"], D)[0, 1]),
                           CT_bias_mean_bins=[float(b[D <= 10].mean()), float(b[(D > 10) & (D < 13)].mean()), float(b[D >= 13].mean())],
                           CT_rise_pred_median=float(np.median(rise)), CT_rise_meas_median=float(np.median(rise_meas)),
                           dlnCT_dlnrpm_pred_median=float(np.median(sp)), within_scatter_median=float(np.median(sc)))
                out.append(row)
                print(f"REexp {rex:+.1f} q {q:+6.2f}: J {J:.4f}  CT中位 {row['CT_MAPE_median']*100:4.1f}% CQ中位 {row['CQ_MAPE_median']*100:4.1f}% "
                      f"CT偏差中位 {row['CT_bias_median']*100:+5.1f}% CQ偏差中位 {row['CQ_bias_median']*100:+5.1f}% | CT偏差与D {row['corr_CT_bias_D']:+.2f} "
                      f"分档 {', '.join(f'{v*100:+.1f}%' for v in row['CT_bias_mean_bins'])} | 升幅 {row['CT_rise_pred_median']*100:.1f}%（实测 {row['CT_rise_meas_median']*100:.1f}%）"
                      f" 斜率 {row['dlnCT_dlnrpm_pred_median']:+.3f} 离散 {row['within_scatter_median']*100:.1f}%", flush=True)
    (HERE / "diag_q_scan.json").write_text(json.dumps(dict(base_params=base.as_dict(), rows=out), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
