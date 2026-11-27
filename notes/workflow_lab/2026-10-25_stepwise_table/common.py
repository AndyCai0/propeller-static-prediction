"""逐步加修正汇总表的公共部分：配置定义、数据读取、误差与诊断量。

不改 2026-09-24_bemt_v2 与 2026-10-13_geom_tiers 里的任何文件，只 import 它们的函数。
注意：calibrate.main() 会把结果写进 2026-09-24_bemt_v2 目录，本目录的程序不调用它，只调用 calibrate.fit / Data / make_folds。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
V2 = REPO / "notes/workflow_lab/2026-09-24_bemt_v2"
RELIFT = V2 / "re_lift"
TIERS = REPO / "notes/workflow_lab/2026-10-13_geom_tiers"
for p in (V2, RELIFT, TIERS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import bemt_v2  # noqa: E402
from bemt_v2 import FULL, V1, Options, Polar2  # noqa: E402
from calibrate import Data, make_folds  # noqa: E402
from apc_data import load_apc  # noqa: E402
from relift import PolarR, patched  # noqa: E402

# 逐步配置：名称、说明、基准翼型参数（标定从它出发）、Options、是否用 re_lift 的翼型（零升迎角随雷诺数）
# Options 里 tip_loss、hub_loss 始终开（不在本次的步骤里）；马赫数修正（升力的 Prandtl–Glauert）程序里不能关，始终开。
STEPS = [
    ("S0", "基本模型：只有轴向诱导、阻力不随雷诺数变、失速后升力截在 CLmax", Polar2(REexp=0.0),
     V1.with_(tangential=False), False),
    ("S1", "S0 + 切向诱导", Polar2(REexp=0.0), V1, False),
    ("S2", "S1 + 阻力的雷诺数修正（= 第一版原样）", Polar2(), V1, False),
    ("S3", "S2 + Viterna 失速后外推", Polar2(), V1.with_(viterna=True), False),
    ("S4", "S3 + Snel 失速延迟", Polar2(), V1.with_(viterna=True, stall_delay=True), False),
    ("S5", "S4 + CLmax 随雷诺数（= 第二版 FULL）", Polar2(), FULL, False),
    ("S6", "S5 + 零升迎角随雷诺数（q）", PolarR(**Polar2().as_dict()), FULL, True),
]
STEP = {s[0]: s for s in STEPS}
CAL_PARAMS = ["CLmax", "CD0", "CL0", "CDmax"]
MEAS_SLOPE_APC = 0.119   # re_lift/within_prop.py 的实测中位（本程序重算核对）


def predict(data: Data, polar, opt, relift: bool, **kw):
    if relift:
        with patched():
            return data.predict(polar, opt, **kw)
    return data.predict(polar, opt, **kw)


def rpm_rows(props):
    return np.concatenate([[r["rpm"] for r in p["rows"]] for p in props])


def _slope(x, y):
    return float(np.polyfit(x, y, 1)[0]) if np.ptp(x) > 0 else float("nan")


def per_prop(data: Data, rpm, ct, cq):
    """每支桨：CT/CQ 的 |相对误差| 平均、带符号平均、预测与实测的 d lnCT / d ln rpm。"""
    et = ct / data.meas[:, 0] - 1
    eq = cq / data.meas[:, 1] - 1
    n = data.n_props
    sl_p = np.array([_slope(np.log(rpm[data.pid == i]), np.log(ct[data.pid == i])) for i in range(n)])
    sl_m = np.array([_slope(np.log(rpm[data.pid == i]), np.log(data.meas[data.pid == i, 0])) for i in range(n)])
    return dict(CT_MAPE=data.per_prop_mean(np.abs(et)), CT_bias=data.per_prop_mean(et),
                CQ_MAPE=data.per_prop_mean(np.abs(eq)), CQ_bias=data.per_prop_mean(eq),
                slope_pred=sl_p, slope_meas=sl_m)


def summary(pp, D):
    out = {}
    for k in ("CT", "CQ"):
        m, b = np.asarray(pp[f"{k}_MAPE"]), np.asarray(pp[f"{k}_bias"])
        out[k] = dict(median=float(np.median(m)), q1=float(np.quantile(m, .25)), q3=float(np.quantile(m, .75)),
                      mean=float(np.mean(m)), p90=float(np.quantile(m, .9)),
                      bias_median=float(np.median(b)), n_within_10pct=int((m <= 0.10).sum()), n=int(len(m)),
                      bias_corr_D=float(np.corrcoef(b, D)[0, 1]))
    out["slope_pred_median"] = float(np.nanmedian(pp["slope_pred"]))
    out["slope_meas_median"] = float(np.nanmedian(pp["slope_meas"]))
    out["n_slope_nan"] = int(np.isnan(pp["slope_pred"]).sum())
    return out
