"""诊断：各配置用 76 支一起标定的参数（full_fit），求解全部 1,167 行，看推力来自什么样的站位。
按推力加权（每个站位 dT·积分权重）统计，分直径三档：
  - 站位厚度比、雷诺数、迎角、失速站位占比；
  - NeuralFoil 在工作点的可信度（analysis_confidence，与 cl 相同的三线性插值），可信度 < 0.5 的站位贡献的推力占比；
  - 同一支桨最低与最高转速之间，推力加权升力系数的变化（看桨内随转速的敏感度来自哪里）。
另算各桨 CT 偏差（full_fit，样本内）与推力加权厚度比的相关。
输出 diag_t.json。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import calib_t as C  # noqa: E402
import polar_bemt_t as pt  # noqa: E402
from bemt_v2 import FULL  # noqa: E402

CFGS = ["prev_split50", "T1_n9", "T2_n9", "T3_n9", "T1_n5", "T2_n5", "T3_n5"]
BINS = (("D<=10", lambda d: d <= 10), ("11-12", lambda d: (d > 10) & (d < 13)), ("D>=13", lambda d: d >= 13))


def conf_lookup(T, z, fam, jt, wt, Re, alpha):
    F = np.ascontiguousarray(z[f"{fam}_conf"]).ravel()
    jf = np.interp(np.log(np.maximum(Re, 1.0)), T.logre, np.arange(len(T.re), dtype=float))
    j = np.minimum(jf.astype(np.intp), len(T.re) - 2); w = jf - j
    adeg = np.clip(np.degrees(alpha), T.adeg[0], T.adeg[-1])
    NA, NR = T.NA, T.NR
    ia = (adeg - T.a_lo) / T.da
    i = np.clip(np.floor(ia).astype(np.intp), 0, NA - 2); u = np.clip(ia - i, 0.0, 1.0)
    b0 = jt * (NR * NA) + j * NA + i; b1 = b0 + NR * NA
    w00 = (1 - w) * (1 - u); w01 = (1 - w) * u; w10 = w * (1 - u); w11 = w * u
    v0 = w00 * F.take(b0) + w01 * F.take(b0 + 1) + w10 * F.take(b0 + NA) + w11 * F.take(b0 + NA + 1)
    v1 = w00 * F.take(b1) + w01 * F.take(b1 + 1) + w10 * F.take(b1 + NA) + w11 * F.take(b1 + NA + 1)
    return (1 - wt) * v0 + wt * v1


def main():
    props, folds, thick = C.load()
    D = np.array([p["D_in"] for p in props])
    out = {}
    for cfg in CFGS:
        f = HERE / f"calib_t_{cfg}.json"
        if not f.exists():
            continue
        j = json.loads(f.read_text())
        scheme, tsrc, nc = C.CONFIGS[cfg]
        pt.N_CRIT[0] = nc
        data = C.make_data(props, cfg, thick)
        pol = pt.TPolar(**j["full_fit"]["params"])
        o = data.batch.solve(pol, FULL, detail=True)
        wdT = o["dT_dr"] * data.batch.w
        T = pt.tables(nc)
        z = np.load(HERE / f"polar3_ncrit{nc:g}.npz")
        sec = data.batch.x.sec
        conf = np.zeros_like(wdT)
        for fam, (wf, jt, wt) in sec.items():
            if np.any(wf > 0):
                conf = conf + wf * conf_lookup(T, z, fam, jt, wt, o["Re"], o["alpha"])
        tst = data.batch.x.t_station if data.batch.x.t_station is not None else np.full_like(wdT, np.nan)
        pid = data.pid
        Dr = D[pid]
        res = {}
        for name, fb in BINS:
            m = fb(Dr)
            W = np.clip(wdT[m], 0, None)
            res[name] = dict(t_mean=float(np.nansum(W * tst[m]) / W.sum()) if tsrc == "pe0" else None,
                             Re_mean=float((W * o["Re"][m]).sum() / W.sum()), alpha_deg_mean=float((W * np.degrees(o["alpha"][m])).sum() / W.sum()),
                             cl_mean=float((W * o["cl"][m]).sum() / W.sum()),
                             conf_mean=float((W * conf[m]).sum() / W.sum()), thrust_frac_conf_lt_0p5=float(W[conf[m] < 0.5].sum() / W.sum()))
        # 桨内：最低与最高转速的推力加权 cl 之比
        rat = []
        for i in range(len(props)):
            ks = np.flatnonzero(pid == i)
            klo, khi = ks[0], ks[-1]
            rpm = [r["rpm"] for r in props[i]["rows"]]
            klo, khi = ks[int(np.argmin(rpm))], ks[int(np.argmax(rpm))]
            cl_lo = (np.clip(wdT[klo], 0, None) * o["cl"][klo]).sum() / np.clip(wdT[klo], 0, None).sum()
            cl_hi = (np.clip(wdT[khi], 0, None) * o["cl"][khi]).sum() / np.clip(wdT[khi], 0, None).sum()
            rat.append(cl_hi / cl_lo - 1)
        rat = np.array(rat)
        e = o["CT"] / data.meas[:, 0] - 1
        bias = np.bincount(pid, weights=e) / np.bincount(pid)
        tw = np.array([np.nansum(np.clip(wdT[pid == i], 0, None) * tst[pid == i]) / np.clip(wdT[pid == i], 0, None).sum() for i in range(len(props))]) if tsrc == "pe0" else None
        out[cfg] = dict(params=j["full_fit"]["params"], bins=res,
                        cl_rise_low_to_high_rpm_median={name: float(np.median(rat[fb(D)])) for name, fb in BINS},
                        corr_insample_bias_with_thrust_weighted_t=float(np.corrcoef(bias, tw)[0, 1]) if tw is not None else None,
                        corr_insample_bias_with_D=float(np.corrcoef(bias, D)[0, 1]))
        print(cfg, json.dumps(out[cfg], ensure_ascii=False), flush=True)
    (HERE / "diag_t.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
