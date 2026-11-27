"""第 4(a) 步：不标定，76 支桨全部 1,167 行。输出 uncal_results.json、uncal_props.csv，并打印一行摘要。
配置（翼型参数都不调；Viterna、Snel 与第二版默认相同，CDmax 2.0，Snel a = 3）：
  base_v2        第二版原样（Polar2 默认，原 clcd），用来核对 7.2% / 9.5%
  tab_split50    全部桨：r/R ≤ 0.5 用 E63，外侧 Clark Y（边界两侧各 0.05 线性混合）
  tab_clarky     全部桨全部 Clark Y
  tab_series50   薄电动、慢飞系列按 split50，Sport 全部 Clark Y
  tab_split30 / tab_split70  边界改为 0.3、0.7
  tab_split50_anchor20       Viterna 一律从 20° 接（失速前直接用表到 20°）
  tab_split50_nosnel         不加 Snel
  tab_split50_ncrit5 / tab_clarky_ncrit5  极曲线改用 n_crit = 5 的表（转捩提前，模拟来流湍流较强；敏感性）
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evalkit as ek  # noqa: E402
import polar_bemt as pb  # noqa: E402
from bemt_v2 import FULL, Polar2  # noqa: E402

CONFIGS = {
    "base_v2": ("all", Polar2(), FULL),
    "tab_split50": ("all", pb.TabPolar(e63_rmax=0.5), FULL),
    "tab_clarky": ("all", pb.TabPolar(e63_rmax=0.0), FULL),
    "tab_series50": ("series", pb.TabPolar(e63_rmax=0.5), FULL),
    "tab_split30": ("all", pb.TabPolar(e63_rmax=0.3), FULL),
    "tab_split70": ("all", pb.TabPolar(e63_rmax=0.7), FULL),
    "tab_split50_anchor20": ("all", pb.TabPolar(e63_rmax=0.5, anchor_deg=20.0), FULL),
    "tab_split50_nosnel": ("all", pb.TabPolar(e63_rmax=0.5), FULL.with_(stall_delay=False)),
    "tab_split50_ncrit5": ("all", pb.TabPolar(e63_rmax=0.5), FULL, 5.0),
    "tab_clarky_ncrit5": ("all", pb.TabPolar(e63_rmax=0.0), FULL, 5.0),
}


def station_diag(data, polar, opt):
    o = data.batch.solve(polar, opt, detail=True)
    ok = o["converged"]
    Re = o["Re"][ok]; a = np.degrees(o["alpha"][ok])
    return dict(frac_converged=float(ok.mean()), Re_p05=float(np.quantile(Re, 0.05)), Re_p50=float(np.median(Re)),
                Re_p95=float(np.quantile(Re, 0.95)), frac_Re_below_20k=float((Re < 2e4).mean()),
                frac_Re_below_10k=float((Re < 1e4).mean()), frac_Re_above_300k=float((Re > 3e5).mean()),
                alpha_p05=float(np.quantile(a, 0.05)), alpha_p50=float(np.median(a)), alpha_p95=float(np.quantile(a, 0.95)),
                frac_alpha_above_20=float((a > 20).mean()), frac_alpha_below_m10=float((a < -10).mean()),
                stalled_fraction_median=float(np.median(o["stalled_fraction"])))


def main(names):
    props, folds = ek.load()
    res, per = {}, {}
    datas = {s: ek.make_data(props, s) for s in ("all", "series")}
    for name in names:
        scheme, polar, opt = CONFIGS[name][:3]
        pb.N_CRIT[0] = CONFIGS[name][3] if len(CONFIGS[name]) > 3 else 9.0
        t0 = time.time()
        e, s, st = ek.evaluate(datas[scheme], props, polar, opt)
        dg = station_diag(datas[scheme], polar, opt)
        res[name] = dict(scheme=scheme, n_crit=pb.N_CRIT[0], polar={k: v for k, v in polar.as_dict().items()}, options=opt.__dict__,
                         summary=s, structure=st, stations=dg, seconds=round(time.time() - t0, 1))
        per[name] = e
        print(ek.fmt_row(name, st), f"| 失速站位中位 {100*dg['stalled_fraction_median']:.0f}% | {time.time()-t0:.0f}s", flush=True)
    (HERE / "uncal_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    with open(HERE / "uncal_props.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prop", "series", "D_in", "P_in", "fold"] + [f"{n}_{k}" for n in names for k in ("CT_bias", "CQ_bias", "CT_MAPE", "CQ_MAPE")])
        for i, p in enumerate(props):
            w.writerow([p["prop"], p["series"], p["D_in"], p["P_in"], folds[p["prop"]]]
                       + [f"{per[n][k][i]:.5f}" for n in names for k in ("CT_bias", "CQ_bias", "CT_MAPE", "CQ_MAPE")])


if __name__ == "__main__":
    main(sys.argv[1:] or list(CONFIGS))
