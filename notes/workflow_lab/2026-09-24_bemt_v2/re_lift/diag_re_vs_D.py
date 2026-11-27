"""诊断：直径偏差与雷诺数偏差能否分开。只读已有标定结果，不再标定。

对第二版 v2_4p（base_v2_4p）与各 re_lift 配置的留出集结果：
  - 每支桨 0.75R 处雷诺数的平均（用 v2_4p full_fit 求解，全部转速平均，取 ln）；
  - 留出集 CT 偏差与 D、ln Re75 的相关；以及在 ln Re75 固定时与 D 的偏相关、在 D 固定时与 ln Re75 的偏相关；
  - 桨内：每支桨 ln(CT) 对 ln(rpm) 的斜率，实测与留出集预测的比较（反映桨内随转速、即随雷诺数的变化）。
输出：diag_re_vs_D.json，diag_re_vs_D.png。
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
from bemt_v2 import FULL, Batch, Polar2  # noqa: E402

CAL = json.load(open(HERE.parent / "calib_v2_4p.json"))
CONFIGS = ["base_v2_4p", "fix_m", "fix_q", "fix_mq", "all5_q", "all6_mq", "all6_qR"]


def partial(y, x, z):
    """y 与 x 在控制 z（线性）后的偏相关。"""
    A = np.c_[np.ones_like(z), z]
    ry = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    rx = x - A @ np.linalg.lstsq(A, x, rcond=None)[0]
    return float(np.corrcoef(ry, rx)[0, 1])


def main():
    props = load_apc()
    cases, pid, rpm_all = [], [], []
    for i, p in enumerate(props):
        for r in p["rows"]:
            cases.append(dict(**p["geom"], rpm=r["rpm"])); pid.append(i); rpm_all.append(r["rpm"])
    pid = np.array(pid); rpm_all = np.array(rpm_all)
    out = Batch(cases).solve(Polar2().with_(**CAL["full_fit"]["params"]), FULL, detail=True)
    x = out["r"] / np.array([c["R"] for c in cases])[:, None]
    i75 = np.argmin(np.abs(x - 0.75), axis=1)
    re75 = out["Re"][np.arange(len(cases)), i75]
    lnRe = np.array([np.mean(np.log(re75[pid == i])) for i in range(len(props))])
    D = np.array([p["D_in"] for p in props])
    ser = np.array([p["series"] for p in props])
    res = dict(corr_D_lnRe75=float(np.corrcoef(D, lnRe)[0, 1]), lnRe75_per_prop=lnRe.tolist(),
               Re75_range_within_prop_median=float(np.median([np.exp(np.ptp(np.log(re75[pid == i]))) for i in range(len(props))])),
               Re75_by_Dbin={name: float(np.exp(np.median(lnRe[m]))) for name, m in
                             (("D<=10", D <= 10), ("D11-12", (D > 10) & (D < 13)), ("D>=13", D >= 13))},
               configs={})
    # 桨内斜率：ln CT 对 ln rpm
    meas_ct = np.array([r["CT"] for p in props for r in p["rows"]])

    def slopes(ct_rows):
        s = []
        for i in range(len(props)):
            k = pid == i
            s.append(np.polyfit(np.log(rpm_all[k]), np.log(ct_rows[k]), 1)[0])
        return np.array(s)
    s_meas = slopes(meas_ct)
    res["within_prop_slope_meas_median"] = float(np.median(s_meas))
    for cfg in CONFIGS:
        f = HERE / f"calib_{cfg}_props.csv"
        if not f.exists():
            continue
        rows = {r["prop"]: r for r in csv.DictReader(open(f))}
        b = np.array([float(rows[p["prop"]]["CT_bias_heldout"]) for p in props])
        rise_m = np.array([float(rows[p["prop"]]["CT_rise_meas"]) for p in props])
        rise_p = np.array([float(rows[p["prop"]]["CT_rise_pred_heldout"]) for p in props])
        res["configs"][cfg] = dict(corr_bias_D=float(np.corrcoef(b, D)[0, 1]), corr_bias_lnRe75=float(np.corrcoef(b, lnRe)[0, 1]),
                                   partial_bias_D_given_lnRe=partial(b, D, lnRe), partial_bias_lnRe_given_D=partial(b, lnRe, D),
                                   rise_meas_median=float(np.median(rise_m)), rise_pred_median=float(np.median(rise_p)),
                                   rise_corr=float(np.corrcoef(rise_m, rise_p)[0, 1]),
                                   rise_diff_median=float(np.median(rise_p - rise_m)))
    (HERE / "diag_re_vs_D.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"每支桨 ln(Re75) 平均 与 D 的相关 {res['corr_D_lnRe75']:+.3f}；桨内 Re75 最高/最低 的中位 {res['Re75_range_within_prop_median']:.2f}；"
          f"按直径分档的 Re75 中位 {({k: round(v) for k, v in res['Re75_by_Dbin'].items()})}")
    print(" 配置         与D   与lnRe  D|lnRe  lnRe|D | 升幅 实测中位 预测中位 相关")
    for k, v in res["configs"].items():
        print(f" {k:11s} {v['corr_bias_D']:+.3f} {v['corr_bias_lnRe75']:+.3f} {v['partial_bias_D_given_lnRe']:+.3f} {v['partial_bias_lnRe_given_D']:+.3f} | "
              f"{v['rise_meas_median']*100:5.1f}% {v['rise_pred_median']*100:5.1f}% {v['rise_corr']:+.2f}")
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
    show = [c for c in ("base_v2_4p", "fix_mq", "all6_mq") if c in res["configs"]]
    col = {"base_v2_4p": "C7", "fix_mq": "C0", "all6_mq": "C1"}
    for cfg in show:
        rows = {r["prop"]: r for r in csv.DictReader(open(HERE / f"calib_{cfg}_props.csv"))}
        b = np.array([float(rows[p["prop"]]["CT_bias_heldout"]) for p in props]) * 100
        rp = np.array([float(rows[p["prop"]]["CT_rise_pred_heldout"]) for p in props]) * 100
        rm = np.array([float(rows[p["prop"]]["CT_rise_meas"]) for p in props]) * 100
        axs[0].plot(D, b, "o", ms=4, color=col[cfg], alpha=0.7, label=cfg)
        axs[1].plot(np.exp(lnRe) / 1e3, b, "o", ms=4, color=col[cfg], alpha=0.7, label=cfg)
        axs[2].plot(rm, rp, "o", ms=4, color=col[cfg], alpha=0.7, label=cfg)
    axs[0].set_xlabel("直径 (in)"); axs[0].set_ylabel("留出集 CT 偏差 (%)")
    axs[1].set_xlabel("0.75R 雷诺数（各转速几何平均，千）"); axs[1].set_ylabel("留出集 CT 偏差 (%)"); axs[1].set_xscale("log")
    axs[2].plot([0, 60], [0, 60], "k--", lw=0.7); axs[2].set_xlabel("实测 CT 升幅，最低到最高转速 (%)"); axs[2].set_ylabel("留出集预测 CT 升幅 (%)")
    for ax in axs:
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    for ax in axs[:2]:
        ax.axhline(0, color="k", lw=0.6)
    fig.suptitle("76 支 APC：留出集 CT 偏差与直径、雷诺数的关系，以及桨内 CT 随转速的升幅")
    fig.tight_layout(); fig.savefig(HERE / "diag_re_vs_D.png", dpi=130)


if __name__ == "__main__":
    main()
