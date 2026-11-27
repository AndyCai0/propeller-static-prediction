"""用"附着流升力随雷诺数变化"的标定参数重算 ENOLA T-Motor MS1101 的 21 个静态点。MS1101 不参与任何标定。

几何与实测直接用 enola_ms1101/ms1101_data.py（表中 r/R 0.15 到 0.95，0.95R 外接 OBJ 叶尖截面；ρ = 1.2 由推力、扭矩重算）。
求解与 enola_ms1101/run_ms1101.py 相同：bemt_v2.Batch，Options = FULL，ρ = 1.2，μ = 1.81×10⁻⁵，40 站位，找根网格 48、二分 40。
设置：
  (b) 第二版 calib_v2_4p.json 的 full_fit（复现 enola_ms1101/REPORT.txt 表 A 的 (b)，用来核对本程序）；
  各 re_lift 配置的 full_fit（翼型换成 relift.clcd_relift）；主配置另算 5 折各自参数。
用法：python run_ms1101_relift.py <主配置名>；输出 ms1101_relift.json、ms1101_relift_rows.csv、ms1101_ct_cq_vs_rpm.png。
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "enola_ms1101"))
from bemt_v2 import FULL, Batch, Polar2  # noqa: E402
from ms1101_data import RHO, geometry, static_rows  # noqa: E402
from relift import PolarR, patched  # noqa: E402

MU = 1.81e-5
CAL = json.load(open(HERE.parent / "calib_v2_4p.json"))
CONFIGS = ["fix_m", "fix_q", "fix_mq", "all5_q", "all6_mq", "all6_qR"]


def solve(geom, rows, p, relift):
    b = Batch([dict(**geom, rpm=r["rpm"]) for r in rows])
    if relift:
        with patched():
            return b.solve(p, FULL, rho=RHO, mu=MU, detail=True)
    return b.solve(p, FULL, rho=RHO, mu=MU, detail=True)


def summ(out, rows, rpm):
    ct = np.array([r["CT"] for r in rows]); cq = np.array([r["CQ"] for r in rows])
    et = out["CT"] / ct - 1; eq = out["CQ"] / cq - 1
    o = np.argsort(rpm)

    def s(e):
        return dict(median_abs=float(np.median(np.abs(e))), mean_abs=float(np.mean(np.abs(e))), mean_signed=float(np.mean(e)),
                    min=float(e.min()), max=float(e.max()))
    hi = rpm >= 3000
    return dict(CT=s(et), CQ=s(eq), CT_ge3000=s(et[hi]), CQ_ge3000=s(eq[hi]),
                CT_rise_first_last=float(out["CT"][o[-1]] / out["CT"][o[0]] - 1),
                CT_pred=[float(v) for v in out["CT"]], CQ_pred=[float(v) for v in out["CQ"]],
                CT_err=[float(v) for v in et], CQ_err=[float(v) for v in eq],
                stalled_fraction_by_rpm=[float(v) for v in out["stalled_fraction"]],
                converged_fraction=float(out["converged"].mean()))


def main(main_cfg):
    rows = static_rows(); rpm = np.array([r["rpm"] for r in rows]); o = np.argsort(rpm)
    g = geometry("obj")
    ct = np.array([r["CT"] for r in rows])
    res = dict(main_config=main_cfg, rho=RHO, measured_CT_rise_first_last=float(ct[o[-1]] / ct[o[0]] - 1),
               rpm=rpm.tolist(), CT_meas=ct.tolist(), CQ_meas=[r["CQ"] for r in rows], settings={})
    res["settings"]["b_v2"] = dict(params=CAL["full_fit"]["params"], **summ(solve(g, rows, Polar2().with_(**CAL["full_fit"]["params"]), False), rows, rpm))
    for cfg in CONFIGS:
        f = HERE / f"calib_{cfg}.json"
        if not f.exists():
            continue
        rc = json.load(open(f))
        p = PolarR(**Polar2().as_dict()).with_(**rc["full_fit"]["params"])
        res["settings"][cfg] = dict(params=rc["full_fit"]["params"], **summ(solve(g, rows, p, True), rows, rpm))
        if cfg == main_cfg:
            fr = []
            for fo in rc["folds"]:
                sk = summ(solve(g, rows, PolarR(**Polar2().as_dict()).with_(**fo["params"]), True), rows, rpm)
                fr.append(dict(fold=fo["fold"], CT_mean_abs=sk["CT"]["mean_abs"], CT_mean_signed=sk["CT"]["mean_signed"],
                               CQ_mean_abs=sk["CQ"]["mean_abs"], CQ_mean_signed=sk["CQ"]["mean_signed"], CT_rise=sk["CT_rise_first_last"]))
            res["settings"][cfg]["fold_params_results"] = fr
    # 与 enola_ms1101/results.json 的 (b) 核对
    old = json.load(open(HERE.parent / "enola_ms1101/results.json"))["settings"]["b"]
    res["check_vs_enola_ms1101_b"] = dict(max_abs_diff_CT=float(np.max(np.abs(np.array(old["CT"]) - np.array(res["settings"]["b_v2"]["CT_pred"])))),
                                         max_abs_diff_CQ=float(np.max(np.abs(np.array(old["CQ"]) - np.array(res["settings"]["b_v2"]["CQ_pred"])))))
    (HERE / "ms1101_relift.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"实测 CT 首末升幅 {res['measured_CT_rise_first_last']*100:+.1f}%；(b) 与 enola_ms1101 结果最大差 CT {res['check_vs_enola_ms1101_b']['max_abs_diff_CT']:.1e}、CQ {res['check_vs_enola_ms1101_b']['max_abs_diff_CQ']:.1e}")
    for k, s in res["settings"].items():
        print(f"{k:8s} CT |误差| 中位 {s['CT']['median_abs']*100:5.1f}% 平均 {s['CT']['mean_abs']*100:5.1f}% 带符号 {s['CT']['mean_signed']*100:+6.1f}%"
              f" | CQ 中位 {s['CQ']['median_abs']*100:5.1f}% 平均 {s['CQ']['mean_abs']*100:5.1f}% 带符号 {s['CQ']['mean_signed']*100:+6.1f}%"
              f" | CT 升幅 {s['CT_rise_first_last']*100:+5.1f}% | ≥3000 rpm CT {s['CT_ge3000']['mean_signed']*100:+5.1f}% CQ {s['CQ_ge3000']['mean_signed']*100:+5.1f}%")
    main_s = res["settings"][main_cfg]; b = res["settings"]["b_v2"]
    with open(HERE / "ms1101_relift_rows.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rpm", "CT_meas", "CT_b", "CT_err_b", f"CT_{main_cfg}", f"CT_err_{main_cfg}", "CQ_meas", "CQ_b", "CQ_err_b",
                    f"CQ_{main_cfg}", f"CQ_err_{main_cfg}"])
        for i in o:
            w.writerow([int(rpm[i]), f"{ct[i]:.5f}", f"{b['CT_pred'][i]:.5f}", f"{b['CT_err'][i]:+.4f}", f"{main_s['CT_pred'][i]:.5f}",
                        f"{main_s['CT_err'][i]:+.4f}", f"{rows[i]['CQ']:.6f}", f"{b['CQ_pred'][i]:.6f}", f"{b['CQ_err'][i]:+.4f}",
                        f"{main_s['CQ_pred'][i]:.6f}", f"{main_s['CQ_err'][i]:+.4f}"])
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, key, meas in ((axs[0], "CT", ct), (axs[1], "CQ", np.array([r["CQ"] for r in rows]))):
        ax.plot(rpm[o], meas[o], "ko", ms=4, label="实测（ρ = 1.2 重算）")
        ax.plot(rpm[o], np.array(b[f"{key}_pred"])[o], "C0-", label="(b) 第二版 full_fit")
        ax.plot(rpm[o], np.array(main_s[f"{key}_pred"])[o], "C1-", label=f"升力随雷诺数 {main_cfg} full_fit")
        ax.set_xlabel("转速 (rpm)"); ax.set_ylabel(key); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle("T-Motor MS1101 静态：第二版与附着流升力随雷诺数变化的标定参数")
    fig.tight_layout(); fig.savefig(HERE / "ms1101_ct_cq_vs_rpm.png", dpi=130)


if __name__ == "__main__":
    main(sys.argv[1])
