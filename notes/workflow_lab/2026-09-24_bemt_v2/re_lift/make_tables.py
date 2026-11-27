"""由 calib_*.json、diag_re_vs_D.json、ms1101_relift.json 生成报告用的表格（tables.txt）。不做计算，只整理。"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIGS = [("base_v2_4p", "第二版 v2_4p（对照）"), ("fix_m", "(ii) 四参数固定 + 斜率指数 m"), ("fix_q", "(ii) 四参数固定 + 零升迎角 q"),
           ("fix_mq", "(ii) 四参数固定 + m、q"), ("all5_q", "(i) 四参数 + q 一起标"), ("all6_mq", "(i) 四参数 + m、q 一起标"),
           ("all6_qR", "补充：四参数 + q + REexp")]
P = lambda v: f"{v * 100:5.1f}%"  # noqa: E731
S = lambda v: f"{v * 100:+5.1f}%"  # noqa: E731


def main():
    L = []
    have = [(c, n, json.load(open(HERE / f"calib_{c}.json"))) for c, n in CONFIGS if (HERE / f"calib_{c}.json").exists()]
    L.append("表 1  留出集误差（76 支 APC，每支桨先对各转速取 |误差| 平均，再对桨汇总）")
    L.append(f"{'配置':30s} {'CT中位':>7s} {'CT平均':>7s} {'CT90分位':>8s} {'CT偏差中位':>9s} {'CQ中位':>7s} {'CQ平均':>7s} {'CQ90分位':>8s} {'CQ偏差中位':>9s} {'≤10%桨数CT/CQ':>13s}")
    for c, n, d in have:
        h = d["cv_held_out"]
        L.append(f"{n:30s} {P(h['CT']['median']):>7s} {P(h['CT']['mean']):>7s} {P(h['CT']['p90']):>8s} {S(h['CT']['bias_median']):>9s} "
                 f"{P(h['CQ']['median']):>7s} {P(h['CQ']['mean']):>7s} {P(h['CQ']['p90']):>8s} {S(h['CQ']['bias_median']):>9s} "
                 f"{h['CT']['n_within_10pct']:>6d}/{h['CQ']['n_within_10pct']:<3d}")
    L.append("")
    L.append("表 2  留出集偏差随直径（判断标准：CT 偏差与直径的相关系数绝对值降到 0.4 以下，且留出集误差不变差）")
    L.append(f"{'配置':30s} {'CT与D相关':>9s} {'CT与P/D':>8s} {'CQ与D':>7s} {'CQ与P/D':>8s} | {'CT平均偏差 D≤10':>14s} {'11–12':>7s} {'≥13':>7s} | {'CQ平均偏差 D≤10':>14s} {'11–12':>7s} {'≥13':>7s}")
    for c, n, d in have:
        s = d["held_out_bias_structure"]
        bt = s["CT"]["bins"]; bq = s["CQ"]["bins"]
        L.append(f"{n:30s} {s['CT']['corr_with_D']:>+9.2f} {s['CT']['corr_with_P_over_D']:>+8.2f} {s['CQ']['corr_with_D']:>+7.2f} {s['CQ']['corr_with_P_over_D']:>+8.2f} | "
                 f"{S(bt['D<=10']['bias_mean']):>14s} {S(bt['D11-12']['bias_mean']):>7s} {S(bt['D>=13']['bias_mean']):>7s} | "
                 f"{S(bq['D<=10']['bias_mean']):>14s} {S(bq['D11-12']['bias_mean']):>7s} {S(bq['D>=13']['bias_mean']):>7s}")
    L.append(f"  分档桨数：D≤10 {have[0][2]['held_out_bias_structure']['CT']['bins']['D<=10']['n']} 支，11–12 {have[0][2]['held_out_bias_structure']['CT']['bins']['D11-12']['n']} 支，≥13 {have[0][2]['held_out_bias_structure']['CT']['bins']['D>=13']['n']} 支。")
    L.append("  系列内 CT 偏差与直径的相关：")
    for c, n, d in have:
        w = d["held_out_bias_structure"]["CT"]["corr_with_D_within_series"]
        L.append(f"    {n:30s} " + "，".join(f"{k} {v:+.2f}" for k, v in w.items()))
    L.append("")
    L.append("表 3  样本内与留出集、目标函数、APC 桨内 CT 随转速的升幅")
    L.append(f"{'配置':30s} {'J(全样本)':>9s} {'样本内CT中位':>11s} {'留出CT中位':>10s} {'样本内CQ中位':>11s} {'留出CQ中位':>10s} | {'CT升幅 实测中位':>13s} {'留出预测中位':>11s} {'逐桨相关':>8s}")
    for c, n, d in have:
        f = d["full_fit"]; h = d["cv_held_out"]; r = d["held_out_ct_rise_with_rpm"]
        L.append(f"{n:30s} {f['J_fit']:>9.4f} {P(f['in_sample']['CT']['median']):>11s} {P(h['CT']['median']):>10s} {P(f['in_sample']['CQ']['median']):>11s} "
                 f"{P(h['CQ']['median']):>10s} | {P(r['measured_median']):>13s} {P(r['predicted_median']):>11s} {r['corr']:>+8.2f}")
    wp = HERE / "within_prop.json"
    if wp.exists():
        w = json.load(open(wp))
        L.append("")
        L.append(f"表 3b  同一支桨内 CT 随转速（留出集；定义同 polars_diam_bias/rpm_trend.py）。实测 d lnCT / d ln rpm 中位 {w['measured_slope_median']:+.3f}，"
                 f"分档 " + "、".join(f"{k} {v:+.2f}" for k, v in w["measured_slope_by_Dbin"].items()) + "；判断标准：预测中位应在 +0.07 到 +0.20")
        L.append(f"  {'配置':30s} {'预测斜率中位':>10s} {'分档 ≤10/11–12/≥13':>20s} {'在范围内':>6s} {'桨内离散中位':>10s} {'桨间|偏差|中位':>12s} {'误差对ln rpm斜率':>14s} {'斜率逐桨相关':>10s}")
        for c, n in CONFIGS:
            if c in w["configs"]:
                v = w["configs"][c]
                L.append(f"  {n:30s} {v['pred_slope_median']:>+10.3f} {' / '.join(f'{x:+.2f}' for x in v['pred_slope_by_Dbin'].values()):>20s} "
                         f"{'是' if v['in_range_007_020'] else '否':>6s} {P(v['within_scatter_median']):>10s} {P(v['abs_bias_median']):>12s} "
                         f"{v['err_slope_per_lnrpm_median'] * 100:>+11.1f} 点 {v['corr_pred_meas_slope']:>+10.2f}")
    L.append("")
    L.append("表 4  标定出的参数：全样本（括号内为 5 折的范围）；q 单位为度每单位 ln(Re/7万)")
    for c, n, d in have:
        if c == "base_v2_4p":
            continue
        names = d["params"]
        parts = []
        for k in names:
            fv = [f["params"][k] for f in d["folds"]]
            parts.append(f"{k} {d['full_fit']['params'][k]:.4g}（{min(fv):.4g} 到 {max(fv):.4g}）")
        hits = sum(f["hit_maxfev"] for f in d["folds"]) + int(d["full_fit"]["hit_maxfev"])
        nfe = [d["full_fit"]["nfev"]] + [f["nfev"] for f in d["folds"]]
        L.append(f"  {n}：" + "；".join(parts) + f"。函数计算次数 {min(nfe)} 到 {max(nfe)}，到达上限 {hits} 次（共 6 次标定）")
    dg = HERE / "diag_re_vs_D.json"
    if dg.exists():
        g = json.load(open(dg))
        L.append("")
        L.append("表 5  直径与雷诺数（每支桨 0.75R 雷诺数取各转速的几何平均；偏相关为控制另一变量的线性影响后）")
        L.append(f"  每支桨 ln Re75 与直径的相关 {g['corr_D_lnRe75']:+.2f}；桨内最高/最低转速的 Re75 之比中位 {g['Re75_range_within_prop_median']:.2f}；"
                 f"各档 Re75 中位 " + "、".join(f"{k} {v / 1e3:.0f} 千" for k, v in g["Re75_by_Dbin"].items()))
        L.append(f"  {'配置':30s} {'偏差与D':>7s} {'与lnRe75':>8s} {'D|lnRe':>7s} {'lnRe|D':>7s}")
        for c, n in CONFIGS:
            if c in g["configs"]:
                v = g["configs"][c]
                L.append(f"  {n:30s} {v['corr_bias_D']:>+7.2f} {v['corr_bias_lnRe75']:>+8.2f} {v['partial_bias_D_given_lnRe']:>+7.2f} {v['partial_bias_lnRe_given_D']:>+7.2f}")
    qs = HERE / "diag_q_scan.json"
    if qs.exists():
        q = json.load(open(qs))
        L.append("")
        L.append("表 5b  样本内诊断：其余参数取 all5_q 全样本值，只改 q 与 REexp（全部 1,167 行；不是留出集）")
        L.append(f"  {'REexp':>6s} {'q':>6s} {'J':>7s} {'CT中位':>7s} {'CQ中位':>7s} {'CT与D相关':>9s} {'CT平均偏差 ≤10/11–12/≥13':>26s} {'桨内斜率中位':>10s} {'桨内离散':>8s}")
        for r in q["rows"]:
            L.append(f"  {r['REexp']:>+6.1f} {r['re_q']:>+6.2f} {r['J_all_rows']:>7.4f} {P(r['CT_MAPE_median']):>7s} {P(r['CQ_MAPE_median']):>7s} {r['corr_CT_bias_D']:>+9.2f} "
                     f"{' / '.join(S(v) for v in r['CT_bias_mean_bins']):>26s} {r['dlnCT_dlnrpm_pred_median']:>+10.3f} {P(r['within_scatter_median']):>8s}")
    ms = HERE / "ms1101_relift.json"
    if ms.exists():
        m = json.load(open(ms))
        L.append("")
        wms = json.load(open(HERE / "within_prop.json"))["MS1101"] if (HERE / "within_prop.json").exists() else None
        L.append(f"表 6  MS1101 21 个静态点（实测 CT 首末升幅 {S(m['measured_CT_rise_first_last'])}"
                 + (f"，实测 d lnCT / d ln rpm {wms['measured']:+.3f}" if wms else "") + "）")
        L.append(f"  {'设置':30s} {'CT中位':>7s} {'CT平均':>7s} {'CT带符号':>8s} {'CT范围':>17s} {'CQ中位':>7s} {'CQ平均':>7s} {'CQ带符号':>8s} {'CQ范围':>17s} {'CT升幅':>7s} {'≥3000rpm CT/CQ 带符号':>20s}")
        names = dict(CONFIGS); names["b_v2"] = "(b) 第二版 full_fit"
        for k, s in m["settings"].items():
            L.append(f"  {names.get(k, k):30s} {P(s['CT']['median_abs']):>7s} {P(s['CT']['mean_abs']):>7s} {S(s['CT']['mean_signed']):>8s} "
                     f"{S(s['CT']['min'])} 到 {S(s['CT']['max'])} {P(s['CQ']['median_abs']):>7s} {P(s['CQ']['mean_abs']):>7s} {S(s['CQ']['mean_signed']):>8s} "
                     f"{S(s['CQ']['min'])} 到 {S(s['CQ']['max'])} {S(s['CT_rise_first_last']):>7s}   {S(s['CT_ge3000']['mean_signed'])} / {S(s['CQ_ge3000']['mean_signed'])}"
                     + (f"   斜率 {wms['settings'][k]:+.3f}" if wms else ""))
        mc = m["main_config"]
        L.append("")
        L.append(f"表 7  MS1101 逐转速：(b) 第二版与 {mc}（预测值与相对误差）")
        L.append(f"  {'rpm':>5s} {'CT实测':>8s} {'CT (b)':>17s} {'CT ' + mc:>17s} | {'CQ实测':>9s} {'CQ (b)':>19s} {'CQ ' + mc:>19s}")
        import numpy as np
        o = np.argsort(m["rpm"])
        b = m["settings"]["b_v2"]; r = m["settings"][mc]
        for i in o:
            L.append(f"  {m['rpm'][i]:5.0f} {m['CT_meas'][i]:8.5f} {b['CT_pred'][i]:8.5f} ({S(b['CT_err'][i])}) {r['CT_pred'][i]:8.5f} ({S(r['CT_err'][i])}) | "
                     f"{m['CQ_meas'][i]:9.6f} {b['CQ_pred'][i]:9.6f} ({S(b['CQ_err'][i])}) {r['CQ_pred'][i]:9.6f} ({S(r['CQ_err'][i])})")
        if "fold_params_results" in r:
            L.append(f"  {mc} 各折参数：" + "；".join(f"第 {f['fold'] + 1} 折 CT {P(f['CT_mean_abs'])}（{S(f['CT_mean_signed'])}）CQ {P(f['CQ_mean_abs'])}（{S(f['CQ_mean_signed'])}）升幅 {S(f['CT_rise'])}"
                                                   for f in r["fold_params_results"]))
    (HERE / "tables.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
