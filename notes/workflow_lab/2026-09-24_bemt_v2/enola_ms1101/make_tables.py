"""由 results.json 生成报告用的文字表格（tables.txt），避免手抄数字出错。"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
r = json.load(open(HERE / "results.json"))
S = r["settings"]
rows = [line.split(",") for line in open(HERE / "results_rows.csv").read().strip().splitlines()]
hdr, data = rows[0], rows[1:]
col = {h: i for i, h in enumerate(hdr)}
order = sorted(range(len(data)), key=lambda i: float(data[i][0]))
out = []
P = lambda x: f"{100 * x:.1f}%"  # noqa: E731
S_ = lambda x: f"{100 * x:+.1f}%"  # noqa: E731

out.append("表 A  汇总：21 个静态点（误差 = 预测/实测 − 1；实测按 ρ = 1.2 由推力、扭矩重算）")
out.append(f"{'设置':<26}{'CT |误差|中位':>12}{'CT |误差|平均':>12}{'CT 带符号平均':>12}{'CT 范围':>18}"
           f"{'CQ |误差|中位':>12}{'CQ |误差|平均':>12}{'CQ 带符号平均':>12}{'CQ 范围':>18}")
for k in ("a", "b", "c0", "c1"):
    e = S[k]["errors"]
    out.append(f"{S[k]['label']:<26}{P(e['CT']['median_abs']):>12}{P(e['CT']['mean_abs']):>12}{S_(e['CT']['mean_signed']):>12}"
               f"{S_(e['CT']['min']) + ' 到 ' + S_(e['CT']['max']):>18}"
               f"{P(e['CQ']['median_abs']):>12}{P(e['CQ']['mean_abs']):>12}{S_(e['CQ']['mean_signed']):>12}"
               f"{S_(e['CQ']['min']) + ' 到 ' + S_(e['CQ']['max']):>18}")
h = r["apc_held_out"]
out.append(f"{'APC 留出集（76 支桨）':<26}{P(h['CT']['median']):>12}{P(h['CT']['mean']):>12}{S_(h['CT']['bias_median']):>12}{'':>18}"
           f"{P(h['CQ']['median']):>12}{P(h['CQ']['mean']):>12}{S_(h['CQ']['bias_median']):>12}")
out.append("  APC 一行：每支桨先对各转速取 |误差| 平均，再对 76 支桨取中位、平均；带符号一栏是偏差中位。"
           f"APC CT 10/50/90 分位 {P(h['CT']['p10'])} / {P(h['CT']['p50'])} / {P(h['CT']['p90'])}，"
           f"CQ {P(h['CQ']['p10'])} / {P(h['CQ']['p50'])} / {P(h['CQ']['p90'])}。")
out.append("  MS1101 的\"|误差|平均\"与 APC 每支桨的误差是同一种量。")
out.append("")
out.append("表 A2  子集与口径变化（|误差|平均，括号内为带符号平均）")
out.append(f"{'设置':<26}{'转速 ≥ 3000（' + str(S['a']['errors_rpm_ge_3000']['CT']['n']) + ' 点）CT':>24}{'CQ':>18}{'去掉 2770 rpm CT':>20}{'CQ':>18}{'用文件 CT、CP 列 CT':>22}{'CQ':>18}")
for k in ("a", "b", "c0", "c1"):
    a, b, c = S[k]["errors_rpm_ge_3000"], S[k]["errors_without_2770"], S[k]["errors_vs_file_columns"]
    f = lambda e, t: f"{P(e[t]['mean_abs'])} ({S_(e[t]['mean_signed'])})"  # noqa: E731
    out.append(f"{S[k]['label']:<26}{f(a, 'CT'):>24}{f(a, 'CQ'):>18}{f(b, 'CT'):>20}{f(b, 'CQ'):>18}{f(c, 'CT'):>22}{f(c, 'CQ'):>18}")
out.append("")
for t, mcol in (("CT", "CT_meas"), ("CQ", "CQ_meas")):
    out.append(f"表 B-{t}  逐转速 {t}：预测值（相对误差）")
    out.append(f"{'rpm':>6}{'实测':>10}{'(a) 未标定':>22}{'(b) APC 标定':>22}{'(c0) 自带极曲线':>22}{'(c1) +Snel':>22}{'0.75R Re（c0）':>16}")
    for i in order:
        d = data[i]
        line = f"{d[col['rpm']]:>6}{float(d[col[mcol]]):>10.{5 if t == 'CT' else 6}f}"
        for k in ("a", "b", "c0", "c1"):
            v = float(d[col[f'{t}_{k}']]); e = float(d[col[f'{t}_err_{k}']])
            line += f"{v:>12.{5 if t == 'CT' else 6}f} ({100 * e:+6.1f}%)"
        line += f"{float(d[col['Re_075_c0']]):>16.0f}"
        out.append(line)
    out.append("")
# 敏感性
out.append("表 C  敏感性（21 点 |误差| 平均，括号内为带符号平均）")
for k, v in r["sensitivity"].items():
    e = v["errors"]
    out.append(f"  {v['label']:<48} CT {P(e['CT']['mean_abs']):>6} ({S_(e['CT']['mean_signed'])})   CQ {P(e['CQ']['mean_abs']):>6} ({S_(e['CQ']['mean_signed'])})")
out.append("")
out.append("表 D  (b) 换用 5 折各自的参数（MS1101 不在任何一折里）")
for f in S["b"]["fold_params_results"]:
    out.append(f"  第 {f['fold'] + 1} 折参数：CT |误差|平均 {P(f['CT_mean_abs'])}（{S_(f['CT_mean_signed'])}），中位 {P(f['CT_median_abs'])}；"
               f"CQ |误差|平均 {P(f['CQ_mean_abs'])}（{S_(f['CQ_mean_signed'])}），中位 {P(f['CQ_median_abs'])}")
out.append("")
fm = r["figure_of_merit"]; o = np.argsort(fm["rpm"])
out.append("表 E  悬停品质因数 FM = CT^1.5 / (√2·CP)")
out.append(f"{'rpm':>6}" + "".join(f"{k:>10}" for k in ("实测", "(a)", "(b)", "(c0)", "(c1)")))
for i in o:
    out.append(f"{fm['rpm'][i]:>6.0f}" + "".join(f"{fm[k][i]:>10.3f}" for k in ("measured", "a", "b", "c0", "c1")))
out.append("")
out.append("表 F  数据集自带 CFD 与实测（实测按 CT、CQ 随转速线性插值，不含 2770 rpm 行；只比实测转速范围内的点）")
out.append(f"{'文件':<30}{'rpm':>6}{'推力 CFD/实测':>14}{'扭矩 CFD/实测':>14}{'FM(ρ=1.2)':>12}")
for c in r["dataset_cfd_vs_exp"]:
    out.append(f"{c['file']:<30}{c['rpm']:>6.0f}{c['T_ratio']:>14.3f}{c['Q_ratio']:>14.3f}{c['FM_cfd_rho1.2']:>12.3f}")
out.append("")
out.append("表 G  求解诊断")
for k in ("a", "b", "c0", "c1"):
    d = S[k]["diagnostics"]
    s = f"  {S[k]['label']}：收敛 {d['converged_fraction']:.3f}；迎角范围 " + "，".join(
        f"{n} {d['alpha_deg_' + n][0]:.1f}°–{d['alpha_deg_' + n][1]:.1f}°" for n in ("0.15-0.30", "0.30-0.60", "0.60-0.90", "0.90-1.00"))
    s += f"；失速站位比例（按转速）{min(d['stalled_fraction_by_rpm']):.2f}–{max(d['stalled_fraction_by_rpm']):.2f}"
    if "Re_outside_table_fraction" in d:
        s += (f"；雷诺数超出表范围的站位 {d['Re_outside_table_fraction']:.2f}（最低转速 {max(d['Re_outside_table_fraction_by_rpm']):.2f}，"
              f"最高转速 {min(d['Re_outside_table_fraction_by_rpm']):.2f}）；超过表中 cl 峰值迎角的站位 {d['alpha_above_table_peak_fraction']:.2f}")
    out.append(s)
out.append(f"  多根检查（400 点细分）：{r['multiple_root_check']}")
(HERE / "tables.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
