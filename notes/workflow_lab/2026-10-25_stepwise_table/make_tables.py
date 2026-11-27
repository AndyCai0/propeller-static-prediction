"""由 result.json 生成 tables.md 与 steps.png。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "result.json").read_text())
STEPS = [s["step"] for s in R["steps"]]
ADD = {"S0": "基本模型（轴向诱导、阻力不随 Re、升力截在 CLmax）", "S1": "+ 切向诱导", "S2": "+ 阻力的雷诺数修正",
       "S3": "+ Viterna 失速后外推", "S4": "+ Snel 失速延迟", "S5": "+ CLmax 随雷诺数", "S6": "+ 零升迎角随雷诺数（q）"}
pc = lambda x: f"{100 * x:.1f}%"  # noqa: E731
sp = lambda x: f"{100 * x:+.1f}%"  # noqa: E731


def iqr(s):
    return f"{100 * s['median']:.1f}%（{100 * s['q1']:.1f}–{100 * s['q3']:.1f}）"


def delta(cur, prev, t):
    if cur is None or prev is None:
        return "—"
    return f"{100 * (cur[t]['median'] - prev[t]['median']):+.1f}"


def get(block, s, kind):
    return R[block].get(s, {}).get(kind)


def full_table(block, kind, steps, n):
    L = ["| 步骤 | 加的修正 | CT 误差中位（Q1–Q3） | ΔCT（点） | CQ 误差中位（Q1–Q3） | ΔCQ（点） | CT 偏差中位 | CQ 偏差中位 | CT 偏差与直径相关 | 桨内 d lnCT/d ln rpm 中位 | CT ≤10% 支数 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    prev = None
    for s in steps:
        x = get(block, s, kind)
        if x is None:
            L.append(f"| {s} | {ADD[s]} | 未做 | | | | | | | | |"); prev = None; continue
        L.append(f"| {s} | {ADD[s]} | {iqr(x['CT'])} | {delta(x, prev, 'CT')} | {iqr(x['CQ'])} | {delta(x, prev, 'CQ')} | "
                 f"{sp(x['CT']['bias_median'])} | {sp(x['CQ']['bias_median'])} | {x['CT']['bias_corr_D']:+.2f} | "
                 f"{x['slope_pred_median']:+.3f} | {x['CT']['n_within_10pct']}/{n} |")
        prev = x
    return L


def main():
    a = R["apc76"]; u = R["uiuc117"]
    meas = a["S0"]["uncal"]["slope_meas_median"]; meas_u = u["S0"]["uncal"]["slope_meas_median"]
    L = ["# 逐步加修正汇总表", "",
         "误差 = 每支桨在它全部实测转速点上的 |相对误差| 平均，再对桨取中位（括号内为四分位 Q1–Q3）。偏差 = 每支桨带符号相对误差的平均，再取中位。",
         "Δ = 本步减上一步，单位为百分点，负数表示误差下降。“CT 偏差与直径相关”是每支桨 CT 带符号平均误差与直径的皮尔逊相关系数。",
         f"“桨内 d lnCT/d ln rpm”是每支桨内 ln CT预测 对 ln rpm 的最小二乘斜率，再取中位；同一批桨的实测中位：76 支 APC {meas:+.3f}，117 支 UIUC {meas_u:+.3f}。", "",
         "## 表 1  76 支 APC 桨：CT、CQ 误差中位逐步变化（不标定与标定并列）", "",
         "| 步骤 | 加的修正 | CT 不标定 | Δ | CT 标定（5 折留出） | Δ | CQ 不标定 | Δ | CQ 标定（5 折留出） | Δ |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    pu = pc_ = None
    for s in STEPS:
        xu, xc = get("apc76", s, "uncal"), get("apc76", s, "cal")
        cu = pc(xu["CT"]["median"]) if s != "S6" else f"{pc(xu['CT']['median'])}（= S5）"
        qu = pc(xu["CQ"]["median"]) if s != "S6" else f"{pc(xu['CQ']['median'])}（= S5）"
        L.append(f"| {s} | {ADD[s]} | {cu} | {delta(xu, pu, 'CT')} | {pc(xc['CT']['median']) if xc else '未做'} | {delta(xc, pc_, 'CT')} | "
                 f"{qu} | {delta(xu, pu, 'CQ')} | {pc(xc['CQ']['median']) if xc else '未做'} | {delta(xc, pc_, 'CQ')} |")
        pu, pc_ = xu, xc
    L += ["", "S6 不标定时 q = 0，与 S5 完全相同；这一行只有标定列有意义。", "",
          "## 表 2  76 支 APC 桨，不标定（QPROP 示例参数；S0、S1 的 REexp = 0）", ""]
    L += full_table("apc76", "uncal", STEPS[:6], 76)
    L += ["", "## 表 3  76 支 APC 桨，标定（按桨分组 5 折留出）", ""]
    L += full_table("apc76", "cal", STEPS, 76)
    L += ["", "### 表 3b  标定参数（76 支一起标定的值；括号内为 5 折范围）与函数计算次数", "",
          "| 步骤 | 来源文件 | CLmax | CD0 | CL0 | CDmax | 其它 | 目标函数 J（全样本） | 函数计算次数：全样本 / 各折 | 上限 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for s in STEPS:
        c = get("apc76", s, "cal")
        if c is None:
            L.append(f"| {s} | 未做 | | | | | | | | |"); continue
        fp, rg = c["full_fit_params"], c["fold_params_range"]
        f = lambda k, d=4: f"{fp[k]:.{d}f}（{rg[k][0]:.{d}f}–{rg[k][1]:.{d}f}）"  # noqa: E731
        other = f"q {fp['re_q']:.2f}°（{rg['re_q'][0]:.2f}–{rg['re_q'][1]:.2f}）" if "re_q" in fp else "—"
        L.append(f"| {s} | `{c['source']}` | {f('CLmax', 3)} | {f('CD0')} | {f('CL0', 3)} | {f('CDmax', 3)} | {other} | "
                 f"{c['full_fit_J']:.4f} | {c['nfev']['full']} / {', '.join(map(str, c['nfev']['folds']))} | {c['maxfev']} |")
    L += ["", f"## 表 4  117 支 UIUC 实测几何桨（10-13 几何分层 T2 档，{R['uiuc117_n_rows']} 个转速点），不标定", ""]
    L += full_table("uiuc117", "uncal", STEPS[:6], 117)
    L += ["", f"核对：S5 在 117 支上 CT {pc(u['S5']['uncal']['CT']['median'])}、CQ {pc(u['S5']['uncal']['CQ']['median'])}；"
          f"10-13 results_T2.json 不标定 CT {pc(R['uiuc117_check_vs_results_T2']['CT'])}、CQ {pc(R['uiuc117_check_vs_results_T2']['CQ'])}。"]
    (HERE / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    # 图
    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    x = list(range(len(STEPS)))
    series = [("76 支 APC，不标定", "apc76", "uncal", "#2a78d6", "-", "o", STEPS[:6]),
              ("76 支 APC，标定（5 折留出）", "apc76", "cal", "#eb6834", "-", "s", STEPS),
              ("117 支 UIUC 实测几何，不标定", "uiuc117", "uncal", "#1baf7a", "--", "^", STEPS[:6])]
    for ax, t in zip(axes, ("CT", "CQ")):
        for lab, blk, kind, col, ls, mk, st in series:
            xs = [STEPS.index(s) for s in st if get(blk, s, kind)]
            ys = [100 * get(blk, s, kind)[t]["median"] for s in st if get(blk, s, kind)]
            ax.plot(xs, ys, ls, color=col, marker=mk, ms=7, lw=2, label=lab)
        ax.set_xticks(x); ax.set_xticklabels(STEPS)
        ax.set_title(f"C_{t[1]} 误差中位（每桨各转速 |相对误差| 平均，再对桨取中位）", fontsize=10)
        ax.set_ylabel("%"); ax.grid(axis="y", color="#dddddd", lw=0.8); ax.set_ylim(bottom=0)
        for sname in ("top", "right"):
            ax.spines[sname].set_visible(False)
    axes[0].legend(fontsize=9, frameon=False, loc="lower left")
    fig.text(0.5, 0.005, "S0 基本模型 → S1 +切向诱导 → S2 +阻力雷诺数修正（第一版） → S3 +Viterna → S4 +Snel → S5 +CLmax 随 Re（第二版） → S6 +零升迎角随 Re（只有标定）",
             ha="center", fontsize=8.5, color="#52514e")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(HERE / "steps.png", dpi=160)


if __name__ == "__main__":
    main()
