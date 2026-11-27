"""逐项看第二版各修正的贡献（不标定，翼型参数全用第一版默认值），76 支 APC 桨、全部 1,167 行。
另外把 calib_*.json 里的标定结果汇成对比表。输出 ablation.json、summary_tables.md。"""
from __future__ import annotations

import json
from pathlib import Path

from apc_data import load_apc
from bemt_v2 import FULL, V1, Polar2
from calibrate import Data, summarise

HERE = Path(__file__).resolve().parent

ABL = [
    ("第一版（a、e 开；阻力随雷诺数变）", Polar2(), V1),
    ("第一版 − (a) 切向诱导", Polar2(), V1.with_(tangential=False)),
    ("第一版 − (e) 毂损失", Polar2(), V1.with_(hub_loss=False)),
    ("第一版 − 阻力的雷诺数修正（REexp = 0）", Polar2(REexp=0.0), V1),
    ("第一版 + (b) Viterna", Polar2(), V1.with_(viterna=True)),
    ("第一版 + (c) Snel 失速延迟", Polar2(), V1.with_(stall_delay=True)),
    ("第一版 + (d) CLmax 随雷诺数", Polar2(), V1.with_(re_clmax=True)),
    ("第一版 + (b)(c)", Polar2(), V1.with_(viterna=True, stall_delay=True)),
    ("第二版全部（b、c、d 开），不标定", Polar2(), FULL),
    ("第二版全部 − (a) 切向诱导", Polar2(), FULL.with_(tangential=False)),
    ("第二版全部 − (e) 毂损失", Polar2(), FULL.with_(hub_loss=False)),
]


def row(name, s):
    return (f"| {name} | {100 * s['CT']['median']:.1f}% | {100 * s['CT']['mean']:.1f}% | {100 * s['CT']['bias_median']:+.1f}% | "
            f"{100 * s['CQ']['median']:.1f}% | {100 * s['CQ']['mean']:.1f}% | {100 * s['CQ']['bias_median']:+.1f}% | "
            f"{100 * s.get('stalled_fraction_median', float('nan')):.0f}% |")


def main():
    props = load_apc()
    data = Data(props)
    out = []
    lines = ["## 逐项贡献（不标定，76 支，1,167 行）", "",
             "| 配置 | CT 误差中位 | CT 误差平均 | CT 偏差中位 | CQ 误差中位 | CQ 误差平均 | CQ 偏差中位 | 失速站位比例中位 |",
             "|---|---|---|---|---|---|---|---|"]
    for name, p, opt in ABL:
        s = summarise(data.prop_errors(p, opt))
        out.append(dict(name=name, options=opt.__dict__, polar=p.as_dict(), summary=s))
        lines.append(row(name, s))
        print(lines[-1], flush=True)
    (HERE / "ablation.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    # 标定结果
    lines += ["", "## 标定对比（误差 = 每支桨内各转速 |相对误差| 的平均，再对 76 支汇总）", "",
              "| 配置 | 数据 | CT 中位 | CT 平均 | CT 10/50/90 分位 | CT 偏差中位 | CQ 中位 | CQ 平均 | CQ 10/50/90 分位 | CQ 偏差中位 | CT ≤10% 桨数 | CQ ≤10% 桨数 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def r2(name, kind, s):
        f = lambda t: f"{100 * s[t]['p10']:.1f} / {100 * s[t]['p50']:.1f} / {100 * s[t]['p90']:.1f}%"  # noqa: E731
        return (f"| {name} | {kind} | {100 * s['CT']['median']:.1f}% | {100 * s['CT']['mean']:.1f}% | {f('CT')} | {100 * s['CT']['bias_median']:+.1f}% | "
                f"{100 * s['CQ']['median']:.1f}% | {100 * s['CQ']['mean']:.1f}% | {f('CQ')} | {100 * s['CQ']['bias_median']:+.1f}% | "
                f"{s['CT']['n_within_10pct']}/76 | {s['CQ']['n_within_10pct']}/76 |")
    lines.append(r2("第一版原样", "全部（未标定）", out[0]["summary"]))
    lines.append(r2("第二版不标定", "全部（未标定）", out[8]["summary"]))
    for cfg in ("v1_4p", "v2_2p", "v2_4p", "v2L_4p", "v2R_4p"):
        f = HERE / f"calib_{cfg}.json"
        if not f.exists():
            lines.append(f"| {cfg} | 未完成 | | | | | | | | | | |")
            continue
        c = json.loads(f.read_text())
        lines.append(r2(cfg, "样本内（76 支一起标定）", c["full_fit"]["in_sample"]))
        lines.append(r2(cfg, "留出集（5 折）", c["cv_held_out"]))
        lines.append(f"| {cfg} 参数（76 支一起） | {json.dumps({k: round(v, 4) for k, v in c['full_fit']['params'].items()})} | | | | | | | | | | |")
    (HERE / "summary_tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-12:]))


if __name__ == "__main__":
    main()
