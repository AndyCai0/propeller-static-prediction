"""叶尖损失强度单独变化时，每支桨的 CT 偏差能动多少、每支桨"想要"的 k 是否随直径变（诊断，不标定）。

做法：翼型参数固定为已有标定结果里各折的参数（第二版 calib_v2_4p.json；all5_q 用 re_lift/calib_all5_q.json），
每支桨用它所在那一折的参数（该折参数没有用这支桨标定），只把 Prandtl 指数里的系数 k 换成网格上的值，另加"不计叶尖损失"；
对每支桨的全部实测转速行求 CT、CQ。然后：
  - 各 k 下的留出集 CT 偏差：76 支与薄电动内与直径的相关、薄电动三档均值；
  - 每支桨的 k_opt：使该桨目标函数（桨内 [ln(CT预测/实测)]² + [ln(CQ预测/实测)]² 的平均）最小的网格值，
    以及使该桨 CT 偏差绝对值最小的网格值 k_ct；这一步用到该桨自己的实测，是样本内的诊断，不是预测；
  - 每支桨在 k = 0.1 与不计叶尖损失之间 CT 偏差的变化幅度（叶尖损失这一项能动多少）。
输出 kscan.json、kscan_props.csv、kscan.png。"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
P = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(P)); sys.path.insert(0, str(P / "re_lift"))
from apc_data import load_apc  # noqa: E402
from bemt_v2 import FULL, Polar2  # noqa: E402
from calibrate import make_folds  # noqa: E402
from relift import patched  # noqa: E402
from tiploss import PolarT, TBatch  # noqa: E402

KS = [0.1, 0.15, 0.2, 0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 3.0, 5.0, 10.0]
LAB = [f"k={k:g}" for k in KS] + ["none"]
props = load_apc()
names = [p["prop"] for p in props]
folds = make_folds(props)
D = np.array([p["D_in"] for p in props]); SER = np.array([p["series"] for p in props]); TE = SER == "Thin Electric"
cases, pid = [], []
for i, p in enumerate(props):
    for r in p["rows"]:
        cases.append(dict(**p["geom"], rpm=r["rpm"])); pid.append(i)
pid = np.array(pid)
meas = np.array([[r["CT"], r["CQ"]] for p in props for r in p["rows"]])
b = TBatch(cases)
fold_of_row = np.array([folds[names[i]] for i in pid])
vol = json.loads((HERE / "volume_check.json").read_text())["volume_by_prop"] if (HERE / "volume_check.json").exists() else {}
V = np.array([vol.get(n, "") for n in names])


def bins(v, m):
    return {lab: float(v[m & f].mean()) for lab, f in (("8-10", D <= 10), ("11-12", (D > 10) & (D < 13)), ("13-21", D >= 13))}


def corr(a, c):
    return float(np.corrcoef(a, c)[0, 1])


out = {"ks": KS}
per = {}
for base, jf, relift in (("v2_4p", P / "calib_v2_4p.json", False), ("all5_q", P / "re_lift" / "calib_all5_q.json", True)):
    J = json.loads(jf.read_text())
    ct = np.zeros((len(LAB), len(pid))); cq = np.zeros_like(ct)
    ctx = patched() if relift else None
    if ctx:
        ctx.__enter__()
    try:
        for fo in J["folds"]:
            pp = PolarT(**Polar2().as_dict()).with_(**fo["params"])
            m = fold_of_row == fo["fold"]
            for j, lab in enumerate(LAB):
                q = pp.with_(tip_model="none") if lab == "none" else pp.with_(tip_k=KS[j])
                o = b.solve(q, FULL)
                ct[j, m] = o["CT"][m]; cq[j, m] = o["CQ"][m]
    finally:
        if ctx:
            ctx.__exit__(None, None, None)
    et = ct / meas[None, :, 0] - 1
    jrow = np.log(ct / meas[None, :, 0]) ** 2 + np.log(cq / meas[None, :, 1]) ** 2
    cnt = np.bincount(pid)
    bias = np.array([np.bincount(pid, weights=et[j]) / cnt for j in range(len(LAB))])       # (设置, 桨)
    Jp = np.array([np.bincount(pid, weights=jrow[j]) / cnt for j in range(len(LAB))])
    kgrid = np.array(KS + [np.inf])
    k_opt = kgrid[np.argmin(Jp, axis=0)]; k_ct = kgrid[np.argmin(np.abs(bias), axis=0)]
    i1 = LAB.index("k=1")
    lever = bias[LAB.index("none")] - bias[0]
    o = dict(by_setting={lab: dict(CT_bias_median=float(np.median(bias[j])), r_D_all=corr(bias[j], D), r_D_TE=corr(bias[j][TE], D[TE]),
                                   TE_bins=bins(bias[j], TE), J_mean=float(Jp[j].mean())) for j, lab in enumerate(LAB)},
             check_k1_equals_heldout=None,
             k_opt_TE=dict(values_by_prop={names[i]: float(k_opt[i]) for i in np.where(TE)[0]},
                           spearman_with_D=float(spearmanr(np.minimum(k_opt[TE], 1e3), D[TE])[0]),
                           median_by_bin={lab: float(np.median(k_opt[TE & f])) for lab, f in (("8-10", D <= 10), ("11-12", (D > 10) & (D < 13)), ("13-21", D >= 13))},
                           n_at_lower_bound=int((k_opt[TE] == KS[0]).sum()), n_none=int(np.isinf(k_opt[TE]).sum())),
             k_ct_TE=dict(median_by_bin={lab: float(np.median(k_ct[TE & f])) for lab, f in (("8-10", D <= 10), ("11-12", (D > 10) & (D < 13)), ("13-21", D >= 13))},
                          n_at_lower_bound=int((k_ct[TE] == KS[0]).sum()), n_none=int(np.isinf(k_ct[TE]).sum())),
             lever_TE=dict(median=float(np.median(lever[TE])), min=float(lever[TE].min()), max=float(lever[TE].max()),
                           corr_with_D=corr(lever[TE], D[TE])),
             lever_all=dict(median=float(np.median(lever)), min=float(lever.min()), max=float(lever.max())))
    # 与已有留出集偏差核对（k = 1 应与 _props.csv 的 CT_bias_heldout 相同，后者保留 5 位小数）
    pf = P / ("calib_v2_4p_props.csv" if base == "v2_4p" else "re_lift/calib_all5_q_props.csv")
    rows = {r["prop"]: r for r in csv.DictReader(open(pf))}
    old = np.array([float(rows[n]["CT_bias_heldout"]) for n in names])
    o["check_k1_equals_heldout"] = float(np.max(np.abs(bias[i1] - old)))
    # 薄电动内按卷号
    if vol:
        o["k_opt_TE_by_volume"] = {v: dict(n=int((TE & (V == v)).sum()), median=float(np.median(k_opt[TE & (V == v)])),
                                          n_none=int(np.isinf(k_opt[TE & (V == v)]).sum()), n_le_0p5=int((k_opt[TE & (V == v)] <= 0.5).sum()),
                                          spearman_with_D=float(spearmanr(np.minimum(k_opt[TE & (V == v)], 1e3), D[TE & (V == v)])[0]))
                                   for v in sorted(set(V[TE]))}
        o["TE_by_volume_k1_vs_none"] = {v: dict(n=int((TE & (V == v)).sum()), bias_k1=float(bias[i1][TE & (V == v)].mean()),
                                                bias_none=float(bias[LAB.index('none')][TE & (V == v)].mean()),
                                                bias_k01=float(bias[0][TE & (V == v)].mean()))
                                         for v in sorted(set(V[TE]))}
    out[base] = o
    per[base] = dict(bias=bias, k_opt=k_opt, k_ct=k_ct, lever=lever)
    print(f"== {base}：k = 1 与已有留出集偏差最大差 {o['check_k1_equals_heldout']:.1e}（后者 5 位小数）")
    for lab, s in o["by_setting"].items():
        tb = s["TE_bins"]
        print(f"  {lab:<7} 偏差中位 {100*s['CT_bias_median']:+5.1f}%  r(D) 全体 {s['r_D_all']:+.2f} 薄电动 {s['r_D_TE']:+.2f}  "
              f"薄电动档 {100*tb['8-10']:+5.1f} / {100*tb['11-12']:+5.1f} / {100*tb['13-21']:+5.1f}%  桨平均目标函数 {s['J_mean']:.4f}")
    print(f"  薄电动 k_opt 分档中位 {o['k_opt_TE']['median_by_bin']}，在下限 0.1 的 {o['k_opt_TE']['n_at_lower_bound']} 支，"
          f"取不计叶尖损失的 {o['k_opt_TE']['n_none']} 支；与直径的秩相关 {o['k_opt_TE']['spearman_with_D']:+.2f}")
    print(f"  薄电动 k_ct 分档中位 {o['k_ct_TE']['median_by_bin']}，在下限 {o['k_ct_TE']['n_at_lower_bound']} 支，不计 {o['k_ct_TE']['n_none']} 支")
    print(f"  CT 偏差能动的幅度（不计叶尖损失 − k 0.1）：薄电动中位 {100*o['lever_TE']['median']:+.1f} 个百分点"
          f"（{100*o['lever_TE']['min']:+.1f} 到 {100*o['lever_TE']['max']:+.1f}），与直径相关 {o['lever_TE']['corr_with_D']:+.2f}")
    if vol:
        for v, s in o["k_opt_TE_by_volume"].items():
            print(f"  薄电动 {v}（{s['n']} 支）：k_opt 中位 {s['median']:g}，取不计叶尖损失 {s['n_none']} 支，k ≤ 0.5 的 {s['n_le_0p5']} 支，卷内与直径秩相关 {s['spearman_with_D']:+.2f}")
        for v, s in o["TE_by_volume_k1_vs_none"].items():
            print(f"  薄电动 {v}（{s['n']} 支）：偏差均值 k 0.1 {100*s['bias_k01']:+.1f}%，k 1 {100*s['bias_k1']:+.1f}%，不计 {100*s['bias_none']:+.1f}%")
(HERE / "kscan.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
with open(HERE / "kscan_props.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["prop", "series", "D_in", "volume"] + [f"{bs}_CTbias_{lab}" for bs in per for lab in LAB] + [f"{bs}_{k}" for bs in per for k in ("k_opt", "k_ct")])
    for i, p in enumerate(props):
        w.writerow([p["prop"], p["series"], p["D_in"], V[i]] + [f"{per[bs]['bias'][j, i]:.5f}" for bs in per for j in range(len(LAB))]
                   + [f"{per[bs][k][i]:g}" for bs in per for k in ("k_opt", "k_ct")])

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import cm  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
norm = Normalize(vmin=8, vmax=21); cmap = cm.viridis
xk = np.array(KS + [20.0])
fig, axs = plt.subplots(2, 2, figsize=(12, 9.5), dpi=130)
fig.subplots_adjust(hspace=0.45)
for row, bs in enumerate(per):
    for i in np.where(TE)[0]:
        ls = "--" if V[i] == "volume-4" else "-"
        axs[row, 0].plot(xk, 100 * per[bs]["bias"][:, i], ls, color=cmap(norm(D[i])), lw=0.9)
    axs[row, 0].set_xscale("log"); axs[row, 0].axhline(0, color="#444", lw=0.8); axs[row, 0].axvline(1, color="#999", lw=0.8)
    axs[row, 0].set_xticks(xk); axs[row, 0].set_xticklabels([f"{k:g}" for k in KS] + ["none"], fontsize=7, rotation=45)
    axs[row, 0].set_xlabel("k (Prandtl exponent factor); 'none' = no tip loss"); axs[row, 0].set_ylabel(f"{bs}: held-out CT bias, %")
    axs[row, 0].set_title("Thin Electric props (solid: UIUC volume-1, dashed: volume-4), colour = diameter", fontsize=8)
    kk = np.minimum(per[bs]["k_opt"], 20.0)
    for v, mk in (("volume-1", "o"), ("volume-4", "s")):
        m = TE & (V == v)
        axs[row, 1].scatter(D[m], kk[m], marker=mk, s=18, label=f"Thin Electric {v}")
    axs[row, 1].set_yscale("log"); axs[row, 1].set_yticks(xk); axs[row, 1].set_yticklabels([f"{k:g}" for k in KS] + ["none"], fontsize=7)
    axs[row, 1].set_xlabel("diameter (in)"); axs[row, 1].set_ylabel(f"{bs}: per-prop best k (grid, in-sample for k)")
    axs[row, 1].legend(frameon=False, fontsize=7); axs[row, 1].grid(alpha=0.25); axs[row, 0].grid(alpha=0.25)
fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=axs[:, 0], label="diameter (in)", shrink=0.8)
fig.suptitle("Tip-loss strength alone: fold parameters fixed, only k varied", fontsize=10)
fig.savefig(HERE / "kscan.png")
