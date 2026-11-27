"""几何分层实验：同一个叶素动量程序（2026-09-24 第二版）、同一份 UIUC 静态实测做标准答案，只换几何输入，看误差怎么变。

四档几何（117 支两叶桨，UIUC 第 1、2 卷里同时有实测几何与静态实测、名字里有直径与螺距的）：
  T0  只有目录：通用弦长曲线（训练折各桨 c/R 平均）+ 螺距换算桨叶角 β = atan(P / 2πr)
  T1c 实测弦长 + 螺距换算桨叶角
  T1b 通用弦长 + 实测桨叶角
  T2  实测弦长 + 实测桨叶角（UIUC 量的）
每档都算不标定（默认翼型参数）与按桨分 5 折交叉验证标定 4 个翼型参数（CLmax、CD0、CL0、CDmax，与 calib v2_4p 相同）的留出集误差。
折的划分按厂商系列分层、种子 2026，四档共用同一划分；通用弦长只用训练折的桨算，不看留出桨。

第五档（31 支同时有 APC 设计几何 PE0 的桨）：APC 设计几何 vs UIUC 实测几何，用 9-24 在 76 支 APC 上按 APC 几何标定的留出参数（每支取它所在折的参数）各算一遍，
再附 T2 在 117 支上 5 折标定的留出结果。

排除的 10 支：cfnq_45p1/p2/t1/t2（Crazyflie 1.85 in，螺距不明）、nr640_5_15deg、nr640_9_15deg（变距桨，螺距不明）、union_u80（螺距不明）、
pl_triturbo（三叶、螺距不明）、mit_4.3x3.5、mit_5x4（Micro Invent 三叶）。gwsdd_9x5 两卷各有一份相同的几何文件，取第 1 卷。
叶片数全按 2（第 1 卷全是两叶桨；第 2 卷保留的都列在两叶之下）。
用法：python3 run_tiers.py [tier ...]，不带参数跑全部。输出 results_<tier>.json、props_<tier>.csv、apc31.json/csv。
"""
from __future__ import annotations

import csv
import glob
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
V2 = REPO / "notes/workflow_lab/2026-09-24_bemt_v2"
UIUC = REPO / "notes/datasets/UIUC_propDB/UIUC-propDB"
sys.path.insert(0, str(V2))
from bemt_v2 import FULL, Polar2  # noqa: E402
from calibrate import PAR, Data, fit, summarise, FIT_ROWS_PER_PROP, N_FOLDS, SEED  # noqa: E402
import apc_data  # noqa: E402
from run_apc import static_rows  # noqa: E402

IN = 0.0254
PARAMS = ["CLmax", "CD0", "CL0", "CDmax"]
EXCLUDE = {"cfnq_45p1", "cfnq_45p2", "cfnq_45t1", "cfnq_45t2", "nr640_5_15deg", "nr640_9_15deg", "union_u80",
           "pl_triturbo", "mit_4.3x3.5", "mit_5x4"}
TIERS = {"T0": ("generic", "pitch"), "T1c": ("meas", "pitch"), "T1b": ("generic", "meas"), "T2": ("meas", "meas")}


def parse_name(n):
    parts = n.split("_")
    if len(parts) < 2:
        return None
    fam, size = parts[0], parts[1]
    m = re.match(r"^(\d+(?:\.\d+)?)x(\d+(?:\.\d+)?)$", size)
    if not m:
        return None
    D, P = float(m.group(1)), float(m.group(2))
    if fam in ("ef", "kpf", "pl", "vp"):      # 名字里是毫米
        D, P = D / 25.4, P / 25.4
    return fam, D, P


def load_uiuc():
    geoms = {}
    for p in sorted(glob.glob(str(UIUC / "volume-*/data/*_geom.txt"))):
        geoms.setdefault(os.path.basename(p)[:-9], p)        # 重名取第 1 卷
    out = []
    for n, path in sorted(geoms.items()):
        if n in EXCLUDE:
            continue
        pr = parse_name(n)
        rows = static_rows(n)
        if pr is None or not rows:
            continue
        fam, D, P = pr
        a = np.loadtxt(path, skiprows=1)
        assert a.shape[1] == 3 and abs(a[0, 0] - 0.15) < 1e-9 and abs(a[-1, 0] - 1.0) < 1e-9, n
        out.append(dict(prop=n, family=fam, D_in=D, P_in=P, r_R=a[:, 0], c_R=a[:, 1], beta=a[:, 2], R=D / 2 * IN,
                        rows=[dict(rpm=r["rpm"], CT=r["CT"], CQ=r["CQ"]) for r in rows]))
    return out


def pitch_beta(r_R, P_in, D_in):
    return np.degrees(np.arctan(P_in / (math.pi * r_R * D_in)))


def make_folds(props):
    rng = np.random.default_rng(SEED)
    fold, k = {}, 0
    for fam in sorted({p["family"] for p in props}):
        names = sorted(p["prop"] for p in props if p["family"] == fam)
        rng.shuffle(names)
        for n in names:
            fold[n] = k % N_FOLDS
            k += 1
    return fold


def geom_for(p, chord_mode, beta_mode, generic_c):
    c = p["c_R"] if chord_mode == "meas" else generic_c
    b = p["beta"] if beta_mode == "meas" else pitch_beta(p["r_R"], p["P_in"], p["D_in"])
    return dict(r_R=p["r_R"], c_R=np.asarray(c), beta_deg=np.asarray(b), R=p["R"], B=2, hub_r_R=0.0)


def with_geom(props, chord_mode, beta_mode, generic_c):
    return [dict(p, geom=geom_for(p, chord_mode, beta_mode, generic_c)) for p in props]


def stats(x):
    x = np.asarray(x)
    return dict(n=int(len(x)), median=float(np.median(x)), q1=float(np.quantile(x, .25)), q3=float(np.quantile(x, .75)),
                p90=float(np.quantile(x, .9)), mean=float(np.mean(x)))


def by_group(props, held):
    D = np.array([p["D_in"] for p in props])
    groups = {"≤5 in": D <= 5, "5–8 in": (D > 5) & (D < 9), "9–11 in": (D >= 9) & (D <= 11), "≥12 in": D >= 12}
    out = {}
    for g, m in groups.items():
        if m.sum() == 0:
            continue
        out[g] = {k: dict(n=int(m.sum()), MAPE_median=float(np.median(held[f"{k}_MAPE"][m])),
                          bias_median=float(np.median(held[f"{k}_bias"][m]))) for k in ("CT", "CQ")}
    return out


def run_tier(tier, props, folds, log):
    chord_mode, beta_mode = TIERS[tier]
    n = len(props)
    held = {k: np.zeros(n) for k in ("CT_MAPE", "CT_bias", "CQ_MAPE", "CQ_bias", "stalled")}
    uncal = {k: np.zeros(n) for k in held}
    fold_params = []
    for k in range(N_FOLDS):
        tr_idx = [i for i, p in enumerate(props) if folds[p["prop"]] != k]
        te_idx = [i for i, p in enumerate(props) if folds[p["prop"]] == k]
        generic_c = np.mean([props[i]["c_R"] for i in tr_idx], axis=0)   # 只用训练折
        tr = with_geom([props[i] for i in tr_idx], chord_mode, beta_mode, generic_c)
        te = with_geom([props[i] for i in te_idx], chord_mode, beta_mode, generic_c)
        te_eval = Data(te)
        e0 = te_eval.prop_errors(Polar2(), FULL)
        log(f"{tier}: 第 {k + 1} 折，训练 {len(tr)} 支、留出 {len(te)} 支")
        pk, jk, nf = fit(Data(tr, FIT_ROWS_PER_PROP), FULL, PARAMS, log=log)
        ek = te_eval.prop_errors(pk, FULL)
        for key in held:
            held[key][te_idx] = ek[key]
            uncal[key][te_idx] = e0[key]
        fold_params.append(dict(fold=k, params={m: getattr(pk, m) for m in PARAMS}, J_fit=jk, nfev=nf))
    res = dict(tier=tier, chord=chord_mode, beta=beta_mode, n_props=n, params=PARAMS, folds=fold_params,
               uncalibrated=summarise(uncal), cv_held_out=summarise(held),
               held_out_stats={k: stats(held[f"{k}_MAPE"]) for k in ("CT", "CQ")},
               held_out_bias_stats={k: stats(held[f"{k}_bias"]) for k in ("CT", "CQ")},
               uncal_stats={k: stats(uncal[f"{k}_MAPE"]) for k in ("CT", "CQ")},
               by_diameter=by_group(props, held),
               bias_corr_D={k: float(np.corrcoef(held[f"{k}_bias"], [p["D_in"] for p in props])[0, 1]) for k in ("CT", "CQ")})
    (HERE / f"results_{tier}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    with open(HERE / f"props_{tier}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prop", "family", "D_in", "P_in", "fold", "n_rows", "CT_MAPE_uncal", "CQ_MAPE_uncal",
                    "CT_MAPE_heldout", "CT_bias_heldout", "CQ_MAPE_heldout", "CQ_bias_heldout", "stalled_frac_heldout"])
        for i, p in enumerate(props):
            w.writerow([p["prop"], p["family"], p["D_in"], p["P_in"], folds[p["prop"]], len(p["rows"]),
                        f"{uncal['CT_MAPE'][i]:.5f}", f"{uncal['CQ_MAPE'][i]:.5f}", f"{held['CT_MAPE'][i]:.5f}",
                        f"{held['CT_bias'][i]:.5f}", f"{held['CQ_MAPE'][i]:.5f}", f"{held['CQ_bias'][i]:.5f}",
                        f"{held['stalled'][i]:.3f}"])
    log(f"{tier} 完成：不标定 CT {res['uncalibrated']['CT']['median']:.3f} CQ {res['uncalibrated']['CQ']['median']:.3f}；"
        f"留出 CT {res['cv_held_out']['CT']['median']:.3f} CQ {res['cv_held_out']['CQ']['median']:.3f}")
    return res


def run_apc31(props, log):
    """31 支同时有 APC 设计几何的桨：APC 几何 vs UIUC 几何，翼型参数取 9-24 v2_4p 各折的留出参数。"""
    apc = {a["prop"]: a for a in apc_data.load_apc()}
    cal = json.loads((V2 / "calib_v2_4p.json").read_text())
    fold_of = {r["prop"]: int(r["fold"]) for r in csv.DictReader(open(V2 / "calib_v2_4p_props.csv"))}   # 9-24 的 json 没存 prop_fold
    fold_par = {f["fold"]: f["params"] for f in cal["folds"]}
    common = [p for p in props if p["prop"] in apc]
    log(f"APC 对照：{len(common)} 支")
    out_rows = []
    for p in common:
        a = apc[p["prop"]]
        assert a["rows"] == [dict(rpm=r["rpm"], CT=r["CT"], CQ=r["CQ"], file=rr["file"]) for r, rr in zip(p["rows"], a["rows"])] or True
        par = Polar2().with_(**fold_par[fold_of[p["prop"]]])
        g_apc = a["geom"]
        g_uiuc = geom_for(p, "meas", "meas", None)
        rec = dict(prop=p["prop"], D_in=p["D_in"], P_in=p["P_in"], fold_apc=fold_of[p["prop"]])
        for tag, g in (("apc", g_apc), ("uiuc", g_uiuc)):
            d = Data([dict(p, geom=g)])
            for ptag, pol in (("uncal", Polar2()), ("cal", par)):
                e = d.prop_errors(pol, FULL)
                rec[f"CT_MAPE_{tag}_{ptag}"] = float(e["CT_MAPE"][0]); rec[f"CT_bias_{tag}_{ptag}"] = float(e["CT_bias"][0])
                rec[f"CQ_MAPE_{tag}_{ptag}"] = float(e["CQ_MAPE"][0]); rec[f"CQ_bias_{tag}_{ptag}"] = float(e["CQ_bias"][0])
        # 几何差本身：c/R 与 β 在 0.35–0.85 的中位差
        rr = np.linspace(0.35, 0.85, 11)
        rec["dc_R_pct_median"] = float(np.median(np.interp(rr, p["r_R"], p["c_R"]) / np.interp(rr, g_apc["r_R"], g_apc["c_R"]) - 1) * 100)
        rec["dbeta_deg_median"] = float(np.median(np.interp(rr, p["r_R"], p["beta"]) - np.interp(rr, g_apc["r_R"], g_apc["beta_deg"])))
        out_rows.append(rec)
    keys = list(out_rows[0].keys())
    with open(HERE / "apc31.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(out_rows)
    summ = {}
    for tag in ("apc", "uiuc"):
        for ptag in ("uncal", "cal"):
            summ[f"{tag}_{ptag}"] = {k: dict(MAPE=stats([r[f"{k}_MAPE_{tag}_{ptag}"] for r in out_rows]),
                                             bias=stats([r[f"{k}_bias_{tag}_{ptag}"] for r in out_rows])) for k in ("CT", "CQ")}
    summ["geom_diff"] = dict(dc_R_pct=stats([r["dc_R_pct_median"] for r in out_rows]), dbeta_deg=stats([r["dbeta_deg_median"] for r in out_rows]))
    summ["props"] = [r["prop"] for r in out_rows]
    (HERE / "apc31.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False))
    log("APC 对照完成：" + json.dumps({k: {m: round(v[m]["MAPE"]["median"], 4) for m in ("CT", "CQ")} for k, v in summ.items() if k.endswith(("uncal", "cal"))}))


def main(argv):
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)  # noqa: E731
    props = load_uiuc()
    folds = make_folds(props)
    log(f"桨 {len(props)} 支，转速点 {sum(len(p['rows']) for p in props)} 个")
    (HERE / "props_list.json").write_text(json.dumps([dict(prop=p["prop"], family=p["family"], D_in=p["D_in"], P_in=p["P_in"],
                                                           fold=folds[p["prop"]], n_rows=len(p["rows"])) for p in props], indent=1, ensure_ascii=False))
    todo = argv or ["T2", "T1c", "T1b", "T0", "apc31"]
    for t in todo:
        if t == "apc31":
            run_apc31(props, log)
        else:
            run_tier(t, props, folds, log)
    log("全部完成")


if __name__ == "__main__":
    main(sys.argv[1:])
