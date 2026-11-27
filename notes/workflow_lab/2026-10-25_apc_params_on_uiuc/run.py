"""用 APC 桨上标定好的翼型参数（不再标定），直接预测 117 支 UIUC 两叶桨（UIUC 实测几何，10-13 的 T2 档）。

四组参数：
  a_default  默认 Polar2（QPROP 示例值，不标定）
  b_v2_4p    9-24 v2_4p 在 76 支 APC 桨（APC 设计几何）上全样本标定的四参数（calib_v2_4p.json 的 full_fit.params）
  c_all5_q   re_lift all5_q 全样本标定的五参数（含零升迎角随雷诺数的 re_q；calib_all5_q.json 的 full_fit.params），
             求解时用 relift.PolarR 并在 relift.patched() 内
  d_T2_cv    10-13 geom_tiers T2 档按系列分层五折自己标定的留出结果，直接读 props_T2.csv，不重算
几何、转速点、误差口径都复用 ../2026-10-13_geom_tiers/run_tiers.py（load_uiuc、geom_for，叶片数 2、毂半径 0），
求解选项 bemt_v2.FULL，评估用 calibrate.Data.prop_errors（每支桨各转速相对误差绝对值的平均、带符号平均）。
补充 apc31：31 支同时有 APC 设计几何的桨，APC 几何与 UIUC 几何各配 all5_q（各桨所在折的留出参数、全样本参数）
以及 v2_4p 全样本参数算一遍，与 ../2026-10-13_geom_tiers/apc31.csv 的现有各列并列。
不改其他目录的任何文件。用法：nice -n 15 python3 run.py
"""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WL = HERE.parent
V2 = WL / "2026-09-24_bemt_v2"
GT = WL / "2026-10-13_geom_tiers"
sys.path.insert(0, str(V2)); sys.path.insert(0, str(V2 / "re_lift"))

spec = importlib.util.spec_from_file_location("run_tiers", GT / "run_tiers.py")
rt = importlib.util.module_from_spec(spec); spec.loader.exec_module(rt)
from bemt_v2 import FULL, Polar2  # noqa: E402
from calibrate import Data  # noqa: E402
import apc_data  # noqa: E402
import relift  # noqa: E402
from relift import PolarR  # noqa: E402

T0 = time.time()
LOG = lambda s: print(f"[{time.time() - T0:6.0f}s] {s}", flush=True)  # noqa: E731

P_V2 = json.loads((V2 / "calib_v2_4p.json").read_text())["full_fit"]["params"]
CAL5 = json.loads((V2 / "re_lift/calib_all5_q.json").read_text())
P_A5 = CAL5["full_fit"]["params"]
A5_FOLD = {f["fold"]: f["params"] for f in CAL5["folds"]}
A5_PROPFOLD = {r["prop"]: int(r["fold"]) for r in csv.DictReader(open(V2 / "re_lift/calib_all5_q_props.csv"))}
A5_HELD = {r["prop"]: r for r in csv.DictReader(open(V2 / "re_lift/calib_all5_q_props.csv"))}


def polar_v2(par):
    return Polar2().with_(**par)


def polar_a5(par):
    return PolarR(**Polar2().as_dict()).with_(**par)


def errors(props_geom, kind, par):
    d = Data(props_geom)
    if kind == "relift":
        with relift.patched():
            return d.prop_errors(polar_a5(par), FULL)
    return d.prop_errors(Polar2() if par is None else polar_v2(par), FULL)


SERIES = ["apce", "apcsp", "apcsf", "gwsdd", "gwssf", "grcp", "mas", "da4002", "kyosho"]


def brand_of(fam):
    """厂商：只按系列代号前缀归类；不能确定厂商的保留代号（其他:代号）。"""
    for pre, b in (("apc", "APC"), ("gws", "GWS"), ("gr", "Graupner"), ("ma", "Master Airscrew"), ("da", "DA"), ("kyosho", "Kyosho")):
        if fam.startswith(pre):
            return b
    return "其他:" + fam


def series_of(fam):
    return fam if fam in SERIES else "其余"


def main():
    props = rt.load_uiuc()
    plist = json.loads((GT / "props_list.json").read_text())
    assert [p["prop"] for p in props] == [q["prop"] for q in plist], "桨名单与 props_list.json 不一致"
    assert len(props) == 117
    LOG(f"桨 {len(props)} 支，转速点 {sum(len(p['rows']) for p in props)} 个")
    pg = [dict(p, geom=rt.geom_for(p, "meas", "meas", None)) for p in props]
    apc76 = {a["prop"] for a in apc_data.load_apc()}

    res = {}
    for tag, kind, par in (("a_default", "v2", None), ("b_v2_4p", "v2", P_V2), ("c_all5_q", "relift", P_A5)):
        t = time.time()
        e = errors(pg, kind, par)
        res[tag] = {k: np.asarray(e[k]) for k in ("CT_MAPE", "CT_bias", "CQ_MAPE", "CQ_bias", "stalled")}
        LOG(f"{tag} 完成（{time.time() - t:.0f} s）：CT 中位 {np.median(res[tag]['CT_MAPE']):.4f}，CQ 中位 {np.median(res[tag]['CQ_MAPE']):.4f}")
    # d：10-13 T2 五折留出（现成）
    t2 = {r["prop"]: r for r in csv.DictReader(open(GT / "props_T2.csv"))}
    res["d_T2_cv"] = {k: np.array([float(t2[p["prop"]][f"{k}_heldout"]) for p in props]) for k in ("CT_MAPE", "CT_bias", "CQ_MAPE", "CQ_bias")}
    res["d_T2_cv"]["stalled"] = np.array([float(t2[p["prop"]]["stalled_frac_heldout"]) for p in props])
    # 复现核对：a 应与 T2 的不标定列逐支相同
    chk = {k: float(np.max(np.abs(res["a_default"][f"{k}_MAPE"] - np.array([float(t2[p["prop"]][f"{k}_MAPE_uncal"]) for p in props]))))
           for k in ("CT", "CQ")}
    LOG(f"复现核对（a 对 10-13 T2 不标定列，最大绝对差，csv 存 5 位小数）：{chk}")

    rows = []
    for i, p in enumerate(props):
        r = dict(prop=p["prop"], family=p["family"], series=series_of(p["family"]), brand=brand_of(p["family"]), is_apc=int(p["family"].startswith("apc")),
                 in_apc76=int(p["prop"] in apc76), D_in=p["D_in"], P_in=p["P_in"], n_rows=len(p["rows"]))
        rows.append(r)
    for tag, e in res.items():
        with open(HERE / f"props_{tag}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(list(rows[0].keys()) + ["CT_MAPE", "CT_bias", "CQ_MAPE", "CQ_bias", "stalled_frac"])
            for i, r in enumerate(rows):
                w.writerow(list(r.values()) + [f"{e['CT_MAPE'][i]:.5f}", f"{e['CT_bias'][i]:.5f}", f"{e['CQ_MAPE'][i]:.5f}",
                                               f"{e['CQ_bias'][i]:.5f}", f"{e['stalled'][i]:.3f}"])

    # 汇总
    D = np.array([r["D_in"] for r in rows]); isapc = np.array([r["is_apc"] for r in rows], bool)
    ser = np.array([r["series"] for r in rows]); in76 = np.array([r["in_apc76"] for r in rows], bool)
    groups = {"全部": np.ones(len(rows), bool), "APC": isapc, "非 APC": ~isapc}
    for s in SERIES + ["其余"]:
        groups[f"系列 {s}"] = ser == s
    groups["其余中的 APC（apcff、apc29ff）"] = (ser == "其余") & isapc
    groups["其余中的非 APC"] = (ser == "其余") & ~isapc
    groups["APC 中在 76 支标定集里的"] = isapc & in76
    groups["APC 中不在 76 支标定集里的"] = isapc & ~in76
    groups["直径 ≤5 in"] = D <= 5
    groups["直径 5–8 in"] = (D > 5) & (D < 9)
    groups["直径 9–11 in"] = (D >= 9) & (D <= 11)
    groups["直径 ≥12 in"] = D >= 12
    groups["非 APC 直径 ≤5 in"] = ~isapc & (D <= 5)
    groups["非 APC 直径 9–11 in"] = ~isapc & (D >= 9) & (D <= 11)

    def q(x):
        return dict(median=float(np.median(x)), q1=float(np.quantile(x, .25)), q3=float(np.quantile(x, .75)))

    summ = {}
    for g, m in groups.items():
        if m.sum() == 0:
            continue
        summ[g] = {"n": int(m.sum())}
        for tag, e in res.items():
            summ[g][tag] = {k: dict(MAPE=q(e[f"{k}_MAPE"][m]), bias_median=float(np.median(e[f"{k}_bias"][m])),
                                    n_within_10pct=int((e[f"{k}_MAPE"][m] <= 0.10).sum())) for k in ("CT", "CQ")}
    paired = {}
    for g in ("全部", "APC", "非 APC"):
        m = groups[g]
        paired[g] = {}
        for tag in ("a_default", "b_v2_4p", "c_all5_q"):
            paired[g][f"{tag}_minus_d"] = {}
            for k in ("CT", "CQ"):
                dd = res[tag][f"{k}_MAPE"][m] - res["d_T2_cv"][f"{k}_MAPE"][m]
                paired[g][f"{tag}_minus_d"][k] = dict(**q(dd), n_worse=int((dd > 0).sum()), n=int(m.sum()))
        for k in ("CT", "CQ"):
            dd = res["c_all5_q"][f"{k}_MAPE"][m] - res["b_v2_4p"][f"{k}_MAPE"][m]
            paired[g].setdefault("c_minus_b", {})[k] = dict(**q(dd), n_worse=int((dd > 0).sum()), n=int(m.sum()))
    corr = {tag: {k: float(np.corrcoef(res[tag][f"{k}_bias"], D)[0, 1]) for k in ("CT", "CQ")} for tag in res}
    corr_nonapc = {tag: {k: float(np.corrcoef(res[tag][f"{k}_bias"][~isapc], D[~isapc])[0, 1]) for k in ("CT", "CQ")} for tag in res}

    a31 = run_apc31(props)
    out = dict(date="2026-10-25", n_props=len(rows), n_rows=int(sum(r["n_rows"] for r in rows)),
               params=dict(b_v2_4p=P_V2, c_all5_q=P_A5), reproduce_check_a_vs_T2_uncal_maxabs=chk,
               groups=summ, paired=paired, bias_corr_D=corr, bias_corr_D_nonAPC=corr_nonapc, apc31=a31,
               runtime_s=round(time.time() - T0, 1))
    (HERE / "result.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    LOG("全部完成")


def run_apc31(props):
    apc = {a["prop"]: a for a in apc_data.load_apc()}
    old = {r["prop"]: r for r in csv.DictReader(open(GT / "apc31.csv"))}
    t2 = {r["prop"]: r for r in csv.DictReader(open(GT / "props_T2.csv"))}
    common = [p for p in props if p["prop"] in apc]
    assert sorted(p["prop"] for p in common) == sorted(old), "31 支名单与 apc31.csv 不一致"
    LOG(f"apc31：{len(common)} 支")
    recs = []
    sets = (("a5fold", "relift", None), ("a5full", "relift", P_A5), ("v2full", "v2", P_V2))
    for p in common:
        a = apc[p["prop"]]
        rec = dict(prop=p["prop"], D_in=p["D_in"], P_in=p["P_in"], fold_a5=A5_PROPFOLD[p["prop"]])
        for gtag, g in (("apc", a["geom"]), ("uiuc", rt.geom_for(p, "meas", "meas", None))):
            for stag, kind, par in sets:
                par = A5_FOLD[A5_PROPFOLD[p["prop"]]] if stag == "a5fold" else par
                e = errors([dict(p, geom=g)], kind, par)
                for k in ("CT", "CQ"):
                    rec[f"{k}_MAPE_{gtag}_{stag}"] = float(e[f"{k}_MAPE"][0]); rec[f"{k}_bias_{gtag}_{stag}"] = float(e[f"{k}_bias"][0])
        # 现有各列（10-13）
        o = old[p["prop"]]
        for gtag in ("apc", "uiuc"):
            for ptag in ("uncal", "cal"):
                for k in ("CT", "CQ"):
                    for m in ("MAPE", "bias"):
                        rec[f"{k}_{m}_{gtag}_{'default' if ptag == 'uncal' else 'v2fold'}"] = float(o[f"{k}_{m}_{gtag}_{ptag}"])
        for k in ("CT", "CQ"):
            rec[f"{k}_MAPE_uiuc_T2cv"] = float(t2[p["prop"]][f"{k}_MAPE_heldout"]); rec[f"{k}_bias_uiuc_T2cv"] = float(t2[p["prop"]][f"{k}_bias_heldout"])
        rec["dc_R_pct_median"] = float(o["dc_R_pct_median"]); rec["dbeta_deg_median"] = float(o["dbeta_deg_median"])
        # 核对：APC 几何 + all5_q 各折留出参数，应与 calib_all5_q_props.csv 的留出列相同（csv 存 5 位小数）
        rec["chk_CT_MAPE_vs_relift_csv"] = rec["CT_MAPE_apc_a5fold"] - float(A5_HELD[p["prop"]]["CT_MAPE_heldout"])
        rec["chk_CQ_MAPE_vs_relift_csv"] = rec["CQ_MAPE_apc_a5fold"] - float(A5_HELD[p["prop"]]["CQ_MAPE_heldout"])
        recs.append(rec)
    with open(HERE / "props_apc31.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(recs[0].keys())); w.writeheader(); w.writerows(recs)
    # 逐桨单独文件：31 支 all5_q 配 UIUC 实测几何（全样本参数、各桨所在折的留出参数各一份）
    for stag, fname in (("a5full", "props_apc31_all5q_full_uiucgeom.csv"), ("a5fold", "props_apc31_all5q_fold_uiucgeom.csv")):
        with open(HERE / fname, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["prop", "series", "brand", "D_in", "is_apc", "CT_MAPE", "CT_bias", "CQ_MAPE", "CQ_bias"])
            fam = {pp["prop"]: pp["family"] for pp in props}
            for r in recs:
                w.writerow([r["prop"], series_of(fam[r["prop"]]), "APC", r["D_in"], 1] +
                           [f"{r[f'{k}_{m}_uiuc_{stag}']:.5f}" for k in ("CT", "CQ") for m in ("MAPE", "bias")])

    def q(x):
        x = np.asarray(x); return dict(median=float(np.median(x)), q1=float(np.quantile(x, .25)), q3=float(np.quantile(x, .75)))
    summ = {}
    for col in ("apc_default", "apc_v2fold", "apc_a5fold", "apc_a5full", "apc_v2full",
                "uiuc_default", "uiuc_v2fold", "uiuc_a5fold", "uiuc_a5full", "uiuc_v2full", "uiuc_T2cv"):
        summ[col] = {k: dict(MAPE=q([r[f"{k}_MAPE_{col}"] for r in recs]), bias_median=float(np.median([r[f"{k}_bias_{col}"] for r in recs])))
                     for k in ("CT", "CQ")}
    shift = {}
    for st in ("default", "v2fold", "a5fold", "a5full", "v2full"):
        shift[st] = {}
        for k in ("CT", "CQ"):
            d = np.array([r[f"{k}_bias_uiuc_{st}"] - r[f"{k}_bias_apc_{st}"] for r in recs])
            shift[st][k] = dict(**q(d), corr_dbeta=float(np.corrcoef(d, [r["dbeta_deg_median"] for r in recs])[0, 1]),
                                corr_dc=float(np.corrcoef(d, [r["dc_R_pct_median"] for r in recs])[0, 1]))
    chk = dict(CT=float(np.max(np.abs([r["chk_CT_MAPE_vs_relift_csv"] for r in recs]))),
               CQ=float(np.max(np.abs([r["chk_CQ_MAPE_vs_relift_csv"] for r in recs]))))
    LOG(f"apc31 完成；APC 几何 + all5_q 留出参数 对 calib_all5_q_props.csv 最大绝对差 {chk}")
    return dict(n=len(recs), summary=summ, bias_shift_uiuc_minus_apc=shift, reproduce_check_a5fold_vs_relift_csv=chk)


if __name__ == "__main__":
    main()
