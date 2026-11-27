"""不借助模型的卷内一致性检查：同一支桨、同一转速下，静态实测 CT0、CP0 与风洞开风的 CT(J)、CP(J) 外推到 J = 0 的值比较。
若某一卷的静态试验有它自己特有的问题（例如试验段关闭时的回流、壁面约束），静态值会相对外推值系统地偏离，而开风数据不受影响。
外推三种：最低 4 个 J 点的直线；最低 6 个 J 点的二次式（点数不够时不算）；
J 在 0.25 到 0.45 之间的点做直线（共同窗口，消除两卷最低 J 不同的影响；少于 3 点不算）。静态值按转速在静态文件里线性插值（超出范围不算）。
开风文件名最后一段是该次运行的转速（数据集网页 'Data' 一栏的说明）。
对象：apc_data.load_apc() 的 76 支（卷号取 ../tip_loss/volume_check.json）。输出 static_vs_sweep.csv（逐次运行）、static_vs_sweep.json、.log。"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P = HERE.parent
REPO = HERE.parents[3]
UIUC = REPO / "notes/datasets/UIUC_propDB/UIUC-propDB"
sys.path.insert(0, str(P))
from apc_data import load_apc  # noqa: E402

props = load_apc()
vol = json.loads((P / "tip_loss/volume_check.json").read_text())["volume_by_prop"]


def read(p, ncol):
    out = []
    for ln in p.read_text(errors="ignore").splitlines():
        f = ln.split()
        if len(f) == ncol:
            try:
                out.append([float(x) for x in f])
            except ValueError:
                pass
    return np.array(out)


rows = []
for pr in props:
    name = pr["prop"]
    for vdir in sorted(UIUC.glob("volume-*")):
        sfiles = sorted((vdir / "data").glob(f"{name}_static_*.txt"))
        if not sfiles:
            continue
        st = read(sfiles[0], 3); st = st[np.argsort(st[:, 0])]
        for f in sorted((vdir / "data").glob(f"{name}_*.txt")):
            if "_static_" in f.name or f.name.endswith("_geom.txt"):
                continue
            rest = f.stem[len(name) + 1:].split("_")
            if len(rest) != 2 or not rest[1].isdigit():
                continue
            rpm = float(rest[1])
            a = read(f, 4)
            if len(a) < 4 or not (st[0, 0] <= rpm <= st[-1, 0]):
                continue
            a = a[np.argsort(a[:, 0])]
            ct0 = float(np.interp(rpm, st[:, 0], st[:, 1])); cp0 = float(np.interp(rpm, st[:, 0], st[:, 2]))
            lin_t = float(np.polyval(np.polyfit(a[:4, 0], a[:4, 1], 1), 0)); lin_p = float(np.polyval(np.polyfit(a[:4, 0], a[:4, 2], 1), 0))
            quad_t = quad_p = None
            if len(a) >= 6:
                quad_t = float(np.polyval(np.polyfit(a[:6, 0], a[:6, 1], 2), 0)); quad_p = float(np.polyval(np.polyfit(a[:6, 0], a[:6, 2], 2), 0))
            w_ = (a[:, 0] >= 0.25) & (a[:, 0] <= 0.45)
            win_t = win_p = None
            if w_.sum() >= 3:
                win_t = float(np.polyval(np.polyfit(a[w_, 0], a[w_, 1], 1), 0)); win_p = float(np.polyval(np.polyfit(a[w_, 0], a[w_, 2], 1), 0))
            rows.append(dict(prop=name, series=pr["series"], D_in=pr["D_in"], volume_prop=vol[name], volume_file=vdir.name, run_file=f.name, rpm=rpm,
                             J_min=float(a[0, 0]), CT0_static=ct0, CP0_static=cp0, CT_Jmin=float(a[0, 1]),
                             CT0_lin=lin_t, CP0_lin=lin_p, CT0_quad=quad_t, CP0_quad=quad_p,
                             rT_lin=ct0 / lin_t, rP_lin=cp0 / lin_p,
                             rT_quad=(ct0 / quad_t) if quad_t else None, rP_quad=(cp0 / quad_p) if quad_p else None,
                             rT_win=(ct0 / win_t) if win_t else None, rP_win=(cp0 / win_p) if win_p else None))

with open(HERE / "static_vs_sweep.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

out = {}
print(f"共 {len(rows)} 次开风运行，{len({r['prop'] for r in rows})} 支桨")
print("比值 = 静态实测 / 开风外推到 J = 0；先在每支桨内对各次运行取平均，再对桨取中位（括号为四分位）")
groups = [("薄电动 volume-1", lambda r: r["series"] == "Thin Electric" and r["volume_file"] == "volume-1"),
          ("薄电动 volume-4", lambda r: r["series"] == "Thin Electric" and r["volume_file"] == "volume-4"),
          ("Sport volume-1", lambda r: r["series"] == "Sport" and r["volume_file"] == "volume-1"),
          ("Slow Flyer volume-1", lambda r: r["series"] == "Slow Flyer" and r["volume_file"] == "volume-1"),
          ("volume-2 文件（任何系列）", lambda r: r["volume_file"] == "volume-2")]
for lab, sel in groups:
    rr = [r for r in rows if sel(r)]
    if not rr:
        continue
    per = {}
    for r in rr:
        per.setdefault(r["prop"], []).append(r)
    stats = {}
    for k in ("rT_lin", "rP_lin", "rT_quad", "rP_quad", "rT_win", "rP_win", "J_min"):
        v = np.array([np.mean([x[k] for x in lst if x[k] is not None]) for lst in per.values() if any(x[k] is not None for x in lst)])
        stats[k] = dict(n=int(len(v)), median=float(np.median(v)), q25=float(np.percentile(v, 25)), q75=float(np.percentile(v, 75)))
    out[lab] = dict(n_props=len(per), n_runs=len(rr), stats=stats,
                    per_prop={p: dict(D_in=lst[0]["D_in"], rT_lin=float(np.mean([x["rT_lin"] for x in lst])), rP_lin=float(np.mean([x["rP_lin"] for x in lst])),
                                      rT_win=float(np.mean([x["rT_win"] for x in lst if x["rT_win"]])) if any(x["rT_win"] for x in lst) else None,
                                      rP_win=float(np.mean([x["rP_win"] for x in lst if x["rP_win"]])) if any(x["rP_win"] for x in lst) else None,
                                      rT_quad=float(np.mean([x["rT_quad"] for x in lst if x["rT_quad"]])) if any(x["rT_quad"] for x in lst) else None)
                              for p, lst in per.items()})
    s = stats
    print(f"{lab:<26} 桨 {len(per):2d} 运行 {len(rr):3d} | 最低 J 中位 {s['J_min']['median']:.3f} | CT 直线 {s['rT_lin']['median']:.3f}（{s['rT_lin']['q25']:.3f}–{s['rT_lin']['q75']:.3f}）"
          f" 二次 {s['rT_quad']['median']:.3f}（{s['rT_quad']['q25']:.3f}–{s['rT_quad']['q75']:.3f}） | CP 直线 {s['rP_lin']['median']:.3f}（{s['rP_lin']['q25']:.3f}–{s['rP_lin']['q75']:.3f}）"
          f" 二次 {s['rP_quad']['median']:.3f} | 共同窗口 CT {s['rT_win']['median']:.3f}（{s['rT_win']['q25']:.3f}–{s['rT_win']['q75']:.3f}） CP {s['rP_win']['median']:.3f}（{s['rP_win']['q25']:.3f}–{s['rP_win']['q75']:.3f}），{s['rT_win']['n']} 支")
print("\n薄电动逐桨（直线外推的 CT、CP 比；二次外推的 CT 比；共同窗口 CT、CP 比）：")
for lab in ("薄电动 volume-1", "薄电动 volume-4"):
    pp = sorted(out[lab]["per_prop"].items(), key=lambda kv: kv[1]["D_in"])
    print(f"  {lab}: " + "；".join(f"{p.replace('apce_', '')} {v['rT_lin']:.3f}/{v['rP_lin']:.3f}/{(v['rT_quad'] or float('nan')):.3f}/{(v['rT_win'] or float('nan')):.3f}/{(v['rP_win'] or float('nan')):.3f}" for p, v in pp))
(HERE / "static_vs_sweep.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
