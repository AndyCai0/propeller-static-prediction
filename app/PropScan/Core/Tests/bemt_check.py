"""叶素动量 Swift 版与 Python 第二版（notes/workflow_lab/2026-09-24_bemt_v2/bemt_v2.py，不改）的一致性检验。
同一份输入（几何、转速、翼型参数、开关）分别交给 bemt_v2.solve_one 与 Swift 的 BEMT.solve（BEMTCheck 命令行程序），
比较 CT、CQ 的相对差，另比较各站位入流角与“是否收敛”。判定线：CT、CQ 相对差都 ≤ 1e-4。

几何（截面表的取法与 bemt_1004_11x9.py 的“重建原样”相同：c/R、β 都有值的站位才用，中间缺值由两侧线性插值，
两端缺值的站位不计入积分范围；桨毂半径比与叶片数取 PE0 文件，与 Mac 端结果页的做法一致）：
  (a) bemt_1004_11x9.py 的“重建原样”：inputs/recon_20261004_180946_11x9_compare.json，PE0 取 11x9
  (b) 两份 live_recon/final/compare.json（10-09 23:59 的 11x9，10-04 18:09 的那份 meta 写 11x8E，实为 11x9）；
      R 取 meta 的 R_mm，桨毂按 meta 的 ref_pe0（App 也这样取，所以 10-04 用的是 11x8E 的桨毂，只影响叶根损失）；另加两份 strict
  (c) APC PE0 11x9 整支：Python 用 run_apc.blade_from_pe0；Swift 一次给同样的数组，一次自己读 PE0 文件（核对 ReferenceFiles.loadPE0Blade）
  (d) 10-09 那份 compare.json 里的 UIUC 几何（结果页对比列用它）
模型：第二版标定后（calib_v2_4p.json 的 full_fit，FULL 开关，App 用这组）；另加第二版不标定（Polar2() + FULL）与第一版（Polar2() + V1）。
转速：2000、3000、4000、5022、6000、7000 rpm。

用法（run_bemt_check.sh 会先编好 Swift 程序再调用本脚本）：
  python bemt_check.py --swift-bin <BEMTCheck 可执行文件> [--out 结果.txt] [--sessions <会话根目录>] [--datasets <notes/datasets>]
会话目录只读。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
BEMT_DIR = REPO / "notes/workflow_lab/2026-09-24_bemt_v2"
V1_DIR = REPO / "notes/workflow_lab/2026-09-21_bemt"
G18 = REPO / "notes/workflow_lab/2026-08-23_G18_apc_geometry_solidity"
for p in (BEMT_DIR, V1_DIR, G18):
    sys.path.insert(0, str(p))
from bemt_v2 import FULL, V1, Polar2, solve_one  # noqa: E402
from g18lib import parse_pe0  # noqa: E402
import run_apc  # noqa: E402  只用 blade_from_pe0

RPMS = [2000.0, 3000.0, 4000.0, 5022.0, 6000.0, 7000.0]
LINE = 1e-4


def find_datasets(arg):
    # 工作区副本里没有 notes/datasets（不进 git），退回主仓库
    for c in [arg, REPO / "notes/datasets", Path.home() / "Desktop/Study/2026S2C/AERO2711/notes/datasets"]:
        if c and (Path(c) / "APC_official/PE0-FILES_WEB").is_dir():
            return Path(c)
    sys.exit("找不到 notes/datasets（PE0 文件）")


def pe0_blade(path):
    rec = parse_pe0(Path(path))
    bl = run_apc.blade_from_pe0(rec, run_apc.Polar())
    return dict(r_R=[float(v) for v in bl.r_R], c_R=[float(v) for v in bl.c_R], beta_deg=[float(v) for v in bl.beta_deg],
                R=float(bl.R), B=float(bl.B), hub_r_R=float(bl.hub_r_R))


def geom_from_stations(stations, kc, kb):
    """bemt_1004_11x9.geom：kc、kb 都有值的行。"""
    rows = [s for s in stations if s.get(kc) is not None and s.get(kb) is not None]
    rows.sort(key=lambda s: s["r_R"])
    return [float(s["r_R"]) for s in rows], [float(s[kc]) for s in rows], [float(s[kb]) for s in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--swift-bin", required=True)
    ap.add_argument("--out")
    ap.add_argument("--sessions", default=str(Path.home() / "Documents/PropScan/sessions"))
    ap.add_argument("--datasets")
    a = ap.parse_args()
    ds = find_datasets(a.datasets)
    pe0_root = ds / "APC_official/PE0-FILES_WEB"
    sess = Path(a.sessions)

    cal = json.loads((BEMT_DIR / "calib_v2_4p.json").read_text())
    models = {"标定后（全样本）+FULL": (Polar2().with_(**cal["full_fit"]["params"]), FULL),
              "不标定+FULL": (Polar2(), FULL),
              "第一版（不标定+V1）": (Polar2(), V1)}

    pe0_11x9 = pe0_blade(pe0_root / "11x9-PERF.PE0")
    geoms = {}
    # (a)
    st = json.loads((BEMT_DIR / "inputs/recon_20261004_180946_11x9_compare.json").read_text())["stations"]
    r, c, b = geom_from_stations(st, "c_R_recon", "beta_recon")
    geoms["(a) 10-04 重建原样（bemt_1004_11x9）"] = dict(r_R=r, c_R=c, beta_deg=b, R=pe0_11x9["R"], B=2.0, hub_r_R=pe0_11x9["hub_r_R"])
    # (b)
    for tag, sid in (("10-09", "20261009_235910_rear_APC_11_9_2"), ("10-04", "20261004_180946_rear_APC_11_8E_2")):
        for sub in ("final", "strict"):
            f = sess / sid / "live_recon" / sub / "compare.json"
            if not f.exists():
                print(f"缺 {f}，跳过")
                continue
            d = json.loads(f.read_text())
            m = d["meta"]
            pe = pe0_blade(m["ref_pe0"].replace(str(Path.home() / "Desktop/Study/2026S2C/AERO2711/notes/datasets"), str(ds))) \
                if m.get("ref_pe0") else None
            r, c, b = geom_from_stations(d["stations"], "c_R_recon", "beta_recon")
            geoms[f"(b) {tag} live_recon/{sub}"] = dict(r_R=r, c_R=c, beta_deg=b, R=m["R_mm"] / 1000.0,
                                                       B=pe["B"] if pe else 2.0, hub_r_R=pe["hub_r_R"] if pe else 0.0)
            if tag == "10-09" and sub == "final":
                r, c, b = geom_from_stations(d["stations"], "c_R_uiuc", "beta_uiuc")
                geoms["(d) 10-09 compare 里的 UIUC 几何"] = dict(r_R=r, c_R=c, beta_deg=b, R=m["R_mm"] / 1000.0,
                                                              B=pe["B"] if pe else 2.0, hub_r_R=pe["hub_r_R"] if pe else 0.0)
    # (c)
    geoms["(c) APC PE0 11x9 整支"] = pe0_11x9

    cases, py = [], {}
    for gname, g in geoms.items():
        for mname, (p, opt) in models.items():
            name = f"{gname} · {mname}"
            cases.append(dict(name=name, geometry=g, rpms=RPMS, polar=asdict(p), options=asdict(opt)))
            py[name] = [solve_one(g["r_R"], g["c_R"], g["beta_deg"], g["R"], int(g["B"]), rpm, g["hub_r_R"], p, opt, detail=True) for rpm in RPMS]
    # (c) 再一次：Swift 自己读 PE0 文件
    p, opt = models["标定后（全样本）+FULL"]
    name_file = "(c') APC PE0 11x9 整支，Swift 自读 PE0 · 标定后（全样本）+FULL"
    cases.append(dict(name=name_file, pe0_file=str(pe0_root / "11x9-PERF.PE0"), rpms=RPMS, polar=asdict(p), options=asdict(opt)))
    g = pe0_11x9
    py[name_file] = [solve_one(g["r_R"], g["c_R"], g["beta_deg"], g["R"], int(g["B"]), rpm, g["hub_r_R"], p, opt, detail=True) for rpm in RPMS]

    with tempfile.TemporaryDirectory() as td:
        fin, fout = Path(td) / "cases.json", Path(td) / "out.json"
        fin.write_text(json.dumps(dict(cases=cases), ensure_ascii=False))
        print(subprocess.run([a.swift_bin, str(fin), str(fout)], check=True, stdout=subprocess.PIPE, text=True).stdout.strip())
        sw = {c["name"]: c for c in json.loads(fout.read_text())["cases"]}

    lines = [f"叶素动量 Swift 版与 bemt_v2.py 的一致性检验（判定线：CT、CQ 相对差 ≤ {LINE:g}）",
             f"转速 {', '.join(f'{x:g}' for x in RPMS)} rpm；相对差 = |Swift/Python − 1|；φ 差为各站位入流角的最大绝对差（弧度）", ""]
    hdr = "| 工况 | 积分范围 r/R | 最大 CT 相对差 | 最大 CQ 相对差 | 最大 φ 差 | 收敛标记一致 | 5022 rpm CT / CP（Python） | 判定 |"
    lines += [hdr, "|---|---|---|---|---|---|---|---|"]
    worst_ct = worst_cq = 0.0
    all_ok = True
    for c in cases:
        s = sw[c["name"]]
        dct = dcq = dphi = 0.0
        conv_same = True
        for o, rs in zip(py[c["name"]], s["results"]):
            dct = max(dct, abs(rs["CT"] / o["CT"] - 1)); dcq = max(dcq, abs(rs["CQ"] / o["CQ"] - 1))
            ok_mask = np.asarray(o["converged"], bool)
            conv_same &= bool(np.array_equal(ok_mask, np.asarray(rs["converged"], bool)))
            dphi = max(dphi, float(np.max(np.abs(np.asarray(rs["phi"]) - np.asarray(o["phi"])))))
        if "pe0_file" in c:   # Swift 读出的几何与 blade_from_pe0 比较
            gs, gp = s["geometry"], pe0_11x9
            gd = max(max(abs(x - y) for x, y in zip(gs[k], gp[k])) for k in ("r_R", "c_R", "beta_deg"))
            gd = max(gd, abs(gs["R"] - gp["R"]), abs(gs["hub_r_R"] - gp["hub_r_R"]), abs(gs["B"] - gp["B"]))
            lines_geo = f"(c') Swift 读 PE0 与 blade_from_pe0 的几何最大差 {gd:.1e}（{len(gs['r_R'])} 站，R {gs['R']:.4f} m，桨毂 r/R {gs['hub_r_R']:.4f}，{int(gs['B'])} 叶）"
        o5 = py[c["name"]][RPMS.index(5022.0)]
        rr = c["geometry"]["r_R"] if "geometry" in c else pe0_11x9["r_R"]
        hub = c["geometry"]["hub_r_R"] if "geometry" in c else pe0_11x9["hub_r_R"]
        rng = f"{max(min(rr), 0.15, hub + 0.02):.2f}–{min(max(rr), 0.995):.3f}"
        ok = dct <= LINE and dcq <= LINE and conv_same
        all_ok &= ok
        worst_ct, worst_cq = max(worst_ct, dct), max(worst_cq, dcq)
        lines.append(f"| {c['name']} | {rng} | {dct:.1e} | {dcq:.1e} | {dphi:.1e} | {'是' if conv_same else '否'} | "
                     f"{o5['CT']:.4f} / {o5['CP']:.4f} | {'通过' if ok else '未通过'} |")
    lines += ["", lines_geo, f"全部 {len(cases)} 个工况 × {len(RPMS)} 个转速：最大 CT 相对差 {worst_ct:.1e}，最大 CQ 相对差 {worst_cq:.1e}；"
              + ("全部通过" if all_ok else "有未通过")]
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
