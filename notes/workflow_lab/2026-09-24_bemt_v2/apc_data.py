"""读取 76 支 APC 桨：APC 官方 PE0 几何 + UIUC 静态实测。读法与第一版 run_apc.py 相同（直接调用它的两个函数）。
不读 APC 的性能文件 PERFILES（那是 APC 自己算的，不是实测）。"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
V1_DIR = REPO / "notes/workflow_lab/2026-09-21_bemt"
G18 = REPO / "notes/workflow_lab/2026-08-23_G18_apc_geometry_solidity"
PE0_ROOT = REPO / "notes/datasets/APC_official/PE0-FILES_WEB"
sys.path.insert(0, str(G18))
sys.path.insert(0, str(V1_DIR))
from g18lib import parse_pe0  # noqa: E402
import run_apc  # noqa: E402  第一版的读取函数（static_rows、blade_from_pe0）


def load_apc():
    """→ list of dict(prop, series, D_in, P_in, geom=dict(r_R, c_R, beta_deg, R, B, hub_r_R), rows=[dict(rpm, CT, CQ, file)])"""
    mapping = [m for m in csv.DictReader(open(G18 / "mapping_r0.csv")) if m["status"] == "matched"]
    out = []
    for m in mapping:
        rec = parse_pe0(PE0_ROOT / m["pe0_file"])
        bl = run_apc.blade_from_pe0(rec, run_apc.Polar())
        rows = run_apc.static_rows(m["prop"])
        if not rows:
            continue
        out.append(dict(prop=m["prop"], series=m["series_name_uiuc"], D_in=float(m["D_in"]), P_in=float(m["P_in"]),
                        pe0_file=m["pe0_file"],
                        geom=dict(r_R=bl.r_R, c_R=bl.c_R, beta_deg=bl.beta_deg, R=bl.R, B=bl.B, hub_r_R=bl.hub_r_R),
                        rows=[dict(rpm=r["rpm"], CT=r["CT"], CQ=r["CQ"], file=r["file"]) for r in rows]))
    return out


def v1_stored_rows():
    """第一版 run_apc.py 写下的逐转速结果（apc_rows.csv），用于核对第二版关掉新项时与第一版一致。"""
    return list(csv.DictReader(open(V1_DIR / "apc_rows.csv")))
