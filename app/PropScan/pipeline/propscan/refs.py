"""参照几何：APC PE0（复用 g18lib.parse_pe0 / pe0_rows_rR，只读不改）与 UIUC geom 文件。"""
from __future__ import annotations

import importlib.util
import os
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
G18LIB = Path(os.environ.get(
    "PROPSCAN_G18LIB",
    REPO / "notes/workflow_lab/2026-08-23_G18_apc_geometry_solidity/g18lib.py"))
PE0_ROOT = REPO / "notes/datasets/APC_official/PE0-FILES_WEB"
UIUC_ROOT = REPO / "notes/datasets/UIUC_propDB/UIUC-propDB"

_g18 = None


def g18():
    global _g18
    if _g18 is None:
        spec = importlib.util.spec_from_file_location("g18lib", str(G18LIB))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _g18 = mod
    return _g18


def load_pe0(path):
    """→ {"rows": [(r/R, c/R, twist_deg)...], "R_in", "model", "file"}"""
    rec = g18().parse_pe0(Path(path))
    rows = g18().pe0_rows_rR(rec)
    return {"rows": rows, "R_in": rec["R_tip_in"], "R_mm": rec["R_tip_in"] * 25.4,
            "model": rec["model"], "file": Path(path).name, "n_rows": len(rows),
            "hubrad_in": rec["hubrad_in"], "blades": rec["blades"]}


def _floats3(line):
    f = line.split()
    if len(f) < 3:
        return None
    try:
        return float(f[0]), float(f[1]), float(f[2])
    except ValueError:
        return None


def load_uiuc(path):
    rows = []
    for ln in Path(path).read_text(errors="ignore").splitlines():
        t = _floats3(ln)
        if t is not None:
            rows.append(t)
    rows.sort(key=lambda x: x[0])
    return {"rows": rows, "file": Path(path).name, "n_rows": len(rows)}


def interp(rows, col, x):
    """线性插值（与 g18lib._interp 同口径）；超出范围返回 None。"""
    xs = [r[0] for r in rows]
    ys = [r[col] for r in rows]
    if not xs or x < xs[0] - 1e-9 or x > xs[-1] + 1e-9:
        return None
    for i in range(len(xs) - 1):
        if xs[i] - 1e-9 <= x <= xs[i + 1] + 1e-9:
            dx = xs[i + 1] - xs[i]
            if abs(dx) < 1e-12:
                return ys[i]
            t = (x - xs[i]) / dx
            return ys[i] + t * (ys[i + 1] - ys[i])
    return ys[-1]


def guess_reference_files(prop_model: str, pe0_root=PE0_ROOT, uiuc_root=UIUC_ROOT):
    """从型号串猜文件名，例如 'APC 10x7E' → 10x7E-PERF.PE0 与 apce_10x7_geom.txt。找不到返回 None。"""
    s = prop_model.strip()
    s = re.sub(r"(?i)^apc\s*", "", s)
    m = re.match(r"([0-9.]+)\s*x\s*([0-9.]+)\s*([A-Za-z\-]*)", s)
    if not m:
        return None, None
    d, p, suf = m.group(1), m.group(2), m.group(3).upper()
    if suf in ("SPORT", "SP"):      # APC Sport 系列的型号没有后缀字母，文件名里也没有
        suf = ""
    pe0 = None
    for cand in (f"{d}x{p}{suf}-PERF.PE0", f"{d.replace('.', '')}x{p.replace('.', '')}{suf}-PERF.PE0"):
        if (Path(pe0_root) / cand).exists():
            pe0 = Path(pe0_root) / cand
            break
    prefix = g18().SUFFIX_TO_UIUC.get(suf)
    uiuc = None
    if prefix:
        stem = f"{prefix}_{d.replace('.', '')}x{p.replace('.', '')}_geom.txt"
        hits = sorted(Path(uiuc_root).glob(f"volume-*/data/{stem}"))
        if hits:
            uiuc = hits[0]
    return pe0, uiuc
