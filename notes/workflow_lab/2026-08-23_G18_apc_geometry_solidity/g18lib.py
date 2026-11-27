#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G18 线底座：UIUC 静态数据（行级）+ UIUC 实测几何 + APC PE0 设计几何 → σ (solidity)、c/R@0.75R (chord ratio)。

刻意**不 import** `geometry_photo/geomlib.py` 与 `G15_series_surrogates/g15lib.py`，
只把它们的清洗决定表、几何积分/插值、`grouped_folds` **逻辑逐字复制**（未改），以便口径一致。

🔴 只读 `PE0-FILES_WEB/`；本文件没有任何代码路径会打开 `PERFILES_WEB/`。
🔴 本文件不使用任何 LLM。
"""
from __future__ import annotations

import math
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(".")
DATA_ROOT = ROOT / "notes/datasets/UIUC_propDB/UIUC-propDB"
PE0_ROOT = ROOT / "notes/datasets/APC_official/PE0-FILES_WEB"
G15_FOLDS = ROOT / "notes/workflow_lab/2026-08-23_G15_series_surrogates/folds.csv"

# --- 清洗决定表（逐字复制自 geomlib.py L22–L30，未改） ---
SIZE_TYPO_FIX = {
    "ancf_125x6": (12.5, 6.0), "ancf_125x75": (12.5, 7.5), "ancf_125x9": (12.5, 9.0),
    "ancf_12x65": (12.0, 6.5), "ancf_13x65": (13.0, 6.5),
    "apce_13x65": (13.0, 6.5), "apce_14x85": (14.0, 8.5),
}
MM_SIZED = {
    "ef_130x70": (130.0, 70.0), "kpf_96x70": (96.0, 70.0),
    "pl_57x20": (57.0, 20.0), "pl_100x80": (100.0, 80.0), "vp_140x45": (140.0, 45.0),
}
MM_PER_INCH = 25.4
BLADES = 2
TWO_PI = 2.0 * math.pi
med = statistics.median

# APC 官方 Nomenclature Rev 6（APC_nomenclature_rev6_transcript.md）→ UIUC 前缀
SUFFIX_TO_UIUC = {"": "apcsp", "E": "apce", "SF": "apcsf", "C": "apccf"}
UIUC_APC_PREFIXES = ["apce", "apcsf", "apcsp", "apccf", "apcff", "apc29ff"]
UIUC_SERIES_NAME = {  # 来自 UIUC propDB-volume-*.html 的系列子标题（r0 脚本另行程序核对）
    "apce": "Thin Electric", "apcsf": "Slow Flyer", "apcsp": "Sport", "apccf": "Carbon Fiber",
    "apcff": "Free Flight", "apc29ff": "29 Free Flight",
}
GRID = [round(0.15 + 0.05 * i, 2) for i in range(18)]  # 0.15 … 1.00


# ======================================================================
# 1. UIUC 静态性能文件 → 行级数据（逻辑复制自 g15lib.load_rows / geomlib._parse_static_name）
# ======================================================================
def _floats3(line: str):
    f = line.split()
    if len(f) < 3:
        return None
    try:
        return float(f[0]), float(f[1]), float(f[2])
    except ValueError:
        return None


def _parse_static_name(name: str):
    stem = name.split("_static_")[0]
    fam = stem.split("_")[0]
    if fam == "nr640":
        return fam, None, None, stem, "excl_angle_pitch"
    if stem.endswith("_3b") or stem.endswith("_4b"):
        return fam, None, None, stem, "excl_blade_count"
    prop = re.sub(r"_spec\d+$", "", stem)
    tok = prop[len(fam) + 1:] if len(prop) > len(fam) else ""
    m = re.fullmatch(r"([0-9.]+)x([0-9.]+)", tok)
    if not m:
        return fam, None, None, prop, "excl_no_size"
    d, p = float(m.group(1)), float(m.group(2))
    if prop in SIZE_TYPO_FIX:
        d, p = SIZE_TYPO_FIX[prop]
    elif prop in MM_SIZED:
        mm_d, mm_p = MM_SIZED[prop]
        d, p = mm_d / MM_PER_INCH, mm_p / MM_PER_INCH
    return fam, d, p, prop, None


def load_rows():
    files = sorted(DATA_ROOT.glob("volume-*/data/*_static_*.txt"))
    excluded = defaultdict(list)
    rows = []
    by_prop = defaultdict(list)
    for path in files:
        fam, d, p, prop, flag = _parse_static_name(path.name)
        if flag:
            excluded[flag].append(path.name)
            continue
        got = 0
        for ln in path.read_text(errors="ignore").splitlines():
            t = _floats3(ln)
            if t is None:
                continue
            rpm, ct, cp = t
            rows.append({"prop": prop, "family": fam, "diameter_in": d, "pitch_in": p,
                         "pitch_over_diameter": p / d, "rpm": rpm, "n_rps": rpm / 60.0,
                         "ct": ct, "cp": cp, "cq": cp / TWO_PI,
                         "file": path.name, "volume": path.parent.parent.name})
            got += 1
        if got == 0:
            excluded["unreadable"].append(path.name)
            continue
        by_prop[prop].append(path.name)
    props = []
    for prop in sorted(by_prop):
        rs = [r for r in rows if r["prop"] == prop]
        props.append({"prop": prop, "family": rs[0]["family"],
                      "diameter_in": rs[0]["diameter_in"], "pitch_in": rs[0]["pitch_in"],
                      "pitch_over_diameter": rs[0]["pitch_over_diameter"],
                      "n_static_files": len(by_prop[prop]), "n_rows": len(rs),
                      "volumes": sorted({r["volume"] for r in rs}),
                      "rpm_min": min(r["rpm"] for r in rs), "rpm_max": max(r["rpm"] for r in rs),
                      "ct_med": med([r["ct"] for r in rs]), "cq_med": med([r["cq"] for r in rs])})
    meta = {"n_static_files": len(files), "n_props": len(props), "n_rows": len(rows),
            "n_excluded_files": sum(len(v) for v in excluded.values()),
            "excluded": {k: sorted(v) for k, v in excluded.items()}}
    return rows, props, meta


# ======================================================================
# 2. 几何积分 / 插值（逐字复制自 geomlib.py L128–L159，未改）
# ======================================================================
def _interp(rows, col, x):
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


def _integrate_cR(rows, lo, hi):
    xs = [r[0] for r in rows]
    if not xs or lo < xs[0] - 1e-9 or hi > xs[-1] + 1e-9:
        return None
    pts = [(lo, _interp(rows, 1, lo))]
    pts += [(r[0], r[1]) for r in rows if lo + 1e-9 < r[0] < hi - 1e-9]
    pts.append((hi, _interp(rows, 1, hi)))
    s = 0.0
    for i in range(len(pts) - 1):
        s += 0.5 * (pts[i][1] + pts[i + 1][1]) * (pts[i + 1][0] - pts[i][0])
    return s


def _ols_slope(xs, ys):
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den < 1e-15:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def geom_features_from_rows(rows):
    """rows = [(r/R, c/R, beta_deg), ...] 已按 r/R 排序 → 特征字典（逐字沿用 geomlib.geom_features_from_rows 的定义）。"""
    if len(rows) < 3:
        return None
    xs = [r[0] for r in rows]
    cs = [r[1] for r in rows]
    f = {}
    f["r_min"] = xs[0]
    f["r_max"] = xs[-1]
    f["n_rows"] = len(rows)
    sig_full = _integrate_cR(rows, 0.15, 1.00)
    sig_30 = _integrate_cR(rows, 0.30, 1.00)
    f["sigma_full"] = None if sig_full is None else BLADES * sig_full / math.pi
    f["sigma_30"] = None if sig_30 is None else BLADES * sig_30 / math.pi
    f["cR_075"] = _interp(rows, 1, 0.75)
    f["beta_075"] = _interp(rows, 2, 0.75)
    imax = max(range(len(cs)), key=lambda i: cs[i])
    f["cR_max"] = cs[imax]
    f["r_maxchord"] = xs[imax]
    c30 = _interp(rows, 1, 0.30)
    c90 = _interp(rows, 1, 0.90)
    f["taper"] = None if (c30 is None or c90 is None or c90 <= 1e-9) else c30 / c90
    tip = [(x, c) for x, c in zip(xs, cs) if 0.90 - 1e-9 <= x <= 1.00 + 1e-9]
    f["tip_slope"] = _ols_slope([t[0] for t in tip], [t[1] for t in tip]) if len(tip) >= 3 else None
    f["PD_geo"] = (0.75 * math.pi * math.tan(math.radians(f["beta_075"]))
                   if f["beta_075"] is not None else None)
    return f


FEATURE_KEYS = ["sigma_full", "sigma_30", "cR_075", "cR_max", "r_maxchord", "taper", "beta_075",
                "tip_slope", "PD_geo"]


# ======================================================================
# 3. UIUC 实测几何 → 每支桨（多份取中位数；逻辑同 geomlib.load_geometry）
# ======================================================================
def _read_geom(path: Path):
    rr = []
    for ln in path.read_text(errors="ignore").splitlines():
        t = _floats3(ln)
        if t is not None:
            rr.append(t)
    rr.sort(key=lambda x: x[0])
    return rr


def load_uiuc_geometry(prop_names):
    gfiles = sorted(DATA_ROOT.glob("volume-*/data/*_geom.txt"))
    per_stem = defaultdict(list)
    for gp in gfiles:
        stem = gp.name[: -len("_geom.txt")]
        prop = re.sub(r"_spec\d+$", "", stem)
        rr = _read_geom(gp)
        f = geom_features_from_rows(rr)
        if f is None:
            continue
        f["file"] = gp.name
        f["rows"] = rr
        per_stem[prop].append(f)
    matched = {k: v for k, v in per_stem.items() if k in prop_names}
    out = {}
    for k, v in matched.items():
        rec = {}
        for key in FEATURE_KEYS:
            vals = [x[key] for x in v if x[key] is not None]
            rec[key] = med(vals) if vals else None
        # 逐站 c/R 曲线（插到 GRID），多份取中位数
        prof = []
        for g in GRID:
            vals = [_interp(x["rows"], 1, g) for x in v]
            vals = [z for z in vals if z is not None]
            prof.append(med(vals) if vals else None)
        bet = []
        for g in GRID:
            vals = [_interp(x["rows"], 2, g) for x in v]
            vals = [z for z in vals if z is not None]
            bet.append(med(vals) if vals else None)
        rec["cR_profile"] = prof
        rec["beta_profile"] = bet
        rec["n_geom_files"] = len(v)
        rec["geom_files"] = [x["file"] for x in v]
        rec["r_min"] = min(x["r_min"] for x in v)
        out[k] = rec
    diag = {"n_geom_files": len(gfiles), "n_unique_stems": len(per_stem), "n_matched": len(matched),
            "props_with_multiple_geom_files": sorted(k for k, v in matched.items() if len(v) > 1)}
    return out, diag


# ======================================================================
# 4. APC PE0 设计几何
# ======================================================================
PE0_COLS = ["station_in", "chord_in", "pitch_quoted", "pitch_lete", "pitch_prather", "sweep",
            "rake", "thickness_ratio", "twist_deg", "max_thick", "cross_section", "zhigh", "cgy", "cgz"]


def parse_pe0(path: Path):
    """→ dict(model, header_dat, version, sim_date, radius, hubrad, blades, table=[dict…], n_table_rows)"""
    txt = path.read_text(errors="ignore")
    lines = txt.splitlines()
    first = lines[0].split()
    model = first[0] if first else ""
    dat = first[1].strip("()") if len(first) > 1 else ""
    version = lines[1].strip() if len(lines) > 1 else ""
    sim = ""
    for ln in lines[:6]:
        if "Simulation Date" in ln:
            sim = ln.split(":", 1)[1].strip()
    table = []
    in_table = False
    ncol = None
    cols = list(PE0_COLS)
    for ln in lines:
        s = ln.strip()
        if s.startswith("STATION") and "CHORD" in s:
            in_table = True
            # 三种表头：14 列（含 RAKE(Z)）；13 列（旧版文件无 RAKE）；13 列 + 末尾多一列 PITCH(REAL)（15x12E）
            hdr = s.split()
            has_rake = "RAKE" in s
            extra_pitch_real = hdr[-1] == "PITCH" and len(hdr) == 14 and not has_rake
            ncol = 14 if (has_rake or extra_pitch_real) else 13
            cols = list(PE0_COLS)
            if not has_rake:
                cols = [c for c in cols if c != "rake"]
            if extra_pitch_real:
                cols = cols + ["pitch_real"]
            continue
        if in_table:
            if s.startswith("RADIUS:"):
                break
            f = s.split()
            if len(f) == ncol:
                try:
                    vals = [float(x) for x in f]
                except ValueError:
                    continue
                table.append(dict(zip(cols, vals)))
    radius = hubrad = blades = None
    for ln in lines:
        s = ln.strip()
        if s.startswith("RADIUS:"):
            radius = float(s.split()[1])
        elif s.startswith("HUBRAD:"):
            hubrad = float(s.split()[1])
        elif s.startswith("BLADES:"):
            blades = int(float(s.split()[1]))
    return {"file": path.name, "model": model, "dat": dat, "version": version, "sim_date": sim,
            "radius_in": radius, "hubrad_in": hubrad, "blades": blades, "table": table,
            "n_table_rows": len(table), "n_cols": ncol, "cols": cols}


def pe0_rows_rR(rec):
    """PE0 表 → [(r/R, c/R, twist_deg)]，按 r/R 排序。
    预注册修订 4：归一化半径取表里最末站位 max(STATION)（物理叶尖），而不是文件尾 `RADIUS:` 字段——
    17x12E 的 RADIUS 印 8.48 而末站位 8.475，按 RADIUS 归一化 r/R 只到 0.9994、积分越界返回 None。
    两者之差记在 rec["R_tip_minus_RADIUS"]。"""
    R = max(t["station_in"] for t in rec["table"])
    rec["R_tip_in"] = R
    rec["R_tip_minus_RADIUS"] = R - rec["radius_in"]
    rr = [(t["station_in"] / R, t["chord_in"] / R, t["twist_deg"]) for t in rec["table"]]
    rr.sort(key=lambda x: x[0])
    return rr


def decode_digits(s: str):
    """'45' → [45.0, 4.5, 0.45]；'105' → [105, 10.5, 1.05, 0.105]（所有小数点插法，含无小数点）。"""
    if not s:
        return []
    out = [float(s)]
    for k in range(1, len(s)):
        out.append(float(s[:k] + "." + s[k:]))
    return out


def split_model(model: str):
    """文件第 1 行的型号串自带小数点：'10.5x4.5' → ('10.5','4.5','')；'10x5.8EP(F2B)' → ('10','5.8','EP(F2B)')；'10x6-4' → ('10','6','-4')。"""
    m = re.fullmatch(r"([0-9.]+)x([0-9.]+)(.*)", model, re.I)
    if not m:
        return None
    return m.group(1), m.group(2), m.group(3)


def load_pe0_all():
    files = sorted(PE0_ROOT.glob("*.PE0"))
    recs = []
    for f in files:
        r = parse_pe0(f)
        sp = split_model(r["model"])
        r["d_str"], r["p_str"], r["suffix"] = sp if sp else (None, None, None)
        if r["radius_in"] and r["table"]:
            D = 2 * r["radius_in"]
            pq = max(t["pitch_quoted"] for t in r["table"])
            r["D_pe0"] = D
            r["P_quoted_max"] = pq
            # 预注册修订 1：文件第 1 行型号串自带小数点，直接取值；decode_digits 只留作文件名（无小数点）的备用解码
            r["D_decoded"] = float(r["d_str"]) if r["d_str"] else None
            r["P_decoded"] = float(r["p_str"]) if r["p_str"] else None
            r["decode_flag"] = []
            if r["D_decoded"] is None or abs(r["D_decoded"] - D) > 0.02 * D:
                r["decode_flag"].append("D")
            if r["P_decoded"] is None or abs(r["P_decoded"] - pq) > 0.02 * max(pq, 1e-9):
                r["decode_flag"].append("P")
        else:
            r["D_pe0"] = r["P_quoted_max"] = r["D_decoded"] = r["P_decoded"] = None
            r["decode_flag"] = ["unparsed"]
        recs.append(r)
    return recs


# ======================================================================
# 5. 折（逐字复制自 geomlib.grouped_folds，未改）
# ======================================================================
def grouped_folds(groups, k=5, seed=31337):
    """按 group 分折：同一 group 永远在同一折；贪心塞进当前最小的折。"""
    uniq = sorted(set(groups))
    rng = random.Random(seed)
    rng.shuffle(uniq)
    sizes = Counter(groups)
    assign = {}
    load = [0] * k
    for g in sorted(uniq, key=lambda g: -sizes[g]):
        j = min(range(k), key=lambda i: load[i])
        assign[g] = j
        load[j] += sizes[g]
    return [assign[g] for g in groups], load


def size_cell(d, p):
    return f"{d:g}x{p:g}"


# ======================================================================
# 6. 统计工具
# ======================================================================
def ols_fit_predict(Xtr, ytr, Xte):
    A = np.asarray(Xtr, float)
    b = np.asarray(ytr, float)
    beta, *_ = np.linalg.lstsq(A, b, rcond=None)
    return np.asarray(Xte, float) @ beta, beta


def spearman(x, y):
    from scipy.stats import spearmanr
    r = spearmanr(x, y)
    return float(r.correlation), float(r.pvalue)


def pearson(x, y):
    from scipy.stats import pearsonr
    r = pearsonr(x, y)
    return float(r[0]), float(r[1])


def wilcoxon_p(d):
    from scipy.stats import wilcoxon
    d = np.asarray(d, float)
    d = d[np.abs(d) > 0]
    if len(d) < 5:
        return float("nan")
    return float(wilcoxon(d).pvalue)


def boot_ci_median(d, n_boot=2000, seed=2711):
    rng = np.random.default_rng(seed)
    d = np.asarray(d, float)
    n = len(d)
    meds = np.empty(n_boot)
    for i in range(n_boot):
        meds[i] = np.median(d[rng.integers(0, n, n)])
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def mde_pp(d):
    """单侧 0.05、80% 功效的近似最小可检出效应：(1.645+0.842)·sd/√n。"""
    d = np.asarray(d, float)
    if len(d) < 3:
        return float("nan")
    return float(2.487 * d.std(ddof=1) / math.sqrt(len(d)))
