"""ENOLA T-Motor MS1101：几何、静态实测与数据集自带极曲线的读取（数据文件只读）。

几何
  - 表 MS110_blade_definition.csv：r/R 0.05–0.95，弦长 mm、扭转 deg。0.05、0.10 两行扭转为 0，属于桨毂，不用。
  - 扭转角 = 弦线（前缘–后缘连线）相对旋转平面的角度，已用 OBJ 截面核对（obj_sections.py）。
    APC PE0 的 TWIST 列也是前缘–后缘连线的角度（等于 PITCH(LE-TE) 列），两者定义相同。
  - 表只到 0.95R；程序的站位取到几何最后一行为止（最多 0.995R），APC 几何给到 1.0R，
    所以主结果在 0.95R 外侧接上 OBJ 量得的 0.97、0.98、0.99、0.995、1.0R 截面（obj_sections.json）；
    只用表、截在 0.95R 的结果作为对照。
  - R = 0.1397 m（数据集直径 0.2794 m），B = 2，桨毂半径 0.107R（OBJ 中心平板到 r = 15 mm）。
实测
  - MS1101_exp_0deg.csv 中 V = 0 的 21 行。CT、CQ 由 THRUST、TORQUE、RPM 按 ρ = 1.2 kg/m³ 重算：
    文件里的 CT、CP 列不能用同一个 ρ 复算（逐行反推 ρ：由 CT 列 1.200–1.256，由 CP 列 1.175–1.210），见报告。
极曲线（TablePolar）
  - 四个站位 0.20、0.50、0.75、0.95R；每站按雷诺数分档，档内按迎角线性插值，档间按 ln(Re) 线性插值，
    超出最低、最高档时取端档（不外推）。站位之间按 r/R 线性插值，0.20R 以内用 0.20R，0.95R 以外用 0.95R。
  - 数据整理：同一 (α, Re) 的重复行取平均；丢掉 0.50R、Re = 1 万 在 α ≤ 0° 的 6 个点（数值来回跳，
    例如 −1° 时 cl = −0.417、−2° 时 −0.008，明显是未收敛的点）；−5° 到 15° 之间少于 7 个迎角的档不作为雷诺数档
    （0.20R 的 Re = 3 千；该档的大迎角点仍并入失速后数据）。
  - 失速后（α > 15° 或 α < −5°）：每站把各档在这个范围的点按相同迎角取平均，得到一条不分雷诺数的曲线；
    某一档自己在 −5° 到 15° 以外没有数据时，用这条曲线接上。这些点看来本身是外推生成的（90° 时 cd ≈ 1.3）。
  - 0.75R 只有 Re = 8 万一档、−5° 到 15°。三种处理（re75）：
      "borrow"（主结果）：P75(α, Re) = P75(α, 8万) + ½[P50(α, Re) − P50(α, 8万)] + ½[P95(α, Re) − P95(α, 8万)]；
      "fixed"：0.75R 不随雷诺数变；
      "skip"：不用 0.75R，0.50R 与 0.95R 之间直接按半径插值。
    0.75R 在 −5° 到 15° 以外用 0.50R、0.95R 两站失速后曲线的平均。
  - 线性升力（供 Snel 修正用）：每档由 cl = 0 的迎角 α0（在 −5° 到 5° 找第一个由负变正的点）与
    α0 到 α0 + 6° 之间过 (α0, 0) 的最小二乘斜率给出，cl_lin = k·(α − α0)。
    0.50R、Re = 1 万 一档因丢掉了 α ≤ 0° 的点，改用该档 2°–6° 的点做带截距的直线拟合。
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3] / "notes/datasets/ENOLA/extracted/BBDD/T-Motor/MS1101"
GEOM_CSV = ROOT / "geometry/MS110_blade_definition.csv"
EXP_CSV = ROOT / "results/MS1101_exp_0deg.csv"
POLAR_FILES = {0.20: "MS1101_Polar_0_20.csv", 0.50: "MS1101_Polar_0_50.csv",
               0.75: "MS1101_Polar_0_75.csv", 0.95: "MS1101_Polar_0_95.csv"}
D = 0.2794
R = D / 2
B = 2
HUB_R_R = 0.107
RHO = 1.2
TIP_X = (0.97, 0.98, 0.99, 0.995, 1.0)


# ---------------------------------------------------------------- 几何
def geometry(tip="obj"):
    """tip = "obj"：0.95R 外接 OBJ 截面；"table"：只用表（到 0.95R）。返回 dict(r_R, c_R, beta_deg, R, B, hub_r_R)。"""
    rows = list(csv.DictReader(open(GEOM_CSV, encoding="utf-8-sig")))
    r = [float(x["r/R"]) for x in rows]
    c = [float(x["chord(mm)"]) / 1000 / R for x in rows]
    b = [float(x["twist(deg)"]) for x in rows]
    keep = [i for i, v in enumerate(r) if v >= 0.15 - 1e-9]
    r, c, b = [r[i] for i in keep], [c[i] for i in keep], [b[i] for i in keep]
    if tip == "obj":
        sec = {round(s["r_R"], 3): s for s in json.load(open(HERE / "obj_sections.json"))["sections"]}
        for x in TIP_X:
            s = sec[round(x, 3)]
            r.append(x); c.append(s["chord_mm_mean"] / 1000 / R); b.append(s["chord_line_deg_mean"])
    return dict(r_R=np.array(r), c_R=np.array(c), beta_deg=np.array(b), R=R, B=B, hub_r_R=HUB_R_R)


# ---------------------------------------------------------------- 实测
def static_rows(rho=RHO):
    out = []
    for x in csv.DictReader(open(EXP_CSV, encoding="utf-8-sig")):
        if float(x["V[m/s]"]) != 0.0:
            continue
        rpm, T, Q = float(x["RPM"]), float(x["THRUST[N]"]), float(x["TORQUE[Nm]"])
        n = rpm / 60
        out.append(dict(rpm=rpm, T=T, Q=Q, CT=T / (rho * n ** 2 * D ** 4), CQ=Q / (rho * n ** 2 * D ** 5),
                        CT_file=float(x["CT"]), CP_file=float(x["CP"]), CQ_file=float(x["CP"]) / (2 * math.pi),
                        rho_from_CT=T / (float(x["CT"]) * n ** 2 * D ** 4),
                        rho_from_CP=2 * math.pi * Q / (float(x["CP"]) * n ** 2 * D ** 5)))
    return out


# ---------------------------------------------------------------- 极曲线
AMIN, AMAX, DA = -180.0, 180.0, 0.25
AGRID = np.arange(AMIN, AMAX + 1e-9, DA)
ATT_LO, ATT_HI = -5.0, 15.0
MIN_ATT_POINTS = 7


def read_polar_points(station):
    pts = {}
    for line in open(ROOT / "geometry" / POLAR_FILES[station], encoding="utf-8-sig"):
        p = line.strip().replace("\r", "").split(",")
        if len(p) < 4 or not p[0] or p[0].startswith("AoA"):
            continue
        a, re_, cl, cd = (float(v) for v in p[:4])
        if a >= 179.0:
            a = 180.0
        pts.setdefault((a, re_), []).append((cl, cd))
    dups = sum(1 for v in pts.values() if len(v) > 1)
    avg = {k: (float(np.mean([v[0] for v in vs])), float(np.mean([v[1] for v in vs]))) for k, vs in pts.items()}
    dropped = []
    if station == 0.50:
        for k in list(avg):
            if k[1] == 10000 and ATT_LO <= k[0] <= 0.0:
                dropped.append(k); del avg[k]
    return avg, dups, dropped


def _curve(points):
    """points: dict α → (cl, cd)；返回按 AGRID 插值的 cl、cd。−180° 与 180° 视为同一点。"""
    a = np.array(sorted(points))
    cl = np.array([points[x][0] for x in a]); cd = np.array([points[x][1] for x in a])
    if a[0] > AMIN and 180.0 in points:
        a = np.r_[AMIN, a]; cl = np.r_[points[180.0][0], cl]; cd = np.r_[points[180.0][1], cd]
    return np.interp(AGRID, a, cl), np.interp(AGRID, a, cd)


def _lin_params(cl_row):
    """α0（°）与斜率 k（1/°）。"""
    ai = np.arange(-5, 6)
    v = np.interp(ai, AGRID, cl_row)
    a0 = None
    for i in range(len(ai) - 1):
        if v[i] <= 0 < v[i + 1]:
            a0 = ai[i] + (0 - v[i]) / (v[i + 1] - v[i]); break
    if a0 is None:
        a0 = float(ai[np.argmin(np.abs(v))])
    aa = np.linspace(a0, a0 + 6, 13)
    cc = np.interp(aa, AGRID, cl_row)
    k = float(np.sum((aa - a0) * cc) / np.sum((aa - a0) ** 2))
    return float(a0), k


def _peak(cl_row):
    m = (AGRID >= 0) & (AGRID <= 20)
    return float(AGRID[m][np.argmax(cl_row[m])])


class StationPolar:
    def __init__(self, station, poststall_override=None):
        self.station = station
        avg, self.n_dup, self.dropped = read_polar_points(station)
        res = sorted({k[1] for k in avg})
        # 失速后曲线（不分雷诺数）
        post = {}
        for (a, r_), v in avg.items():
            if a > ATT_HI or a < ATT_LO:
                post.setdefault(a, []).append(v)
        self.post = {a: (float(np.mean([x[0] for x in vs])), float(np.mean([x[1] for x in vs]))) for a, vs in post.items()}
        if poststall_override is not None:
            self.post = poststall_override
        levels, CL, CDt, info = [], [], [], []
        for r_ in res:
            own = {a: v for (a, rr), v in avg.items() if rr == r_}
            n_att = len([a for a in own if ATT_LO <= a <= ATT_HI])
            if n_att < MIN_ATT_POINTS:
                continue
            lo, hi = min(own), max(own)
            merged = dict(own)
            for a, v in self.post.items():
                if a > hi or a < lo:
                    merged[a] = v
            cl, cd = _curve(merged)
            levels.append(r_); CL.append(cl); CDt.append(cd)
            if any(k_[1] == r_ for k_ in self.dropped):
                # 该档 α ≤ 0° 的点已丢掉：线性升力改用该档 2°–6° 的点做带截距的直线拟合
                aa = np.array([a for a in own if 2.0 <= a <= 6.0]); cc = np.array([own[a][0] for a in aa])
                kk, bb = np.polyfit(aa, cc, 1)
                a0, k = float(-bb / kk), float(kk)
            else:
                a0, k = _lin_params(cl)
            info.append(dict(Re=r_, n_attached_alpha=n_att, alpha0_deg=a0, slope_per_rad=k * 180 / math.pi,
                             alpha_peak_deg=_peak(cl), cl_peak=float(cl[(AGRID >= 0) & (AGRID <= 20)].max())))
        self.Re = np.array(levels, float)
        self.lnRe = np.log(self.Re)
        self.CL = np.array(CL); self.CD = np.array(CDt)
        self.A0 = np.array([i["alpha0_deg"] for i in info]); self.K = np.array([i["slope_per_rad"] for i in info]) * math.pi / 180
        self.APK = np.array([i["alpha_peak_deg"] for i in info])
        self.info = info
        self.levels_skipped = [r_ for r_ in res if r_ not in levels]

    def _re_weights(self, Re):
        lr = np.log(np.maximum(Re, 1.0))
        if len(self.Re) == 1:
            return np.zeros(lr.shape, int), np.zeros(lr.shape), (lr < self.lnRe[0]) | (lr > self.lnRe[0])
        clamped = (lr < self.lnRe[0]) | (lr > self.lnRe[-1])
        lr = np.clip(lr, self.lnRe[0], self.lnRe[-1])
        i = np.clip(np.searchsorted(self.lnRe, lr) - 1, 0, len(self.Re) - 2)
        w = (lr - self.lnRe[i]) / (self.lnRe[i + 1] - self.lnRe[i])
        return i, w, clamped

    def eval(self, a_deg, Re):
        """返回 cl、cd、α0、k、α_peak（与 a_deg 同形），以及是否超出雷诺数范围。"""
        j = (np.clip(a_deg, AMIN, AMAX - 1e-9) - AMIN) / DA
        j0 = np.floor(j).astype(int); t = j - j0
        i, w, clamped = self._re_weights(Re)
        if len(self.Re) == 1:
            cl = self.CL[0, j0] * (1 - t) + self.CL[0, j0 + 1] * t
            cd = self.CD[0, j0] * (1 - t) + self.CD[0, j0 + 1] * t
            return cl, cd, np.full(a_deg.shape, self.A0[0]), np.full(a_deg.shape, self.K[0]), np.full(a_deg.shape, self.APK[0]), clamped

        def g(T, ii):
            return T[ii, j0] * (1 - t) + T[ii, j0 + 1] * t
        cl = g(self.CL, i) * (1 - w) + g(self.CL, i + 1) * w
        cd = g(self.CD, i) * (1 - w) + g(self.CD, i + 1) * w
        a0 = self.A0[i] * (1 - w) + self.A0[i + 1] * w
        k = self.K[i] * (1 - w) + self.K[i + 1] * w
        apk = self.APK[i] * (1 - w) + self.APK[i + 1] * w
        return cl, cd, a0, k, apk, clamped


class TablePolar:
    """数据集自带极曲线：cl(α, Re, r/R)、cd(α, Re, r/R)。"""

    def __init__(self, re75="borrow"):
        self.re75 = re75
        s20, s50, s95 = StationPolar(0.20), StationPolar(0.50), StationPolar(0.95)
        # 0.75R 的失速后曲线：0.50R、0.95R 两站的平均
        grid = sorted(set(s50.post) | set(s95.post))
        p50 = _curve(s50.post); p95 = _curve(s95.post)
        ov = {}
        for a in grid:
            jj = int(round((min(a, AMAX) - AMIN) / DA))
            ov[a] = (0.5 * (p50[0][jj] + p95[0][jj]), 0.5 * (p50[1][jj] + p95[1][jj]))
        s75 = StationPolar(0.75, poststall_override=ov)
        self.st = {0.20: s20, 0.50: s50, 0.75: s75, 0.95: s95}
        self.xs = [0.20, 0.50, 0.95] if re75 == "skip" else [0.20, 0.50, 0.75, 0.95]

    def station_eval(self, s, a_deg, Re):
        if s != 0.75 or self.re75 != "borrow":
            return self.st[s].eval(a_deg, Re)
        base = self.st[0.75].eval(a_deg, np.full(a_deg.shape, 80000.0))
        ref = 80000.0 * np.ones(a_deg.shape)
        out = list(base)
        for nb in (0.50, 0.95):
            e = self.st[nb].eval(a_deg, Re)
            e80 = self.st[nb].eval(a_deg, ref)
            for q in range(5):
                out[q] = out[q] + 0.5 * (e[q] - e80[q])
        out[5] = self.st[0.50].eval(a_deg, Re)[5] & self.st[0.95].eval(a_deg, Re)[5]
        return tuple(out)

    def eval(self, a_deg, Re, x):
        """径向插值后的 cl、cd、cl_lin（线性升力）、α_peak、是否超出雷诺数范围（按权重 > 0 的站位合并）。"""
        cl = np.zeros_like(a_deg); cd = np.zeros_like(a_deg); cll = np.zeros_like(a_deg); apk = np.zeros_like(a_deg)
        clamped = np.zeros(a_deg.shape, bool)
        for kk, s in enumerate(self.xs):
            e = np.zeros(len(self.xs)); e[kk] = 1.0
            wx = np.interp(x, self.xs, e)
            if not np.any(wx > 0):
                continue
            c_, d_, a0, k, pk, cla = self.station_eval(s, a_deg, Re)
            cl += wx * c_; cd += wx * d_; cll += wx * k * (a_deg - a0); apk += wx * pk
            clamped |= (wx > 0) & cla
        return cl, np.maximum(cd, 0.003), cll, apk, clamped

    def describe(self):
        out = {}
        for s, sp in self.st.items():
            out[f"{s:.2f}"] = dict(levels=[float(v) for v in sp.Re], skipped_levels=[float(v) for v in sp.levels_skipped],
                                   duplicate_alpha_Re_pairs=sp.n_dup, dropped_points=[list(k) for k in sp.dropped],
                                   per_level=sp.info)
        return out
