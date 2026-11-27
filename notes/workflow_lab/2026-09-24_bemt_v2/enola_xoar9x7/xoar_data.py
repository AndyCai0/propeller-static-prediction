"""ENOLA XOAR 9x7（SLA 打印件）：几何、静态实测与数据集自带极曲线的读取（数据文件只读）。

几何（geometry(kind)）
  - "stl"（主）：STL 截面，r/R 0.15 到 0.975 每 0.0125，外加 0.985、0.99、0.995；弦长取逐站量得值，
    弦线角取前缘–后缘连线角的局部线性平滑值（stl_twist_check.py；r/R > 0.98 取 0.98 处的值）。
    弦线角的定义与 APC PE0 的 TWIST、MS1101 表中扭转相同（前缘–后缘连线相对旋转平面）。
  - "stl_ps"、"stl_camber"：弦长同上，弦线角换成压力面直线角 + 1.91°、中弧线直线角 − 1.00°（两者都已对齐到内侧的前缘–后缘连线角）。
  - "table"：表中弦长、扭转原样（r/R 0.175 到 0.9624，外侧四站 18.44°；第 4 行 "02625" 按 0.2625）。
  - "table_fix"：表的 r/R ≤ 0.6124 部分 + STL 外侧（r/R > 0.6124 用 "stl"）。
  - "stl_trunc"：与 "stl" 相同但截在 0.9625（与表的最外站 0.9624 相同），用来区分"叶尖截断"与"扭转不同"两种影响。
  R = 0.1143 m（数据集直径 0.2286 m；STL 最大半径 114.07 mm，为 0.998R），B = 2（STL 方位角两簇），
  桨毂半径 0.0875R（STL 在 r ≤ 9 mm 为整圆，10 mm 起分成两叶；表中 r/R 0.0875 一行弦长 10 mm、扭转 0，属于桨毂）。
实测（static_rows(name)）
  - V = 0 且 RPM 不为空的行；CT、CQ 由 THRUST、TORQUE、RPM 按 ρ = 1.2 kg/m³、D = 0.2286 m 重算。
  - 主：XOAR9x7_exp_WT.csv（20 点，2771 到 10557 rpm，CT、CQ 列为 NaN）。
  - 对照：各材料 _WT（风洞，各 20 点）与 _AC（消声室，各 4 点）；XOAR9x7_exp.csv 只有推力（8 点）。
极曲线（TablePolar1）
  - XOAR9x7_airfoil_polar.csv：一条 −80° 到 80° 的 cl、cd，不分雷诺数、不分站位，数据集没有说明雷诺数与来源。
  - 迎角方向线性插值；超出 ±80° 时取端值（解处迎角远在此范围内，只在找根时可能用到）。
  - 线性升力（供 Snel 用）：cl = 0 的迎角 α0（−6° 到 −4° 之间线性插值）与 α0 到 α0 + 6° 之间过 (α0, 0) 的最小二乘斜率。
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3] / "notes/datasets/ENOLA/extracted/BBDD/XOAR/XOAR_9x7"
D = 0.2286
R = D / 2
B = 2
HUB_R_R = 0.0875
RHO = 1.2
MAIN_EXP = "XOAR9x7_exp_WT.csv"
WT_FILES = ["XOAR9x7_exp_WT.csv", "XOAR9x7_exp_ABS_WT.csv", "XOAR9x7_exp_PA12_WT.csv", "XOAR9x7_exp_Resin_WT.csv",
            "XOAR9x7_exp_ResinRigid_WT.csv"]
AC_FILES = ["XOAR9x7_exp_ABS_AC.csv", "XOAR9x7_exp_PA12_AC.csv", "XOAR9x7_exp_Resin_AC.csv"]


def _table():
    from stl_sections import read_table
    return [t for t in read_table() if t["r_R"] > 0.1]


def geometry(kind="stl"):
    tw = json.load(open(HERE / "stl_twist_check.json"))
    rows = tw["rows"]
    key = {"stl": "le_te_deg_smooth", "stl_trunc": "le_te_deg_smooth", "table_fix": "le_te_deg_smooth",
           "stl_ps": "ps_plus_offset_deg_smooth", "stl_camber": "camber_minus_offset_deg_smooth"}.get(kind)
    if kind == "table":
        t = _table()
        r = np.array([x["r_R"] for x in t]); c = np.array([x["chord_mm"] for x in t]) / 1000 / R
        b = np.array([x["twist_deg"] for x in t])
    else:
        r = np.array([w["r_R"] for w in rows]); c = np.array([w["chord_mm"] for w in rows]) / 1000 / R
        b = np.array([w[key] for w in rows])
        if kind == "stl_trunc":
            k = r <= 0.9625 + 1e-9
            r, c, b = r[k], c[k], b[k]
        if kind == "table_fix":
            t = _table()
            ti = [x for x in t if x["r_R"] <= 0.6124 + 1e-9]
            k = r > 0.6124 + 1e-9
            r = np.r_[[x["r_R"] for x in ti], r[k]]
            c = np.r_[[x["chord_mm"] / 1000 / R for x in ti], c[k]]
            b = np.r_[[x["twist_deg"] for x in ti], b[k]]
    return dict(r_R=r, c_R=c, beta_deg=b, R=R, B=B, hub_r_R=HUB_R_R)


def static_rows(name=MAIN_EXP, rho=RHO):
    out = []
    for x in csv.DictReader(open(ROOT / "results" / name, encoding="utf-8-sig")):
        if x["V"].strip() != "0" or x["RPM"].strip() == "NaN":
            continue
        rpm = float(x["RPM"]); n = rpm / 60
        T = float(x["THRUST"]); Q = float(x["TORQUE"]) if x["TORQUE"].strip() != "NaN" else float("nan")
        out.append(dict(rpm=rpm, T=T, Q=Q, CT=T / (rho * n ** 2 * D ** 4), CQ=Q / (rho * n ** 2 * D ** 5)))
    return out


class TablePolar1:
    def __init__(self):
        a, cl, cd = [], [], []
        for x in csv.DictReader(open(ROOT / "geometry/XOAR9x7_airfoil_polar.csv", encoding="utf-8-sig")):
            a.append(float(x["Alpha[deg]"])); cl.append(float(x["Cl"])); cd.append(float(x["Cd"]))
        self.a, self.cl, self.cd = np.array(a), np.array(cl), np.array(cd)
        i = np.where((self.cl[:-1] <= 0) & (self.cl[1:] > 0) & (self.a[:-1] >= -7))[0][0]
        self.a0 = float(self.a[i] + (0 - self.cl[i]) / (self.cl[i + 1] - self.cl[i]) * (self.a[i + 1] - self.a[i]))
        aa = np.linspace(self.a0, self.a0 + 6, 13); cc = np.interp(aa, self.a, self.cl)
        self.k = float(np.sum((aa - self.a0) * cc) / np.sum((aa - self.a0) ** 2))      # 1/°
        m = (self.a >= 0) & (self.a <= 25)
        self.a_peak = float(self.a[m][np.argmax(self.cl[m])]); self.cl_peak = float(self.cl[m].max())

    def eval(self, a_deg):
        return np.interp(a_deg, self.a, self.cl), np.interp(a_deg, self.a, self.cd), self.k * (a_deg - self.a0)

    def describe(self):
        return dict(alpha0_deg=self.a0, slope_per_rad=self.k * 180 / math.pi, alpha_peak_deg=self.a_peak, cl_peak=self.cl_peak,
                    cd_min=float(self.cd.min()), alpha_cd_min=float(self.a[np.argmin(self.cd)]))
