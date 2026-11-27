"""量得的截面套最接近的 NACA 四位翼型（2026-11-20，Andy 要求试）。

做法（P277 Dougherty 2025 p.28–30 是对实物扫描截面做最小二乘匹配 NACA 四位、五位翼型；这里只用四位）：
- 厚度比固定为 APC PE0 文件该站的值（不拟合），只拟合最大弯度 m 和最大弯度位置 p。
- 截面在各自量得的前后缘连线坐标里（前缘 x=0、后缘 x=c），模型弦长取量得弦长。
- 拟合用 x/c 0.1–0.9 段，避开前后缘。
  方式 U：只用上侧（吸力面，剪影法直接量到的一侧）。
  方式 UT：上侧 + 闪光灯压力面（只有 11x9 两次采集有）。
- 每种方式各用两种上侧：原始外侧包络（raw）与平滑后（smooth）。
自检：对同站的 NACA 44xx 参照截面（m=0.04, p=0.4）与按 Clark Y 推算的截面各拟合一次。
判断：两叶之间、两次采集之间 m 相差是否在半档（0.5%）以内。相邻两档 NACA 四位翼型弯度差 1%。
数据：`../2026-11-19_section_compare/section_data.json`（由该目录 build.py 生成）。
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SC = HERE.parent / "2026-11-19_section_compare"
sys.path.insert(0, str(SC))
from smooth import XC, split_sides, envelope  # noqa: E402

D = json.load(open(SC / "section_data.json"))
MS = np.round(np.arange(0.0, 0.1201, 0.001), 4)
PS = np.round(np.arange(0.15, 0.651, 0.01), 3)
XF = np.linspace(0, 1, 801)
BETA = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 801)))


def naca_sides(m, p, t):
    x = BETA
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    if m == 0:
        yc = np.zeros_like(x); dy = np.zeros_like(x)
    else:
        f = x < p
        yc = np.where(f, m / p**2 * (2 * p * x - x**2), m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x**2))
        dy = np.where(f, 2 * m / p**2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
    th = np.arctan(dy)
    xu, yu = x - yt * np.sin(th), yc + yt * np.cos(th)
    xl, yl = x + yt * np.sin(th), yc - yt * np.cos(th)
    return (xu, yu), (xl, yl)


TABLE = {}


def table(t):
    key = round(t, 4)
    if key not in TABLE:
        U = np.zeros((len(MS), len(PS), len(XC))); L = np.zeros_like(U)
        for i, m in enumerate(MS):
            for j, p in enumerate(PS):
                (xu, yu), (xl, yl) = naca_sides(m, p, t)
                U[i, j] = np.interp(XC, xu, yu); L[i, j] = np.interp(XC, xl, yl)
        TABLE[key] = (U, L)
    return TABLE[key]


MID = (XC >= 0.1) & (XC <= 0.9)


def fit(t, up=None, lo=None):
    """up、lo：XC 网格上的 y/c（nan 表示没有）。返回 (m, p, rms_mm_factor)。"""
    U, L = table(t)
    err = np.zeros((len(MS), len(PS))); n = 0
    if up is not None:
        k = MID & np.isfinite(up); err += ((U[:, :, k] - up[k]) ** 2).sum(-1); n += k.sum()
    if lo is not None:
        k = MID & np.isfinite(lo); err += ((L[:, :, k] - lo[k]) ** 2).sum(-1); n += k.sum()
    if n < 8:
        return None
    i, j = np.unravel_index(np.argmin(err), err.shape)
    # m 的“有效范围”：误差不超过最小值 1.25 倍的 m 区间（粗略看拟合对 m 有多敏感）
    em = err.min(1)
    ok = MS[em <= 1.25 * em.min()]
    return dict(m=float(MS[i]), p=float(PS[j]), rms=float(np.sqrt(err[i, j] / n)), m_lo=float(ok.min()), m_hi=float(ok.max()))


def side_on_grid(pts, c, upper):
    P = np.asarray(pts, float)
    e = envelope(P, c, upper) / c
    return e


def smooth_sides(row):
    S = row.get("smooth")
    if not S:
        return None, None
    S = np.asarray(S, float); c = row["c_meas"]
    i = int(np.argmax(S[:, 0]))
    U, Lw = S[: i + 1], S[i:]
    up = np.interp(XC, U[:, 0] / c, U[:, 1] / c, left=np.nan, right=np.nan)
    Lw = Lw[np.argsort(Lw[:, 0])]
    lo = np.interp(XC, Lw[:, 0] / c, Lw[:, 1] / c, left=np.nan, right=np.nan) if len(Lw) > 3 else None
    return up, lo


def raw_upper(row):
    c = row["c_meas"]; parts = []
    for m in row["meas"]:
        P = np.asarray(m["pts"], float)
        if m["open"]:
            if P[:, 1].mean() > 0:
                parts.append(P)
        else:
            parts.append(split_sides(P)[0])
    if not parts:
        return None
    return side_on_grid(np.vstack(parts), c, True)


def design_sides(pts, c):
    P = np.asarray(pts, float)
    u, l = split_sides(P)
    u = u[np.argsort(u[:, 0])]; l = l[np.argsort(l[:, 0])]
    return np.interp(XC, u[:, 0] / c, u[:, 1] / c), np.interp(XC, l[:, 0] / c, l[:, 1] / c)


out = []
for P in D["props"]:
    for row in P["rows"]:
        t = row["t_ratio"]; r = row["r"]; bl = row["blade"]
        rec = dict(prop=P["id"], r=r, blade=bl, t=t, c_meas=row["c_meas"])
        # 自检
        nu, nl = design_sides(row["naca"], row["c_design"])
        rec["selfcheck_naca"] = fit(t, nu, nl)
        rec["selfcheck_naca_U"] = fit(t, nu)
        du, dl = design_sides(row["design"], row["c_design"])
        rec["design_clarky"] = fit(t, du, dl)
        rec["design_clarky_U"] = fit(t, du)
        # 量得
        su, sl = smooth_sides(row)
        ru = raw_upper(row)
        rec["U_smooth"] = fit(t, su) if su is not None else None
        rec["U_raw"] = fit(t, ru) if ru is not None else None
        if row.get("torch"):
            tp = np.asarray(row["torch"]["pts"], float); c = row["c_meas"]
            tp = tp[np.argsort(tp[:, 0])]
            tl = np.interp(XC, tp[:, 0] / c, tp[:, 1] / c, left=np.nan, right=np.nan)
            rec["UT_smooth"] = fit(t, su, tl) if su is not None else None
            rec["UT_raw"] = fit(t, ru, tl) if ru is not None else None
        out.append(rec)

json.dump(out, open(HERE / "result.json", "w"), ensure_ascii=False, indent=1)


def g(rec, k, f="m"):
    v = rec.get(k)
    return None if not v else v[f]


# ---- 汇总 ----
lines = []
def P(s=""):
    print(s); lines.append(s)

P("## 自检：NACA 44xx 参照截面（应得 m=4.0%、p=0.40）与按 Clark Y 推算的截面")
P("| 采集 | r/R | NACA 参照 上下两侧 m/p | 只用上侧 m/p | Clark Y 推算 上下两侧 m/p | 只用上侧 m/p |")
P("|---|---|---|---|---|---|")
for rec in out:
    if rec["blade"] == "A" and rec["prop"] in ("11x5_merged", "11x9_s1004") and rec["r"] in (0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9):
        a, b, c, d = rec["selfcheck_naca"], rec["selfcheck_naca_U"], rec["design_clarky"], rec["design_clarky_U"]
        P(f"| {rec['prop']} | {rec['r']} | {a['m']*100:.1f}% / {a['p']:.2f} | {b['m']*100:.1f}% / {b['p']:.2f} | {c['m']*100:.1f}% / {c['p']:.2f} | {d['m']*100:.1f}% / {d['p']:.2f} |")

for mode in ("U_smooth", "U_raw", "UT_smooth", "UT_raw"):
    P(f"\n## 量得截面拟合：{mode}（单位：最大弯度 %；括号内为误差不超过最小值 1.25 倍的 m 范围）")
    P("| r/R | Clark Y 推算（只用上侧） | 11x5 A | 11x5 B | 11x9 10-04 A | 11x9 10-04 B | 11x9 10-10 A | 11x9 10-10 B |")
    P("|---|---|---|---|---|---|---|---|")
    for r in D["stations"]:
        cells = []
        dref = [x for x in out if x["prop"] == "11x5_merged" and x["r"] == r and x["blade"] == "A"]
        cells.append(f"{dref[0]['design_clarky_U']['m']*100:.1f}" if dref and dref[0]["design_clarky_U"] else "—")
        for pid in ("11x5_merged", "11x9_s1004", "11x9_s0034"):
            for bl in "AB":
                x = [q for q in out if q["prop"] == pid and q["r"] == r and q["blade"] == bl]
                v = x[0].get(mode) if x else None
                cells.append(f"{v['m']*100:.1f} ({v['m_lo']*100:.1f}–{v['m_hi']*100:.1f})" if v else "—")
        P(f"| {r} | " + " | ".join(cells) + " |")

# 一致性统计（0.35–0.85）
P("\n## 一致性（r/R 0.35–0.85 各站 m 差的绝对值，单位 %）")
P("| 方式 | 11x5 A−B 中位/最大 | 11x9 10-04 A−B | 11x9 10-10 A−B | 11x9 两次采集同叶（A、B 合并） | 站数 |")
P("|---|---|---|---|---|---|")
for mode in ("U_smooth", "U_raw", "UT_smooth", "UT_raw"):
    def m_of(pid, bl, r):
        x = [q for q in out if q["prop"] == pid and q["r"] == r and q["blade"] == bl]
        v = x[0].get(mode) if x else None
        return v["m"] * 100 if v else None
    rs = [r for r in D["stations"] if 0.35 - 1e-9 <= r <= 0.85 + 1e-9]
    cols = []
    for pid in ("11x5_merged", "11x9_s1004", "11x9_s0034"):
        d = [abs(m_of(pid, "A", r) - m_of(pid, "B", r)) for r in rs if m_of(pid, "A", r) is not None and m_of(pid, "B", r) is not None]
        cols.append(f"{np.median(d):.2f} / {max(d):.2f}（{len(d)}）" if d else "—")
    d = [abs(m_of("11x9_s1004", bl, r) - m_of("11x9_s0034", bl, r)) for bl in "AB" for r in rs if m_of("11x9_s1004", bl, r) is not None and m_of("11x9_s0034", bl, r) is not None]
    cols.append(f"{np.median(d):.2f} / {max(d):.2f}（{len(d)}）" if d else "—")
    P(f"| {mode} | " + " | ".join(cols) + f" | {len(rs)} |")

open(HERE / "tables.md", "w").write("\n".join(lines) + "\n")
