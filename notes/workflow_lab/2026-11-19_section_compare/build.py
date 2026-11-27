"""截面对照页的数据整理（2026-11-19）。

输入：交付物/52_figures/prop3d_11x5_data.js、prop3d_11x9_data.js（10-11 第二版 3D 对比页的数据，
设计截面按 PE0 弦长、扭转、厚度比加 Clark Y 放样；量得外包轮廓来自流水线 --contours-out；
11x9 两份会话另有闪光灯法压力面轮廓）。
输出：section_data.json，供 sections.html 内嵌；并打印两种翼型在各站的压力面偏离量。

坐标：每条截面线放到自己的前后缘连线坐标里，x 从前缘沿弦向（mm），y 垂直弦线，吸力面（凸面）为正。
设计截面用设计前后缘，量得轮廓与闪光灯线用量得前后缘（前缘取离设计前缘近的那一端）。
"""
import json, math, sys
from pathlib import Path
import numpy as np
from smooth import XC, split_sides, envelope, smooth_session

ROOT = Path(__file__).resolve().parents[3]
FIG = ROOT / '交付物/52_figures'
OUT = Path(__file__).with_name('section_data.json')
STATIONS = [round(0.30 + 0.05 * i, 2) for i in range(13)]  # 0.30 … 0.90

CY = np.array([[0, 3.50, 3.50], [1.25, 5.45, 1.93], [2.5, 6.50, 1.47], [5, 7.90, 0.93], [7.5, 8.85, 0.63], [10, 9.60, 0.42],
               [15, 10.68, 0.15], [20, 11.36, 0.03], [30, 11.70, 0.0], [40, 11.40, 0.0], [50, 10.52, 0.0], [60, 9.15, 0.0],
               [70, 7.35, 0.0], [80, 5.22, 0.0], [90, 2.80, 0.0], [95, 1.49, 0.0], [100, 0.12, 0.0]])


def load(p):
    s = p.read_text()
    return json.loads(s[s.index('{'):s.rindex('}') + 1])


def frame(le, te, sign):
    le, te = np.asarray(le, float), np.asarray(te, float)
    e1 = (te - le) / np.linalg.norm(te - le)
    e2 = sign * np.array([-e1[1], e1[0]])
    return le, e1, e2, float(np.linalg.norm(te - le))


def to_frame(pts, fr):
    le, e1, e2, _ = fr
    P = np.asarray(pts, float) - le
    return np.stack([P @ e1, P @ e2], 1)


def thin(P, n=140):
    if len(P) <= n:
        return P
    idx = np.linspace(0, len(P) - 1, n).round().astype(int)
    return P[idx]


def r2(a):
    return [[round(float(x), 2), round(float(y), 2)] for x, y in a]


def pressure_offset_clarky(x):
    """Clark Y 下表面相对前后缘连线的偏离（弦长分数），正值朝外（远离吸力面）。"""
    yl = np.interp(x * 100, CY[:, 0], CY[:, 2]) / 100
    le_y, te_y = 0.035, 0.0012  # 前缘、后缘点（取上下表面中点）
    chord_y = le_y + (te_y - le_y) * x
    return chord_y - yl  # 下表面在弦线下方为正（朝外）


def naca4_lower(x, m=0.04, p=0.4, t=0.12):
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    yc = np.where(x < p, m / p**2 * (2 * p * x - x**2), m / (1 - p)**2 * ((1 - 2 * p) + 2 * p * x - x**2))
    dyc = np.where(x < p, 2 * m / p**2 * (p - x), 2 * m / (1 - p)**2 * (p - x))
    th = np.arctan(dyc)
    xl = x + yt * np.sin(th)
    ylo = yc - yt * np.cos(th)
    xu = x - yt * np.sin(th)
    yup = yc + yt * np.cos(th)
    return xl, ylo, xu, yup


def naca_section(t, n=60):
    b = np.linspace(0, math.pi, n)
    x = (1 - np.cos(b)) / 2
    xl, yl, xu, yu = naca4_lower(x, t=t)
    up = np.stack([xu, yu], 1)[::-1]
    lo = np.stack([xl, yl], 1)[1:]
    return np.concatenate([up, lo])  # 前缘在 (0,0)、后缘在 (1,0)，吸力面为正


def pressure_offset_naca(x, t):
    xl, yl, _, _ = naca4_lower(np.linspace(0, 1, 2001), t=t)
    return -np.interp(x, xl, yl)  # 朝外为正


PE0_DIR = ROOT / 'notes/datasets/APC_official/PE0-FILES_WEB'


def pe0_tratio(name, R_mm):
    rows = []
    for line in (PE0_DIR / f'{name}-PERF.PE0').read_text(errors='ignore').splitlines():
        f = line.split()
        if len(f) >= 13:
            try:
                rows.append([float(v) for v in f[:13]])
            except ValueError:
                pass
        elif rows:
            break
    T = np.array(rows)
    return lambda r_R: float(np.interp(r_R * R_mm / 25.4, T[:, 0], T[:, 7]))


def hull_depth(x, out):
    """朝外一侧的凸包与曲线之差的最大值（与闪光灯法的凹深同一定义）。"""
    pts = list(zip(x, out))
    hull = []
    for p in pts:  # 上凸包（朝外为正）
        while len(hull) >= 2 and (hull[-1][0] - hull[-2][0]) * (p[1] - hull[-2][1]) - (hull[-1][1] - hull[-2][1]) * (p[0] - hull[-2][0]) >= 0:
            hull.pop()
        hull.append(p)
    hx, hy = zip(*hull)
    return float(np.max(np.interp(x, hx, hy) - out))


def main():
    D5, D9 = load(FIG / 'prop3d_11x5_data.js'), load(FIG / 'prop3d_11x9_data.js')
    TR = {'11x5': pe0_tratio('11x5', D5['R_mm']), '11x9': pe0_tratio('11x9', D9['R_mm'])}
    out = {'R_mm': D5['R_mm'], 'stations': STATIONS, 'props': []}
    plan = [('11x5', D5, [('merged', '11x5 Sport，9-23 正面与反面两次采集拼合')]),
            ('11x9', D9, [('s1004', '11x9，10-04 日光采集（凹面朝上）'), ('s0034', '11x9，10-10 00:34 暖光采集（凹面朝上）')])]
    xs = np.linspace(0.05, 0.95, 91)
    for prop, D, sessions in plan:
        for key, label in sessions:
            S = D['sessions'][key]
            rows = []
            # 先把全部细密站位按叶片整理成上、下两侧（各站自己的前后缘坐标），供截面内与展向平滑
            fine = {}
            for s in S['secs']:
                L, T = s['design_chord']
                dd = to_frame(s['design_uv'], frame(L, T, 1))
                sign = 1 if dd[:, 1].max() >= -dd[:, 1].min() else -1
                P, Q = np.asarray(s['chord'], float)
                le, te = (P, Q) if np.linalg.norm(P - np.asarray(L)) <= np.linalg.norm(Q - np.asarray(L)) else (Q, P)
                k = (s['blade'], round(s['r_R'], 4))
                if k in fine and s.get('open'):
                    fr_m = fine[k]['fr']
                else:
                    fr_m = frame(le, te, sign)
                mm = to_frame(s['uv'], fr_m)
                e = fine.setdefault(k, {'r': k[1], 'c': fr_m[3], 'fr': fr_m, 'upper': None, 'lower': None, 'halves': []})
                if s.get('open'):
                    e['halves'].append(mm)
                else:
                    e['upper'], e['lower'] = split_sides(mm)
            for e in fine.values():
                if len(e['halves']) == 2:
                    h = sorted(e['halves'], key=lambda m: -m[:, 1].mean())
                    e['upper'], e['lower'] = h[0], h[1]
                elif len(e['halves']) == 1:
                    e['upper'] = e['halves'][0]
            by_blade = {}
            for (bl, r), e in fine.items():
                by_blade.setdefault(bl, []).append(e)
            SM = smooth_session(by_blade)
            for r in STATIONS:
                for blade in 'AB':
                    secs = [s for s in S['secs'] if abs(s['r_R'] - r) < 1e-6 and s['blade'] == blade]
                    if not secs:
                        continue
                    s0 = secs[0]
                    L, T = s0['design_chord']
                    # 设计截面：定吸力面朝向
                    fr_d = frame(L, T, 1)
                    dd = to_frame(s0['design_uv'], fr_d)
                    sign = 1 if dd[:, 1].max() >= -dd[:, 1].min() else -1
                    fr_d = frame(L, T, sign)
                    dd = to_frame(s0['design_uv'], fr_d)
                    c_d = fr_d[3]
                    t_ratio = TR[prop](r)  # PE0 厚度比，NACA 参照按它缩放
                    meas = []
                    torch = None
                    # 拼合截面的两半已在同一坐标里（10-11 只做了整体平移），共用第一半的弦线摆放，两半首尾相接
                    fr_common = None
                    for s in secs:
                        P, Q = np.asarray(s['chord'], float)
                        le, te = (P, Q) if np.linalg.norm(P - np.asarray(L)) <= np.linalg.norm(Q - np.asarray(L)) else (Q, P)
                        fr_m = frame(le, te, sign)
                        if s.get('open'):
                            fr_common = fr_common or fr_m
                            fr_m = fr_common
                        mm = to_frame(s['uv'], fr_m)
                        meas.append({'pts': r2(mm), 'open': bool(s.get('open')), 'src': s.get('src', key)})
                        if s.get('torch'):
                            tp = to_frame(s['torch']['pts'], fr_m)
                            # 闪光灯线应在压力面一侧（y<吸力面）；若整体落在正侧说明符号反了
                            if np.median(tp[:, 1]) > 0.5 * float(mm[:, 1].max()):
                                tp[:, 1] *= -1
                            torch = {'pts': r2(tp), 'depth': s['torch']['concave_depth_mm'],
                                     'max_out': s['torch']['max_out_mm'], 'tilt': s['torch']['tilt_removed_deg']}
                    naca = naca_section(min(max(t_ratio, 0.06), 0.25)) * c_d
                    c_m = fr_m[3]
                    # 平滑后的截面：上侧前缘→后缘，再下侧后缘→前缘
                    smooth_pts, dev = None, None
                    sm = SM.get(blade, {}).get(round(r, 4))
                    e = fine.get((blade, round(r, 4)))
                    if sm is not None:
                        U, Lo, c_s = sm
                        x = XC * c_s
                        okU, okL = np.isfinite(U), np.isfinite(Lo)
                        poly = [[xx, yy] for xx, yy in zip(x[okU], U[okU])] + [[xx, yy] for xx, yy in zip(x[okL][::-1], Lo[okL][::-1])]
                        smooth_pts = r2(np.array(poly)) if poly else None
                        # 上侧离按 Clark Y 推算截面的距离（各自前后缘坐标、同一 x/c）：原始外侧包络与平滑后
                        dU = split_sides(dd)[0]; dU = dU[np.argsort(dU[:, 0])]
                        du = np.interp(XC * c_d, dU[:, 0], dU[:, 1])
                        raw_u = envelope(e['upper'], e['c'], True) if e and e['upper'] is not None else np.full(len(XC), np.nan)
                        mid = (XC >= 0.1) & (XC <= 0.9)
                        def med(v):
                            v = v[mid & np.isfinite(v)]
                            return (round(float(np.median(v)), 3), round(float(np.max(np.abs(v))), 3)) if len(v) else (None, None)
                        dev = {'raw': med(raw_u - du), 'smooth': med(U - du)}
                    rows.append({'r': r, 'blade': blade, 'design': r2(dd), 'meas': meas, 'torch': torch,
                                 'naca': r2(naca), 't_ratio': round(t_ratio, 4),
                                 'c_design': round(c_d, 2), 'c_meas': round(c_m, 2),
                                 'beta_design': s0['design_beta'], 'beta_meas': s0['beta'], 'up_med': s0['up_med'],
                                 'views': s0['views'], 'smooth': smooth_pts, 'dev_upper': dev})
            out['props'].append({'id': f'{prop}_{key}', 'prop': prop, 'label': label, 'rows': rows})
            print(label, len(rows), 'rows')

    # 两种翼型压力面形状之差（0.75R 附近、按各桨设计弦长与厚度比）
    yard = []
    for P in out['props']:
        for row in P['rows']:
            if row['r'] in (0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9) and row['blade'] == 'A' and P['id'].endswith(('merged', 's1004')):
                c, t = row['c_design'], row['t_ratio']
                d_cy = pressure_offset_clarky(xs) * c
                d_na = pressure_offset_naca(xs, t) * c
                diff = d_cy - d_na
                # 去掉线性项后的形状差（前后缘对齐后仍存在的部分）
                A = np.stack([np.ones_like(xs), xs], 1)
                res = diff - A @ np.linalg.lstsq(A, diff, rcond=None)[0]
                xx = np.linspace(0, 1, 401)
                hd_cy = hull_depth(xx, pressure_offset_clarky(xx)) * c
                hd_na = hull_depth(xx, pressure_offset_naca(xx, t)) * c
                yard.append({'prop': P['prop'], 'r': row['r'], 'c_mm': c, 't_ratio': t,
                             'hull_depth_clarky_mm': round(hd_cy, 3), 'hull_depth_naca_mm': round(hd_na, 3),
                             'clarky_out_max_mm': round(float(d_cy.max()), 3), 'naca_out_max_mm': round(float(d_na.max()), 3),
                             'naca_in_max_mm': round(float(-d_na.min()), 3),
                             'diff_max_mm': round(float(np.abs(diff).max()), 3),
                             'diff_shape_max_mm': round(float(np.abs(res).max()), 3)})
    out['yardstick'] = yard
    for y in yard:
        print(y)
    OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(',', ':')))
    print('written', OUT, OUT.stat().st_size // 1024, 'KB')


if __name__ == '__main__':
    main()
