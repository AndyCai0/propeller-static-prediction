"""截面轮廓的平滑（2026-11-19，Andy 定：桨叶表面一定光滑，量得的轮廓不光滑就平滑）。

两步：
1. 截面内：每站把轮廓分成上、下两侧，各写成 y(x/c)。先按 x/c 分格取最外侧的点（剪影法的错误多是某一帧往里切出缺口，
   取最外侧能去掉格内的缺口），再做局部二次加权回归；往里偏离拟合超过 2 倍稳健标准差的点降权，往外的大跳点在 3 倍处降权。
2. 展向：同一叶、同一侧，在每个 x/c 上沿 r/R 再做一次同样的稳健局部二次回归（相邻站的截面应连续变化）。
只用量得的数据本身，不用设计截面或任何参照；平滑去不掉整段一起偏的系统误差。
"""
import numpy as np

XC = np.linspace(0.02, 0.98, 49)


def split_sides(P):
    """闭合轮廓（已在前后缘连线坐标里，x 沿弦向）分成两侧；返回 (上侧点, 下侧点)。"""
    i0, i1 = int(np.argmin(P[:, 0])), int(np.argmax(P[:, 0]))
    n = len(P)
    a = [P[(i0 + k) % n] for k in range((i1 - i0) % n + 1)]
    b = [P[(i1 + k) % n] for k in range((i0 - i1) % n + 1)]
    a, b = np.array(a), np.array(b)
    return (a, b) if a[:, 1].mean() >= b[:, 1].mean() else (b, a)


def envelope(P, c, upper):
    """按 x/c 分格取最外侧的点。"""
    xc = P[:, 0] / c
    out = np.full(len(XC), np.nan)
    h = 0.5 * (XC[1] - XC[0])
    for k, x in enumerate(XC):
        m = np.abs(xc - x) <= h
        if m.any():
            out[k] = P[m, 1].max() if upper else P[m, 1].min()
    return out


def robust_local_quad(x, y, half_window, upper, iters=4, w0=None):
    """稳健局部二次回归。upper=True 时往下（往里）是坏方向。返回拟合值（输入 nan 的位置也给出）。"""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(y)
    if ok.sum() < 5:
        return np.full_like(x, np.nan)
    w_rob = np.ones(ok.sum()) if w0 is None else np.asarray(w0, float)[ok]
    xs, ys = x[ok], y[ok]
    fit = np.zeros_like(x)
    for _ in range(iters):
        for j, x0 in enumerate(x):
            d = (xs - x0) / half_window
            k = np.clip(1 - np.abs(d) ** 3, 0, None) ** 3 * w_rob
            if (k > 1e-6).sum() < 4:
                fit[j] = np.nan
                continue
            A = np.stack([np.ones_like(xs), xs - x0, (xs - x0) ** 2], 1)
            W = np.sqrt(k)[:, None]
            coef, *_ = np.linalg.lstsq(A * W, ys * W[:, 0], rcond=None)
            fit[j] = coef[0]
        r = ys - fit[ok]
        s = 1.4826 * np.median(np.abs(r)) + 1e-4
        inward = -r if upper else r          # 正值表示往里
        w_rob = np.where(inward > 2 * s, 0.05, 1.0) * np.where(-inward > 3 * s, 0.3, 1.0)
    return fit


def smooth_session(secs_by_blade):
    """secs_by_blade: {blade: [ {r, c, upper_pts, lower_pts} , ...]}（点在各自前后缘坐标里，mm）。
    返回 {blade: {r: (upper_y_mm, lower_y_mm, c)}}，y 在 XC 网格上。"""
    out = {}
    for blade, rows in secs_by_blade.items():
        rows = sorted(rows, key=lambda q: q['r'])
        R = np.array([q['r'] for q in rows])
        U = np.full((len(rows), len(XC)), np.nan)
        L = np.full((len(rows), len(XC)), np.nan)
        for i, q in enumerate(rows):
            c = q['c']
            if q['upper'] is not None and len(q['upper']) >= 5:
                e = envelope(q['upper'], c, True) / c
                U[i] = robust_local_quad(XC, e, 0.10, True)
            if q['lower'] is not None and len(q['lower']) >= 5:
                e = envelope(q['lower'], c, False) / c
                L[i] = robust_local_quad(XC, e, 0.10, False)
        # 展向
        for M, up in ((U, True), (L, False)):
            for j in range(len(XC)):
                col = M[:, j].copy()
                if np.isfinite(col).sum() >= 5:
                    M[:, j] = robust_local_quad(R, col, 0.07, up)
        out[blade] = {round(float(r), 4): (U[i] * rows[i]['c'], L[i] * rows[i]['c'], rows[i]['c']) for i, r in enumerate(R)}
    return out
