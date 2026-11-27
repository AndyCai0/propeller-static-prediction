"""翼型坐标、厚度缩放、PE0 截面信息的公共函数。

翼型坐标（airfoils/）：
  e63.dat、clarky.dat   从 ../polars_diam_bias/airfoils/ 复制，逐字节相同（sha256 eb90138d…、bd1822f0…），上一轮用的就是这两份；
  naca4412.dat          从 aerosandbox 4.2.8 自带翼型库复制（Lednicer 生成的 NACA 4412，Selig 格式，后缘略开口）。
                        PE0 文件写明 "APC12 airfoil is equivalent to NACA 4412"。
读法与 ../polars_diam_bias/polars.py 的 read_dat 相同（Clark Y 是 Lednicer 格式，转成 Selig 格式）。

厚度缩放（scale_thickness）：以中弧线为基准，上、下表面 = 中弧线 ± k·半厚度，k = 目标厚度比 / 原厚度比。
  在每个原始坐标点上做：上表面点 (x, yu) 处，用线性插值取同一 x 的下表面 yl(x)，中弧线 yc = (yu + yl)/2、半厚度 yt = (yu − yl)/2，
  新 yu' = yc + k·yt = yu + (k − 1)·yt；下表面点同理 yl' = yl − (k − 1)·yt。
  - 厚度沿竖直方向（垂直于弦线）量，不是垂直于中弧线量；弯度 5% 左右时两者差别小。
  - 前缘点 yt = 0，不动；后缘中点 yc 不动。所以弦线（前缘到后缘的连线）与迎角定义都与原翼型相同。
  - k = 1 时，返回的坐标与原坐标逐位相同（yu + 0·yt = yu），NeuralFoil 的输入与上一轮完全一样。
另有 scale_all（整个外形 y 坐标乘 k，弯度跟着放大），只用于检验 APC 的缩放方式（pe0_audit.py），不进求解器。
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AF_DIR = HERE / "airfoils"
PE0_NAME = {"E63": "e63", "CLARK-Y": "clarky", "APC12": "naca4412"}   # PE0 翼型标签 → 坐标文件


def read_dat(name):
    lines = (AF_DIR / f"{name}.dat").read_text().splitlines()
    pts = []
    for ln in lines[1:]:
        f = ln.split()
        if len(f) != 2:
            pts.append(None)
            continue
        try:
            pts.append((float(f[0]), float(f[1])))
        except ValueError:
            pts.append(None)
    if name == "clarky":
        groups, cur = [], []
        for p in pts:
            if p is None:
                if cur:
                    groups.append(cur); cur = []
            else:
                cur.append(p)
        if cur:
            groups.append(cur)
        groups = [g for g in groups if len(g) > 5]
        up, lo = np.array(groups[0]), np.array(groups[1])
        xy = np.vstack([up[::-1], lo[1:]])
    else:
        xy = np.array([p for p in pts if p is not None])
    return xy


def split(xy):
    """Selig 格式 → 上表面、下表面（都从前缘到后缘）与前缘下标。"""
    ile = int(np.argmin(xy[:, 0]))
    up = xy[:ile + 1][::-1]
    lo = xy[ile:]
    return up, lo, ile


def _interp(x, xs, ys):
    o = np.argsort(xs, kind="stable")
    return np.interp(x, xs[o], ys[o])


def half_thickness_at_points(xy):
    """每个原始点处的半厚度 yt 与中弧线 yc（前缘点 yt = 0）。"""
    up, lo, ile = split(xy)
    yt = np.zeros(len(xy)); yc = np.zeros(len(xy))
    # 上表面点：xy[0..ile]
    xu, yu = xy[:ile + 1, 0], xy[:ile + 1, 1]
    ylu = _interp(xu, lo[:, 0], lo[:, 1])
    yt[:ile + 1] = 0.5 * (yu - ylu); yc[:ile + 1] = 0.5 * (yu + ylu)
    xl, yl = xy[ile:, 0], xy[ile:, 1]
    yul = _interp(xl, up[:, 0], up[:, 1])
    yt[ile:] = 0.5 * (yul - yl); yc[ile:] = 0.5 * (yul + yl)
    yt[ile] = 0.0; yc[ile] = xy[ile, 1]
    return yt, yc, ile


def max_thickness(xy, n=2001):
    """竖直方向的最大厚度与位置、最大弯度与位置（在 0..1 的细网格上插值）。"""
    up, lo, _ = split(xy)
    x = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    yu = _interp(x, up[:, 0], up[:, 1]); yl = _interp(x, lo[:, 0], lo[:, 1])
    t = yu - yl; c = 0.5 * (yu + yl)
    i, j = int(np.argmax(t)), int(np.argmax(np.abs(c)))
    return dict(t=float(t[i]), x_t=float(x[i]), camber=float(c[j]), x_camber=float(x[j]),
                area=float(np.trapz(t, x)))


def scale_thickness(xy, k):
    """厚度乘 k、中弧线不变。k = 1 时返回原数组的逐位拷贝。"""
    if k == 1.0:
        return xy.copy()
    yt, _, ile = half_thickness_at_points(xy)
    out = xy.copy()
    out[:ile + 1, 1] = xy[:ile + 1, 1] + (k - 1.0) * yt[:ile + 1]
    out[ile + 1:, 1] = xy[ile + 1:, 1] - (k - 1.0) * yt[ile + 1:]
    return out


def scale_all(xy, k):
    """整个外形的 y 乘 k（厚度与弯度一起放大）。只用于检验 APC 的缩放方式。"""
    out = xy.copy(); out[:, 1] = k * xy[:, 1]
    return out


def resample(xy, n=201):
    """重采样到统一的余弦 x 网格（上表面从后缘到前缘、下表面从前缘到后缘，Selig 格式），用于两个翼型按比例混合。"""
    up, lo, _ = split(xy)
    x = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    yu = _interp(x, up[:, 0], up[:, 1]); yl = _interp(x, lo[:, 0], lo[:, 1])
    return np.vstack([np.column_stack([x[::-1], yu[::-1]]), np.column_stack([x[1:], yl[1:]])])


def blend(xyA, xyB, f, n=201):
    """按比例 f 混合两个翼型的坐标（f = 0 为 A，1 为 B），在统一网格上逐点线性插值 y。"""
    a, b = resample(xyA, n), resample(xyB, n)
    out = a.copy(); out[:, 1] = (1 - f) * a[:, 1] + f * b[:, 1]
    return out


# ---------------- PE0 ----------------
_AF_RE = re.compile(r"AIRFOIL(\d):\s*([0-9.]+),\s*(\S+)\s*\((.*?)\)")


def pe0_airfoils(path):
    """PE0 文件尾的翼型段落 → [(站位 英寸, 标签, 说明)]。例如 10x5E：[(0.95, 'E63', 'Transition Start, Airfoil 1'), (3.66, 'APC12', 'Transition End, Airfoil 2')]。"""
    txt = Path(path).read_text(errors="ignore")
    return [(float(m[1]), m[2], m[3]) for m in _AF_RE.findall(txt)]


def transition_fraction(station_in, a1_in, a2_in):
    """站位处第二个翼型的比例：a1 以内 0，a2 以外 1，中间按半径线性。"""
    if a2_in <= a1_in:
        return np.where(np.asarray(station_in) >= a2_in, 1.0, 0.0)
    return np.clip((np.asarray(station_in) - a1_in) / (a2_in - a1_in), 0.0, 1.0)
