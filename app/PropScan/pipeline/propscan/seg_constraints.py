"""板模式下 iPad 屏幕范围以外的桨分割约束（2026-10-10 任务 I 加）。

为什么要它：屏幕范围以外的桨靠 macOS 的前景分割（Vision）分出。叶尖背后有杂物时（10-10 00:34 的会话：电脑键盘、纸袋、
人的衣服紧挨着板），Vision 会把杂物连进桨的掩码，或把叶尖切掉。流水线在分割前已经知道桨心、展向、标称半径和桨的高度，
第一遍截面之后还知道各站的弦长与桨叶角，这里用它们约束板外的掩码。两层，都只作用于屏幕范围以外（屏幕以内仍按板判据）：

1. 几何约束（SpanBand.band_image）：桨只可能在展向线两端一条窄带里。带子是桌面坐标系里的一组长方体：沿展向到
   标称半径加 tip_margin，横向半宽 = 该处弦长的一半加 lateral_margin，竖直方向与交给 Vision 的裁剪带相同（桨的中间高度 ±20 mm）。
   投到画面里取各段的凸包之并；带外的前景像素一律去掉（当作不是物体）。
   第一遍截面之前（120 个视角）：中心、展向取找位置与按掩码定高给出的值，弦长按保守上限 0.22R（APC 11x9 的最大 c/R 约 0.167），
   横向余量 12 mm、叶尖余量 25 mm。余量的依据：找位置给的桨心与两叶尖中点在 00:22 相差 8.4 mm、00:34 约 10 mm（桨轴核对），
   展向差 2° 在叶尖处约 5 mm。
   第一遍截面之后（贴弦帧）：中心、展向取两叶尖中点与两叶尖连线，横向半宽取各站量得的 |弦中点切向位置| + 弦长 × cos β / 2
   （两叶与相邻站取大）加 10 mm，叶尖余量 15 mm。
2. 深度约束（SpanBand.depth_far）：有 LiDAR 深度的帧里，每个深度格反投成三维点，离上面那条带子（第一遍的带子）超过 far_mm（40 mm）
   的算"远"。只做粗排除，不靠它定边：
   - 远的格子要连同周围 8 格都远才算（桨叶边上混了背景深度的格子不算），置信度低于 1 的格子不算；
   - 板外前景里判为远的像素记为"不知道"，不是"不是物体"：薄叶尖在深度图里常整格混成背景的深度（CaptureGuide.swift 的
     ProfileSampler 说明里记过），记为不知道时最多是这一帧在那里不作数，不会把真的叶尖削掉；
   - 支撑物（瓶子）所在的竖直圆柱里的点不算远：那一块另有"不是物体"的处理（tabletop.support_silhouette）。
   "离带子的距离"而不只是"离桨所在平面的高度"：站着的人、竖着的纸袋在桨的高度上也有点，只看高度排除不了。

两层默认都不做（reconstruct_tabletop.py 的 --span-band、--depth-gate 打开）。2026-10-10 在 00:34、00:22、10-04 三个会话上
与"只把分割范围加长到标称半径"相比都没有变好：第 1 层可信站 10/11、6/11、9/11（只加长范围 10/11、8/11、9/11）；
第 2 层在侧面低角度的帧里 LiDAR 量不到桨叶（桨叶处给的是背后衣服、桌面的深度），把真的桨叶记为不知道，10-04 叶尖可用视角减半。
00:34 原来 0/11 的主要原因是分割范围与粗外形范围按找位置得的半径（90 mm）定、比桨短，不是背景杂物（见 REPORT_I）。

叶尖定准（tabletop.refine_tips）只用叶尖周围掩码没有被两层约束截过的视角：colour_views 记下每个视角里紧挨着被去掉
（或被记为不知道）的像素的掩码像素（cut_px），tip_cut_views 看它们落不落在叶尖附近的一块（沿展向叶尖往里 25 mm 到往外 30 mm、
横向 ±30 mm、高度 ±20 mm 投到画面上的凸包）。落进去的视角这一端不用，记数写进日志。两层都关时没有 cut_px，行为与原来相同。
"""
from __future__ import annotations

import math

import cv2
import numpy as np

BAND_CHORD_MAX_C_R = 0.22          # 第一遍截面之前弦长的保守上限（c/R）
BAND_LATERAL_MARGIN_MM = 12.0      # 第一遍：横向余量
BAND_TIP_MARGIN_MM = 25.0          # 第一遍：叶尖余量（沿展向超出标称半径）
BAND_Z_HALF_MM = 20.0              # 竖直方向：桨的中间高度 ± 这么多（与交给 Vision 的裁剪带相同）
PASS2_LATERAL_MARGIN_MM = 10.0     # 贴弦帧：横向余量
PASS2_TIP_MARGIN_MM = 15.0         # 贴弦帧：叶尖余量
BAND_SEGMENT_MM = 10.0             # 带子沿展向分段投影的长度
DEPTH_FAR_MM = 40.0                # 深度约束：LiDAR 点离带子超过这么远算远
DEPTH_MIN_CONF = 1                 # 深度约束：置信度（ARKit 0 低、1 中、2 高）不低于这个才用
SUPPORT_EXEMPT_MM = 10.0           # 支撑物圆柱半径加这么多以内、顶面以下的点不算远
TIP_ZONE_IN_MM = 25.0              # 叶尖附近的一块：沿展向从叶尖往里
TIP_ZONE_OUT_MM = 30.0             # 往外
TIP_ZONE_HALF_WIDTH_MM = 30.0      # 横向半宽
TIP_ZONE_HALF_HEIGHT_MM = 20.0     # 高度半宽
CUT_MIN_PX = 3                     # cut_px 每隔一个像素取一个；叶尖附近至少这么多个才算截过
CUT_SUBSAMPLE = 2


class SpanBand:
    """桌面坐标系（T_tw，z 沿桌面法向）里沿展向的一条带子。

    centre_xy、dir_xy：带子中线经过的点与方向；half_len：沿展向半长；widths：[(离中心的展向距离 mm, 横向半宽 mm), ...]
    （按距离升序，线性插值，两头外推取端值）；z_lo、z_hi：高度范围。
    band、depth：两层各自是否开启。support：tabletop 的 support 字典（深度约束豁免支撑物用），没有为 None。
    """

    def __init__(self, T_tw, centre_xy, dir_xy, half_len, widths, z_lo, z_hi, band=True, depth=True, support=None,
                 far_mm=DEPTH_FAR_MM, depth_band=None, label=""):
        self.T_tw = np.asarray(T_tw, float)
        self.T_wt = np.linalg.inv(self.T_tw)
        self.c = np.asarray(centre_xy, float)[:2]
        d = np.asarray(dir_xy, float)[:2]
        self.e = d / np.linalg.norm(d)
        self.n = np.array([-self.e[1], self.e[0]])
        self.L = float(half_len)
        w = sorted((float(a), float(b)) for a, b in widths)
        self.w_s = np.array([a for a, _ in w])
        self.w_v = np.array([b for _, b in w])
        self.z_lo, self.z_hi = float(z_lo), float(z_hi)
        self.band, self.depth = bool(band), bool(depth)
        self.support = support
        self.far_mm = float(far_mm)
        self.depth_band = depth_band if depth_band is not None else self      # 深度约束量距离用的带子
        self.label = label

    @property
    def active(self):
        return self.band or self.depth

    def width(self, s_abs):
        return np.interp(s_abs, self.w_s, self.w_v)

    def info(self):
        return {"label": self.label, "band": self.band, "depth": self.depth, "centre_xy_table": self.c.tolist(),
                "dir_xy_table": self.e.tolist(), "half_len_mm": self.L, "z_range_mm": [self.z_lo, self.z_hi],
                "width_knots_mm": [[float(a), float(b)] for a, b in zip(self.w_s, self.w_v)],
                "depth_far_mm": self.far_mm if self.depth else None}

    # ------------------------------------------------------------ 几何
    def _table_to_world(self, P):
        return P @ self.T_wt[:3, :3].T + self.T_wt[:3, 3]

    def segments_table(self):
        """各段长方体的 8 个角点（桌面坐标），每段 (8, 3)。"""
        n_seg = max(2, int(math.ceil(2 * self.L / BAND_SEGMENT_MM)))
        ss = np.linspace(-self.L, self.L, n_seg + 1)
        out = []
        for a, b in zip(ss[:-1], ss[1:]):
            lo, hi = (min(abs(a), abs(b)) if a * b > 0 else 0.0), max(abs(a), abs(b))
            w = float(max([self.width(lo), self.width(hi)] + [v for s, v in zip(self.w_s, self.w_v) if lo <= s <= hi]))
            cs = []
            for s in (a, b):
                for y in (-w, w):
                    for z in (self.z_lo, self.z_hi):
                        xy = self.c + s * self.e + y * self.n
                        cs.append([xy[0], xy[1], z])
            out.append(np.array(cs))
        return out

    def band_image(self, T_cw, K, rect):
        """带子投到画面上，rect = (x0, y0, 宽, 高) 这一块的 0/1 图（uint8）；投不出来（在相机后面）的段整段当作在带子里。"""
        x0, y0, bw, bh = rect
        img = np.zeros((bh, bw), np.uint8)
        fx, fy, cx, cy = K
        for corners in self.segments_table():
            Pc = self._table_to_world(corners) @ T_cw[:3, :3].T + T_cw[:3, 3]
            if (Pc[:, 2] <= 10).any():
                img[:] = 1                         # 不应发生；发生时不约束这一帧
                return img
            uv = np.stack([fx * Pc[:, 0] / Pc[:, 2] + cx - x0, fy * Pc[:, 1] / Pc[:, 2] + cy - y0], axis=1)
            cv2.fillConvexPoly(img, cv2.convexHull(np.round(uv).astype(np.int32)), 1)
        return img

    def band_polygons(self, T_cw, K):
        """画叠加图用：各段在原图上的凸包。"""
        fx, fy, cx, cy = K
        polys = []
        for corners in self.segments_table():
            Pc = self._table_to_world(corners) @ T_cw[:3, :3].T + T_cw[:3, 3]
            if (Pc[:, 2] <= 10).any():
                continue
            uv = np.stack([fx * Pc[:, 0] / Pc[:, 2] + cx, fy * Pc[:, 1] / Pc[:, 2] + cy], axis=1)
            polys.append(cv2.convexHull(np.round(uv).astype(np.int32)))
        return polys

    def distance(self, P_table):
        """桌面坐标的点离带子（实心）的距离，mm。"""
        d = P_table[:, :2] - self.c
        s = d @ self.e
        y = d @ self.n
        ds = np.maximum(np.abs(s) - self.L, 0.0)
        dy = np.maximum(np.abs(y) - self.width(np.minimum(np.abs(s), self.L)), 0.0)
        z = P_table[:, 2]
        dz = np.maximum(np.maximum(self.z_lo - z, z - self.z_hi), 0.0)
        return np.sqrt(ds * ds + dy * dy + dz * dz)

    # ------------------------------------------------------------ 深度
    def depth_far(self, fr, rect):
        """这一帧 rect 这一块里 LiDAR 判为"离带子远"的像素（bool）；没有深度时返回 None。"""
        if min(fr.depth_size) == 0:
            return None
        try:
            dep = fr.read_depth().astype(np.float64) * 1000.0
        except (OSError, ValueError):
            return None
        conf = fr.read_conf()
        valid = np.isfinite(dep) & (dep > 0)
        if conf is not None:
            valid &= conf >= DEPTH_MIN_CONF
        dh, dw = dep.shape
        fx, fy, cx, cy = fr.depth_intrinsics()
        us, vs = np.meshgrid(np.arange(dw, dtype=np.float64), np.arange(dh, dtype=np.float64))
        z = np.where(valid, dep, 0.0)
        Pc = np.stack([(us - cx) / fx * z, (vs - cy) / fy * z, z], axis=-1).reshape(-1, 3)
        W = fr.pose_arkit
        Pw = Pc @ W[:3, :3].T + 1000.0 * W[:3, 3]
        Pt = Pw @ self.T_tw[:3, :3].T + self.T_tw[:3, 3]
        dist = self.depth_band.distance(Pt).reshape(dh, dw)
        far = valid & (dist > self.far_mm)
        sp = self.support
        if sp is not None and sp.get("radius_mm"):
            r_h = np.hypot(Pt[:, 0], Pt[:, 1]).reshape(dh, dw)
            far &= ~((r_h <= sp["radius_mm"] + SUPPORT_EXEMPT_MM) & (Pt[:, 2].reshape(dh, dw) <= sp["z_top_mm"] + 5.0))
        # 远的格子要周围 8 格也都远（无效的格子当作不远）：桨叶边上混了背景深度的格子不排除
        far = cv2.erode(far.astype(np.uint8), np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
        x0, y0, bw, bh = rect
        w, h = fr.rgb_size
        cols = np.clip(((np.arange(x0, x0 + bw) + 0.5) * dw / w).astype(int), 0, dw - 1)
        rows = np.clip(((np.arange(y0, y0 + bh) + 0.5) * dh / h).astype(int), 0, dh - 1)
        return far[rows[:, None], cols[None, :]]

    # ------------------------------------------------------------ 贴弦帧用的带子
    def refined(self, T_tw, T_pw, rows, R_mm, R_nominal_mm=None):
        """第一遍截面之后的带子：中心、展向取两叶尖中点与连线，横向半宽按各站量得的弦线。深度约束仍按第一遍的带子量距离。"""
        T_tp = np.asarray(T_tw) @ np.linalg.inv(np.asarray(T_pw))
        centre, span = T_tp[:2, 3], T_tp[:2, 2]
        w0 = 0.5 * BAND_CHORD_MAX_C_R * (R_nominal_mm or R_mm) + BAND_LATERAL_MARGIN_MM
        by_r = {}
        for r in rows:
            ext = []
            for b in ("A", "B"):
                c, beta, my = r.get(f"c_R_{b}_sil"), r.get(f"beta_deg_{b}_sil"), r.get(f"chord_mid_y_{b}_sil")
                if c is not None and beta is not None and my is not None and np.isfinite([c, beta, my]).all():
                    ext.append(abs(float(my)) + 0.5 * float(c) * R_mm * math.cos(math.radians(float(beta))))
            if ext:
                by_r[round(float(r["r_R"]), 2)] = max(ext)
        knots = []
        rs = sorted(by_r)
        for i, rr in enumerate(rs):
            near = [by_r[q] for q in rs[max(0, i - 1):i + 2]]
            knots.append((rr * R_mm, max(near) + PASS2_LATERAL_MARGIN_MM))
        if len(knots) < 3:
            knots = [(0.0, w0), (R_mm, w0)]
        else:
            knots = [(0.0, max(k[1] for k in knots))] + knots      # 毂附近量不到：取各站最大
        half_len = max(R_mm, R_nominal_mm or 0.0) + PASS2_TIP_MARGIN_MM
        return SpanBand(T_tw, centre, span, half_len, knots, self.z_lo, self.z_hi, band=self.band, depth=self.depth,
                        support=self.support, far_mm=self.far_mm, depth_band=self.depth_band, label="pass2")


def initial_band(T_tw, R_nominal_mm, z_mid_mm, band=True, depth=True, support=None, far_mm=DEPTH_FAR_MM):
    """第一遍（120 个视角）用的带子：中心、展向是 T_tw 的原点与 x 轴（找位置、按掩码定高给出的）。"""
    w0 = 0.5 * BAND_CHORD_MAX_C_R * R_nominal_mm + BAND_LATERAL_MARGIN_MM
    return SpanBand(T_tw, (0.0, 0.0), (1.0, 0.0), R_nominal_mm + BAND_TIP_MARGIN_MM, [(0.0, w0), (R_nominal_mm, w0)],
                    z_mid_mm - BAND_Z_HALF_MM, z_mid_mm + BAND_Z_HALF_MM, band=band, depth=depth, support=support,
                    far_mm=far_mm, label="pass1")


def cut_pixels(mask_s, removed_s, x0, y0):
    """掩码里紧挨着被去掉（或改记为不知道）的像素的那些像素，原图坐标 (N, 2) int32，每隔 CUT_SUBSAMPLE 取一个。"""
    if removed_s is None or not removed_s.any():
        return np.zeros((0, 2), np.int32)
    near = cv2.dilate(removed_s.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    ys, xs = np.nonzero(near & (mask_s > 0))
    sel = slice(None, None, CUT_SUBSAMPLE)
    return np.stack([xs[sel] + x0, ys[sel] + y0], axis=1).astype(np.int32)


def tip_cut_views(views, T_tw, tipA_xy, tipB_xy, height_mm):
    """叶尖附近掩码被两层约束截过的视角下标：{"A": set, "B": set}。没有 cut_px 的视角不算。"""
    T_wt = np.linalg.inv(np.asarray(T_tw, float))
    A0, B0 = np.asarray(tipA_xy, float)[:2], np.asarray(tipB_xy, float)[:2]
    e = (A0 - B0) / max(float(np.linalg.norm(A0 - B0)), 1e-9)
    nrm = np.array([-e[1], e[0]])
    zones = {}
    for end, P, sgn in (("A", A0, 1.0), ("B", B0, -1.0)):
        cs = []
        for s in (-TIP_ZONE_IN_MM, TIP_ZONE_OUT_MM):
            for y in (-TIP_ZONE_HALF_WIDTH_MM, TIP_ZONE_HALF_WIDTH_MM):
                for z in (height_mm - TIP_ZONE_HALF_HEIGHT_MM, height_mm + TIP_ZONE_HALF_HEIGHT_MM):
                    xy = P + sgn * s * e + y * nrm
                    cs.append([xy[0], xy[1], z])
        zones[end] = np.array(cs) @ T_wt[:3, :3].T + T_wt[:3, 3]
    out = {"A": set(), "B": set()}
    for i, v in enumerate(views):
        cut = v.get("cut_px")
        if cut is None or len(cut) < CUT_MIN_PX:
            continue
        T, (fx, fy, cx, cy) = v["T"], v["K"]
        for end, Pw in zones.items():
            Pc = Pw @ T[:3, :3].T + T[:3, 3]
            if (Pc[:, 2] <= 10).any():
                continue
            uv = np.stack([fx * Pc[:, 0] / Pc[:, 2] + cx, fy * Pc[:, 1] / Pc[:, 2] + cy], axis=1)
            hull = cv2.convexHull(np.round(uv).astype(np.int32)).reshape(-1, 2)
            bx0, by0 = hull.min(axis=0)
            bx1, by1 = hull.max(axis=0)
            sel = (cut[:, 0] >= bx0) & (cut[:, 0] <= bx1) & (cut[:, 1] >= by0) & (cut[:, 1] <= by1)
            if sel.sum() < CUT_MIN_PX:
                continue
            m = np.zeros((by1 - by0 + 1, bx1 - bx0 + 1), np.uint8)
            cv2.fillConvexPoly(m, hull - [bx0, by0], 1)
            q = cut[sel] - [bx0, by0]
            if int(m[q[:, 1], q[:, 0]].sum()) >= CUT_MIN_PX:
                out[end].add(i)
    return out


def summarise(infos):
    """colour_views 各帧记录里 constraints 一项的汇总，一行日志。"""
    cs = [i["constraints"] for i in infos if isinstance(i.get("constraints"), dict)]
    if not cs:
        return "分割约束：没有帧用到（Vision 没分出或帧被跳过）"
    nb = sum(1 for c in cs if c.get("band_removed_px", 0) > 0)
    nd = sum(1 for c in cs if c.get("depth_unknown_px", 0) > 0)
    nn = sum(1 for c in cs if c.get("depth") == "none")
    nc = sum(1 for c in cs if c.get("cut_px", 0) >= CUT_MIN_PX)
    return (f"分割约束：{len(cs)} 帧里带子去掉了板外前景的 {nb} 帧，深度把板外前景记为不知道的 {nd} 帧"
            + (f"（{nn} 帧没有深度）" if nn else "") + f"，掩码挨着被去掉部分的 {nc} 帧")
