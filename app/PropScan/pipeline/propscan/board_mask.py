"""板模式下找遮挡物：按板位姿和板的图案合成"应该看到的画面"，与实际画面不一样的地方就是桨、瓶子这类挡在屏幕前的东西。

为什么要它：tabletop.py 原来的两种颜色判据都假设"桌面是单一颜色、桨是范围里唯一的中性色物体"。
iPad 显示的黑白标记板不满足这一点：2026-09-23 14:05 的真机数据里，饱和度判据因为范围里大半是黑白板而跳过，
色度判据把板的无彩色当成桌面、把棕色桌面当成物体，掩码完全反了。

屏幕上应该看到什么（板坐标，毫米，原点在板中心）：
- 标记：board json 的 markers，bits 1 白 0 黑（含最外一圈黑边），行 0 在上，每格边长 marker_mm / 6；
  json 里没有 bits 时（reconstruct.py 由 meta 生成的 board_from_meta.json）按 ArUco 字典生成，两者已核对一致（48 个全同）。
- 白色板面：标记区域加四周 display.margin_mm 的白边（13 英寸版 230 × 174 mm）。
- 板外的屏幕区域：显示 display.background_rgb 的颜色（2026-09-23 前 App 是中灰 128，之后是黑）。
- 屏幕可显示区 265.19 × 199.14 mm，整机外形 281.58 × 215.53 mm，都以板中心为中心（苹果给配件厂商的尺寸图，README §3.3），
  两者之间是黑色边框。四角是圆角，半径没有核对，角上一块当作两种区域都可能。机身厚 5.1 mm，斜着看时露出的侧面当作边框或桌面都可能。

各区域在画面里是什么颜色，每帧从画面本身量（各区域内部像素的中位数），不用设定值：曝光、屏幕亮度和视角都会改变它们。
设定的板外颜色只在这一区域量不出来时用来推算。

对准：板位姿按无畸变针孔模型解，这份数据的镜头有径向畸变（README §4.7b），离像心远处投影差几个像素。
所以每帧用本帧检出的标记角点求一个改正场（仿射加一个径向 r² 项），把合成图对准到 1 像素左右。
挡住的标记检不出来，那里的改正由周围检出的标记外推；离检出的标记越远，允许的对准误差越大（reach_px 分三档放宽）。

判据：每个像素只要与"附近可能出现的区域颜色"之一接近，或者落在两个相邻区域颜色的连线上（边缘的混合色），就算没被挡住。
中性灰的桨落在黑白两色的连线上，所以黑白格边缘附近几个像素内的桨像素判不出来，留下细缝，用闭运算补上；
这些细缝只在桨内部，不影响桨的外轮廓，除非桨的边缘恰好与格子边平行且离得很近。
屏幕外（桌面）按"与桌面颜色不同"判断（先试饱和度，再试色度，与 tabletop.py 的两种判据相同），桌面模型只用外形以外的像素估计。
桌面模型建不起来时，那一块记为"不知道"（unknown），调用方把它当作看不到，而不是当作没有物体。
"""
from __future__ import annotations

import os

import cv2
import numpy as np

# 苹果尺寸图：iPad Pro 13-inch (M5)，有效显示区与整机外形，毫米；机身厚度
IPAD13_SCREEN_MM = (265.19, 199.14)
IPAD13_OUTER_MM = (281.58, 215.53)
IPAD13_THICKNESS_MM = 5.1
SCREEN_CORNER_MM = 14.0      # 屏幕圆角：角上这么大的正方形里边框、屏幕底色都可能（半径未核对，取宽一些）
OUTER_CORNER_MM = 22.0       # 外形圆角：角上这么大的正方形里边框、桌面都可能

OUTSIDE, BEZEL, SCREEN_BG, WHITE, BLACK, SCREEN_CORNER, OUTER_CORNER, SIDE = 0, 1, 2, 3, 4, 5, 6, 7
CLASS_NAMES = {BEZEL: "bezel", SCREEN_BG: "screen_background", WHITE: "board_white", BLACK: "marker_black"}
# 相邻、边缘处会混色的区域对
ADJACENT = ((WHITE, BLACK), (WHITE, SCREEN_BG), (SCREEN_BG, BEZEL), (WHITE, BEZEL), (BLACK, BEZEL))


def marker_bits(board):
    """{id: 6×6 的 0/1 数组}。json 里有 bits 就用，没有按 ArUco 字典生成。"""
    out = {}
    for m in board.get("markers", []) or []:
        if isinstance(m, dict) and "bits" in m:
            out[int(m["id"])] = np.array(m["bits"], np.uint8)
    if not out:
        dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, board.get("dict", "DICT_4X4_50")))
        for i in range(int(board["cols"]) * int(board["rows"])):
            out[i] = (cv2.aruco.generateImageMarker(dic, i, 6) > 127).astype(np.uint8)
    return out


def _kmat(K):
    return np.array([[K[0], 0, K[2]], [0, K[1], K[3]], [0, 0, 1.0]])


class BoardScene:
    """板、屏幕与 iPad 外形的几何，和按位姿投到画面里的区域图。"""

    def __init__(self, board, mm_per_px=0.1, background_gray=None, screen_mm=None, outer_mm=None, thickness_mm=None):
        from .board import grid_board_corners
        self.board = board
        disp = board.get("display") or {}
        meta = board.get("meta_board") or {}        # reconstruct.py 由 meta.json 生成的 board_from_meta.json 把原始字段放在这里
        margin = float(disp.get("margin_mm", board.get("margin_mm", meta.get("margin_mm", 6.0))))
        cols, rows = int(board["cols"]), int(board["rows"])
        self.marker_mm, gap = float(board["marker_mm"]), float(board["gap_mm"])
        w = cols * self.marker_mm + (cols - 1) * gap
        h = rows * self.marker_mm + (rows - 1) * gap
        self.board_half = (w / 2 + margin, h / 2 + margin)
        # 屏幕与外形尺寸：json 的 display 里有 screen_mm、outer_mm 就用，否则按 iPad Pro 13 英寸（目前只有这一种显示板）
        self.screen_half = tuple(0.5 * np.array(screen_mm or disp.get("screen_mm") or IPAD13_SCREEN_MM))
        self.outer_half = tuple(0.5 * np.array(outer_mm or disp.get("outer_mm") or IPAD13_OUTER_MM))
        self.thickness = float(thickness_mm if thickness_mm is not None else IPAD13_THICKNESS_MM)
        if background_gray is None:
            rgb = disp.get("background_rgb", meta.get("background_rgb"))
            background_gray = float(np.mean(rgb)) if rgb is not None else 128.0
        self.background_gray = float(background_gray)
        self.mpp = float(mm_per_px)
        ids, corners = grid_board_corners(cols, rows, self.marker_mm, gap)
        self.corners = {int(i): corners[k] for k, i in enumerate(ids)}
        self.bits = marker_bits(board)
        self.labels = self._render()
        ox, oy = self.outer_half
        # 板面毫米 (x, y, 1) → 区域图像素（像素中心在整数坐标）
        self.A = np.array([[1 / self.mpp, 0, ox / self.mpp - 0.5], [0, -1 / self.mpp, oy / self.mpp - 0.5], [0, 0, 1.0]])

    def info(self):
        return {"board_with_margin_mm": [2 * self.board_half[0], 2 * self.board_half[1]],
                "screen_mm": [2 * self.screen_half[0], 2 * self.screen_half[1]],
                "outer_mm": [2 * self.outer_half[0], 2 * self.outer_half[1]], "thickness_mm": self.thickness,
                "background_gray_setting": self.background_gray}

    def _render(self):
        ox, oy = self.outer_half
        W, H = int(round(2 * ox / self.mpp)), int(round(2 * oy / self.mpp))
        lab = np.full((H, W), BEZEL, np.uint8)

        def box(x0, y0, x1, y1):
            c0, c1 = int(round((x0 + ox) / self.mpp)), int(round((x1 + ox) / self.mpp))
            r0, r1 = int(round((oy - y1) / self.mpp)), int(round((oy - y0) / self.mpp))
            return slice(max(r0, 0), max(r1, 0)), slice(max(c0, 0), max(c1, 0))
        sx, sy = self.screen_half
        bx, by = self.board_half
        lab[box(-sx, -sy, sx, sy)] = SCREEN_BG
        for ax in (-1, 1):
            for ay in (-1, 1):
                x0, x1 = sorted((ax * sx, ax * (sx - SCREEN_CORNER_MM)))
                y0, y1 = sorted((ay * sy, ay * (sy - SCREEN_CORNER_MM)))
                lab[box(x0, y0, x1, y1)] = SCREEN_CORNER
                x0, x1 = sorted((ax * ox, ax * (ox - OUTER_CORNER_MM)))
                y0, y1 = sorted((ay * oy, ay * (oy - OUTER_CORNER_MM)))
                sl = box(x0, y0, x1, y1)
                sub = lab[sl]
                sub[sub == BEZEL] = OUTER_CORNER
        lab[box(-bx, -by, bx, by)] = WHITE
        cell = self.marker_mm / 6.0
        for i, c in self.corners.items():
            bits = self.bits.get(i)
            if bits is None:
                continue
            x0, y1 = c[0, 0], c[0, 1]
            for r in range(6):
                for q in range(6):
                    if bits[r, q] == 0:
                        lab[box(x0 + q * cell, y1 - (r + 1) * cell, x0 + (q + 1) * cell, y1 - r * cell)] = BLACK
        return lab

    # ------------------------------------------------------------ 投影与改正场
    @staticmethod
    def _proj(P, T, K):
        Pc = P @ T[:3, :3].T + T[:3, 3]
        return np.stack([K[0] * Pc[:, 0] / Pc[:, 2] + K[2], K[1] * Pc[:, 1] / Pc[:, 2] + K[3]], axis=1), Pc[:, 2]

    @staticmethod
    def _design(uv, K):
        """改正场的设计矩阵：du = a0 + a1 x + a2 y + k·fx·x·r²，dv = b0 + b1 x + b2 y + k·fy·y·r²（x、y 为归一化坐标）。"""
        x = (uv[:, 0] - K[2]) / K[0]
        y = (uv[:, 1] - K[3]) / K[1]
        r2 = x * x + y * y
        n = len(uv)
        X = np.zeros((2 * n, 7))
        X[0::2, 0], X[0::2, 1], X[0::2, 2] = 1.0, x, y
        X[1::2, 3], X[1::2, 4], X[1::2, 5] = 1.0, x, y
        X[0::2, 6] = K[0] * x * r2
        X[1::2, 6] = K[1] * y * r2
        return X

    def field(self, uv, K, corr):
        if corr is None:
            return np.zeros_like(uv)
        return (self._design(uv, K) @ corr["coef"]).reshape(-1, 2)

    def correction(self, corners, ids, T_cb, K, inset_mm=0.0):
        """本帧的改正场：检出角点减投影角点，最小二乘拟合（剔除离群点三轮）。角点少于 12 个返回 None。"""
        from .board import INWARD
        if len(ids) < 3:
            return None
        shift = np.column_stack([INWARD * inset_mm, np.zeros(4)])
        P = np.concatenate([self.corners[i] + shift for i in ids])
        uv, _ = self._proj(P, T_cb, K)
        d = np.concatenate(corners).reshape(-1, 2) - uv
        X = self._design(uv, K)
        keep = np.ones(len(d), bool)
        coef = None
        for _ in range(3):
            if keep.sum() < 12:
                return None
            coef, *_ = np.linalg.lstsq(X[np.repeat(keep, 2)], d[keep].ravel(), rcond=None)
            r = np.linalg.norm(d - (X @ coef).reshape(-1, 2), axis=1)
            keep = r <= max(1.0, 3.0 * 1.4826 * np.median(r[keep]))
        res = np.linalg.norm(d - (X @ coef).reshape(-1, 2), axis=1)
        return {"coef": coef, "k_radial": float(coef[6]), "rms_before_px": float(np.sqrt(np.mean(np.sum(d ** 2, 1)))),
                "rms_after_px": float(np.sqrt(np.mean(res[keep] ** 2))), "n_corners": int(keep.sum())}

    def label_image(self, T_cb, K, size, scale=1.0, corr=None, rect=None, grid=8):
        """区域图投到画面里，uint8 区域代码。size 为原图 (w, h)；scale 缩放；rect = (x0, y0, x1, y1) 为缩放后坐标里要算的范围。

        每 grid 个像素取一个点：减去改正场得到针孔投影位置，用板平面单应的逆映回板面，查区域图；其间线性插值后按最近邻取值。
        机身侧面（外形以外、机身立方体投影以内）记为 SIDE。
        """
        W, H = int(round(size[0] * scale)), int(round(size[1] * scale))
        x0, y0, x1, y1 = rect if rect is not None else (0, 0, W, H)
        w, h = x1 - x0, y1 - y0
        us = x0 + np.arange(0, w + grid, grid, dtype=np.float64)
        vs = y0 + np.arange(0, h + grid, grid, dtype=np.float64)
        U, V = np.meshgrid(us, vs)
        uv = np.stack([(U.ravel() + 0.5) / scale - 0.5, (V.ravel() + 0.5) / scale - 0.5], axis=1)   # 原图像素
        uv = uv - self.field(uv, K, corr)             # 改正场变化平缓，在观测点处取值与在投影点处取值只差高阶小量
        Hb = _kmat(K) @ np.column_stack([T_cb[:3, 0], T_cb[:3, 1], T_cb[:3, 3]])       # 板面 (x, y, 1) → 原图像素
        p = np.column_stack([uv, np.ones(len(uv))]) @ (self.A @ np.linalg.inv(Hb)).T
        mx = (p[:, 0] / p[:, 2]).reshape(U.shape).astype(np.float32)
        my = (p[:, 1] / p[:, 2]).reshape(U.shape).astype(np.float32)
        mx[(p[:, 2] <= 0).reshape(U.shape)] = -1e6
        big = ((len(us) - 1) * grid + 1, (len(vs) - 1) * grid + 1)          # resize 端点对齐：格点落在 k·grid 处
        mx = cv2.resize(mx, big, interpolation=cv2.INTER_LINEAR)[:h, :w]
        my = cv2.resize(my, big, interpolation=cv2.INTER_LINEAR)[:h, :w]
        lab = cv2.remap(self.labels, mx, my, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=OUTSIDE)
        ox, oy = self.outer_half
        slab = np.array([[sx * ox, sy * oy, z] for z in (0.0, -self.thickness) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        buv, bz = self._proj(slab, T_cb, K)
        if (bz > 10).all():
            buv = buv + self.field(buv, K, corr)
            hull = cv2.convexHull(np.round((buv + 0.5) * scale - 0.5 - [x0, y0]).astype(np.int32))
            m = np.zeros((h, w), np.uint8)
            cv2.fillConvexPoly(m, hull, 1)
            lab[(m > 0) & (lab == OUTSIDE)] = SIDE
        return lab


def _seg_dist(img, a, b):
    """各像素到颜色 a、b 连线段的距离。img float32 (h, w, 3)。"""
    ab = (np.asarray(b) - np.asarray(a)).astype(np.float32)
    L = float(ab @ ab)
    if L < 1e-6:
        return np.linalg.norm(img - a, axis=2)
    t = np.clip(((img - a) @ ab) / L, 0.0, 1.0)
    return np.linalg.norm(img - (a + t[..., None] * ab), axis=2)


def _table_split(sub, region):
    """桌面上的物体：先按饱和度（桨比桌面更接近灰色），再按色度（颜色与桌面不同）。返回 (物体掩码或 None, 记录)。"""
    from . import tabletop as TT
    m, info = TT._saturation_split(sub, region)
    if m is not None:
        info["method"] = "saturation"
        return m, info
    m2, info2 = TT._chroma_split(sub, region)
    if m2 is not None:
        info2["saturation_failed"] = info.get("skipped")
        return m2, info2
    info2["saturation_failed"] = info.get("skipped")
    return None, info2


PATTERN_HIDDEN_RATIO = 0.4      # 图案判据：观察到的局部对比不到应有对比的这个比例，算被挡住
PATTERN_MIN_CONTRAST = 0.25     # 图案判据：应有的局部对比（0/1 图的局部标准差）不低于这个值才用图案判据
PATTERN_UNIFORM_MAX = 0.08      # 应有对比低于这个值的地方（白边、黑底、大块同色格的内部）用颜色差


def occlusion_mask(img, scene, T_cb, K, scale=1.0, detect=None, inset_mm=0.0, reach_px=(3.0, 6.0, 10.0),
                   thr=None, thr_dark=35.0, roi=None, rect=None, table_roi=None, outside_mask=None, return_debug=False,
                   pattern="gate"):
    """画面里挡住屏幕（或与桌面颜色不同）的像素。

    pattern：屏幕以内的图案判据（2026-09-23 晚加）。逐像素比颜色差要求应有画面与实拍对准到几个像素以内，整圈采集离得远
    （每像素约 0.28 mm，一格 3.7 mm 只有 13 像素）又有运动模糊时，每个黑格的边缘都会被判成一圈"物体"，连成网接到桨上，
    找桨和求高度都失败。图案判据看的是"应有的黑白图案在这里还看不看得见"：在约一格半的窗口里算应有 0/1 图与实拍亮度
    （按白格、黑格的颜色归一）的局部标准差，应有对比高而实拍对比不到它的 PATTERN_HIDDEN_RATIO 倍就是被挡住；对准差几个
    像素、模糊几个像素都不影响，阴影只把对比按比例压低也不影响；边界精度约半格。应有对比很低的地方（白边、黑底、
    大块同色格的内部）仍用颜色差。
      "only"：屏幕以内只用图案判据（粗，找桨位置、按掩码求高度用）；
      "gate"：颜色差判出的像素只保留离图案判据结果一格半以内的（细，轮廓用：去掉远处的格边网，桨边上仍是颜色差的精度）；
      "off"：只用颜色差（原来的做法）。

    img：原图 BGR（全分辨率）。T_cb：T_cam_from_board（mm）。K：(fx, fy, cx, cy) 原图内参。
    detect：(corners, ids) 本帧检出的标记角点（原图像素），给出时用来求改正场并决定各处允许的对准误差。
    reach_px：原图像素，离检出的标记 150 px 以内、150 到 500 px、500 px 以外三档允许的对准误差（含模糊）。
    rect：缩放后坐标里只算这一块 (x0, y0, x1, y1)；roi：与 rect 同尺寸（没有 rect 时与缩放后整图同尺寸）的 0/1 图。
    thr：亮区颜色差阈值（BGR 欧氏距离），None 时按区域内的噪声定，限制在 30 到 60；thr_dark：暗区比应有亮度高出多少灰度算遮挡物。
    table_roi：与 roi 同尺寸，桌面上（屏幕外形以外）只在这里面找物体；None 时与 roi 相同。
    outside_mask：与 roi 同尺寸的 0/1 图（Vision 的掩码）。给出时外形以外和外形边上一圈都用它，不用桌面颜色判据；屏幕以内仍按板判据。
    返回 (遮挡物掩码 uint8, 不知道的区域 uint8, 记录)；return_debug 时另返回 (区域图, 差异图)。
    """
    h0, w0 = img.shape[:2]
    W, H = int(round(w0 * scale)), int(round(h0 * scale))
    x0, y0, x1, y1 = rect if rect is not None else (0, 0, W, H)
    corr = None
    if detect is not None and len(detect[1]) < 8:
        detect = None                   # 检出的标记太少（多是模糊的帧），角点本身不可靠，不用来改正
    if detect is not None:
        corr = scene.correction(detect[0], detect[1], T_cb, K, inset_mm)
    lab = scene.label_image(T_cb, K, (w0, h0), scale=scale, corr=corr, rect=(x0, y0, x1, y1))
    h, w = lab.shape
    if scale == 1.0:
        sub = img[y0:y1, x0:x1]
    else:
        X0, Y0 = int(np.floor(x0 / scale)), int(np.floor(y0 / scale))
        X1, Y1 = min(w0, int(np.ceil(x1 / scale))), min(h0, int(np.ceil(y1 / scale)))
        sub = cv2.resize(img[Y0:Y1, X0:X1], (w, h), interpolation=cv2.INTER_AREA)
    f = cv2.GaussianBlur(sub, (0, 0), 0.7).astype(np.float32)
    info = {"correction": None if corr is None else {k: v for k, v in corr.items() if k != "coef"}}
    # 各处允许的对准误差：离本帧检出的标记越远（改正场靠外推）越大
    zone = np.zeros((h, w), np.uint8)
    if detect is not None and len(detect[1]):
        near = np.ones((h, w), np.uint8)
        for c in detect[0]:
            q = np.round((c + 0.5) * scale - 0.5 - [x0, y0]).astype(np.int32)
            cv2.fillConvexPoly(near, q, 0)
        dist = cv2.distanceTransform(near, cv2.DIST_L2, 3) / scale           # 原图像素
        zone[dist > 150] = 1
        zone[dist > 500] = 2
    else:
        zone[:] = 2
    # 模糊大、角点残差大的帧对准差，允许的误差按改正后的残差放大
    grow = max(1.0, (corr["rms_after_px"] / 1.5) if corr is not None else 2.0)
    info["reach_px"] = [round(rp * grow, 1) for rp in reach_px]
    kers = [cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
            for r in (max(1, int(round(rp * grow * scale))) for rp in reach_px)]

    def dilate(m):
        out = np.zeros_like(m, bool)
        for z, k in enumerate(kers):
            out |= (cv2.dilate(m, k) > 0) & (zone == z)
        return out
    members = {BEZEL: (BEZEL, SCREEN_CORNER, OUTER_CORNER, SIDE), SCREEN_BG: (SCREEN_BG, SCREEN_CORNER),
               WHITE: (WHITE,), BLACK: (BLACK,)}
    # 暗区（黑格、边框）靠近亮区（白色板面、屏幕底色）的地方被亮区的光晕抬亮：14:05 的数据里黑格离白格 5 px 处约 55，
    # 25 px 处约 25（全分辨率，约 0.16 mm/px），差得比阈值还大。所以暗区的颜色按"离最近亮区的距离"分档量，逐像素取对应档的值。
    bright = np.isin(lab, (WHITE, SCREEN_BG, SCREEN_CORNER))
    d_bright = cv2.distanceTransform((~bright).astype(np.uint8), cv2.DIST_L2, 5) / scale       # 原图像素
    bins = np.array([0, 2, 4, 6, 8, 11, 14, 18, 23, 30, 40, 60, 1e9])
    b_idx = np.clip(np.digitize(d_bright, bins) - 1, 0, len(bins) - 2)
    clean = None
    if detect is not None and len(detect[1]):
        clean = np.zeros((h, w), np.uint8)
        for c in detect[0]:
            cv2.fillConvexPoly(clean, np.round((c + 0.5) * scale - 0.5 - [x0, y0]).astype(np.int32), 1)
        clean = cv2.erode(clean, kers[0]) > 0          # 检出的标记没有被挡
    possible, colours, expected, noise = {}, {}, {}, []
    er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * kers[0].shape[0] + 1,) * 2)
    for c, codes in members.items():
        m = np.isin(lab, codes).astype(np.uint8)
        possible[c] = dilate(m)
        own = lab == c
        core = cv2.erode(own.astype(np.uint8), er) > 0
        if roi is not None:
            core &= roi > 0
        if core.sum() >= 200:
            px = f[core]
            med = np.median(px, axis=0)
            colours[c] = med
            noise.append(float(np.median(np.linalg.norm(px - med, axis=1))))
        if c in (BLACK, BEZEL) and c in colours:
            src = own if (c != BLACK or clean is None) else own & clean
            prof = np.full((len(bins) - 1, 3), np.nan, np.float32)
            for b in range(len(bins) - 1):
                sel = src & (b_idx == b)
                if sel.sum() >= 30:
                    prof[b] = np.median(f[sel], axis=0)
            ok = np.isfinite(prof[:, 0])
            if ok.sum() >= 2:
                for j in range(3):
                    prof[:, j] = np.interp(np.arange(len(prof)), np.flatnonzero(ok), prof[ok, j])
                expected[c] = prof
    info["colours_bgr"] = {CLASS_NAMES[c]: [round(float(x), 1) for x in v] for c, v in colours.items()}
    info["dark_profile_gray"] = {CLASS_NAMES[c]: [round(float(x), 1) for x in v.mean(axis=1)] for c, v in expected.items()}
    if SCREEN_BG not in colours and WHITE in colours and BLACK in colours:
        # 板外区域量不出来：按设定的显示灰度在黑白之间线性推算（只作后备）
        a = scene.background_gray / 255.0
        colours[SCREEN_BG] = colours[BLACK] + a * (colours[WHITE] - colours[BLACK])
        info["screen_background_from_setting"] = scene.background_gray
    if thr is None:
        thr = float(np.clip(6.0 * (min(noise) if noise else 6.0), 30.0, 60.0))
    info["threshold"] = thr
    info["threshold_dark_gray"] = thr_dark
    # D 是除以阈值后的差异，大于 1 算遮挡物。
    # 暗区（黑格、边框）只看"比应有的亮了多少"（灰度）：黑色玻璃上常有环境的反光，颜色偏得多但不亮
    # （14:05 的数据里边框上一块偏青的反光 BGR 约 [55, 42, 16]，边框本身约 [12, 10, 6]，桨约 [99, 111, 115]）。
    lum = f.mean(axis=2)
    D = np.full((h, w), np.inf, np.float32)
    for c, col in colours.items():
        if c in (BLACK, BEZEL):
            e = expected[c][b_idx].mean(axis=2) if c in expected else float(np.mean(col))
            d = np.maximum(lum - e, 0.0) / thr_dark
        else:
            d = np.linalg.norm(f - col, axis=2) / thr
        D = np.where(possible[c], np.minimum(D, d), D)
    for a, b in ADJACENT:
        if a in colours and b in colours:
            both = possible[a] & possible[b]
            if both.any():
                D = np.where(both, np.minimum(D, _seg_dist(f, colours[a], colours[b]) / thr), D)
    display = np.isin(lab, (BEZEL, SCREEN_BG, WHITE, BLACK, SCREEN_CORNER, OUTER_CORNER, SIDE))
    # 桌面，以及可能是桌面的地方（外形圆角、机身侧面、外形边上对准误差范围内）
    tableish = ~display | np.isin(lab, (OUTER_CORNER, SIDE)) | dilate((~display).astype(np.uint8))
    region = tableish if roi is None else tableish & (roi > 0)
    table_obj = np.zeros((h, w), bool)
    unknown = np.zeros((h, w), bool)
    ext = None
    if outside_mask is not None:
        # 外形以外和外形边上一圈改用调用方给的掩码（Vision）：杂乱的桌面上颜色判据会把键盘、线和叶尖连成一块，Vision 分得开
        ext = outside_mask > 0
        table_obj = ext & region
        info["table"] = {"method": "external_mask"}
    elif region.sum() >= 2000:
        tm, tinfo = _table_split(sub, region)
        info["table"] = {k: v for k, v in tinfo.items() if k in ("skipped", "method", "s_table", "s_obj", "threshold", "table_rg", "saturation_failed")}
        if tm is not None:
            table_obj = (tm > 0) & region
        elif tinfo.get("skipped") not in ("no_object_by_chroma",):
            unknown = ~display                        # 桌面模型建不起来：桌面那一块不作判断
            info["table"]["unknown"] = True
    else:
        info["table"] = {"skipped": "too_few_table_pixels"}
    if table_roi is not None:
        table_obj &= table_roi > 0               # 桨不可能出现的地方（离桨所在高度太远）桌面上的东西不算
    # 可能是桌面的地方：只要桌面判据认为是桌面，就不算遮挡物；外形以外只看桌面判据
    occ_disp = display & (D > 1.0) & ~(tableish & ~table_obj)
    if pattern != "off":
        k_bits = next(iter(scene.bits.values())).shape[0] if scene.bits else 6
        cell_mm = scene.marker_mm / k_bits
        z_board = float((T_cb @ np.array([0.0, 0.0, 0.0, 1.0]))[2])
        cell_px = cell_mm * K[0] * scale / max(z_board, 1.0)
        win = max(3, int(round(1.5 * cell_px)) | 1)
        E = (lab == WHITE).astype(np.float32)
        m1, m2 = cv2.blur(E, (win, win)), cv2.blur(E * E, (win, win))
        C_E = np.sqrt(np.maximum(m2 - m1 * m1, 0.0))
        if WHITE in colours and BLACK in colours:
            lw, lb = float(np.mean(colours[WHITE])), float(np.mean(colours[BLACK]))
        else:
            lw, lb = 220.0, 20.0
        Ln = ((lum - lb) / max(lw - lb, 40.0)).astype(np.float32)
        n1, n2 = cv2.blur(Ln, (win, win)), cv2.blur(Ln * Ln, (win, win))
        C_L = np.sqrt(np.maximum(n2 - n1 * n1, 0.0))
        grid = np.isin(lab, (WHITE, BLACK, SCREEN_BG))
        hidden = grid & (C_E >= PATTERN_MIN_CONTRAST) & (C_L < PATTERN_HIDDEN_RATIO * C_E)
        uniform = display & (C_E < PATTERN_UNIFORM_MAX)
        occ_pat = (hidden | (uniform & (D > 1.0))) & ~(tableish & ~table_obj)
        info["pattern"] = {"mode": pattern, "cell_px": round(float(cell_px), 2), "window_px": int(win),
                           "n_hidden": int(hidden.sum()), "n_colour": int(occ_disp.sum())}
        if pattern == "only":
            occ_disp = occ_pat
        else:
            r = max(1, int(round(1.5 * cell_px)))
            gate = cv2.dilate(occ_pat.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
            occ_disp &= gate
    occ = occ_disp | (~display & table_obj)
    # 外形边上一圈（外形两侧各一个对准误差、外形圆角、机身侧面）：iPad 的铝制侧面、圆角、对准误差都会在这里留下
    # 既不像边框也不像桌面的像素，2026-09-23 的数据里沿着外形连成细线接到叶尖上。这一圈里判为遮挡物的像素改记为"不知道"。
    rim = (display & tableish) | (~display & dilate(display.astype(np.uint8)))
    if ext is not None:
        occ = (occ & ~rim) | (rim & ext)
    else:
        unknown |= occ & rim
        occ &= ~rim
    if roi is not None:
        occ &= roi > 0
    m = occ.astype(np.uint8)
    # 黑白格边缘处的细缝（见文件开头）用闭运算补上，再去掉零星的小点
    rc = max(2, int(round(2 * reach_px[0] * scale)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rc + 1, 2 * rc + 1)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    if roi is not None:
        m &= (roi > 0).astype(np.uint8)
    unk = (unknown & (m == 0)).astype(np.uint8)
    if roi is not None:
        unk &= (roi > 0).astype(np.uint8)
    if return_debug:
        return m, unk, info, (lab, D)
    return m, unk, info


class BoardMasker:
    """给 tabletop._split 用的板模式判据（SPLIT_METHOD = "board"）。

    ctx：{"frame": 帧, "image": 全分辨率 BGR 原图, "scale": 缩放, "offset": (x0, y0) 缩放后坐标里 roi_s 左上角的位置}。
    位姿取 frame.pose_arkit（板模式下已换成板坐标系，米）；检出的角点取 frame.board_detection（tabletop_board.solve_board_poses 留下的）。
    ctx 里可以有 "table_roi"（与 roi_s 同尺寸）：桌面上只在这里面找物体；"outside_mask"：外形以外改用这个掩码（Vision）；
    "pattern"：屏幕以内的图案判据方式（见 occlusion_mask，缺省 "gate"）。
    返回 (掩码, 记录)。记录里 "_unknown" 是判断不了的区域（外形边上一圈里的可疑像素、桌面模型建不起来时的桌面，与 roi_s 同尺寸），
    调用方当作看不到；找"与毂相连的那一块"时要把它当作连通的（叶尖越过 iPad 外形时中间隔着这一圈）。

    默认用 GPU 版（board_mask_gpu.occlusion_mask_gpu_or_cpu，与 occlusion_mask 同签名，GPU 不可用时退回本文件的 occlusion_mask）；
    环境变量 PROPSCAN_BOARD_MASK_GPU=0 时只用 CPU 版。2026-11-20 起默认打开：9-23 21:01 会话按同样参数重建，sections.csv、
    sections_contours.json、board_poses.json 与 CPU 版逐字节相同，用时 1689 s → 812 s（notes/workflow_lab/2026-11-19_bblade_offset/runs/g0_gpu）。
    """

    def __init__(self, scene, inset_mm=0.0):
        self.scene = scene
        self.inset_mm = float(inset_mm)
        self.mask_fn = occlusion_mask
        if os.environ.get("PROPSCAN_BOARD_MASK_GPU", "1") != "0":
            from .board_mask_gpu import occlusion_mask_gpu_or_cpu
            self.mask_fn = occlusion_mask_gpu_or_cpu

    def __call__(self, ctx, roi_s):
        fr = ctx["frame"]
        if fr.pose_arkit is None:
            return None, {"skipped": "no_pose"}
        W = fr.pose_arkit.copy()
        W[:3, 3] *= 1000.0
        T_cb = np.linalg.inv(W)
        x0, y0 = ctx.get("offset", (0, 0))
        rect = (int(x0), int(y0), int(x0) + roi_s.shape[1], int(y0) + roi_s.shape[0])
        det = getattr(fr, "board_detection", None)
        m, unk, info = self.mask_fn(ctx["image"], self.scene, T_cb, fr.intrinsics, scale=ctx.get("scale", 1.0),
                                    detect=det, inset_mm=self.inset_mm, roi=roi_s.astype(np.uint8), rect=rect,
                                    table_roi=ctx.get("table_roi"), outside_mask=ctx.get("outside_mask"),
                                    pattern=ctx.get("pattern", "gate"))
        info["method"] = "board" if ctx.get("outside_mask") is None else "vision+board"
        if unk.any():
            info["_unknown"] = unk
        if m.sum() < 50:
            return None, dict(info, skipped="no_occluder_on_board")
        return m, info
