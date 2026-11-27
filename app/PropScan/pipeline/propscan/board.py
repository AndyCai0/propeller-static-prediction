"""ArUco 网格板：几何定义、检测器、单帧位姿解算。

板坐标系（与 fixture/board.json 一致）：
- 原点在板中心；
- X 沿列方向，指向印刷面的右侧；
- Y 沿行方向，指向印刷面的上方；
- Z = X × Y，从印刷面朝外（板贴在底板上时即朝上，与立柱同向）；
- 单位 mm。
标记编号按行优先：id = row * cols + col，row 0 是印刷面最上一行。
每个标记的四角顺序与 OpenCV 一致：左上、右上、右下、左下。
"""
from __future__ import annotations

import numpy as np

try:
    import cv2
except ImportError:  # make_board.py 在没有 cv2 的环境里只用几何函数
    cv2 = None


def grid_board_corners(cols: int, rows: int, marker_mm: float, gap_mm: float):
    """返回 (ids, corners_mm)。corners_mm 形状 (N, 4, 3)。"""
    pitch = marker_mm + gap_mm
    ids = []
    corners = []
    for r in range(rows):
        for c in range(cols):
            cx = (c - (cols - 1) / 2.0) * pitch
            cy = ((rows - 1) / 2.0 - r) * pitch
            h = marker_mm / 2.0
            ids.append(r * cols + c)
            corners.append([[cx - h, cy + h, 0.0],
                            [cx + h, cy + h, 0.0],
                            [cx + h, cy - h, 0.0],
                            [cx - h, cy - h, 0.0]])
    return np.array(ids, dtype=np.int32), np.array(corners, dtype=np.float64)


def board_extent_mm(cols: int, rows: int, marker_mm: float, gap_mm: float):
    return cols * marker_mm + (cols - 1) * gap_mm, rows * marker_mm + (rows - 1) * gap_mm


def board_json(cols, rows, marker_mm, gap_mm, dict_name="DICT_4X4_50"):
    ids, corners = grid_board_corners(cols, rows, marker_mm, gap_mm)
    w, h = board_extent_mm(cols, rows, marker_mm, gap_mm)
    return {
        "type": "aruco_grid", "dict": dict_name,
        "marker_mm": marker_mm, "gap_mm": gap_mm, "cols": cols, "rows": rows,
        "width_mm": w, "height_mm": h,
        "frame": {"origin": "board centre", "units": "mm",
                  "x": "along columns, toward the right of the printed face",
                  "y": "along rows, toward the top of the printed face",
                  "z": "x cross y, out of the printed face (up when glued on the base plate)"},
        "corner_order": ["top-left", "top-right", "bottom-right", "bottom-left"],
        "markers": [{"id": int(i), "row": int(i) // cols, "col": int(i) % cols,
                     "corners_mm": corners[k].tolist()} for k, i in enumerate(ids)],
    }


# 每个标记四角（左上、右上、右下、左下）指向标记中心的方向，板坐标（x 向右、y 向上）。
INWARD = np.array([[1.0, -1.0], [-1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]])


class BoardPoseEstimator:
    """用 meta.json 的 board 字段建板，逐帧检测标记并 solvePnP。

    inset_mm：每个标记的黑框每条边向内缩的毫米数（见 tabletop_board.estimate_marker_inset）。
    位姿按缩进后的四角解；为 0 时与原来的做法完全相同。
    dist：镜头畸变系数（OpenCV 顺序 k1 k2 p1 p2 k3）；None 按无畸变针孔模型，与流水线其余部分一致。
    """

    def __init__(self, board: dict, min_markers: int = 4, inset_mm: float = 0.0, dist=None):
        if cv2 is None:
            raise RuntimeError("需要 opencv-contrib-python")
        if board.get("type") != "aruco_grid":
            raise ValueError(f"不支持的板类型: {board.get('type')}")
        self.cols = int(board["cols"])
        self.rows = int(board["rows"])
        self.marker_mm = float(board["marker_mm"])
        self.gap_mm = float(board["gap_mm"])
        self.min_markers = min_markers
        dict_id = getattr(cv2.aruco, board.get("dict", "DICT_4X4_50"))
        self.dictionary = cv2.aruco.getPredefinedDictionary(dict_id)
        ids, corners = grid_board_corners(self.cols, self.rows, self.marker_mm, self.gap_mm)
        self.ids = ids
        self.nominal = {int(i): corners[k].astype(np.float64) for k, i in enumerate(ids)}
        self.set_inset(inset_mm)
        self.dist = None if dist is None else np.asarray(dist, np.float64)
        self.last_detail = {}
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 5
        self.detector = cv2.aruco.ArucoDetector(self.dictionary, params)

    def set_inset(self, inset_mm: float):
        self.inset_mm = float(inset_mm)
        shift = np.column_stack([INWARD * self.inset_mm, np.zeros(4)])
        self.obj = {i: (c + shift).astype(np.float32) for i, c in self.nominal.items()}

    def detect(self, gray: np.ndarray):
        corners, ids, _ = self.detector.detectMarkers(gray)
        if ids is None:
            return [], []
        out_c, out_i = [], []
        for c, i in zip(corners, ids.flatten()):
            if int(i) in self.obj:
                out_c.append(c.reshape(4, 2).astype(np.float64))
                out_i.append(int(i))
        return out_c, out_i

    def marker_inset(self, corners, ids):
        """一帧里标记黑框每条边向内缩了多少毫米；标记少于 4 个或单应求不出时返回 None。

        做法：检出的角点与名义四角拟合一个单应（整块板），把角点用单应的逆映回板面，
        映回的点减名义位置，按四角各自指向标记中心的方向取分量，所有角平均，再除以 2（两个方向的分量之和）。
        单应只吸收整块板的透视，吸收不了每个标记各自缩小，所以缩进量留在残差里。
        """
        if len(ids) < 4:
            return None
        O = np.concatenate([self.nominal[i][:, :2] for i in ids])
        P = np.concatenate(corners).reshape(-1, 2)
        # 镜头畸变使远离像心的标记略微放大、近处的略微缩小，整块板平均下来抵消，这里不去畸变
        H, _ = cv2.findHomography(O, P, 0)
        if H is None or not np.isfinite(H).all():
            return None
        back = cv2.perspectiveTransform(P.reshape(-1, 1, 2), np.linalg.inv(H)).reshape(-1, 4, 2)
        res = back - O.reshape(-1, 4, 2)
        return float(np.mean(np.sum(res * INWARD[None], axis=2)) / 2.0)

    def solve(self, corners, ids, fx, fy, cx, cy, inset_mm=None):
        """由检出的角点解位姿。返回 (T_cam_from_board 4x4 [mm], reproj_rms_px) 或 (None, None)。"""
        if inset_mm is None:
            obj_map = self.obj
        else:
            shift = np.column_stack([INWARD * float(inset_mm), np.zeros(4)])
            obj_map = {i: c + shift for i, c in self.nominal.items()}
        obj = np.concatenate([obj_map[i] for i in ids], axis=0).astype(np.float64)
        img = np.concatenate(corners, axis=0).astype(np.float64)
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        D = self.dist
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, D, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return None, None
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, D, rvec=rvec, tvec=tvec,
                                      useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
        err = np.linalg.norm(proj.reshape(-1, 2) - img, axis=1)
        rms = float(np.sqrt(np.mean(err ** 2)))
        R, _ = cv2.Rodrigues(rvec)
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = tvec.flatten()
        return T, rms

    def estimate(self, gray: np.ndarray, fx, fy, cx, cy):
        """返回 (T_cam_from_board 4x4 [mm], n_markers, reproj_rms_px) 或 (None, n, None)。

        缩进不为 0 时，last_detail 里另存按名义四角（不补偿）解出的位姿与 RMS，供核对补偿的影响。
        """
        corners, ids = self.detect(gray)
        self.last_detail = {"corners": corners, "ids": ids}
        if len(ids) < self.min_markers:
            return None, len(ids), None
        T, rms = self.solve(corners, ids, fx, fy, cx, cy)
        if T is None:
            return None, len(ids), None
        if self.inset_mm != 0.0:
            T0, rms0 = self.solve(corners, ids, fx, fy, cx, cy, inset_mm=0.0)
            self.last_detail.update(T_uncompensated=T0, rms_uncompensated=rms0)
        return T, len(ids), rms
