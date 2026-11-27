"""板位姿判定 board_gate_v1：手机采集时“这一帧能不能计入覆盖”与流水线“这一帧位姿合格、可用于重建”用同一套规则（2026-11-20，Andy 定）。

Andy 的原话：“如果一个照片不可用，应该直接在手机端剔除吧，就是采集的时候，到最后应用，标准应该是完全一样的。”

Swift 端的实现在 app/PropScan/Core/Sources/Board/BoardGate.swift（OpenCV 部分在 PSOpenCV.mm 的 ps_board_gate_v1_corners），
逐步与这里相同。两端的常数由 tools/check_board_gate_consistency.py 核对（读两份源码比较），改常数要两边一起改，并换一个规则名。

逐步：
  1. 原图灰度（手机：相机亮度平面；流水线：保存的 JPEG 按 cv2.IMREAD_GRAYSCALE 读）按 DOWNSCALE×DOWNSCALE 块取平均缩小，
     整数和加一半再整除（与 Swift GuideInputs.lumaDown 相同的取整）。
  2. 缩小图上 ArUco 检测（DICT 按板文件；角点细化 CORNER_REFINE_SUBPIX、窗口 SMALL_SUBPIX_WIN，其余参数取 OpenCV 默认）。
     只留板上有的编号。
  3. 角点换回原图坐标：x_full = DOWNSCALE * x_small + (DOWNSCALE - 1) / 2（块平均缩小时小图像素中心在原图块的中心）。
  4. 原图上 cv2.cornerSubPix 细化：窗口 FULL_SUBPIX_WIN、零区 (-1, -1)、最多 SUBPIX_MAX_ITER 次或移动小于 SUBPIX_EPS 像素。
  5. 标记数少于 MIN_MARKERS → insufficient_markers。
  6. 物方四角按固定的标记向内偏差 INSET_MM 补偿（float32，与 BoardPoseEstimator.set_inset 相同），
     solvePnP IPPE、再以它为初值 ITERATIVE（无畸变针孔模型）；IPPE 失败或结果不是有限数 → pnp_failed。
  7. 重投影 RMS（原图像素）超过 MAX_RMS_PX → reprojection_rms_exceeded。
  8. 相机在板面以下或板面上（板坐标里相机中心 z ≤ 0）→ camera_below_board。
  9. 以上都过 → 合格。

常数的来源（数据见 notes/workflow_lab/2026-11-20_board_gate_v1/）：
  - DOWNSCALE 4：缩小图只用来找标记，角点都在原图上细化。手机要能判定按视角可计入的每一帧（约每秒 30 帧）：
    9-23 两份会话的位姿回放里，每秒只判定 10 帧时覆盖图比每帧判定少 30° 到 75°（没轮到判定的帧不计入）。
    Mac 上一帧的判定 1/4 单线程中位 13.7 ms，1/2 让 OpenCV 多线程也要约 28 ms，所以取 1/4（与手机 2026-10-04 起重新锚定用的缩小倍数相同）。
    代价：与流水线原来的 4K 直接检测相比，1/4 时相机中心相差中位 0.21、0.28 mm（10-04、9-23 21:01，各抽约 130 帧，
    原做法 RMS 不到 3.5 px 的帧；九成 0.68、1.04 mm），1/2 时 0.15、0.18 mm；差别来自 1/4 图上检出、4K 上本来认不出的标记，
    它们的角点细化不到位，残差大，这样的帧多半被 4.0 px 的门槛拒掉。
  - INSET_MM 0.22：已有五份会话由流水线估出的向内偏差 0.193（10-04）、0.195（10-10 00:34）、0.216（9-23 14:05）、
    0.275（9-23 21:01）、0.287（9-23 21:09）mm 的中位数，取两位小数。
  - MAX_RMS_PX 4.0：流水线原来按会话自适应（中位加 3 倍稳健标准差，限 2 到 4 px），论文用的 9-23 21:01、21:09、10-04、10-10 00:34
    四份会话都落在上限 4.00 px；固定为 4.0 后这四份会话的门槛不变。
  - MIN_MARKERS 4：Andy 2026-10-25 定，与流水线 --board-min-markers 默认值相同。
"""
from __future__ import annotations

import numpy as np

try:
    import cv2
except ImportError:  # 只读常数时（一致性检查）不需要 cv2
    cv2 = None

NAME = "board_gate_v1"
DOWNSCALE = 4
SMALL_SUBPIX_WIN = 3
FULL_SUBPIX_WIN = 5
SUBPIX_MAX_ITER = 30
SUBPIX_EPS = 0.1
INSET_MM = 0.22
MAX_RMS_PX = 4.0
MIN_MARKERS = 4

REASONS = ("insufficient_markers", "pnp_failed", "reprojection_rms_exceeded", "camera_below_board")


def constants() -> dict:
    """写进 meta.json 的 board_gate 与 board_poses.json 的常数（两端同名同值）。"""
    return {"name": NAME, "downscale": DOWNSCALE, "small_subpix_win": SMALL_SUBPIX_WIN, "full_subpix_win": FULL_SUBPIX_WIN,
            "subpix_max_iter": SUBPIX_MAX_ITER, "subpix_eps": SUBPIX_EPS, "inset_mm": INSET_MM, "max_rms_px": MAX_RMS_PX,
            "min_markers": MIN_MARKERS}


def session_gate(meta: dict):
    """会话 meta.json 标了哪套板位姿判定：board_gate.name 为 board_gate_v1 时返回 "v1"，否则 None（旧会话，按原来的自适应规则）。"""
    g = meta.get("board_gate") if isinstance(meta, dict) else None
    if isinstance(g, dict) and g.get("name") == NAME:
        return "v1"
    return None


def constants_mismatch(meta: dict) -> dict:
    """meta.json 里记的常数与这里不同的项（{名: [meta 的, 这里的]}）；相同时为空。"""
    g = meta.get("board_gate") or {}
    out = {}
    for k, v in constants().items():
        if k in g and g[k] != v and not (isinstance(v, float) and isinstance(g[k], (int, float)) and abs(g[k] - v) < 1e-9):
            out[k] = [g[k], v]
    return out


def box_downscale(gray: np.ndarray, f: int = DOWNSCALE) -> np.ndarray:
    """f×f 块平均缩小，(和 + f²/2) // f²；宽高按整除截掉余下的行列（与 Swift GuideInputs.lumaDown 相同）。"""
    h, w = gray.shape[0] // f, gray.shape[1] // f
    s = gray[:h * f, :w * f].reshape(h, f, w, f).astype(np.uint32).sum(axis=(1, 3))
    n = f * f
    return ((s + n // 2) // n).astype(np.uint8)


class BoardGateV1:
    """一帧的板位姿判定。estimator：propscan.board.BoardPoseEstimator（用它的板几何与 solve；向内偏差在这里设成 INSET_MM）。"""

    def __init__(self, estimator):
        if cv2 is None:
            raise RuntimeError("需要 opencv-contrib-python")
        self.est = estimator
        self.est.set_inset(INSET_MM)
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        p.cornerRefinementWinSize = SMALL_SUBPIX_WIN
        self.detector = cv2.aruco.ArucoDetector(estimator.dictionary, p)

    def detect(self, gray: np.ndarray):
        """第 1 到 4 步：返回 (corners 列表，每个 (4, 2) float64 原图像素；ids 列表)。"""
        small = box_downscale(gray, DOWNSCALE)
        cs, ids, _ = self.detector.detectMarkers(small)
        if ids is None:
            return [], []
        keep = [(c.reshape(4, 2), int(i)) for c, i in zip(cs, ids.flatten()) if int(i) in self.est.obj]
        if not keep:
            return [], []
        pts = (np.concatenate([c for c, _ in keep]).astype(np.float32) * np.float32(DOWNSCALE)
               + np.float32((DOWNSCALE - 1) / 2.0)).reshape(-1, 1, 2)
        pts = cv2.cornerSubPix(gray, pts, (FULL_SUBPIX_WIN, FULL_SUBPIX_WIN), (-1, -1),
                               (cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS, SUBPIX_MAX_ITER, SUBPIX_EPS)).reshape(-1, 2)
        corners = [pts[4 * k:4 * k + 4].astype(np.float64) for k in range(len(keep))]
        return corners, [i for _, i in keep]

    def evaluate(self, gray: np.ndarray, fx, fy, cx, cy) -> dict:
        """第 1 到 9 步。返回 ok、reason（合格时 None）、n_markers、rms_px、T_cam_from_board_mm（解出时）、corners、ids。"""
        corners, ids = self.detect(gray)
        out = {"ok": False, "reason": None, "n_markers": len(ids), "rms_px": None, "T": None, "corners": corners, "ids": ids}
        if len(ids) < MIN_MARKERS:
            out["reason"] = "insufficient_markers"
            return out
        T, rms = self.est.solve(corners, ids, fx, fy, cx, cy)
        if T is None or not np.isfinite(T).all() or rms is None or not np.isfinite(rms):
            out["reason"] = "pnp_failed"
            return out
        out.update(T=T, rms_px=float(rms))
        if rms > MAX_RMS_PX:
            out["reason"] = "reprojection_rms_exceeded"
            return out
        # 板坐标里的相机中心 z = (T⁻¹)[2, 3]；只取这一项：-(R[:,2] · t)
        cz = -float(T[:3, 2] @ T[:3, 3])
        if not cz > 0:
            out["reason"] = "camera_below_board"
            return out
        out["ok"] = True
        return out
