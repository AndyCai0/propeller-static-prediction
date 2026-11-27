"""逐帧位姿：板解算为主；缺标记的帧用 ARKit 相邻帧链接补入；都没有则丢弃。

输出 T_cam_from_board（4x4，平移单位 mm）。
"""
from __future__ import annotations

import numpy as np

from .board import BoardPoseEstimator


def solve_poses(session, min_markers=4, max_rms_px=2.0, chain_window_sec=3.0,
                consist_rot_deg=2.0, consist_mm=6.0, log=print):
    est = BoardPoseEstimator(session.board, min_markers=min_markers)
    n = len(session.frames)
    board_T = [None] * n
    info = [None] * n
    for k, fr in enumerate(session.frames):
        gray = fr.read_gray()
        fx, fy, cx, cy = fr.intrinsics
        T, nm, rms = est.estimate(gray, fx, fy, cx, cy)
        if T is not None and rms is not None and rms > max_rms_px:
            info[k] = {"source": "aruco_rejected", "n_markers": nm, "rms_px": rms}
            T = None
        elif T is not None:
            info[k] = {"source": "aruco", "n_markers": nm, "rms_px": rms}
        else:
            info[k] = {"source": "none", "n_markers": nm, "rms_px": None}
        board_T[k] = T
        if (k + 1) % 20 == 0 or k + 1 == n:
            log(f"  位姿 {k + 1}/{n}")

    # 板解算位姿互检：平面靶标 PnP 在掠射角下有双解歧义，重投影误差差不多但位姿差很多。
    # 用 ARKit 相对运动把窗口内其它板解算帧的位姿预测到本帧，没有任何一帧支持的位姿作废（改走链接）。
    def predict(i, j):
        W_T_ci = session.frames[i].pose_arkit.copy()
        W_T_cj = session.frames[j].pose_arkit.copy()
        W_T_ci[:3, 3] *= 1000.0
        W_T_cj[:3, 3] *= 1000.0
        return np.linalg.inv(W_T_ci) @ W_T_cj @ board_T[j]

    def pose_diff(A, B):
        dR = A[:3, :3] @ B[:3, :3].T
        ang = np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
        cA = -A[:3, :3].T @ A[:3, 3]
        cB = -B[:3, :3].T @ B[:3, 3]
        return float(ang), float(np.linalg.norm(cA - cB))

    solved_idx = [k for k in range(n) if board_T[k] is not None]
    rejected = []
    for k in solved_idx:
        fk = session.frames[k]
        if fk.pose_arkit is None:
            continue
        cands = [j for j in solved_idx if j != k and session.frames[j].pose_arkit is not None
                 and abs(session.frames[j].t_sec - fk.t_sec) <= chain_window_sec]
        if len(cands) < 2:
            continue
        agree = 0
        for j in cands:
            ang, dist = pose_diff(predict(k, j), board_T[k])
            if ang < consist_rot_deg and dist < consist_mm:
                agree += 1
        if agree == 0:
            rejected.append(k)
    for k in rejected:
        board_T[k] = None
        info[k]["source"] = "aruco_inconsistent"
    if rejected:
        log(f"  板解算位姿互检作废 {len(rejected)} 帧：{[session.frames[k].index for k in rejected]}")

    # ARKit 链接：T_cb(i) = (W_T_ci)^-1 · W_T_cj · T_cb(j)，j 是时间最近且有板位姿的帧
    solved_idx = [k for k in range(n) if board_T[k] is not None]
    for k, fr in enumerate(session.frames):
        if board_T[k] is not None or fr.pose_arkit is None or not solved_idx:
            continue
        j = min(solved_idx, key=lambda i: abs(session.frames[i].t_sec - fr.t_sec))
        fj = session.frames[j]
        if abs(fj.t_sec - fr.t_sec) > chain_window_sec or fj.pose_arkit is None:
            continue
        W_T_ci = fr.pose_arkit.copy()
        W_T_cj = fj.pose_arkit.copy()
        # ARKit 平移单位是米，板位姿单位是 mm
        W_T_ci[:3, 3] *= 1000.0
        W_T_cj[:3, 3] *= 1000.0
        board_T[k] = np.linalg.inv(W_T_ci) @ W_T_cj @ board_T[j]
        info[k]["source_before_chain"] = info[k]["source"]
        info[k]["source"] = "arkit_chain"
        info[k]["chained_from"] = int(fj.index)

    counts = {}
    for i in info:
        counts[i["source"]] = counts.get(i["source"], 0) + 1
    log(f"  位姿来源统计: {counts}")
    return board_T, info
