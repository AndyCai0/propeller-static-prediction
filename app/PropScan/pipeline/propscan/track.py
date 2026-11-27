"""没有位姿的帧用深度配准补入（帧对模型跟踪）。

什么时候用得上：前置路走 AVFoundation 备用路径时没有 ARKit 位姿，彩色图里又看不到足够的标记（下圈时标记板呈掠射角），
这些帧原来只能丢弃（README §4.7 第 13 条），桨叶下表面因此缺观测。这里用相邻已有位姿的帧作初值，把该帧的深度点云
配准到已融合的模型上求位姿；成功的帧并入跟踪用的粗模型，再去带动下一帧。做法与 Open3D_TrueDepth_registration
（BSD-2，深度点云配准加位姿图）同类，但目标是已有模型而不是两两配准，不需要位姿图。

前提：相邻帧之间运动小（10 fps 手持绕行约 1–2°、1–2 cm）。帧间隔大时初值太远，ICP 不收敛，该帧仍然丢弃。
只在合成数据上用人为扰动的初值检验过收敛范围（tools/test_tracking.py），没有在连续的真实序列上运行过。
"""
from __future__ import annotations

import numpy as np
import open3d as o3d

from .fusion import TSDFFusion, mask_depth_to_box
from .refine import frame_cloud_board


def _model_cloud(fusion, voxel_mm):
    pcd = fusion.extract_points()
    if len(pcd.points) == 0:
        return None
    pcd = pcd.voxel_down_sample(voxel_mm)
    if not pcd.has_normals():
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=4 * voxel_mm, max_nn=30))
    return pcd


def track_frame(fr, T_init, target, box_min, box_max, conf_min, corr_mm=(15.0, 6.0, 2.0), max_iter=40):
    """从初值 T_init（T_cam_from_board）出发，把这一帧的深度点云配准到 target（板系点云，带法向）。

    返回 (T 或 None, 记录)。对应距离分三级，先宽后窄；第一级 15 mm 是为了容纳相邻帧之间 1 cm 左右的平移。
    """
    src = frame_cloud_board(fr, T_init, box_min, box_max, conf_min, voxel_mm=1.0)
    if src is None or len(src.points) < 300:
        return None, {"reason": "too_few_points", "n_src": 0 if src is None else len(src.points)}
    crit = o3d.pipelines.registration.ICPConvergenceCriteria(relative_fitness=1e-7, relative_rmse=1e-7,
                                                              max_iteration=max_iter)
    dT = np.eye(4)
    reg = None
    for c in corr_mm:
        reg = o3d.pipelines.registration.registration_icp(
            src, target, c, dT, o3d.pipelines.registration.TransformationEstimationPointToPlane(), crit)
        dT = reg.transformation
    T = np.asarray(T_init) @ np.linalg.inv(dT)
    ang = float(np.degrees(np.arccos(np.clip((np.trace(dT[:3, :3]) - 1) / 2, -1, 1))))
    rec = {"fitness": float(reg.fitness), "rmse_mm": float(reg.inlier_rmse), "rot_deg": ang,
           "shift_mm": float(np.linalg.norm(dT[:3, 3])), "n_src": len(src.points)}
    return T, rec


def baseline_rmse(session, board_T, target, box_min, box_max, conf_min, n_sample=8):
    """已有位姿的帧以自身位姿为初值配准后的残差中位数。它反映深度噪声与模型粗细，用来给补入的帧定接受线。"""
    idx = [k for k, T in enumerate(board_T) if T is not None]
    if not idx:
        return None
    step = max(1, len(idx) // n_sample)
    vals = []
    for k in idx[::step][:n_sample]:
        T, rec = track_frame(session.frames[k], board_T[k], target, box_min, box_max, conf_min)
        if T is not None:
            vals.append(rec["rmse_mm"])
    return float(np.median(vals)) if vals else None


def recover_missing_poses(session, board_T, pose_info, box_min, box_max, conf_min, max_gap_frames=15,
                          min_fitness=0.6, rmse_ratio=1.3, voxel_mm=1.0, trunc_mm=4.0, refresh_every=5, log=print):
    """给 board_T 里为 None 的帧补位姿。返回 (board_T, pose_info, n_recovered)。原地不改，返回新列表。

    接受线：配准残差不超过已有位姿帧残差中位数的 rmse_ratio 倍。合成数据里收敛到错误位置的帧残差是正常值的
    1.5 倍以上，正常收敛的在 1.1 倍以内（tools/test_tracking.py）。宁可少补，不收错的位姿。
    """
    n = len(session.frames)
    out = list(board_T)
    missing = [k for k in range(n) if out[k] is None]
    posed = [k for k in range(n) if out[k] is not None]
    if not missing or not posed:
        return out, pose_info, 0

    fusion = TSDFFusion(voxel_mm=voxel_mm, trunc_mm=trunc_mm)

    def integrate(k):
        fr = session.frames[k]
        depth = fr.read_depth().astype(np.float64) * 1000.0
        conf = fr.read_conf()
        if conf is not None and conf_min > 0:
            depth[conf < conf_min] = 0.0
        depth[~np.isfinite(depth)] = 0.0
        fx, fy, cx, cy = fr.depth_intrinsics()
        if box_min is not None:
            depth = mask_depth_to_box(depth, out[k], fx, fy, cx, cy, np.asarray(box_min), np.asarray(box_max))
        if np.count_nonzero(depth):
            fusion.integrate(depth, fx, fy, cx, cy, out[k])

    for k in posed:
        integrate(k)
    target = _model_cloud(fusion, voxel_mm)
    if target is None:
        return out, pose_info, 0
    base = baseline_rmse(session, out, target, box_min, box_max, conf_min)
    if base is None:
        return out, pose_info, 0
    max_rmse_mm = rmse_ratio * base
    log(f"  深度跟踪：已有位姿帧的配准残差中位 {base:.3f} mm，接受线 {max_rmse_mm:.3f} mm")

    posed_set = set(posed)
    todo = set(missing)
    failed = set()
    recovered = 0
    since_refresh = 0
    while todo:
        # 取离已有位姿的帧最近（按帧号）的那一帧
        best = None
        for k in todo:
            j = min(posed_set, key=lambda i: abs(i - k))
            gap = abs(j - k)
            if best is None or gap < best[0] or (gap == best[0] and k < best[1]):
                best = (gap, k, j)
        gap, k, j = best
        todo.discard(k)
        if gap > max_gap_frames:
            failed.add(k)
            continue
        T, rec = track_frame(session.frames[k], out[j], target, box_min, box_max, conf_min)
        ok = T is not None and rec["fitness"] >= min_fitness and rec["rmse_mm"] <= max_rmse_mm
        info = dict(pose_info[k]) if pose_info[k] else {}
        info["tracking"] = {**rec, "from": int(session.frames[j].index), "accepted": bool(ok)}
        if ok:
            out[k] = T
            info["source_before_tracking"] = info.get("source")
            info["source"] = "depth_tracking"
            posed_set.add(k)
            integrate(k)
            recovered += 1
            since_refresh += 1
            if since_refresh >= refresh_every:
                t2 = _model_cloud(fusion, voxel_mm)
                if t2 is not None:
                    target = t2
                since_refresh = 0
        else:
            failed.add(k)
        pose_info[k] = info
    log(f"  深度跟踪补位姿：缺 {len(missing)} 帧，补入 {recovered} 帧，仍缺 {len(failed)} 帧")
    return out, pose_info, recovered
