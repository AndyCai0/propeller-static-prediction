"""逐帧位姿精修：以融合模型为目标，用每帧的深度点云做点到面 ICP。

板解算的位姿（平面靶标 PnP）在 25 cm 距离上有 0.1–0.5° 与 1–3 mm 的误差，会把桨叶融合成双影；
深度点云对模型配准可以把这部分误差压下去。
"""
from __future__ import annotations

import numpy as np
import open3d as o3d

from .fusion import mask_depth_to_box, unproject


def frame_cloud_board(fr, T_cam_from_board, box_min, box_max, conf_min, voxel_mm=0.6):
    depth = fr.read_depth().astype(np.float64) * 1000.0
    conf = fr.read_conf()
    if conf is not None and conf_min > 0:
        depth[conf < conf_min] = 0.0
    depth[~np.isfinite(depth)] = 0.0
    fx, fy, cx, cy = fr.depth_intrinsics()
    if box_min is not None:
        depth = mask_depth_to_box(depth, T_cam_from_board, fx, fy, cx, cy, box_min, box_max)
    pts_c = unproject(depth, fx, fy, cx, cy).reshape(-1, 3)
    pts_c = pts_c[depth.reshape(-1) > 0]
    if len(pts_c) == 0:
        return None
    T_bc = np.linalg.inv(T_cam_from_board)
    pts_b = pts_c @ T_bc[:3, :3].T + T_bc[:3, 3]
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts_b))
    return pcd.voxel_down_sample(voxel_mm)


def model_cloud(mesh, voxel_mm=0.5):
    pcd = o3d.geometry.PointCloud(mesh.vertices)
    if len(mesh.vertex_normals) == len(mesh.vertices):
        pcd.normals = mesh.vertex_normals
    pcd = pcd.voxel_down_sample(voxel_mm)
    if not pcd.has_normals():
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=2.0, max_nn=30))
    return pcd


def refine_poses_icp(session, board_T, mesh, box_min, box_max, conf_min, max_corr_mm=1.5,
                     max_iter=30, min_fitness=0.3, log=print):
    target = model_cloud(mesh)
    n = len(session.frames)
    out = list(board_T)
    stats = []
    crit = o3d.pipelines.registration.ICPConvergenceCriteria(relative_fitness=1e-7, relative_rmse=1e-7,
                                                              max_iteration=max_iter)
    for k, fr in enumerate(session.frames):
        T = board_T[k]
        if T is None:
            continue
        src = frame_cloud_board(fr, T, box_min, box_max, conf_min)
        if src is None or len(src.points) < 200:
            stats.append({"index": fr.index, "skipped": True})
            continue
        reg = o3d.pipelines.registration.registration_icp(
            src, target, max_corr_mm, np.eye(4),
            o3d.pipelines.registration.TransformationEstimationPointToPlane(), crit)
        dT = reg.transformation
        ang = np.degrees(np.arccos(np.clip((np.trace(dT[:3, :3]) - 1) / 2, -1, 1)))
        shift = float(np.linalg.norm(dT[:3, 3]))
        rec = {"index": fr.index, "fitness": float(reg.fitness), "rmse_mm": float(reg.inlier_rmse),
               "rot_deg": float(ang), "shift_mm": shift, "n_src": len(src.points)}
        if reg.fitness >= min_fitness:
            out[k] = T @ np.linalg.inv(dT)
            rec["applied"] = True
        else:
            rec["applied"] = False
        stats.append(rec)
        if (k + 1) % 20 == 0 or k + 1 == n:
            log(f"  ICP {k + 1}/{n}")
    applied = [s for s in stats if s.get("applied")]
    if applied:
        log(f"  ICP 应用 {len(applied)} 帧：转角中位 {np.median([s['rot_deg'] for s in applied]):.3f}°，"
            f"平移中位 {np.median([s['shift_mm'] for s in applied]):.3f} mm，"
            f"残差中位 {np.median([s['rmse_mm'] for s in applied]):.3f} mm")
    return out, stats
