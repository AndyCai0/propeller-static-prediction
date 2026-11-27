"""Open3D TSDF 融合。世界系 = 板坐标系（mm）。"""
from __future__ import annotations

import numpy as np
import open3d as o3d


def unproject(depth_mm, fx, fy, cx, cy):
    h, w = depth_mm.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    z = depth_mm
    x = (us - cx) / fx * z
    y = (vs - cy) / fy * z
    return np.stack([x, y, z], axis=-1)


def mask_depth_to_box(depth_mm, T_cam_from_board, fx, fy, cx, cy, box_min, box_max):
    """把落在板坐标系包围盒之外的深度像素置 0。用于避免把房间背景也融合进去。"""
    pts_c = unproject(depth_mm, fx, fy, cx, cy).reshape(-1, 3)
    T_bc = np.linalg.inv(T_cam_from_board)
    pts_b = pts_c @ T_bc[:3, :3].T + T_bc[:3, 3]
    inside = np.all((pts_b >= box_min) & (pts_b <= box_max), axis=1)
    valid = depth_mm.reshape(-1) > 0
    out = depth_mm.copy().reshape(-1)
    out[~(inside & valid)] = 0.0
    return out.reshape(depth_mm.shape)


class TSDFFusion:
    def __init__(self, voxel_mm=0.3, trunc_mm=1.5, depth_trunc_mm=800.0):
        self.voxel_mm = voxel_mm
        self.trunc_mm = trunc_mm
        self.depth_trunc_mm = depth_trunc_mm
        self.vol = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=voxel_mm, sdf_trunc=trunc_mm,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor,
            volume_unit_resolution=16, depth_sampling_stride=1)
        self.n_integrated = 0

    def integrate(self, depth_mm, fx, fy, cx, cy, T_cam_from_board):
        h, w = depth_mm.shape
        depth_img = o3d.geometry.Image(np.ascontiguousarray(depth_mm.astype(np.float32)))
        gray = o3d.geometry.Image(np.zeros((h, w, 3), dtype=np.uint8))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            gray, depth_img, depth_scale=1.0, depth_trunc=self.depth_trunc_mm,
            convert_rgb_to_intensity=False)
        intr = o3d.camera.PinholeCameraIntrinsic(w, h, fx, fy, cx, cy)
        self.vol.integrate(rgbd, intr, T_cam_from_board)
        self.n_integrated += 1

    def extract_mesh(self):
        mesh = self.vol.extract_triangle_mesh()
        mesh.compute_vertex_normals()
        return mesh

    def extract_points(self):
        return self.vol.extract_point_cloud()


def fuse_session(session, board_T, voxel_mm=0.3, trunc_mm=1.5, box_min=None, box_max=None,
                 conf_min=2, log=print):
    """逐帧融合。后置路只用置信度 >= conf_min 的像素；前置路没有置信度文件则全用。"""
    fusion = TSDFFusion(voxel_mm=voxel_mm, trunc_mm=trunc_mm)
    n = len(session.frames)
    used = 0
    for k, fr in enumerate(session.frames):
        T = board_T[k]
        if T is None:
            continue
        depth = fr.read_depth().astype(np.float64) * 1000.0  # 米 → mm
        conf = fr.read_conf()
        if conf is not None:
            depth[conf < conf_min] = 0.0
        depth[~np.isfinite(depth)] = 0.0
        fx, fy, cx, cy = fr.depth_intrinsics()
        if box_min is not None:
            depth = mask_depth_to_box(depth, T, fx, fy, cx, cy, np.asarray(box_min), np.asarray(box_max))
        if np.count_nonzero(depth) == 0:
            continue
        fusion.integrate(depth, fx, fy, cx, cy, T)
        used += 1
        if (k + 1) % 10 == 0 or k + 1 == n:
            log(f"  融合 {k + 1}/{n}（已用 {used} 帧）")
    return fusion, used
