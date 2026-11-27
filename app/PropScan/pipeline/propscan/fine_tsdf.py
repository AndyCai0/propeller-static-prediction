"""桨叶区域的细融合：非对称截断的 TSDF（numpy 实现）。

为什么不用 Open3D 的对称截断：桨叶厚度常小于截断距离（桨尖 0.6 mm，后缘楔形更薄），对称截断会让
薄处向外膨胀约（截断距离 − 厚度），自测里 R 多 1.7 mm、0.95 站位弦长多 6%；把截断距离缩到 0.6 mm
又会让外侧薄截面边缘丢失。这里表面前方保留 front_mm 的带宽抗噪声，表面后方只保留 back_mm 且权重 w_back，
厚度大于 back_mm 的部分不再膨胀。

两处与教科书 TSDF 不同的细节：
1. 距离按表面法向换算：sdf = (深度 − 体素深度) × cos θ，θ 是像素法向与视线的夹角（法向由深度图差分得到）。
   只用沿光轴的投影距离时，掠射角下薄楔形内部的体素会被放大到后带之外，后缘就丢了。cos θ 同时作权重，
   cos θ < min_cos 的像素不用。
2. 等值面只在 8 个角点都被观测过的立方体上提取，避免"已观测负值"与"未观测默认正值"之间出现假表面。

网格坐标系 = 粗对齐得到的桨坐标系（mm）。
"""
from __future__ import annotations

import cv2
import numpy as np
import open3d as o3d

from .fusion import unproject


def normal_cos_map(depth_mm, fx, fy, cx, cy, blur=3, max_jump_mm=4.0):
    """返回 (cos θ 图, 轮廓像素掩码)。cos θ = |n · 视线单位向量|。"""
    d = depth_mm.astype(np.float32)
    valid = d > 0
    ds = cv2.blur(d, (blur, blur)) if blur > 1 else d
    ds[~valid] = 0
    P = unproject(ds, fx, fy, cx, cy).astype(np.float32)
    h, w = d.shape
    cosm = np.zeros((h, w), np.float32)
    dx = P[1:-1, 2:] - P[1:-1, :-2]
    dy = P[2:, 1:-1] - P[:-2, 1:-1]
    n = np.cross(dx, dy)
    nn = np.linalg.norm(n, axis=-1)
    ok = (valid[1:-1, 2:] & valid[1:-1, :-2] & valid[2:, 1:-1] & valid[:-2, 1:-1] & valid[1:-1, 1:-1]
          & (np.abs(ds[1:-1, 2:] - ds[1:-1, :-2]) < max_jump_mm)
          & (np.abs(ds[2:, 1:-1] - ds[:-2, 1:-1]) < max_jump_mm) & (nn > 1e-9))
    ray = P[1:-1, 1:-1]
    rn = np.linalg.norm(ray, axis=-1)
    c = np.abs((n * ray).sum(-1)) / np.maximum(nn * rn, 1e-9)
    cosm[1:-1, 1:-1] = np.where(ok, c, 0.0)
    # 深度有效但法向算不出的像素（轮廓边缘、孤立点）：用周围 5x5 有效像素的 cos θ 平均值补上，不丢弃。
    have = (cosm > 0).astype(np.float32)
    num = cv2.blur(cosm * have, (5, 5))
    den = cv2.blur(have, (5, 5))
    fill = np.where(den > 1e-6, num / np.maximum(den, 1e-6), 1.0)
    need = valid & (cosm <= 0)
    cosm[need] = fill[need]
    # 轮廓像素：3x3 邻域内有无效像素或深度跳变。这些像素只允许近表面观测，不做空间雕刻（见 integrate）。
    big = np.where(valid, d, -1e9).astype(np.float32)
    small = np.where(valid, d, 1e9).astype(np.float32)
    k = np.ones((3, 3), np.uint8)
    dmax = cv2.dilate(big, k)
    dmin = -cv2.dilate(-small, k)
    edge = (~valid) | (dmax - dmin > max_jump_mm)
    return cosm, edge


class FineTSDF:
    def __init__(self, bounds_min, bounds_max, voxel_mm=0.3, front_mm=1.5, back_mm=0.45, w_back=1.0,
                 min_cos=0.35, chunk=2_000_000, max_voxels=60_000_000):
        self.voxel = float(voxel_mm)
        self.front = float(front_mm)
        self.back = float(back_mm)
        self.w_back = float(w_back)
        self.min_cos = float(min_cos)
        self.origin = np.asarray(bounds_min, dtype=np.float64)
        extent = np.asarray(bounds_max) - self.origin
        est = np.prod(np.ceil(extent / self.voxel) + 1)
        if est > max_voxels:
            self.voxel = float(np.cbrt(np.prod(extent) / max_voxels))
            self.voxel_enlarged = True
        else:
            self.voxel_enlarged = False
        dims = np.ceil(extent / self.voxel).astype(int) + 1
        self.dims = tuple(int(d) for d in dims)
        n = int(np.prod(self.dims))
        self.tsdf = np.full(n, self.front, dtype=np.float32)
        self.W = np.zeros(n, dtype=np.float32)
        self.count = np.zeros(n, dtype=np.uint16)
        ii, jj, kk = np.meshgrid(np.arange(self.dims[0]), np.arange(self.dims[1]), np.arange(self.dims[2]),
                                 indexing="ij")
        self.centres = (np.stack([ii.ravel(), jj.ravel(), kk.ravel()], axis=1).astype(np.float32) * self.voxel
                        + self.origin.astype(np.float32))
        self.chunk = chunk
        self.n_frames = 0

    @property
    def n_voxels(self):
        return len(self.tsdf)

    def integrate(self, depth_mm, fx, fy, cx, cy, T_cam_from_grid):
        """depth_mm: (h, w) float，0 无效。T_cam_from_grid: 4x4。"""
        R = T_cam_from_grid[:3, :3].astype(np.float32)
        t = T_cam_from_grid[:3, 3].astype(np.float32)
        h, w = depth_mm.shape
        depth = depth_mm.astype(np.float32)
        cosm, edge = normal_cos_map(depth, fx, fy, cx, cy)
        edge_u8 = edge.astype(np.uint8)
        n = self.n_voxels
        for s in range(0, n, self.chunk):
            C = self.centres[s:s + self.chunk]
            P = C @ R.T + t
            z = P[:, 2]
            ok = z > 1.0
            uf = np.zeros(len(C), dtype=np.float32)
            vf = np.zeros(len(C), dtype=np.float32)
            uf[ok] = P[ok, 0] / z[ok] * fx + cx
            vf[ok] = P[ok, 1] / z[ok] * fy + cy
            u = np.rint(uf).astype(np.int64)
            v = np.rint(vf).astype(np.int64)
            ok &= (u >= 1) & (u < w - 1) & (v >= 1) & (v < h - 1)
            if not ok.any():
                continue
            d = np.zeros(len(C), dtype=np.float32)
            cs = np.zeros(len(C), dtype=np.float32)
            d[ok] = self._sample_depth(depth, uf[ok], vf[ok], u[ok], v[ok])
            cs[ok] = cosm[v[ok], u[ok]]
            eg = np.zeros(len(C), dtype=np.uint8)
            eg[ok] = edge_u8[v[ok], u[ok]]
            ok &= (d > 0) & (cs >= self.min_cos)
            sdf = (d - z) * cs
            # 轮廓像素不做雕刻：体素远在采样表面之前（sdf >= front）时不更新
            ok &= ~((eg > 0) & (sdf >= self.front))
            ok &= (sdf > -self.back) & (sdf < self.front)
            idx = np.nonzero(ok)[0]
            if len(idx) == 0:
                continue
            val = np.minimum(sdf[idx], self.front)
            wt = np.where(val >= 0, 1.0, self.w_back).astype(np.float32) * cs[idx]
            gi = idx + s
            Wold = self.W[gi]
            self.tsdf[gi] = (self.tsdf[gi] * Wold + val * wt) / (Wold + wt)
            self.W[gi] = Wold + wt
            self.count[gi] += 1
        self.n_frames += 1

    @staticmethod
    def _sample_depth(depth, uf, vf, u, v):
        """双线性取样；四邻像素任一无效或深度跳变 > 2 mm 时退回最近像素。"""
        u0 = np.floor(uf).astype(np.int64)
        v0 = np.floor(vf).astype(np.int64)
        fu = (uf - u0).astype(np.float32)
        fv = (vf - v0).astype(np.float32)
        d00 = depth[v0, u0]
        d01 = depth[v0, u0 + 1]
        d10 = depth[v0 + 1, u0]
        d11 = depth[v0 + 1, u0 + 1]
        four = np.stack([d00, d01, d10, d11], axis=1)
        good = (four > 0).all(axis=1) & ((four.max(axis=1) - four.min(axis=1)) < 2.0)
        bil = (d00 * (1 - fu) * (1 - fv) + d01 * fu * (1 - fv) + d10 * (1 - fu) * fv + d11 * fu * fv)
        return np.where(good, bil, depth[v, u]).astype(np.float32)

    def extract_mesh(self, min_count=1):
        from skimage import measure
        vol = self.tsdf.reshape(self.dims)
        obs = self.count.reshape(self.dims) >= min_count
        cube = np.ones(tuple(d - 1 for d in self.dims), dtype=bool)
        for di in (0, 1):
            for dj in (0, 1):
                for dk in (0, 1):
                    cube &= obs[di:di + self.dims[0] - 1, dj:dj + self.dims[1] - 1, dk:dk + self.dims[2] - 1]
        mask = np.zeros(self.dims, dtype=bool)
        mask[:-1, :-1, :-1] = cube
        verts, faces, _, _ = measure.marching_cubes(vol, level=0.0, spacing=(self.voxel,) * 3, mask=mask)
        verts = verts.astype(np.float64) + self.origin
        mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(verts),
                                         o3d.utility.Vector3iVector(faces.astype(np.int32)))
        mesh.remove_degenerate_triangles()
        mesh.remove_unreferenced_vertices()
        mesh.compute_vertex_normals()
        return mesh


def fuse_fine(session, board_T, T_grid_from_board, bounds_min, bounds_max, conf_min=2,
              voxel_mm=0.3, front_mm=1.5, back_mm=0.45, w_back=1.0, min_cos=0.35, log=print):
    grid = FineTSDF(bounds_min, bounds_max, voxel_mm, front_mm, back_mm, w_back, min_cos)
    log(f"  细融合网格 {grid.dims}，体素 {grid.n_voxels}，体素边长 {grid.voxel:.3f} mm"
        f"{'（超过上限，已自动放大）' if grid.voxel_enlarged else ''}，前带 {front_mm} mm，后带 {back_mm} mm（权重 {w_back}），最小 cos θ {min_cos}")
    T_board_from_grid = np.linalg.inv(T_grid_from_board)
    n = len(session.frames)
    used = 0
    for k, fr in enumerate(session.frames):
        T = board_T[k]
        if T is None:
            continue
        depth = fr.read_depth().astype(np.float64) * 1000.0
        conf = fr.read_conf()
        if conf is not None and conf_min > 0:
            depth[conf < conf_min] = 0.0
        depth[~np.isfinite(depth)] = 0.0
        fx, fy, cx, cy = fr.depth_intrinsics()
        grid.integrate(depth, fx, fy, cx, cy, T @ T_board_from_grid)
        used += 1
        if (k + 1) % 10 == 0 or k + 1 == n:
            log(f"  细融合 {k + 1}/{n}（已用 {used} 帧）")
    return grid, used
