"""裁切、对齐到桨坐标系、截面提取。

桨坐标系（与 W037 一致，见 FEATURES.md §4 第 5 步）：
- 原点：毂中心（两叶尖连线的中点，高度取毂区域点的中位数）；
- Z：展向（两叶尖连线方向，A 叶为 +Z，B 叶为 -Z）；
- X：推力轴 = 板坐标系 Z（立柱方向）；
- Y = Z × X。
所有长度 mm。
"""
from __future__ import annotations

import math

import numpy as np
import open3d as o3d
from scipy.spatial import ConvexHull

DEFAULT_FIXTURE = {
    "base_mm": [200.0, 150.0],     # 底板长宽（X, Y）
    "base_thickness_mm": 8.0,
    "column_height_mm": 120.0,     # 底板上表面到立柱顶面
    "column_diameter_mm": 16.0,
    "pin_diameter_mm": 6.35,
    "pin_height_mm": 15.0,
    "max_prop_diameter_in": 16.0,  # 融合包围盒的 xy 半宽按它取
}

STATIONS = [round(0.15 + 0.05 * i, 2) for i in range(18)]  # 0.15 … 1.00


def fuse_box(fixture, margin_xy=10.0, z_above=80.0):
    """融合前保留的板坐标系包围盒：xy 取底板与最大桨径两者的较大者，z 从底板下 2 mm 到立柱顶上 z_above。"""
    bx, by = fixture["base_mm"]
    r_prop = fixture.get("max_prop_diameter_in", 16.0) * 25.4 / 2
    hx = max(bx / 2, r_prop) + margin_xy
    hy = max(by / 2, r_prop) + margin_xy
    return (np.array([-hx, -hy, -2.0]), np.array([hx, hy, fixture["column_height_mm"] + z_above]))


def crop_prop_mesh(mesh, fixture, base_margin=2.0, z_margin=0.5, column_margin=2.0, pin_margin=2.0,
                   hub_xy=(0.0, 0.0)):
    """去掉板、底板、立柱与销，保留桨。

    去掉的顶点：z < base_margin（板与底板）；z < 立柱顶 + z_margin 且离轴 < 立柱半径 + column_margin（立柱）；
    离轴 < 销半径 + pin_margin（销与毂中心）。桨根低于立柱顶面但在立柱半径之外的部分保留。
    """
    v = np.asarray(mesh.vertices)
    col_top = fixture["column_height_mm"] + z_margin
    r_col = fixture["column_diameter_mm"] / 2 + column_margin
    r_pin = fixture["pin_diameter_mm"] / 2 + pin_margin
    radial = np.linalg.norm(v[:, :2] - np.asarray(hub_xy, dtype=np.float64), axis=1)
    drop = (v[:, 2] < base_margin) | ((v[:, 2] < col_top) & (radial < r_col)) | (radial < r_pin)
    out = o3d.geometry.TriangleMesh(mesh)
    out.remove_vertices_by_mask(drop)
    out.remove_degenerate_triangles()
    out.remove_unreferenced_vertices()
    return out


def largest_component(mesh, keep_ratio=0.3):
    """只保留最大连通块，以及三角形数不低于最大块 keep_ratio 倍的块（两叶与毂通常连成一块）。"""
    tri_cluster, tri_n, _ = mesh.cluster_connected_triangles()
    tri_cluster = np.asarray(tri_cluster)
    tri_n = np.asarray(tri_n)
    if len(tri_n) == 0:
        return mesh, 0, 0
    thresh = max(1, int(tri_n.max() * keep_ratio))
    small = tri_n[tri_cluster] < thresh
    out = o3d.geometry.TriangleMesh(mesh)
    out.remove_triangles_by_mask(small)
    out.remove_unreferenced_vertices()
    return out, int((tri_n >= thresh).sum()), int(len(tri_n))


def align_prop(mesh, hub_xy=(0.0, 0.0), hub_radius_mm=12.0):
    """返回 (T_prop_from_board 4x4, R_mm, info)。"""
    v = np.asarray(mesh.vertices)
    xy = v[:, :2] - np.asarray(hub_xy, dtype=np.float64)
    # 展向：xy 的主成分方向
    cov = np.cov(xy.T)
    w, vec = np.linalg.eigh(cov)
    d = vec[:, np.argmax(w)]
    d = d / np.linalg.norm(d)
    if d[0] < 0:  # 固定符号：A 叶朝板 +X 一侧
        d = -d
    rho = xy @ d
    rho_min, rho_max = float(rho.min()), float(rho.max())
    centre_rho = 0.5 * (rho_min + rho_max)
    R = 0.5 * (rho_max - rho_min)
    perp = np.array([-d[1], d[0]])
    # 毂中心：沿展向取两叶尖中点；垂直展向取 hub_xy（支架名义值）；高度取毂区域点的中位数
    near_hub = np.linalg.norm(xy - centre_rho * d, axis=1) < hub_radius_mm
    z_hub = float(np.median(v[near_hub, 2])) if near_hub.any() else float(np.median(v[:, 2]))
    hub_board = np.array([hub_xy[0] + centre_rho * d[0], hub_xy[1] + centre_rho * d[1], z_hub])
    Zp = np.array([d[0], d[1], 0.0])
    Xp = np.array([0.0, 0.0, 1.0])
    Yp = np.cross(Zp, Xp)
    Rm = np.stack([Xp, Yp, Zp], axis=0)  # 行 = 桨系基向量在板系里的坐标
    T = np.eye(4)
    T[:3, :3] = Rm
    T[:3, 3] = -Rm @ hub_board
    info = {"span_dir_board": d.tolist(), "hub_centre_board_mm": hub_board.tolist(),
            "tip_rho_min_mm": rho_min, "tip_rho_max_mm": rho_max, "R_mm": R,
            "perp_offset_note": "hub centre perpendicular to span taken from fixture nominal hub_xy"}
    return T, R, info


def transform_mesh(mesh, T):
    out = o3d.geometry.TriangleMesh(mesh)
    out.transform(T)
    return out


def plane_cut(vertices, triangles, axis, value, half_slab=0.25):
    """网格与平面 axis = value 的精确相交点集（用 ±half_slab 预筛三角形）。返回 (N,3)。"""
    z = vertices[:, axis]
    tz = z[triangles]
    zmin, zmax = tz.min(axis=1), tz.max(axis=1)
    cand = (zmin <= value) & (zmax >= value) & (zmax - zmin > 1e-9)
    cand &= (zmin >= value - max(half_slab, 5.0)) & (zmax <= value + max(half_slab, 5.0))
    tri = triangles[cand]
    if len(tri) == 0:
        return np.zeros((0, 3))
    pts = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        A = vertices[tri[:, a]]
        B = vertices[tri[:, b]]
        da = A[:, axis] - value
        db = B[:, axis] - value
        cross = (da <= 0) != (db <= 0)
        denom = da - db
        ok = cross & (np.abs(denom) > 1e-12)
        t = np.zeros(len(tri))
        t[ok] = da[ok] / denom[ok]
        P = A[ok] + t[ok, None] * (B[ok] - A[ok])
        pts.append(P)
    return np.concatenate(pts, axis=0) if pts else np.zeros((0, 3))


def slab_points(vertices, axis, value, half_slab=0.25):
    m = np.abs(vertices[:, axis] - value) <= half_slab
    return vertices[m]


def chord_from_section(uv):
    """uv: (N,2)，列 0 = 推力轴方向，列 1 = 旋转平面内切向。返回 (c, beta_deg, LE, TE) 或 None。"""
    if len(uv) < 6:
        return None
    try:
        hull = ConvexHull(uv)
        hv = uv[hull.vertices]
    except Exception:
        hv = uv
    d2 = ((hv[:, None, :] - hv[None, :, :]) ** 2).sum(-1)
    i, j = np.unravel_index(np.argmax(d2), d2.shape)
    P, Q = hv[i], hv[j]
    c = math.sqrt(d2[i, j])
    du, dv = abs(P[0] - Q[0]), abs(P[1] - Q[1])
    beta = math.degrees(math.atan2(du, dv))
    return c, beta, P, Q


def extract_sections(mesh_prop, R, stations=STATIONS, half_slab=0.25, method="mesh",
                     tip_inset_mm=0.25):
    """两叶分别提取，再取平均。返回 rows(list of dict)。"""
    v = np.asarray(mesh_prop.vertices)
    tri = np.asarray(mesh_prop.triangles)
    rows = []
    for s in stations:
        r0 = s * R
        if r0 > R - tip_inset_mm:
            r0 = R - tip_inset_mm
        rec = {"r_R": s, "r_mm": r0}
        vals_c, vals_b = [], []
        for blade, sign in (("A", 1.0), ("B", -1.0)):
            if method == "mesh":
                pts = plane_cut(v, tri, 2, sign * r0, half_slab)
            else:
                pts = slab_points(v, 2, sign * r0, half_slab)
            uv = np.stack([pts[:, 0], sign * pts[:, 1]], axis=1) if len(pts) else np.zeros((0, 2))
            res = chord_from_section(uv)
            rec[f"n_points_{blade}"] = int(len(uv))
            if res is None:
                rec[f"c_R_{blade}"] = None
                rec[f"beta_deg_{blade}"] = None
                continue
            c, beta, P, Q = res
            rec[f"c_R_{blade}"] = c / R
            rec[f"beta_deg_{blade}"] = beta
            vals_c.append(c / R)
            vals_b.append(beta)
        rec["c_R"] = float(np.mean(vals_c)) if vals_c else None
        rec["beta_deg"] = float(np.mean(vals_b)) if vals_b else None
        rec["n_blades"] = len(vals_c)
        rows.append(rec)
    return rows
