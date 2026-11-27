"""轮廓法：用彩色帧里的物体外形与逐帧位姿，求各站位截面的外包区域，再取前后缘、弦长与桨叶角。

为什么要有它：深度融合在薄截面的前后缘处误差最大（README §4.7 第 3、4、11 条），而彩色帧分辨率高、
外形边缘清楚，且不依赖叶片表面有没有纹理。位姿来自标记板与 ICP 精修，与叶片颜色无关。

做法（三步）：
1. 先验范围：把深度融合出的全场景网格投影到每张彩色帧，板面以上的部分记为物体（桨、毂、支架）。
2. 边缘精修：先验范围向内、向外各留一条带，带内由 GrabCut 按颜色决定归属，得到物体掩码。
3. 截面雕刻：在桨坐标系的每个站位平面上布点，逐帧投影；一个点只要在足够多的帧里落在物体掩码之外就去掉。
   留下的区域是真实截面的外包。取其凸包最远点对为弦线，与深度法同一定义。

掩码把支架和毂也算作物体，是因为它们挡在叶片前面时不能把叶片雕掉。

已知限制：
- 外包区域不小于真实截面；视角不足的方向上会偏大。需要有高俯视角的帧来约束大桨叶角的内侧站位。
- 前缘是圆的，外形边缘随视角移动，量级与前缘半径相同。
- 掩码依赖颜色差别：叶片与背景同色的地方 GrabCut 会判错，--sil-outliers 允许少数帧判错。
所有长度 mm，像素坐标按彩色帧。
"""
from __future__ import annotations

import math

import cv2
import numpy as np
import open3d as o3d
from skimage import measure

from . import geometry as G

# GPU 取样的开关（2026-09-24，试验）：None = 全部在 CPU 上算（默认）。设成 propscan.gpu.GpuSampler 后，
# 距离图在 GPU 上的视角（v["sdf"] 是 gpu.GpuSdf）在 carve_slice、_sample_view、chord_ends_by_median 里改走 GPU，
# 结果与 CPU 路径逐位相同（tools/gpu/check_gpu_sampling.py 核对）。
GPU = None


# ---------------------------------------------------------------- 先验范围
def make_raycast_scene(mesh_board):
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh_board))
    return scene


def prior_mask(scene, T_cam_from_board, fx, fy, cx, cy, w, h, scale=0.5, base_margin_mm=2.0):
    """把全场景网格投影到彩色帧，板面以上（板系 z > base_margin）的像素为 1。按 scale 降采样计算后放大回原尺寸。"""
    ws, hs = max(8, int(round(w * scale))), max(8, int(round(h * scale)))
    sx, sy = ws / w, hs / h
    # 本项目的内参按"像素中心在整数坐标"理解；Open3D 的 create_rays_pinhole 让像素 (x, y) 的光线穿过 (x+0.5, y+0.5)，
    # 所以传给它的主点要加 0.5。缩放后的整数中心主点是 (cx+0.5)*sx-0.5，再加 0.5 即下式。
    K = np.array([[fx * sx, 0, (cx + 0.5) * sx], [0, fy * sy, (cy + 0.5) * sy], [0, 0, 1.0]])
    rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
        o3d.core.Tensor(K, dtype=o3d.core.Dtype.Float64),
        o3d.core.Tensor(np.asarray(T_cam_from_board, dtype=np.float64), dtype=o3d.core.Dtype.Float64), ws, hs)
    t = scene.cast_rays(rays)["t_hit"].numpy()
    r = rays.numpy()
    hit = np.isfinite(t)
    z_board = np.where(hit, r[..., 2] + r[..., 5] * np.where(hit, t, 0.0), -1e9)
    m = (hit & (z_board > base_margin_mm)).astype(np.uint8)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)


# ---------------------------------------------------------------- 边缘精修
def refine_mask(gray_or_bgr, prior, band_px=12, iters=3, roi_margin_px=40):
    """GrabCut 精修。prior: uint8 0/1。返回 (mask uint8 0/1, info)。先验为空时原样返回。"""
    h, w = prior.shape
    if prior.sum() < 50:
        return prior.copy(), {"grabcut": False, "reason": "empty_prior"}
    img = gray_or_bgr if gray_or_bgr.ndim == 3 else cv2.cvtColor(gray_or_bgr, cv2.COLOR_GRAY2BGR)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band_px + 1, 2 * band_px + 1))
    sure_fg = cv2.erode(prior, k)
    maybe = cv2.dilate(prior, k)
    ys, xs = np.nonzero(maybe)
    x0, x1 = max(0, xs.min() - roi_margin_px), min(w, xs.max() + roi_margin_px + 1)
    y0, y1 = max(0, ys.min() - roi_margin_px), min(h, ys.max() + roi_margin_px + 1)
    gc = np.full((y1 - y0, x1 - x0), cv2.GC_BGD, np.uint8)
    sub_prior, sub_fg, sub_maybe = prior[y0:y1, x0:x1], sure_fg[y0:y1, x0:x1], maybe[y0:y1, x0:x1]
    gc[sub_maybe > 0] = cv2.GC_PR_BGD
    gc[sub_prior > 0] = cv2.GC_PR_FGD
    gc[sub_fg > 0] = cv2.GC_FGD
    if not (gc == cv2.GC_FGD).any():
        # 物体太窄，腐蚀后没有确定前景：把先验本身当确定前景的种子
        gc[sub_prior > 0] = cv2.GC_FGD
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(np.ascontiguousarray(img[y0:y1, x0:x1]), gc, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    except cv2.error as e:  # 颜色模型退化（例如整块同色）时退回先验
        return prior.copy(), {"grabcut": False, "reason": f"cv2.error: {e.err if hasattr(e, 'err') else e}"}
    out = np.zeros_like(prior)
    out[y0:y1, x0:x1] = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)
    changed = int(np.count_nonzero(out != prior))
    return out, {"grabcut": True, "roi": [int(x0), int(y0), int(x1), int(y1)], "changed_px": changed}


def signed_distance_px(mask):
    """掩码的带符号距离（像素），物体内为正。边界在像素之间，所以内外各减去 0.5。"""
    m = (mask > 0).astype(np.uint8)
    din = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    dout = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    return (np.where(m > 0, din - 0.5, -(dout - 0.5))).astype(np.float32)


# ---------------------------------------------------------------- 逐帧准备
def prepare_views(session, board_T, mesh_board, max_frames=90, band_px=None, band_mm=2.0, grabcut_iters=3,
                  use_grabcut=True, prior_scale=0.5, debug_dir=None, keep_masks=False, log=print):
    """为每个选中的帧算出带符号距离图。返回 views(list of dict)。

    band_px 为 None 时按 band_mm 与该帧的像素尺寸换算（物距取相机到板原点的距离）。
    """
    idx = [k for k, T in enumerate(board_T) if T is not None]
    if len(idx) > max_frames:
        step = len(idx) / max_frames
        idx = [idx[int(i * step)] for i in range(max_frames)]
    scene = make_raycast_scene(mesh_board)
    views = []
    for n, k in enumerate(idx):
        fr = session.frames[k]
        T = np.asarray(board_T[k], dtype=np.float64)
        fx, fy, cx, cy = fr.intrinsics
        w, h = fr.rgb_size
        gray = fr.read_gray()
        if gray.shape != (h, w):
            continue
        if float(gray.std()) < 2.0:   # 整张同色（自测里故意抹掉的帧，或曝光失败）
            continue
        prior = prior_mask(scene, T, fx, fy, cx, cy, w, h, scale=prior_scale)
        dist_mm = float(np.linalg.norm(T[:3, 3]))
        bp = band_px if band_px is not None else int(np.clip(round(band_mm * fx / max(dist_mm, 1.0)), 4, 40))
        if use_grabcut:
            mask, info = refine_mask(gray, prior, band_px=bp, iters=grabcut_iters)
        else:
            mask, info = prior.copy(), {"grabcut": False, "reason": "disabled"}
        info.update({"index": fr.index, "band_px": bp, "prior_px": int(prior.sum()), "mask_px": int(mask.sum())})
        if debug_dir is not None and n % 8 == 0:
            vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            cnt_p, _ = cv2.findContours(prior, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cnt_m, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(vis, cnt_p, -1, (0, 160, 255), 1)
            cv2.drawContours(vis, cnt_m, -1, (0, 255, 0), 1)
            cv2.imwrite(str(debug_dir / f"mask_{fr.index:06d}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
        views.append({"k": k, "T": T, "K": (fx, fy, cx, cy), "size": (w, h), "sdf": signed_distance_px(mask),
                      "info": info})
        if keep_masks:
            views[-1]["mask"] = mask
        if (n + 1) % 10 == 0 or n + 1 == len(idx):
            log(f"  外形掩码 {n + 1}/{len(idx)}")
    return views


# ---------------------------------------------------------------- 截面雕刻
def _slice_grid(x_rng, y_rng, step):
    xs = np.arange(x_rng[0], x_rng[1] + 1e-9, step)
    ys = np.arange(y_rng[0], y_rng[1] + 1e-9, step)
    return xs, ys


TRUSTED_SPARE_FROM = 4     # 可信帧每这么多张允许其中 1 张判错（n 张取第 n//4 + 1 小），不足 4 张直接取最小（2026-10-11 Andy 定“按贴弦判可信”）
TRUST_DEG_DEFAULT = 6.0    # 视线与弦平面夹角不超过这个角度的帧算可信。角度本身不会让帧多切：夹角 θ 的帧在弦中最多少切 (c/2)·tanθ（6° 约 1.2 mm），
                           # 只会比贴得更近的帧切得浅，取最小时没有害处；放宽到 6° 是为了每站多几张可信帧（3° 时 11x5 反面 36 个站叶有 21 个不足 3 张）
# 第一版可信帧 3 张以上取中位：0.1° 与 3° 的帧合法的切口本来就差 0.6 mm，再混上位姿误差，中位反而把凹面侧抬回去（11x5 反面 0.3A 2.75 mm，与不分可信相同）


def _combine_trust(vals, outliers, trusted, spare_from=TRUSTED_SPARE_FROM):
    """vals (V, N) 各视角在各点的带符号距离（看不到为 inf）→ 每点的雕刻值。

    trusted 为 None 时与原来相同：取第 outliers+1 小。给了 trusted（每视角一个 bool）时：不可信的帧照旧取第 outliers+1 小
    （判错名额只在它们之间算），可信的帧不占判错名额——每 spare_from 张允许 1 张判错（n 张取第 n // spare_from + 1 小，
    不足 spare_from 张直接取最小；个别帧位姿有误差时不至于把凹面侧切过头）；两边取小。
    为什么要分可信帧：凹面那一侧只有视线贴着弦平面的帧切得到弦中附近，这样的帧每站每叶只有 0 到 8 张，比允许判错的
    张数（5%，104 视角 5 张）少，按数目丢离群会把它们全丢掉，凹面侧就只剩斜着看的帧搭的“屋顶”（DESIGN §13.49）。
    """
    if trusted is None:
        kth = min(outliers, max(vals.shape[0] - 1, 0))
        return np.partition(vals, kth, axis=0)[kth]
    tr = np.asarray(trusted, dtype=bool)
    vu, vt = vals[~tr], vals[tr]
    if len(vu):
        kth = min(outliers, len(vu) - 1)
        part = np.partition(vu, kth, axis=0)[kth]
    else:
        part = np.full(vals.shape[1], np.inf, dtype=np.float32)
    kt = len(vt) // spare_from
    pt = vt.min(axis=0) if kt == 0 else np.partition(vt, kt, axis=0)[kt]
    return np.minimum(part, pt)


def trusted_views(C_p, g, max_angle_deg, min_az_deg):
    """哪些视角对这一站这一叶算可信：视线（弦中点 → 相机）与弦平面的夹角不超过 max_angle_deg，且视线在旋转平面上的投影
    与展向的夹角不小于 min_az_deg。min_az_deg 给 0 就不限方位：顺着展向看的帧剪影里叠着别的站位，只会少切、不会多切，
    对取最小没有害处（tabletop.select_chord_aligned 挑贴弦帧时要限 60°，那是为了别补进没用的帧）。
    C_p (V,3) 各相机在桨系的位置；g 同 tabletop.chord_geometry 的一项。"""
    n = np.cross(np.array([0.0, 0.0, 1.0]), g["d"])
    n /= np.linalg.norm(n)
    v = C_p - g["P"]
    dist = np.linalg.norm(v, axis=1)
    ang = np.degrees(np.arcsin(np.clip(np.abs(v @ n) / np.maximum(dist, 1e-9), 0.0, 1.0)))
    az = np.degrees(np.arctan2(np.abs(v[:, 1]), np.abs(v[:, 2])))
    return (ang <= max_angle_deg) & (az >= min_az_deg)


def chord_prior_from_rows(rows, R_mm, stations):
    """上一遍截面结果 → 各站各叶的弦线（格式同 tabletop.chord_geometry：{(站, 叶): {"P", "d", "beta_deg", "c_mm", "source"}}）。
    没量到的站按 r/R 在量到的站之间线性插值桨叶角、弦中点、弦长（范围外取最近的站）；弦线斜向按这一叶量到的站的多数。
    一叶量到的站不足 2 个时这一叶不给。"""
    out = {}
    for blade, sign in (("A", 1.0), ("B", -1.0)):
        meas = sorted((float(r["r_R"]), r) for r in rows
                      if r.get(f"beta_deg_{blade}_sil") is not None and r.get(f"chord_mid_x_{blade}_sil") is not None)
        if len(meas) < 2:
            continue
        rr = np.array([m[0] for m in meas])
        beta = np.array([float(m[1][f"beta_deg_{blade}_sil"]) for m in meas])
        mx = np.array([float(m[1][f"chord_mid_x_{blade}_sil"]) for m in meas])
        my = np.array([float(m[1][f"chord_mid_y_{blade}_sil"]) for m in meas])
        cm = np.array([float(m[1][f"c_R_{blade}_sil"]) * R_mm if m[1].get(f"c_R_{blade}_sil") is not None else 0.2 * R_mm for m in meas])
        votes = [m[1][f"chord_slope_sign_{blade}_sil"] for m in meas if m[1].get(f"chord_slope_sign_{blade}_sil") is not None]
        slope = (1 if sum(votes) >= 0 else -1) if votes else 1
        for st in stations:
            b = float(np.interp(st, rr, beta))
            d = np.array([slope * math.sin(math.radians(b)), sign * math.cos(math.radians(b)), 0.0])
            out[(float(st), blade)] = {"P": np.array([float(np.interp(st, rr, mx)), sign * float(np.interp(st, rr, my)), sign * st * R_mm]),
                                       "d": d / np.linalg.norm(d), "beta_deg": b, "c_mm": float(np.interp(st, rr, cm)), "source": "interp"}
    return out


def carve_slice(views, T_board_from_prop, z_prop, x_rng, y_rng, step=0.1, outliers=1, tol_px=0.5, edge_margin_px=3,
                min_seen_frac=0.0, trusted=None, trusted_spare_from=TRUSTED_SPARE_FROM):
    """返回 (field, xs, ys, n_seen)。field[i,j] = 第 outliers+1 小的带符号距离（像素）加 tol_px，>0 表示保留。
    trusted（每视角一个 bool）给了时可信帧不占判错名额，见 _combine_trust。

    tol_px 是掩码边界自身的不确定量（二值掩码的量化为 ±0.5 像素）。不留这个余量时，视线几乎贴着表面的那些帧
    对前后缘附近的点没有分辨力，却会带来 ±0.5 像素的噪声，逐帧取最小值后把前后缘削掉约 0.5 mm（合成数据实测）。
    留了余量后外包区域最多向外多出 tol_px 个像素的物方尺寸。
    """
    if trusted is not None and not np.any(trusted):
        trusted = None
    if GPU is not None and GPU.handles(views):
        return GPU.carve_slice(views, T_board_from_prop, z_prop, x_rng, y_rng, step, outliers, tol_px, edge_margin_px, min_seen_frac,
                               trusted=trusted, trusted_spare_from=trusted_spare_from)
    xs, ys = _slice_grid(x_rng, y_rng, step)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel(), np.full(X.size, z_prop)], axis=1)
    Pb = P @ T_board_from_prop[:3, :3].T + T_board_from_prop[:3, 3]
    vals = np.full((len(views), len(P)), np.inf, dtype=np.float32)
    for n, v in enumerate(views):
        T = v["T"]
        Pc = Pb @ T[:3, :3].T + T[:3, 3]
        z = Pc[:, 2]
        fx, fy, cx, cy = v["K"]
        w, h = v["size"]
        ok = z > 1.0
        u = np.where(ok, fx * Pc[:, 0] / np.where(ok, z, 1.0) + cx, -1.0)
        vv = np.where(ok, fy * Pc[:, 1] / np.where(ok, z, 1.0) + cy, -1.0)
        ok &= (u >= edge_margin_px) & (u <= w - 1 - edge_margin_px) & (vv >= edge_margin_px) & (vv <= h - 1 - edge_margin_px)
        if not ok.any():
            continue
        mu = u.astype(np.float32).reshape(-1, 1)
        mv = vv.astype(np.float32).reshape(-1, 1)
        # cv2.remap 的输出边长上限 32767：分块
        s = np.empty(len(P), np.float32)
        for a in range(0, len(P), 30000):
            s[a:a + 30000] = cv2.remap(v["sdf"], mu[a:a + 30000], mv[a:a + 30000], cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_REPLICATE).ravel()
        ok &= np.isfinite(s)             # 掩码里标成"不知道"的地方（NaN）按这一帧没看到处理
        vals[n, ok] = s[ok]
    n_seen = np.isfinite(vals).sum(axis=0)
    kth = min(outliers, max(len(views) - 1, 0))
    part = _combine_trust(vals, outliers, trusted, trusted_spare_from) + np.float32(tol_px)
    part[n_seen <= max(kth, int(min_seen_frac * len(views)))] = -1.0          # 没有足够的帧看到这个点：不保留
    part[~np.isfinite(part)] = -1.0
    return part.reshape(X.shape), xs, ys, n_seen.reshape(X.shape)


def _sample_view(v, Pb, edge_margin_px=3):
    """板系点 Pb(N,3) 在一帧里的带符号距离（像素）与像素的物方尺寸（mm/像素）。看不到的点为 nan。"""
    if GPU is not None and GPU.handles([v]):
        return GPU.sample_view(v, Pb, edge_margin_px)
    T = v["T"]
    Pc = Pb @ T[:3, :3].T + T[:3, 3]
    z = Pc[:, 2]
    fx, fy, cx, cy = v["K"]
    w, h = v["size"]
    ok = z > 1.0
    zz = np.where(ok, z, 1.0)
    u = fx * Pc[:, 0] / zz + cx
    vv = fy * Pc[:, 1] / zz + cy
    ok &= (u >= edge_margin_px) & (u <= w - 1 - edge_margin_px) & (vv >= edge_margin_px) & (vv <= h - 1 - edge_margin_px)
    out = np.full(len(Pb), np.nan, np.float32)
    if ok.any():
        mu = u.astype(np.float32).reshape(-1, 1)
        mv = vv.astype(np.float32).reshape(-1, 1)
        val = np.empty(len(Pb), np.float32)
        for a in range(0, len(Pb), 30000):          # cv2.remap 的输出边长上限 32767：分块
            val[a:a + 30000] = cv2.remap(v["sdf"], mu[a:a + 30000], mv[a:a + 30000], cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_REPLICATE).ravel()
        out[ok] = val[ok]
    return out, (zz / fx).astype(np.float32)


def _robust_line_point(points, normals, x0, huber_mm=0.1, iters=12, huber_mad=None, huber_floor_mm=0.3):
    """求离一组直线（过 points[i]、单位法向 normals[i]）都近的点：Huber 权重的迭代最小二乘。

    法向都差不多平行时，垂直方向定不住：那个方向上不动（保持 x0 的分量）。返回 (点, 是否二维可定)。

    huber_mad：None 时 Huber 尺度固定为 huber_mm；给一个数时，每轮取"各线到当前点距离的中位数 × huber_mad"，
    不小于 huber_floor_mm。为什么：各视角边界线到端点的离散有 0.65 到 1.4 mm，固定 0.1 mm 时几乎所有线都按
    离得远处理，解接近各线的"中位点"，从不同起点出发会停在不同位置，前后缘点迭代在两个值之间来回
    （2026-09-23 APC 11x5 带板整圈采集，abgap_2026-09-23.md 第 3.1 节）。
    """
    Pn = np.asarray(points, float)
    N = np.asarray(normals, float)
    x = np.asarray(x0, float).copy()
    A0 = N.T @ N
    w_eig, v_eig = np.linalg.eigh(A0)
    two_d = bool(w_eig[0] >= 0.03 * w_eig[1])      # 法向张角约 ±10° 以上才解二维
    for _ in range(iters):
        r = np.einsum("ij,ij->i", N, x[None, :] - Pn)
        c = huber_mm if huber_mad is None else max(huber_floor_mm, huber_mad * float(np.median(np.abs(r))))
        w = np.where(np.abs(r) <= c, 1.0, c / np.maximum(np.abs(r), 1e-9))
        A = (N * w[:, None]).T @ N
        b = (N * w[:, None]).T @ np.einsum("ij,ij->i", N, Pn)
        if two_d:
            x_new = np.linalg.solve(A + 1e-9 * np.eye(2), b)
        else:
            d = v_eig[:, 1]                          # 只沿法向的主方向解一维
            t = float(d @ (b - A @ x) / max(d @ A @ d, 1e-12))
            x_new = x + t * d
        if np.linalg.norm(x_new - x) < 1e-5:
            x = x_new
            break
        x = x_new
    return x, two_d


def _first_event(g, seq, step, from_outside):
    """按 seq 的顺序逐个看相邻两点 (g[i], g[i+step])，每个视角第一次"停下"的地方是不是过零点。g: (V, ns)。
    返回每个视角的过零点下标（没有为 -1）。停下的条件与 chord_ends_by_median 循环里的 break 相同。"""
    V = g.shape[0]
    if len(seq) == 0:
        return np.full(V, -1, np.int64)
    A = g[:, seq]
    B = g[:, seq + step]
    fin = np.isfinite(A) & np.isfinite(B)
    hitc = fin & (A > 0) & (B <= 0)
    stop = ~fin | hitc
    if from_outside:
        stop |= fin & (B > 0)
    first = np.argmax(stop, axis=1)
    rows = np.arange(V)
    is_hit = stop[rows, first] & hitc[rows, first]
    return np.where(is_hit, np.asarray(seq)[first], -1)


def _boundary_lines_batch(G_all, svals, ns, mid, win, ds, h_mm, min_slope, from_outside, reach_mm, lines):
    """chord_ends_by_median 逐视角循环的成批版本（GPU 开着时用）：G_all (V, 3, ns) 是各视角三条取样线的 mm 值。
    过零点的搜索用数组一次做完；找到之后的计算与循环里逐字相同（同样的标量类型与运算顺序），按视角顺序、先 Q 后 P 追加到 lines。"""
    V = G_all.shape[0]
    G1 = G_all[:, 1, :]
    n_search = int(round(2 * reach_mm / ds))
    if from_outside:
        valid = np.ones(V, bool)
        seqQ = np.arange(ns - 2, ns - 2 - n_search, -1)
        seqQ = seqQ[:np.argmax(seqQ <= 0)] if (seqQ <= 0).any() else seqQ
        seqQ = seqQ[seqQ < ns - 1]
        seqP = np.arange(1, 1 + n_search)
        seqP = seqP[:np.argmax(seqP >= ns - 1)] if (seqP >= ns - 1).any() else seqP
    else:
        valid = np.isfinite(G1[:, mid]) & (G1[:, mid] > 0)
        seqQ = np.arange(mid, ns - 1) if 0 < mid else np.arange(0)
        seqP = np.arange(mid, 0, -1) if mid < ns - 1 else np.arange(0)
    hits = {"Q": _first_event(G1, seqQ, 1, from_outside), "P": _first_event(G1, seqP, -1, from_outside)}
    for n_v in range(V):
        if not valid[n_v]:
            continue
        g_all = G_all[n_v]
        g = g_all[1]
        for name, step in (("Q", 1), ("P", -1)):
            hit = int(hits[name][n_v])
            if hit < 0:
                continue
            # 以下与 chord_ends_by_median 循环里 "if hit is None" 之后的一段逐字相同
            a, b = g[hit], g[hit + step]
            frac = float(a / (a - b))
            s_cross = svals[hit] + step * ds * frac
            lo, hi = max(hit - win, 0), min(hit + win, ns - 1)
            j = int(np.clip(round((s_cross - svals[0]) / ds), 0, ns - 1))
            vals = (g[lo], g[hi], g_all[0][j], g_all[2][j])
            if not all(np.isfinite(x) for x in vals):
                continue
            gs = float(g[hi] - g[lo]) / (svals[hi] - svals[lo])
            gt = float(g_all[2][j] - g_all[0][j]) / (2 * h_mm)
            if abs(gs) < min_slope:
                continue
            nrm = np.array([gs, gt]) / math.hypot(gs, gt)          # （弦向, 垂直弦向）坐标下的边界线法向
            lines[name][0].append([s_cross, 0.0])
            lines[name][1].append(nrm)


def chord_ends_by_median(views, T_board_from_prop, z_prop, P_xy, Q_xy, reach_mm=3.0, ds=0.05, h_mm=0.15,
                         min_slope=0.6, min_views=5, from_outside=False, huber_mm=0.1, huber_mad=None, partial=False):
    """逐帧找外形边缘在前后缘处的那条边界线，再求离各帧边界线都近的点，作为前缘点与后缘点。

    为什么不直接用外包区域的端点：外包区域是各帧外形的交集，端点由误差最大的那几帧决定。各帧位姿有零点零几度的
    误差时，交集系统偏小，而且离转轴越远偏得越多（合成数据：r/R 0.85 处弦长短 4% 到 5%，桨叶角偏小约 0.5°）。
    对各帧分别定边界线、再用稳健的最小二乘求公共点，位姿误差正负相抵，也不受个别帧影响。

    做法：沿外包区域的弦线及其两侧各 h_mm 的平行线取样，找到每帧带符号距离过零的位置与该处的梯度，得到截面平面内的
    一条边界线。只用边缘处沿弦线变化率 >= min_slope mm/mm 的帧：视线几乎顺着弦线的帧对端点没有分辨力。
    前缘是圆的，各帧的边界线与前缘圆相切而不共点，求出的点落在前缘点外侧，量级是前缘半径的零点几倍，这里不修正。

    P_xy, Q_xy：外包区域给出的两个端点（桨系 X、Y）。返回 dict；取不到时 c_mm 为 None。

    from_outside=False：从两端点的中点向外找第一次离开物体的位置，要求两端点之间的连线都在物体内（截面的弦线满足）。
    from_outside=True：从端点外侧 reach_mm 处向内找第一次进入物体的位置，搜索 2 × reach_mm；
    用于两点之间的连线不一定在物体内的情形（桌面模式定叶尖：毂到叶尖的连线在叶片下方，斜着看会露出桌面）。
    huber_mm、huber_mad：求公共点时的 Huber 尺度，见 _robust_line_point。
    partial=True：一端的视角不到 min_views 时，另一端够数仍单独求出，结果里够数的一端有 P_xy 或 Q_xy、spread_P_mm 或
    spread_Q_mm，c_mm 为 None。桌面模式定叶尖时按端分别判断够不够（tabletop.refine_tips）。默认 False，行为与原来相同。
    """
    P_xy, Q_xy = np.asarray(P_xy, float), np.asarray(Q_xy, float)
    c0 = float(np.linalg.norm(Q_xy - P_xy))
    if c0 < 1.0:
        return None
    e = (Q_xy - P_xy) / c0
    nperp = np.array([-e[1], e[0]])
    M = 0.5 * (P_xy + Q_xy)
    half = 0.5 * c0 + reach_mm
    svals = np.arange(-half, half + 1e-9, ds)
    ns = len(svals)
    rows_t = (-h_mm, 0.0, h_mm)
    pts = []
    for t in rows_t:
        xy = M[None, :] + svals[:, None] * e[None, :] + t * nperp[None, :]
        pts.append(np.concatenate([xy, np.full((ns, 1), z_prop)], axis=1))
    pts = np.concatenate(pts, axis=0)
    Pb = pts @ T_board_from_prop[:3, :3].T + T_board_from_prop[:3, 3]
    mid = ns // 2
    win = max(2, int(round(0.3 / ds)))
    lines = {"P": ([], []), "Q": ([], [])}
    if GPU is not None and GPU.handles(views):
        # GPU 开着：一次取完所有视角，找过零点的搜索按视角成批做（_boundary_lines_batch），结果与下面的逐视角循环相同
        g_px, mm_per_px = GPU.sample_views(views, Pb)
        _boundary_lines_batch((g_px * mm_per_px).reshape(len(views), 3, ns), svals, ns, mid, win, ds, h_mm, min_slope,
                              from_outside, reach_mm, lines)
        views = ()
    for v in views:
        g_px, mm_per_px = _sample_view(v, Pb)
        g_all = (g_px * mm_per_px).reshape(3, ns)
        g = g_all[1]
        if not from_outside and (not np.isfinite(g[mid]) or g[mid] <= 0):
            continue                      # 这一帧里弦线中点不在物体内：被裁出画面或掩码有误，不用
        n_search = int(round(2 * reach_mm / ds))
        for name, step in (("Q", 1), ("P", -1)):
            hit = None
            if from_outside:
                # 从最外侧向内走：找 a > 0 >= b（a 在内侧、b 在外侧）的相邻两点
                i = ns - 2 if name == "Q" else 1
                for _ in range(n_search):
                    if not (0 < i < ns - 1):
                        break
                    a, b = g[i], g[i + step]
                    if not (np.isfinite(a) and np.isfinite(b)):
                        break
                    if b > 0:              # 起点就在物体内：搜索范围没有伸到物体之外，这一帧不用
                        break
                    if a > 0 >= b:
                        hit = i
                        break
                    i -= step
            else:
                i = mid
                while 0 < i < ns - 1:
                    a, b = g[i], g[i + step]
                    if not (np.isfinite(a) and np.isfinite(b)):
                        break
                    if a > 0 >= b:
                        hit = i
                        break
                    i += step
            if hit is None:
                continue
            a, b = g[hit], g[hit + step]
            frac = float(a / (a - b))
            s_cross = svals[hit] + step * ds * frac
            lo, hi = max(hit - win, 0), min(hit + win, ns - 1)
            j = int(np.clip(round((s_cross - svals[0]) / ds), 0, ns - 1))
            vals = (g[lo], g[hi], g_all[0][j], g_all[2][j])
            if not all(np.isfinite(x) for x in vals):
                continue
            gs = float(g[hi] - g[lo]) / (svals[hi] - svals[lo])
            gt = float(g_all[2][j] - g_all[0][j]) / (2 * h_mm)
            if abs(gs) < min_slope:
                continue
            nrm = np.array([gs, gt]) / math.hypot(gs, gt)          # （弦向, 垂直弦向）坐标下的边界线法向
            lines[name][0].append([s_cross, 0.0])
            lines[name][1].append(nrm)
    out = {"n_P": len(lines["P"][0]), "n_Q": len(lines["Q"][0]), "c0_mm": c0}
    enough = {name: out[f"n_{name}"] >= min_views for name in ("P", "Q")}
    if not all(enough.values()) and not (partial and any(enough.values())):
        out["c_mm"] = None
        return out
    ends, spread = {}, {}
    for name in ("P", "Q"):
        if not enough[name]:
            continue
        pts_l, nrm_l = np.array(lines[name][0]), np.array(lines[name][1])
        x0 = np.array([float(np.median(pts_l[:, 0])), 0.0])
        x, two_d = _robust_line_point(pts_l, nrm_l, x0, huber_mm=huber_mm, huber_mad=huber_mad,
                                      iters=12 if huber_mad is None else 40)
        res = np.einsum("ij,ij->i", nrm_l, x[None, :] - pts_l)
        spread[name] = 1.4826 * float(np.median(np.abs(res)))
        ends[name] = M + x[0] * e + x[1] * nperp
        out[f"two_d_{name}"] = two_d
        if partial:
            out[f"{name}_xy"] = ends[name].tolist()
            out[f"spread_{name}_mm"] = spread[name]
    if len(ends) < 2:
        out["c_mm"] = None
        return out
    d = ends["Q"] - ends["P"]
    out.update({"c_mm": float(np.linalg.norm(d)),
                "beta_deg": math.degrees(math.atan2(abs(d[0]), abs(d[1]))),
                "spread_mm": math.hypot(spread["P"], spread["Q"]),
                "P_xy": ends["P"].tolist(), "Q_xy": ends["Q"].tolist()})
    return out


def _pick_contour(field, xs, ys, seed_xy, largest=False):
    """取零等值线里包含 seed 或离 seed 最近的一条；largest=True 时取面积最大的一条。返回 (N,2) 的 (x, y) mm。"""
    cs = measure.find_contours(field, 0.0)
    if not cs:
        return None
    step_x = xs[1] - xs[0]
    step_y = ys[1] - ys[0]
    best, best_d = None, np.inf
    for c in cs:
        if len(c) < 8:
            continue
        pts = np.stack([xs[0] + c[:, 0] * step_x, ys[0] + c[:, 1] * step_y], axis=1)
        d = float(np.min(np.linalg.norm(pts - np.asarray(seed_xy)[None, :], axis=1)))
        inside = cv2.pointPolygonTest(pts.astype(np.float32).reshape(-1, 1, 2),
                                      (float(seed_xy[0]), float(seed_xy[1])), False) >= 0
        if inside:
            d = 0.0
        # 同样距离时取面积大的
        area = abs(cv2.contourArea(pts.astype(np.float32).reshape(-1, 1, 2)))
        key = -area if largest else d - 1e-6 * area
        if key < best_d:
            best, best_d = pts, key
    return best


def extract_sections(views, T_prop_from_board, R, depth_mesh_prop=None, stations=G.STATIONS, step=0.1,
                     outliers=1, tol_px=0.5, margin_mm=3.0, tip_inset_mm=0.25, keep_contours=False,
                     x_rng_default=(-12.0, 12.0), pick="seed", refine_passes=1, min_seen_frac=0.0,
                     init="farthest", converge_mm=0.05, reach_mm=3.0, reach_scale=None, huber_mm=0.1, huber_mad=None,
                     damping=None, carve_retry=False, chord_prior=None, trust_deg=0.0, trust_min_az_deg=0.0,
                     trusted_spare_from=TRUSTED_SPARE_FROM, trust_exclude_k=(), log=print):
    """轮廓法各站位的弦长与桨叶角。返回 rows；字段与 geometry.extract_sections 对应，键名加 _sil。

    chord_prior、trust_deg（2026-10-11 Andy 定）：给了上一遍的弦线（chord_prior_from_rows 或 tabletop.chord_geometry 的格式）
    且 trust_deg > 0 时，每站每叶把视线与弦平面夹角不超过 trust_deg 的视角当可信帧，雕外包区域时不占判错名额
    （见 _combine_trust、trusted_views）；trust_exclude_k 里的视角（v["k"]，例如 ARKit 桥接位姿的帧：位姿可能差一两毫米，
    贴着弦面看时这点误差直接进凹面侧）不算可信。记 trusted_views_{A,B}_sil。前后缘点那一步不变。

    x_rng_default：没有深度网格时，截面平面里沿推力轴的布点范围。pick="largest" 时取面积最大的那条等值线
    （桌面模式没有深度截面可作种子）。refine_passes：求前后缘点最多做几遍（第 1 遍从外包区域的端点出发，之后每遍
    以上一遍的结果为弦线）；两端移动都小于 converge_mm 就停。到了最多遍数还在动，多半是在两个值之间来回，
    这时取最后两遍端点的平均，并记 chord_converged_{A,B}_sil = False。refine_passes = 1 时只做一遍，不判断收敛。
    reach_mm：每遍在上一遍端点外多远以内找边界；reach_scale 不为 None 时改为 max(reach_mm, reach_scale × 上一遍端点的移动量)。
    huber_mm、huber_mad：求公共点时的 Huber 尺度，见 _robust_line_point。damping：第 3 遍起每遍只朝新结果走这个比例。
    carve_retry：第 1 遍前后缘点一端取不到或两端视角数相差一倍以上时，外包区域的离群数加倍重雕（最多 4 倍）。
    init：前后缘点的初值怎么从外包区域取。"farthest" = 凸包最远点对（四周都拍得到时用）；
    "upper" = 外包区域沿切向两端、各自最高的那一点（桌面模式用：叶片下方到桌面之间从上方看不到，外包区域会把这块
    也算进去，最远点对会被拉到桌面上；而外包区域的上沿是各帧都能雕到的，两端就是前缘与后缘）。
    """
    T_bp = np.linalg.inv(T_prop_from_board)
    C_p = None
    if chord_prior and trust_deg > 0:
        C_b = np.array([np.linalg.inv(np.asarray(v["T"], dtype=np.float64))[:3, 3] for v in views])
        C_p = C_b @ T_prop_from_board[:3, :3].T + T_prop_from_board[:3, 3]
        excl = set(trust_exclude_k)
        trust_ok = np.array([v.get("k") not in excl for v in views], dtype=bool)
    dv = dtri = None
    if depth_mesh_prop is not None and len(depth_mesh_prop.vertices):
        dv = np.asarray(depth_mesh_prop.vertices)
        dtri = np.asarray(depth_mesh_prop.triangles)
    rows = []
    for s in stations:
        r0 = min(s * R, R - tip_inset_mm)
        rec = {"r_R": s, "r_mm": r0}
        cs, bs, cps, bps = [], [], [], []
        for blade, sign in (("A", 1.0), ("B", -1.0)):
            # 布点范围：有深度截面时取其外接矩形加余量，否则取按半径估的默认范围
            x_rng, y_rng, seed = tuple(x_rng_default), (-0.16 * R - 3.0, 0.16 * R + 3.0), (0.0, 0.0)
            if dv is not None:
                pts = G.plane_cut(dv, dtri, 2, sign * r0, 0.25)
                if len(pts) >= 6:
                    x_rng = (float(pts[:, 0].min()) - margin_mm, float(pts[:, 0].max()) + margin_mm)
                    y_rng = (float(pts[:, 1].min()) - margin_mm, float(pts[:, 1].max()) + margin_mm)
                    seed = (float(np.median(pts[:, 0])), float(np.median(pts[:, 1])))
            # carve_retry：第 1 遍前后缘点有一端取不到，或一端用到的视角不到另一端的一半时，多半是外包区域被少数几个视角
            # 削小了（2026-09-24 正面 r/R 0.55、0.85 的 A 叶：离群数 5 时外包区域只剩 2.5 到 12 mm，放到 10 就正常），
            # 这时把离群数加倍重新雕一次，最多到 4 倍。
            mults = (1, 2, 4) if carve_retry else (1,)
            skip = False
            trusted = None
            if C_p is not None:
                g_prior = next((v for (ss, bb), v in chord_prior.items() if bb == blade and abs(ss - s) < 1e-6), None)
                if g_prior is not None:
                    trusted = trusted_views(C_p, g_prior, trust_deg, trust_min_az_deg) & trust_ok
                    rec[f"trusted_views_{blade}_sil"] = int(trusted.sum())
            for i_m, mult in enumerate(mults):
                last = i_m == len(mults) - 1
                field, xs, ys, n_seen = carve_slice(views, T_bp, sign * r0, x_rng, y_rng, step=step, outliers=outliers * mult,
                                                    tol_px=tol_px, min_seen_frac=min_seen_frac, trusted=trusted,
                                                    trusted_spare_from=trusted_spare_from)
                contour = _pick_contour(field, xs, ys, seed, largest=(pick == "largest"))
                rec[f"n_views_{blade}_sil"] = int(np.median(n_seen)) if n_seen.size else 0
                if contour is None:
                    if last:
                        rec[f"c_R_{blade}_sil"] = rec[f"beta_deg_{blade}_sil"] = None
                        skip = True
                        break
                    continue
                touches = bool((init != "upper" and np.any(contour[:, 0] <= xs[0] + step))   # 桌面模式下沿就是桌面，碰到是正常的
                               or np.any(contour[:, 0] >= xs[-1] - step)
                               or np.any(contour[:, 1] <= ys[0] + step) or np.any(contour[:, 1] >= ys[-1] - step))
                rec[f"open_{blade}_sil"] = touches      # 外包区域伸到布点范围边上：这个方向缺视角约束
                uv = np.stack([contour[:, 0], sign * contour[:, 1]], axis=1)
                res = G.chord_from_section(uv)
                if res is None:
                    if last:
                        rec[f"c_R_{blade}_sil"] = rec[f"beta_deg_{blade}_sil"] = None
                        skip = True
                        break
                    continue
                c, beta, P, Q = res
                if init == "upper":
                    vmin, vmax = float(uv[:, 1].min()), float(uv[:, 1].max())
                    band = max(0.4, 0.03 * (vmax - vmin))
                    lo = uv[uv[:, 1] <= vmin + band]
                    hi = uv[uv[:, 1] >= vmax - band]
                    P = lo[np.argmax(lo[:, 0])]
                    Q = hi[np.argmax(hi[:, 0])]
                    c = float(np.linalg.norm(Q - P))
                    beta = math.degrees(math.atan2(abs(P[0] - Q[0]), abs(P[1] - Q[1])))
                rec[f"c_R_{blade}_hull"] = c / R          # 外包区域的端点距离（各帧外形的交集，位姿有误差时偏短）
                # 前后缘点：逐帧定边界线，再求离各帧边界线都近的点（见 chord_ends_by_median）；取不到时退回外包区域的端点
                hk = {"huber_mm": huber_mm, "huber_mad": huber_mad}
                P0, Q0 = np.array([P[0], sign * P[1]]), np.array([Q[0], sign * Q[1]])
                med = chord_ends_by_median(views, T_bp, sign * r0, P0, Q0, reach_mm=reach_mm, **hk)
                ok = (med is not None and med.get("c_mm") is not None
                      and min(med["n_P"], med["n_Q"]) >= 0.5 * max(med["n_P"], med["n_Q"]))
                if ok or last:
                    break
            if skip:
                continue
            if carve_retry:
                rec[f"carve_outliers_{blade}_sil"] = outliers * mult
            n_pass, converged, prev = 1, None, None
            move = None
            if med is not None and med.get("c_mm") is not None:
                move = max(float(np.linalg.norm(np.array(med["P_xy"]) - P0)), float(np.linalg.norm(np.array(med["Q_xy"]) - Q0)))
            while n_pass < refine_passes and med is not None and med.get("c_mm") is not None:
                reach = reach_mm if reach_scale is None else max(reach_mm, reach_scale * move)
                med2 = chord_ends_by_median(views, T_bp, sign * r0, med["P_xy"], med["Q_xy"], reach_mm=reach, **hk)
                if med2 is None or med2.get("c_mm") is None:
                    break
                n_pass += 1
                move = max(float(np.linalg.norm(np.array(med2[f"{end}_xy"]) - med[f"{end}_xy"])) for end in ("P", "Q"))
                if damping is not None and n_pass >= 3:
                    # 阻尼：只朝这一遍的结果走 damping 那么远。在两个值之间来回时，每遍的来回幅度按比例缩小
                    Pd = np.array(med["P_xy"]) + damping * (np.array(med2["P_xy"]) - med["P_xy"])
                    Qd = np.array(med["Q_xy"]) + damping * (np.array(med2["Q_xy"]) - med["Q_xy"])
                    dd = Qd - Pd
                    med2 = dict(med2, P_xy=Pd.tolist(), Q_xy=Qd.tolist(), c_mm=float(np.linalg.norm(dd)),
                                beta_deg=math.degrees(math.atan2(abs(dd[0]), abs(dd[1]))))
                rec[f"chord_last_update_mm_{blade}_sil"] = move
                rec[f"chord_last_update_deg_{blade}_sil"] = abs(med2["beta_deg"] - med["beta_deg"])
                prev, med = med, med2
                if move < converge_mm:
                    converged = True
                    break
            if refine_passes > 1 and prev is not None and not converged and n_pass >= refine_passes:
                # 到了最多遍数还在动：取最后两遍端点的平均（中途某一遍取不到时保留上一遍的结果，不取平均）
                Pm = 0.5 * (np.array(prev["P_xy"]) + np.array(med["P_xy"]))
                Qm = 0.5 * (np.array(prev["Q_xy"]) + np.array(med["Q_xy"]))
                dm = Qm - Pm
                med = dict(med, P_xy=Pm.tolist(), Q_xy=Qm.tolist(), c_mm=float(np.linalg.norm(dm)),
                           beta_deg=math.degrees(math.atan2(abs(dm[0]), abs(dm[1]))))
                converged = False
            if refine_passes > 1:
                rec[f"chord_passes_{blade}_sil"] = n_pass
                rec[f"chord_converged_{blade}_sil"] = converged
            rec[f"beta_deg_{blade}_hull"] = beta
            if med is not None and med.get("c_mm") is not None:
                c = med["c_mm"]
                beta = med["beta_deg"]
                rec[f"chord_spread_mm_{blade}_sil"] = med["spread_mm"]
                rec[f"chord_views_{blade}_sil"] = min(med["n_P"], med["n_Q"])
                for end in ("P", "Q"):
                    rec[f"chord_views_{end}_{blade}_sil"] = med[f"n_{end}"]
                    rec[f"chord_two_d_{end}_{blade}_sil"] = med[f"two_d_{end}"]
                # 输出实际参与角度计算的端点；初始外包端点与最终端点可能相差几毫米。
                P = np.array([med["P_xy"][0], sign * med["P_xy"][1]])
                Q = np.array([med["Q_xy"][0], sign * med["Q_xy"][1]])
            else:
                rec[f"chord_views_{blade}_sil"] = 0 if med is None else min(med["n_P"], med["n_Q"])
            rec[f"c_R_{blade}_sil"] = c / R
            rec[f"beta_deg_{blade}_sil"] = beta
            # 弦中点（截面坐标：沿推力轴、横向，B 叶横向已取反）。估计整桨倾斜用（propscan/tilt.py，2026-10-03 加）；不进 sections.csv
            rec[f"chord_mid_x_{blade}_sil"] = 0.5 * (float(P[0]) + float(Q[0]))
            rec[f"chord_mid_y_{blade}_sil"] = 0.5 * (float(P[1]) + float(Q[1]))
            # 弦线的斜向：沿推力轴随横向增加为 +1，减小为 −1。桨的旋向（正反面）不同，绕展向倾斜使两叶桨叶角变化的正负跟着反过来
            rec[f"chord_slope_sign_{blade}_sil"] = 1 if (float(P[0]) - float(Q[0])) * (float(P[1]) - float(Q[1])) >= 0 else -1
            # 投影法：外接矩形的两条边（旋转平面内的宽度、沿推力轴的高度）
            wy = float(uv[:, 1].max() - uv[:, 1].min())
            hx = float(uv[:, 0].max() - uv[:, 0].min())
            rec[f"c_R_{blade}_proj"] = math.hypot(wy, hx) / R
            rec[f"beta_deg_{blade}_proj"] = math.degrees(math.atan2(hx, wy))
            if keep_contours:
                rec[f"contour_{blade}"] = uv.tolist()
                rec[f"chord_{blade}"] = [P.tolist(), Q.tolist()]
            if not touches:
                cs.append(c / R)
                bs.append(beta)
                cps.append(rec[f"c_R_{blade}_proj"])
                bps.append(rec[f"beta_deg_{blade}_proj"])
        rec["c_R_sil"] = float(np.mean(cs)) if cs else None
        rec["beta_deg_sil"] = float(np.mean(bs)) if bs else None
        rec["c_R_proj"] = float(np.mean(cps)) if cps else None
        rec["beta_deg_proj"] = float(np.mean(bps)) if bps else None
        rec["n_blades_sil"] = len(cs)
        rows.append(rec)
    if refine_passes > 1:
        bad = [f"{r['r_R']:.2f}{b}" for r in rows for b in ("A", "B") if r.get(f"chord_converged_{b}_sil") is False]
        npass = [r[f"chord_passes_{b}_sil"] for r in rows for b in ("A", "B") if r.get(f"chord_passes_{b}_sil")]
        log(f"  前后缘点迭代：最多 {refine_passes} 遍，两端移动都小于 {converge_mm} mm 算收敛；用了 "
            + (f"{min(npass)} 到 {max(npass)} 遍" if npass else "0 遍")
            + ("；全部收敛" if not bad else f"；{len(bad)} 个没有收敛，取最后两遍的平均：{', '.join(bad)}"))
    if carve_retry:
        more = [f"{r['r_R']:.2f}{b}（{r[f'carve_outliers_{b}_sil']}）" for r in rows for b in ("A", "B")
                if r.get(f"carve_outliers_{b}_sil", outliers) > outliers]
        if more:
            log(f"  外包区域离群数由 {outliers} 加大后重雕的站位：{', '.join(more)}")
    if C_p is not None:
        nt = [r[f"trusted_views_{b}_sil"] for r in rows for b in ("A", "B") if f"trusted_views_{b}_sil" in r]
        if nt:
            log(f"  可信帧（视线与该站弦平面夹角不超过 {trust_deg:g}°、板位姿，不占判错名额；每 {trusted_spare_from} 张允许 1 张判错）："
                f"每站每叶 {min(nt)} 到 {max(nt)} 张，中位 {int(np.median(nt))}，"
                f"少于 {trusted_spare_from} 张（直接取最小）的站叶 {sum(1 for x in nt if x < trusted_spare_from)}/{len(nt)}")
    return rows
