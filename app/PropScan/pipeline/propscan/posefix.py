"""桌面模式的位姿慢漂移修正：依据是桨自己的外形，不依赖桌面或环境的纹理（Andy 2026-09-21 定）。

为什么需要：ARKit 几秒之内的相对位姿很准，几十秒以上有几毫米到一两厘米的慢漂移。叶片只有 1 到 3 mm 厚，
各视角差几毫米，外形的交集就是空的（2026-09-21 第二次真机采集，3 分 47 秒，粗外形只剩 62 个点）。

做法（文献里同类做法叫 silhouette coherence，凭记忆，未入库核对）：
1. 取一批时间上均匀、整支桨在画面里、估计模糊不大的帧，按颜色分出外形，缩到四分之一分辨率存成带符号距离图。
2. 在桌面坐标系里撒一批候选点，留下在多数视角里都落在外形之内（放宽容差）的那些：它们大致就是桨所在的位置。
3. 按时间把帧分成若干段（默认 8 秒一段）。一段之内位姿当作一致，段与段之间差一个刚体修正，
   只取四个量：桌面内平移两个、高度一个、绕桌面法向的转角一个。
4. 从视角最多的一段出发，向两侧逐段求修正量：使"在已对齐各段里都落在外形内的候选点"在这一段的各帧里也尽量都落在外形内。
   逐级缩小步长做局部搜索，初值取相邻段的结果（漂移是连续的）。对齐后的段并入参照。
5. 各帧的修正量按时间在段中心之间线性插值。

LiDAR 深度在这里不直接当高度依据：2026-09-21 用两份数据量过，在 3 秒以内（ARKit 漂移可忽略）的时间窗里，
深度拟合出的桌面高度随拍摄距离变化，每远 100 mm 约低 3 到 4 mm，是深度本身的偏差，要先标定才能用。

未验证的地方：只在 2026-09-21 的两份真机数据上运行过；段长、容差、搜索范围都是按这两份数据定的。
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from . import silhouette as SIL
from . import tabletop as TT

SCALE = 0.25
DRIFT_PENALTY = 0.002


def _small_view(v, t_sec):
    """colour_views 给的全分辨率视角缩到四分之一：距离图 33 MB 一张，几百张放不进内存。"""
    w, h = v["size"]
    ws, hs = int(round(w * SCALE)), int(round(h * SCALE))
    sdf = v["sdf"]
    nan = ~np.isfinite(sdf)
    filled = np.where(nan, 0.0, sdf).astype(np.float32)
    small = cv2.resize(filled, (ws, hs), interpolation=cv2.INTER_AREA) * SCALE
    small_nan = cv2.resize(nan.astype(np.float32), (ws, hs), interpolation=cv2.INTER_AREA) > 0.01
    small[small_nan] = np.nan
    fx, fy, cx, cy = v["K"]
    K = (fx * SCALE, fy * SCALE, (cx + 0.5) * SCALE - 0.5, (cy + 0.5) * SCALE - 0.5)
    return {"k": v["k"], "T": v["T"], "K": K, "size": (ws, hs), "sdf": small, "info": v["info"], "t": t_sec}


def _whole_prop_in_frame(fr, corners_w):
    uv, z = TT._project(corners_w, TT.cam_from_world(fr), fr.intrinsics)
    w, h = fr.rgb_size
    m = 0.01 * w
    return not ((z <= 10).any() or (uv[:, 0] < m).any() or (uv[:, 0] > w - 1 - m).any()
                or (uv[:, 1] < m).any() or (uv[:, 1] > h - 1 - m).any())


def _motion(p):
    """四个量 (tx, ty, tz, yaw°) → 桌面坐标系里的 4x4。"""
    tx, ty, tz, yaw = p
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    M = np.eye(4)
    M[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    M[:3, 3] = [tx, ty, tz]
    return M


def _outside_count(views, P_world, tol):
    """各点在这些视角里落在外形之外（或看不到）的次数。"""
    out = np.zeros(len(P_world), np.int32)
    for v in views:
        s, _ = SIL._sample_view(v, P_world, edge_margin_px=1)
        out += ~(s >= -tol)                       # nan 比较为 False：看不到按"在外面"算，防止靠把点移出画面来得分
    return out


def refine_drift(session, ok, blur_px, T_tw, roi_poly, half_len, half_wid, R_mm, *, max_frames=240, min_dt=0.45,
                 max_blur_px=8.0, node_s=8.0, tol_px=0.75, cand_tol_px=4.0, mask_source="colour", support=None, h_max=30.0, z_mid=6.0, vision_crop=None, log=print):
    """返回 (corr, info)。corr(t_sec) 给出该时刻的 4x4 修正 M_world：视角的 T_cam_from_world 右乘它即可。

    视角不够或候选点太少时返回 (None, info)，调用方按不修正继续。
    """
    T_wt = np.linalg.inv(T_tw)
    corners_w = TT.prop_box_corners(R_mm) @ T_wt[:3, :3].T + T_wt[:3, 3]
    picked, last_t = [], -1e9
    for k in ok:
        fr = session.frames[k]
        if fr.t_sec - last_t < min_dt or not (blur_px[k] <= max_blur_px) or not _whole_prop_in_frame(fr, corners_w):
            continue
        picked.append(k)
        last_t = fr.t_sec
    if len(picked) > max_frames:
        picked = [picked[i] for i in np.linspace(0, len(picked) - 1, max_frames).round().astype(int)]
    if len(picked) < 24:
        return None, {"skipped": "too_few_frames", "n_frames": len(picked)}
    quiet = lambda *a, **k: None                  # noqa: E731
    views = []
    for a in range(0, len(picked), 16):
        vs, _ = TT.colour_views(session, picked[a:a + 16], T_tw, roi_poly, grabcut=False, mask_source=mask_source, support=support, vision_crop=vision_crop, roi_height_mm=h_max, log=quiet)
        views += [_small_view(v, session.frames[v["k"]].t_sec) for v in vs]
        del vs
    views = TT.filter_views_by_area(views, T_tw, log=quiet)
    views = TT.filter_views_by_span(views, T_tw, R_mm, z_mid, log=quiet)     # 缩小后的视角 K 与尺寸已一并缩放，世界坐标不变
    if len(views) < 24:
        return None, {"skipped": "too_few_views", "n_views": len(views)}

    step = 1.5
    gx = np.arange(-half_len, half_len + 1e-6, step)
    gy = np.arange(-half_wid, half_wid + 1e-6, step)
    gz = np.arange(0.75, h_max, step)
    G = np.stack(np.meshgrid(gx, gy, gz, indexing="ij"), axis=-1).reshape(-1, 3)

    # 分段
    t0 = min(v["t"] for v in views)
    nodes = {}
    for v in views:
        nodes.setdefault(int((v["t"] - t0) // node_s), []).append(v)
    ids = sorted(nodes)
    anchor = max(ids, key=lambda j: (len(nodes[j]), -j))
    times = np.array([t0 + (j + 0.5) * node_s for j in ids])
    base_T = {id(v): v["T"].copy() for v in views}
    passes = []                                    # 每一轮各段的四个量
    n_cand = []

    def total_motion(j_index):
        M = np.eye(4)
        for pr in passes:
            M = M @ _motion(pr[j_index])
        return M

    # 多轮：第一轮的候选点是用未修正的位姿挑的，叶尖一带各视角偏差最大，多半没被挑进来，对齐时就照顾不到它。
    # 所以每一轮先按上一轮修正后的位姿重新挑候选点，再逐段对齐；候选点按离桨心的展向距离加权，叶尖权重大。
    for n_pass in range(3):
        for ji, j in enumerate(ids):
            Mw = T_wt @ total_motion(ji) @ T_tw
            for v in nodes[j]:
                v["T"] = base_T[id(v)] @ Mw
        Gw = G @ T_wt[:3, :3].T + T_wt[:3, 3]
        out_all = _outside_count(views, Gw, cand_tol_px if n_pass == 0 else 0.5 * cand_tol_px)
        P = G[out_all <= (0.6 if n_pass == 0 else 0.4) * len(views)]
        if len(P) < 1500:
            if not passes:
                return None, {"skipped": "too_few_candidates", "n_candidates": int(len(P))}
            break
        if len(P) > 40000:
            P = P[np.random.default_rng(0).choice(len(P), 40000, replace=False)]
        n_cand.append(int(len(P)))
        wgt = 0.3 + np.abs(P[:, 0]) / max(R_mm, 1.0)

        sol = {anchor: np.zeros(4)}
        ref_out = _outside_count(nodes[anchor], P @ T_wt[:3, :3].T + T_wt[:3, 3], tol_px)
        n_ref_views = len(nodes[anchor])

        def score(j, p, ref_ok):
            M = _motion(p)
            Pw = (P[ref_ok] @ M[:3, :3].T + M[:3, 3]) @ T_wt[:3, :3].T + T_wt[:3, 3]
            o = _outside_count(nodes[j], Pw, tol_px)
            allow = 0 if len(nodes[j]) < 5 else 1
            prev = sol.get(j - 1, sol.get(j + 1, np.zeros(4)))
            drift = abs(p[0] - prev[0]) + abs(p[1] - prev[1]) + abs(p[2] - prev[2]) + 4.0 * abs(p[3] - prev[3])
            w = wgt[ref_ok]
            return float(w[o <= allow].sum()) - DRIFT_PENALTY * w.sum() * drift      # 后一项只用来在得分相近时选变动小的

        order = [j for j in ids if j > anchor] + [j for j in reversed(ids) if j < anchor]
        scales = ((4.0, 1.0), (2.0, 0.5), (1.0, 0.25), (0.5, 0.12)) if n_pass == 0 else ((1.0, 0.25), (0.5, 0.12), (0.25, 0.06))
        for j in order:
            ref_ok = ref_out <= max(1, int(0.08 * n_ref_views))
            if ref_ok.sum() < 300:
                ref_ok = ref_out <= np.sort(ref_out)[min(len(ref_out) - 1, 1500)]
            near = [i for i in sol if abs(i - j) == min(abs(i - j) for i in sol)][0]
            p = sol[near].copy()
            best = score(j, p, ref_ok)
            for st, sy in scales:
                improved = True
                while improved:
                    improved = False
                    for d in range(4):
                        for sign in (1.0, -1.0):
                            q = p.copy()
                            q[d] += sign * (sy if d == 3 else st)
                            if abs(q[:3]).max() > 60.0 or abs(q[3]) > 10.0:
                                continue
                            sq = score(j, q, ref_ok)
                            if sq > best + 1e-9:
                                best, p, improved = sq, q, True
            sol[j] = p
            M = _motion(p)
            ref_out += _outside_count(nodes[j], (P @ M[:3, :3].T + M[:3, 3]) @ T_wt[:3, :3].T + T_wt[:3, 3], tol_px)
            n_ref_views += len(nodes[j])
        passes.append(np.array([sol[j] for j in ids]))

    for v in views:                                 # 这些视角只在这里用，恢复原样以免误用
        v["T"] = base_T[id(v)]

    def corr(t_sec):
        M = np.eye(4)
        for pr in passes:
            M = M @ _motion(np.array([np.interp(t_sec, times, pr[:, d]) for d in range(4)]))
        return T_wt @ M @ T_tw

    # 汇总用：各段合成后的修正量（平移与转角都小，直接读合成矩阵）
    params = []
    for ji in range(len(ids)):
        M = total_motion(ji)
        params.append([M[0, 3], M[1, 3], M[2, 3], math.degrees(math.atan2(M[1, 0], M[0, 0]))])
    params = np.array(params)
    P = np.zeros((n_cand[-1], 3))
    shift = np.hypot(params[:, 0], params[:, 1])
    info = {"n_views": len(views), "n_nodes": len(ids), "node_s": node_s, "n_candidates": int(len(P)),
            "anchor_t_sec": float(times[ids.index(anchor)]),
            "horizontal_mm_max": float(shift.max()), "height_mm_range": [float(params[:, 2].min()), float(params[:, 2].max())],
            "yaw_deg_range": [float(params[:, 3].min()), float(params[:, 3].max())],
            "nodes": [{"t": float(t), "tx": float(p[0]), "ty": float(p[1]), "tz": float(p[2]), "yaw_deg": float(p[3]),
                       "n_views": len(nodes[j])} for t, p, j in zip(times, params, ids)]}
    info["passes"] = len(passes)
    info["n_candidates_per_pass"] = n_cand
    log(f"  位姿慢漂移修正：{len(views)} 个视角分成 {len(ids)} 段，每段 {node_s:.0f} 秒；做了 {len(passes)} 轮，各轮候选点 {n_cand}")
    log(f"  各段修正量：水平最大 {info['horizontal_mm_max']:.1f} mm，高度 {info['height_mm_range'][0]:+.1f} 到 {info['height_mm_range'][1]:+.1f} mm，"
        f"转角 {info['yaw_deg_range'][0]:+.2f}° 到 {info['yaw_deg_range'][1]:+.2f}°")
    return corr, info
