"""桌面模式：桨平放在桌面上、手持绕拍，没有支架也没有标记板。

与支架模式的区别：
- 相机位姿与尺度取 ARKit（世界系，米 → 这里统一换成 mm），不是标记板。
- 物体范围由颜色给出：桌面有颜色（饱和度高），桨是灰、黑、白一类的中性色（饱和度低）。
  后置 LiDAR 分不开 1–3 mm 厚的叶片和桌面，所以这里不用深度找物体，深度只用来拟合桌面平面。
- 桨坐标系：推力轴取桌面法向，展向取外形在桌面上的主方向，毂中心取两叶尖中点。
  桨放得不平时，绕展向的倾斜使一叶桨叶角偏大、另一叶偏小同样的量，两叶平均后一阶抵消；两叶之差的一半就是这个倾斜量。
- 桨的下表面看不到。弦长与桨叶角只需要前后缘两点，这两点从上方都看得到；厚度与弯度量不了。
  正面、反面各扫一次，两次结果用 tools/merge_tabletop.py 合并。

前后缘点的求法与支架模式相同（silhouette.py）。所有长度 mm。

适用条件：桌面颜色均匀且与桨明显不同；桨周围一个半径之内的桌面上没有别的东西。桌面反光处饱和度也低，
会被当成物体，但它随视角移动，在三维里站不住，多数会被其他帧去掉。
"""
from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from . import silhouette as SIL
from . import visionmask as VM
from . import seg_constraints as SC
from .fusion import unproject


# ---------------------------------------------------------------- 帧的信息与挑选
def load_raw_info(session):
    """raw/video_frames.jsonl 里与 frames/ 对应的那些行：帧号 → {tracking, exposure_s, iso, lens_pos}。没有 raw/ 返回空。"""
    out = {}
    q = session.dir / "raw_info.json"          # extract_raw.py 重新抽帧时写的
    if q.exists():
        return {int(k): v for k, v in json.loads(q.read_text()).items()}
    p = session.dir / "raw" / "video_frames.jsonl"
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        f = json.loads(line)
        k = f.get("frames_index")
        if k is not None:
            out[int(k)] = {"tracking": f.get("tracking"), "exposure_s": f.get("exposure_s"),
                           "iso": f.get("iso"), "lens_pos": f.get("lens_pos")}
    return out


_UNDIST_CACHE = {}


def read_bgr(fr):
    """读一帧的彩色原图。帧上有 undistort（镜头径向畸变系数，板模式 --board-undistort 时由 tabletop_board 设）时先去畸变，
    内参不变，之后所有投影照旧按无畸变针孔模型。没有时与直接 cv2.imread 完全相同（ARKit 模式不受影响）。"""
    img = cv2.imread(str(fr.stem.with_suffix(".jpg")), cv2.IMREAD_COLOR)
    D = getattr(fr, "undistort", None)
    if img is None or D is None:
        return img
    fx, fy, cx, cy = fr.intrinsics
    key = (round(fx, 1), round(fy, 1), round(cx, 1), round(cy, 1), tuple(np.round(D, 6)), img.shape[:2])
    maps = _UNDIST_CACHE.get(key)
    if maps is None:
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        maps = cv2.initUndistortRectifyMap(K, np.asarray(D, float), None, K, (img.shape[1], img.shape[0]), cv2.CV_16SC2)
        if len(_UNDIST_CACHE) >= 4:
            _UNDIST_CACHE.pop(next(iter(_UNDIST_CACHE)))
        _UNDIST_CACHE[key] = maps
    return cv2.remap(img, maps[0], maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def cam_from_world(fr):
    """T_cam_from_world，平移 mm。fr.pose_arkit 是相机到世界（OpenCV 相机轴，米）。"""
    W = fr.pose_arkit.copy()
    W[:3, 3] *= 1000.0
    return np.linalg.inv(W)


def estimate_blur_px(session, raw_info, distance_mm):
    """按 ARKit 位姿估计每帧的运动模糊（像素）：曝光时间 ×（平移速度 / 像素物方尺寸 + 角速度 × 焦距）。"""
    n = len(session.frames)
    C = np.full((n, 3), np.nan)
    Rm = [None] * n
    for k, fr in enumerate(session.frames):
        if fr.pose_arkit is not None:
            C[k] = fr.pose_arkit[:3, 3] * 1000.0
            Rm[k] = fr.pose_arkit[:3, :3]
    blur = np.full(n, np.inf)
    for k in range(n):
        a, b = max(k - 1, 0), min(k + 1, n - 1)
        if a == b or Rm[a] is None or Rm[b] is None:
            continue
        dt = session.frames[b].t_sec - session.frames[a].t_sec
        if not (0 < dt < 1.0):
            continue
        v = float(np.linalg.norm(C[b] - C[a])) / dt
        dR = Rm[a].T @ Rm[b]
        w = math.acos(max(-1.0, min(1.0, (np.trace(dR) - 1) / 2))) / dt
        fx = session.frames[k].intrinsics[0]
        exp = (raw_info.get(session.frames[k].index, {}) or {}).get("exposure_s") or 0.01
        blur[k] = exp * (v * fx / max(distance_mm, 1.0) + w * fx)
    return blur


def tracked_frames(session, raw_info):
    """有 ARKit 位姿且追踪正常的帧下标。"""
    ok = []
    for k, fr in enumerate(session.frames):
        if fr.pose_arkit is None or np.allclose(fr.pose_arkit[:3, 3], 0.0):
            continue
        tr = (raw_info.get(fr.index) or {}).get("tracking")
        if tr is not None and tr != "追踪正常":
            continue
        ok.append(k)
    return ok


def view_angles(session, ks, T_tw):
    """各帧相机相对桌面上某点（T_tw 的原点）的方位角与仰角（度）、距离（mm）。"""
    out = []
    for k in ks:
        cw = session.frames[k].pose_arkit[:3, 3] * 1000.0
        ct = T_tw[:3, :3] @ cw + T_tw[:3, 3]
        out.append((math.degrees(math.atan2(ct[1], ct[0])), math.degrees(math.atan2(ct[2], math.hypot(ct[0], ct[1]))),
                    float(np.linalg.norm(ct))))
    return np.array(out)


def select_frames(session, ok, blur_px, T_tw, max_frames=120, max_blur_px=8.0, relax_blur_px=16.0, min_frames=60,
                  az_bin=10.0, el_bin=8.0, log=print):
    """按视角分格挑帧：每个"方位 × 仰角"格子里取估计运动模糊最小的一帧。

    为什么不能只挑最清楚的帧：手机静止时的帧最清楚，但它们都是同一个视角；外形法要的是视角分散。
    返回 (选中的帧下标, 记录)。
    """
    ang = view_angles(session, ok, T_tw)

    def pick(limit):
        cells = {}
        for (az, el, _), k in zip(ang, ok):
            if blur_px[k] > limit:
                continue
            key = (int(math.floor(az / az_bin)), int(math.floor(el / el_bin)))
            if key not in cells or blur_px[k] < blur_px[cells[key]]:
                cells[key] = k
        return sorted(cells.values())

    chosen = pick(max_blur_px)
    limit = max_blur_px
    if len(chosen) < min_frames:
        chosen = pick(relax_blur_px)
        limit = relax_blur_px
        log(f"  运动模糊不超过 {max_blur_px:.0f} 像素的视角不足 {min_frames} 个，放宽到 {relax_blur_px:.0f} 像素。拍摄时移动太快，结果会受影响")
    if len(chosen) > max_frames:
        chosen = sorted(sorted(chosen, key=lambda k: blur_px[k])[:max_frames])
    a = view_angles(session, chosen, T_tw)
    az_cover = len({int(math.floor(x / 30.0)) for x in a[:, 0]}) * 30 if len(a) else 0
    low_az = {int(math.floor(x / 30.0)) for x, e, _ in a if e < 45.0}
    info = {"n_tracked": len(ok), "n_selected": len(chosen), "blur_limit_px": limit,
            "blur_px_median_all": float(np.median([blur_px[k] for k in ok])),
            "blur_px_median_selected": float(np.median([blur_px[k] for k in chosen])) if chosen else None,
            "elevation_deg_range": [float(a[:, 1].min()), float(a[:, 1].max())] if len(a) else None,
            "azimuth_coverage_deg": az_cover, "azimuth_coverage_below_45deg": len(low_az) * 30,
            "distance_mm_median": float(np.median(a[:, 2])) if len(a) else None}
    log(f"  追踪正常 {len(ok)} 帧，全部帧估计运动模糊中位 {info['blur_px_median_all']:.1f} 像素；"
        f"按视角选用 {len(chosen)} 帧（模糊中位 {info['blur_px_median_selected']:.1f} 像素）")
    log(f"  视角覆盖：仰角 {info['elevation_deg_range'][0]:.0f}° 到 {info['elevation_deg_range'][1]:.0f}°，"
        f"方位覆盖约 {az_cover}°，其中仰角低于 45° 的方位覆盖约 {info['azimuth_coverage_below_45deg']}°")
    return chosen, info

# ---------------------------------------------------------------- 贴着弦线看的帧（2026-10-05 加）
# 依据：notes/workflow_lab/2026-10-05_photometric_concave/ 的报告 §5。视线落在某站的弦平面里（含展向与弦向的平面）时，
# 这一帧的轮廓上沿、下沿就是该站压力面、吸力面的切线，前后缘端点也最清楚；10-04 的会话全部 2921 帧里每站有 52 到 196 张
# 这种帧（离弦面 6° 以内），select_frames 按方位、仰角均匀分格选的 120 张里只剩 1 到 6 张。
# 做法是两遍：select_frames 与原来完全相同；第一遍截面求出各站弦线后，每站每叶另加最多 CHORD_ALIGNED_PER_STATION 张，
# 再求一遍截面。为什么不在 select_frames 里按型号螺距一次选好，见 notes/workflow_lab/2026-10-05_capture_v2/REPORT_D.md：
# 主要是弦线朝哪一侧抬起（后缘在 +y 还是 −y）取决于旋向与正反面，选帧时不知道；绕满一圈的会话两侧都有候选帧，
# 猜错一侧选到的帧离真实弦平面约 2β（10-04 模拟：63 张里 0 张在 3° 以内）。其次型号螺距的 β 与量得的差到 2°，
# 选到的帧离弦平面中位 1.0°（两遍法 0.3°）。选帧时桨心的误差（10-04 沿展向 28 mm）影响不大：弦平面含展向。
CHORD_ALIGNED_STATIONS = (0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)
CHORD_ALIGNED_PER_STATION = 5
CHORD_ALIGNED_MAX_ANGLE_DEG = 3.0       # 视线与弦平面的夹角上限
CHORD_ALIGNED_MIN_AZ_DEG = 60.0         # 视线在旋转平面上的投影与展向的夹角下限（顺着展向看的帧也在弦平面里，要去掉）
CHORD_ALIGNED_MIN_SEP_MM = 10.0         # 同一站同一叶选的帧，相机位置彼此至少隔这么远
CHORD_ALIGNED_EDGE_PX = 20.0            # 前后缘点投到画面里离边至少这么多像素


def model_pitch_in(model):
    """型号字符串里的螺距（英寸），例如 "APC 11x9" → 9.0、"APC 11×8E" → 8.0；没有时返回 None。"""
    import re
    m = re.search(r"\d+(?:\.\d+)?\s*[xX×]\s*(\d+(?:\.\d+)?)", model or "")
    return float(m.group(1)) if m else None


def chord_geometry(rows, R_mm, stations=CHORD_ALIGNED_STATIONS, pitch_in=None):
    """第一遍截面结果 → 各站各叶的弦线（桨坐标系：x 沿推力轴，y 旋转平面内切向，z 沿展向，A 叶在 +z）。

    返回 {(站, 叶): {"P": 弦中点 (3,), "d": 弦向单位向量 (3,), "beta_deg", "source", "c_mm"}}。
    第一遍量到的站用量得的弦线（silhouette.extract_sections 的 chord_mid_*、beta_deg、chord_slope_sign）；
    量不到的站按型号螺距 β = atan(P / 2πr)，弦中点取这一叶其他站的中位，斜向取这一叶其他站的多数；都没有时这一站不选。
    """
    by_r = {round(float(r["r_R"]), 2): r for r in rows}
    out = {}
    for blade, sign in (("A", 1.0), ("B", -1.0)):
        meas = [r for r in by_r.values() if r.get(f"beta_deg_{blade}_sil") is not None and r.get(f"chord_mid_x_{blade}_sil") is not None]
        slope_vote = [r[f"chord_slope_sign_{blade}_sil"] for r in meas if r.get(f"chord_slope_sign_{blade}_sil") is not None]
        slope_major = (1 if sum(slope_vote) >= 0 else -1) if slope_vote else None
        mid_x_med = float(np.median([r[f"chord_mid_x_{blade}_sil"] for r in meas])) if meas else None
        for s in stations:
            r = by_r.get(round(s, 2))
            r_mm = s * R_mm
            if r is not None and r.get(f"beta_deg_{blade}_sil") is not None and r.get(f"chord_mid_x_{blade}_sil") is not None:
                beta = float(r[f"beta_deg_{blade}_sil"])
                slope = int(r.get(f"chord_slope_sign_{blade}_sil") or slope_major or 1)
                mx, my = float(r[f"chord_mid_x_{blade}_sil"]), float(r[f"chord_mid_y_{blade}_sil"])
                c_mm = float(r[f"c_R_{blade}_sil"]) * R_mm if r.get(f"c_R_{blade}_sil") is not None else 0.2 * R_mm
                src = "measured"
            elif pitch_in and slope_major is not None and mid_x_med is not None:
                beta = math.degrees(math.atan2(pitch_in * 25.4, 2 * math.pi * r_mm))
                slope, mx, my, c_mm, src = slope_major, mid_x_med, 0.0, 0.2 * R_mm, "model_pitch"
            else:
                continue
            b = math.radians(beta)
            # 截面坐标 (u, v) = (推力轴, sign × 切向)；斜向 +1 时 u 随 v 增加。换回桨坐标系时切向乘 sign
            d = np.array([slope * math.sin(b), sign * math.cos(b), 0.0])
            out[(s, blade)] = {"P": np.array([mx, sign * my, sign * r_mm]), "d": d / np.linalg.norm(d),
                               "beta_deg": beta, "source": src, "c_mm": c_mm}
    return out


def select_chord_aligned(session, ok, blur_px, T_pw, geom, exclude=(), per_station=CHORD_ALIGNED_PER_STATION,
                         max_angle_deg=CHORD_ALIGNED_MAX_ANGLE_DEG, min_az_deg=CHORD_ALIGNED_MIN_AZ_DEG,
                         min_sep_mm=CHORD_ALIGNED_MIN_SEP_MM, max_blur_px=8.0, edge_px=CHORD_ALIGNED_EDGE_PX, have=None,
                         mode="aligned", quota=None, seed=0, log=print):
    """每站每叶挑最多 per_station 张"视线贴着弦平面"的帧（不在 exclude 里）。

    条件：视线（站位弦中点 → 相机）与弦平面（含展向与弦向）的夹角不超过 max_angle_deg；视线在旋转平面上的投影与展向的夹角
    不小于 min_az_deg；估计运动模糊不超过 max_blur_px；前后缘点都投在画面里、离边至少 edge_px。按夹角从小到大取，
    同一站同一叶已选的帧相机位置至少隔 min_sep_mm。一帧可以同时算几个站。
    have：补帧时用，{(站, 叶): [已留下的帧下标]}；这一站这一叶只补到 per_station 张，新帧与已留下的帧也要隔 min_sep_mm。
    exclude 里要包括已经试过（分割后没通过检查）的帧。
    返回 (新加的帧下标（排好序）, 记录)；记录的 picks 是 {帧下标: [[站, 叶], …]}。

    quota：{(站, 叶): 张数}，给了就按它代替 per_station（对照运行用，张数取一次贴弦运行每站每叶留下的张数）。
    mode="random"（2026-10-08 任务 G 加，只供对照）：不按夹角排，从对任何一站任何一叶都不满足贴弦条件（夹角与方位）的
    候选里，按固定随机种子 seed 给每站每叶各排一个随机顺序取帧；模糊、前后缘在画面里、相机间距的条件与贴弦相同；
    同一轮里一帧只给一个站叶，使总张数等于各站叶张数之和。用来分开"贴弦"与"视角数增加"各自的作用。
    """
    if mode not in ("aligned", "random"):
        raise ValueError(f"mode 只能是 aligned 或 random：{mode}")
    exclude = set(exclude)
    have = have or {}
    cand = [k for k in ok if k not in exclude and np.isfinite(blur_px[k]) and blur_px[k] <= max_blur_px]
    if not cand or not geom:
        return [], {"n_candidates": len(cand), "n_added": 0, "frames_added": [], "stations": [], "picks": {}}
    T_wp = np.linalg.inv(T_pw)
    C_w = np.array([session.frames[k].pose_arkit[:3, 3] * 1000.0 for k in cand])
    C_p = C_w @ T_pw[:3, :3].T + T_pw[:3, 3]
    span = np.array([0.0, 0.0, 1.0])

    def plane_angles(g):
        n = np.cross(span, g["d"])
        n /= np.linalg.norm(n)
        v = C_p - g["P"]
        dist = np.linalg.norm(v, axis=1)
        ang = np.degrees(np.arcsin(np.clip(np.abs(v @ n) / dist, 0.0, 1.0)))
        az = np.degrees(np.arctan2(np.abs(v[:, 1]), np.abs(v[:, 2])))
        return v, dist, ang, az

    if mode == "random":
        aligned_any = np.zeros(len(cand), dtype=bool)
        for g in geom.values():
            _, _, ang_g, az_g = plane_angles(g)
            aligned_any |= (ang_g <= max_angle_deg) & (az_g >= min_az_deg)
    chosen, recs, picks = set(), [], {}
    for (s, blade), g in sorted(geom.items()):
        kept = list(have.get((s, blade), []))
        target = per_station if quota is None else int(quota.get((s, blade), 0))
        n_want = target - len(kept)
        if n_want <= 0:
            continue
        C_have = [T_pw[:3, :3] @ (session.frames[k].pose_arkit[:3, 3] * 1000.0) + T_pw[:3, 3] for k in kept]
        v, dist, ang, az = plane_angles(g)
        if mode == "aligned":
            good = np.where((ang <= max_angle_deg) & (az >= min_az_deg))[0]
        else:
            good = np.where(~aligned_any & np.array([k not in chosen for k in cand]))[0]
        ends_w = np.stack([g["P"] + 0.5 * g["c_mm"] * g["d"], g["P"] - 0.5 * g["c_mm"] * g["d"]]) @ T_wp[:3, :3].T + T_wp[:3, 3]
        vis = []
        for i in good:
            fr = session.frames[cand[i]]
            uv, z = _project(ends_w, cam_from_world(fr), fr.intrinsics)
            w, h = fr.rgb_size
            if (z > 10).all() and (uv[:, 0] >= edge_px).all() and (uv[:, 0] <= w - edge_px).all() \
                    and (uv[:, 1] >= edge_px).all() and (uv[:, 1] <= h - edge_px).all():
                vis.append(i)
        if mode == "aligned":
            order = sorted(vis, key=lambda i: (ang[i], blur_px[cand[i]]))
        else:
            key = np.random.default_rng([int(seed), int(round(s * 100)), 0 if blade == "A" else 1]).random(len(session.frames))
            order = sorted(vis, key=lambda i: key[cand[i]])
        picked = []
        for i in order:
            if len(picked) >= n_want:
                break
            if all(np.linalg.norm(C_p[i] - C_p[j]) >= min_sep_mm for j in picked) \
                    and all(np.linalg.norm(C_p[i] - c) >= min_sep_mm for c in C_have):
                picked.append(i)
        side = ("+y" if float(np.median(v[picked, 1])) > 0 else "-y") if picked else None
        for i in picked:
            picks.setdefault(int(cand[i]), []).append([s, blade])
        recs.append({"r_R": s, "blade": blade, "beta_deg": g["beta_deg"], "beta_source": g["source"], **({"target": target} if quota is not None else {}),
                     "n_candidates_angle_az": int(len(good)), "n_candidates_in_image": len(vis), "n_had": len(kept),
                     "n_added": len(picked), "camera_side": side,
                     "frames": [{"frame_index": session.frames[cand[i]].index, "k": int(cand[i]), "angle_deg": float(ang[i]),
                                 "az_from_span_deg": float(az[i]),
                                 "elevation_deg": float(np.degrees(np.arcsin(np.clip(v[i, 0] / dist[i], -1, 1)))),
                                 "distance_mm": float(dist[i]), "blur_px": float(blur_px[cand[i]])} for i in picked]})
        chosen.update(cand[i] for i in picked)
    new_idx = sorted(chosen)
    info = {"rule": {"stations": list(CHORD_ALIGNED_STATIONS), "per_station": per_station, "max_angle_deg": max_angle_deg,
                     "min_az_from_span_deg": min_az_deg, "min_sep_mm": min_sep_mm, "max_blur_px": max_blur_px, "edge_px": edge_px,
                     "mode": mode, **({"seed": int(seed), "n_not_aligned_any": int((~aligned_any).sum())} if mode == "random" else {}),
                     **({"quota": {f"{k[0]:.2f}{k[1]}": int(n) for k, n in sorted(quota.items())}} if quota is not None else {})},
            "n_candidates": len(cand), "n_added": len(new_idx), "frames_added": [session.frames[k].index for k in new_idx],
            "stations": recs, "picks": picks}
    if mode == "random":
        log(f"  对照组：不贴弦的随机帧（对任何一站任何一叶，视线离弦平面都超过 {max_angle_deg:g}° 或离展向不到 {min_az_deg:g}°；"
            f"随机种子 {int(seed)}；模糊不超过 {max_blur_px:g} 像素，同站同叶相机彼此隔 {min_sep_mm:g} mm 以上）："
            f"候选 {len(cand)} 帧，其中不贴弦的 {int((~aligned_any).sum())} 帧（不含已选或已试过的 {len(exclude)} 帧），共加 {len(new_idx)} 帧")
    else:
        log(f"  贴着弦线看的帧（视线离该站弦平面不超过 {max_angle_deg:g}°、离展向至少 {min_az_deg:g}°、模糊不超过 {max_blur_px:g} 像素，"
            f"同站同叶相机彼此隔 {min_sep_mm:g} mm 以上）：候选 {len(cand)} 帧（不含已选或已试过的 {len(exclude)} 帧），共加 {len(new_idx)} 帧")
    for s in sorted({r["r_R"] for r in recs}):
        parts = []
        for r in recs:
            if r["r_R"] != s:
                continue
            a = [f["angle_deg"] for f in r["frames"]]
            parts.append(f"{r['blade']} 叶" + (f"已有 {r['n_had']} 张、" if r["n_had"] else "") + f"加 {r['n_added']} 张（桨叶角按{'第一遍量得' if r['beta_source'] == 'measured' else '型号螺距'} "
                         f"{r['beta_deg']:.1f}°；{'夹角与方位合格' if mode == 'aligned' else '不贴弦且本轮未给别的站叶'} {r['n_candidates_angle_az']} 张，前后缘在画面里 {r['n_candidates_in_image']} 张"
                         + (f"；夹角 {min(a):.2f}° 到 {max(a):.2f}°" if a else "") + "）")
        log(f"    r/R {s:.2f}：" + "；".join(parts))
    return new_idx, info


def filter_added_views(new_views, ref_views, T_tw, R_mm, z_mid_mm, high=1.8, min_cover=0.6, tol_mm=6.0, log=print):
    """后加的贴弦帧过 filter_views_by_area、filter_views_by_span 的同一套检查，参照取原来的视角：

    - 面积：只按上限（不超过原来视角物方面积中位的 high 倍）去掉。上限是要的：贴弦帧是从侧面低处看，桨叶后面就是
      iPad 外形以外的背景，Vision 常把背景里的东西与桨分成一块（10-04 会话：一侧是笔记本电脑，另一侧是拍摄者的手臂和衣服；
      这种帧的比例 2.7 到 8.2，掩码正确的帧 0.47 到 2.4，见 notes/workflow_lab/2026-10-05_capture_v2 的任务 D 报告）。
      不用下限：写这段时担心侧视的帧窄、会被下限整批去掉；10-04 实际只有 1 帧低于 0.5 倍。低于 0.5 倍的个数记在记录里。
      被去掉的站叶由调用方按排名往后补（见 reconstruct_tabletop.py）。
    - 展向线：与 filter_views_by_span 相同，展向线的倾斜沿用原来视角定下的角度（info["span_tilt_deg"]）。
    返回 (留下的视角, 记录)。
    """
    if not new_views:
        return [], {"n_in": 0, "n_kept": 0}
    ref_area = float(np.median(_normalised_areas(ref_views, T_tw))) if ref_views else None
    a = _normalised_areas(new_views, T_tw)
    tilt = next((v["info"].get("span_tilt_deg") for v in ref_views if v["info"].get("span_tilt_deg")), 0.0) or 0.0
    T_wt = np.linalg.inv(T_tw)
    xs = np.concatenate([np.linspace(-0.85 * R_mm, -0.3 * R_mm, 16), np.linspace(0.3 * R_mm, 0.85 * R_mm, 16)])
    covers = _span_covers(new_views, T_wt, xs, z_mid_mm + xs * math.tan(math.radians(tilt)), tol_mm)
    keep, n_big, n_small, n_span = [], 0, 0, 0
    for v, ai, c in zip(new_views, a, covers):
        ratio = float(ai / ref_area) if ref_area else None
        v["info"]["area_ratio_to_ref"] = ratio
        v["info"]["span_cover"] = c
        if ratio is not None and ratio < 0.5:
            n_small += 1
        if ratio is not None and ratio > high:
            n_big += 1
            continue
        if c is not None and c < min_cover:
            n_span += 1
            continue
        keep.append(v)
    ratios = [v["info"]["area_ratio_to_ref"] for v in new_views if v["info"]["area_ratio_to_ref"] is not None]
    rec = {"n_in": len(new_views), "n_kept": len(keep), "n_area_above_high": n_big, "n_span_cover_low": n_span,
           "n_area_below_0p5": n_small, "area_ratio_median": float(np.median(ratios)) if ratios else None,
           "span_tilt_deg": tilt, "kept_frame_index": [v["info"]["index"] for v in keep]}
    log(f"  贴弦帧分割出 {len(new_views)} 帧：物方面积是原来视角中位的 "
        + (f"{rec['area_ratio_median']:.2f}" if rec["area_ratio_median"] is not None else "无值")
        + f" 倍（中位），{n_small} 帧低于 0.5 倍（侧视本来就窄，不按这一条去掉）；面积超过 {high} 倍去掉 {n_big} 帧，"
        f"展向线落在掩码内不到 {min_cover} 去掉 {n_span} 帧；留下 {len(keep)} 帧")
    return keep, rec

# ---------------------------------------------------------------- 视角覆盖（与手机端实时提示同一套分格）
# 分格定义与 Core/Sources/CaptureGuide.swift 的 CoverageGrid 一致：改一处要同时改另一处。
# 与手机端 CoverageGrid.bands 相同，顺序也相同：低、中、高三圈在前，平视圈在最后。平视圈只在桨垫高时要求。
COVERAGE_BANDS = [("低圈", 12.0, 35.0, 24, 25), ("中圈", 35.0, 58.0, 24, 45), ("高圈", 58.0, 90.01, 12, 70),
                  ("平视圈", -12.0, 12.0, 24, 0)]
COVERAGE_LEVEL_BAND = 3
COVERAGE_MIN_FRAMES = 3


# 测厚度用的低仰角带（2026-09-28），与 Core/Sources/CaptureGuide.swift 的 ThicknessGrid 一致：改一处要同时改另一处。
# 两侧扇区（方位以展向为 0°，中心 90° 与 270°，各 ±25°）× 六段仰角（2026-10-05 由四段 5°–33° 加两段到 47°）；一格要 THICK_MIN_PASSES 段，
# 一段是"进入这一格、离开（超出边界 2° 仰角或 5° 方位）再进入"，一段里要有 THICK_MIN_FRAMES_PER_PASS 个计入的位置（相隔至少 5 mm），
# 而且这些位置的仰角最高与最低相差至少 THICK_MIN_EL_SPAN（2026-10-08 加，任务 H：横着经过或停着不动的一段不计数，记为 rejected_passes）。
# 依据见 notes/workflow_lab/2026-09-28_convex_section/reselect/REPORT.md 4.4 节与 DESIGN.md §13.32。
THICK_SIDE_CENTRES = (90.0, 270.0)
THICK_HALF_WIDTH = 25.0
THICK_BANDS = ((5.0, 12.0), (12.0, 19.0), (19.0, 26.0), (26.0, 33.0), (33.0, 40.0), (40.0, 47.0))
THICK_EL_MARGIN = 2.0
THICK_AZ_MARGIN = 5.0
THICK_MIN_PASSES = 5
THICK_MIN_FRAMES_PER_PASS = 3
THICK_MIN_EL_SPAN = 4.0


def _az_diff(a, b):
    d = math.fmod(a - b, 360.0)
    if d >= 180.0:
        d -= 360.0
    if d < -180.0:
        d += 360.0
    return d


def thickness_cell(az, el):
    """测厚度的格子下标（侧 × 段数 + 段，现在段数是 6）；不在任何一格里时为 None。"""
    side = next((i for i, c in enumerate(THICK_SIDE_CENTRES) if abs(_az_diff(az, c)) < THICK_HALF_WIDTH), None)
    band = next((i for i, (lo, hi) in enumerate(THICK_BANDS) if lo <= el < hi), None)
    return None if side is None or band is None else side * len(THICK_BANDS) + band


def _thick_inside(c, az, el, margin):
    lo, hi = THICK_BANDS[c % len(THICK_BANDS)]
    em, am = (THICK_EL_MARGIN, THICK_AZ_MARGIN) if margin else (0.0, 0.0)
    return lo - em <= el < hi + em and abs(_az_diff(az, THICK_SIDE_CENTRES[c // len(THICK_BANDS)])) < THICK_HALF_WIDTH + am


class ThicknessTracker:
    """与 Swift 端 ThicknessGrid.observe 同一做法：每一帧（追踪正常）调用 observe，counted 为这一帧能否计入。"""

    def __init__(self, min_spacing_mm=5.0, min_el_span=THICK_MIN_EL_SPAN):
        n = len(THICK_SIDE_CENTRES) * len(THICK_BANDS)
        self.frames = [0] * n
        self.passes = [0] * n
        self.rejected = [0] * n
        self.open = [False] * n
        self.current = [0] * n
        self.credited = [False] * n
        self.el_lo = [0.0] * n
        self.el_hi = [0.0] * n
        self.last = None
        self.min_spacing_mm = min_spacing_mm
        self.min_el_span = min_el_span

    def observe(self, az, el, cam_mm, counted):
        for c in range(len(self.open)):
            if self.open[c] and not _thick_inside(c, az, el, True):
                self.open[c] = False
                if not self.credited[c] and self.current[c] >= THICK_MIN_FRAMES_PER_PASS:
                    self.rejected[c] += 1
        if not counted:
            return None
        c = thickness_cell(az, el)
        if c is None:
            return None
        if self.last is not None and np.linalg.norm(cam_mm - self.last) < self.min_spacing_mm:
            return None
        self.last = cam_mm
        if not self.open[c]:
            self.open[c] = True
            self.current[c] = 0
            self.credited[c] = False
            self.el_lo[c] = self.el_hi[c] = el
        self.current[c] += 1
        self.frames[c] += 1
        self.el_lo[c] = min(self.el_lo[c], el)
        self.el_hi[c] = max(self.el_hi[c], el)
        if (not self.credited[c] and self.current[c] >= THICK_MIN_FRAMES_PER_PASS
                and self.el_hi[c] - self.el_lo[c] >= self.min_el_span):
            self.credited[c] = True
            self.passes[c] += 1
            return c
        return None

    def report(self):
        cells = []
        for c in range(len(self.frames)):
            s, b = divmod(c, len(THICK_BANDS))
            cells.append({"side": s, "azimuth_deg": [THICK_SIDE_CENTRES[s] - THICK_HALF_WIDTH, THICK_SIDE_CENTRES[s] + THICK_HALF_WIDTH],
                          "elevation_deg": list(THICK_BANDS[b]), "frames": self.frames[c], "passes": self.passes[c],
                          "rejected_passes": self.rejected[c], "done": self.passes[c] >= THICK_MIN_PASSES})
        return {"side_centres_deg": list(THICK_SIDE_CENTRES), "half_width_deg": THICK_HALF_WIDTH,
                "elevation_bands_deg": [list(b) for b in THICK_BANDS],
                "leave_margin_deg": {"elevation": THICK_EL_MARGIN, "azimuth": THICK_AZ_MARGIN},
                "min_passes": THICK_MIN_PASSES, "min_frames_per_pass": THICK_MIN_FRAMES_PER_PASS, "min_el_span_deg": self.min_el_span,
                "cells_done": sum(1 for x in cells if x["done"]), "cells": cells}


def prop_box_corners(R_mm):
    """包住整支桨的盒子在桌面坐标系里的 8 个角（mm），x 沿展向。与 GuideLogic.boxSize 一致。"""
    hl, hw, hh = 1.04 * R_mm, 0.14 * R_mm + 6.0, 35.0
    return np.array([[a * hl, b * hw, z] for z in (0.0, hh) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def coverage_report(session, ok, blur_px, T_tw, R_mm, max_blur_px=5.0, min_spacing_mm=5.0, raised=False):
    """按手机端的规则统计哪些视角已经有可用的帧。T_tw 的原点在桨心、x 轴沿展向。

    一帧计入的条件：追踪正常、估计运动模糊不超过 max_blur_px、整支桨在画面里、距离不太远、仰角不低于 12°（桨垫高时 −12°）。
    max_blur_px 为 None 时不按模糊筛选。返回 dict：各圈已覆盖的度数、还缺的方位范围、各格帧数、这一圈这次是否要求；
    thickness 一节是测厚度的格子（ThicknessTracker，与手机端 coverage.json 的 thickness 一节同一口径）：
    计入条件同上但不看仰角下限，离开一格按每一帧（追踪正常）的相机位置判断。
    """
    el_min = COVERAGE_BANDS[COVERAGE_LEVEL_BAND][1] if raised else COVERAGE_BANDS[0][1]
    T_wt = np.linalg.inv(T_tw)
    corners_w = prop_box_corners(R_mm) @ T_wt[:3, :3].T + T_wt[:3, 3]
    counts = [np.zeros(b[3], int) for b in COVERAGE_BANDS]
    ang = view_angles(session, ok, T_tw)
    last = None
    n_used = 0
    thick = ThicknessTracker(min_spacing_mm)
    for (az, el, dist), k in zip(ang, ok):
        fr = session.frames[k]
        cw = fr.pose_arkit[:3, 3] * 1000.0
        w, h = fr.rgb_size
        countable = (max_blur_px is None or blur_px[k] <= max_blur_px) and dist <= 5.0 * R_mm * fr.intrinsics[0] / w
        if countable:
            uv, z = _project(corners_w, cam_from_world(fr), fr.intrinsics)
            m = 0.01 * w
            countable = not ((z <= 10).any() or (uv[:, 0] < m).any() or (uv[:, 0] > w - 1 - m).any() or (uv[:, 1] < m).any()
                             or (uv[:, 1] > h - 1 - m).any())
        thick.observe(az, el, cw, countable)
        if not countable:
            continue
        if last is not None and np.linalg.norm(cw - last) < min_spacing_mm:
            continue
        last = cw
        if el < el_min:
            continue
        for b, (_, lo, hi, nsec, _) in enumerate(COVERAGE_BANDS):
            if lo <= el < hi:
                counts[b][min(nsec - 1, int((az % 360.0) / (360.0 / nsec)))] += 1
                n_used += 1
    bands = []
    for b, (name, lo, hi, nsec, _) in enumerate(COVERAGE_BANDS):
        step = 360 // nsec
        miss = counts[b] < COVERAGE_MIN_FRAMES
        ranges = []
        if miss.all():
            ranges = [[0, 360]]
        elif miss.any():
            start = next(s for s in range(nsec) if miss[s] and not miss[s - 1])
            i = 0
            while i < nsec:
                s = (start + i) % nsec
                if miss[s]:
                    ln = 0
                    while ln < nsec and miss[(s + ln) % nsec]:
                        ln += 1
                    ranges.append([s * step, ((s + ln) % nsec) * step or 360])
                    i += ln
                else:
                    i += 1
        bands.append({"name": name, "elevation_deg": [lo, min(hi, 90.0)], "sector_deg": step,
                      "covered_deg": int((~miss).sum()) * step, "missing_ranges_deg": ranges, "counts": counts[b].tolist(),
                      "required": raised or b != COVERAGE_LEVEL_BAND})
    return {"max_blur_px": max_blur_px, "n_frames_counted": n_used, "raised": raised, "bands": bands, "thickness": thick.report()}


def coverage_lines(rep):
    """覆盖统计写成几句话。方位角以展向为 0°，从上往下看逆时针为正。"""
    out = []
    for b in sorted(rep["bands"], key=lambda x: -x["elevation_deg"][0]):
        if not b.get("required", True):
            out.append(f"{b['name']}（仰角 {b['elevation_deg'][0]:.0f}° 到 {b['elevation_deg'][1]:.0f}°）这次不要求：桨贴着桌面，看不到桨的下面")
        elif not b["missing_ranges_deg"]:
            out.append(f"{b['name']}（仰角 {b['elevation_deg'][0]:.0f}° 到 {b['elevation_deg'][1]:.0f}°）方位 360° 都有可用的帧")
        else:
            rs = "、".join(f"{a}°–{c}°" for a, c in b["missing_ranges_deg"])
            out.append(f"{b['name']}（仰角 {b['elevation_deg'][0]:.0f}° 到 {b['elevation_deg'][1]:.0f}°）已覆盖 {b['covered_deg']}°，还缺方位 {rs}")
    th = rep.get("thickness")
    if th:
        for s in range(len(th["side_centres_deg"])):
            cs = [c for c in th["cells"] if c["side"] == s]
            parts = "，".join(f"{c['elevation_deg'][0]:.0f}°–{c['elevation_deg'][1]:.0f}° {c['passes']} 段 {c['frames']} 帧" for c in cs)
            miss = [c for c in cs if not c["done"]]
            out.append(f"测厚度的格子，方位 {cs[0]['azimuth_deg'][0]:.0f}°–{cs[0]['azimuth_deg'][1]:.0f}°：{parts}"
                       + (f"；{len(miss)} 格不够 {th['min_passes']} 段" if miss else "；都够"))
    return out


# ---------------------------------------------------------------- 桌面平面与关注点
def fit_table_plane(session, idx, n_frames=24, conf_min=2, log=print):
    """用深度拟合桌面平面。返回 (单位法向 n 指向相机一侧, 平面上一点 p0, 记录)。世界系 mm。"""
    pts = []
    cams = []
    for k in idx[::max(1, len(idx) // n_frames)][:n_frames]:
        fr = session.frames[k]
        depth = fr.read_depth().astype(np.float64) * 1000.0
        conf = fr.read_conf()
        if conf is not None:
            depth[conf < conf_min] = 0.0
        depth[~np.isfinite(depth)] = 0.0
        depth[depth > 600.0] = 0.0
        fx, fy, cx, cy = fr.depth_intrinsics()
        P = unproject(depth, fx, fy, cx, cy).reshape(-1, 3)
        P = P[depth.reshape(-1) > 0][::7]
        W = fr.pose_arkit.copy()
        W[:3, 3] *= 1000.0
        pts.append(P @ W[:3, :3].T + W[:3, 3])
        cams.append(W[:3, 3])
    pts = np.concatenate(pts)
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    o3d.utility.random.seed(0)                     # 随机抽样定种子：同一份数据两次运行要得到同一个平面，否则后面的选帧和结果都会跟着变
    model, inl = pcd.segment_plane(distance_threshold=3.0, ransac_n=3, num_iterations=2000)
    n = np.array(model[:3])
    d = float(model[3]) / np.linalg.norm(n)
    n /= np.linalg.norm(n)
    cam_mean = np.mean(cams, axis=0)
    if n @ cam_mean + d < 0:
        n, d = -n, -d
    p_in = pts[inl]
    # 内点再做一次最小二乘
    c = p_in.mean(axis=0)
    _, _, vt = np.linalg.svd(p_in - c, full_matrices=False)
    n2 = vt[2]
    if n2 @ n < 0:
        n2 = -n2
    res = (p_in - c) @ n2
    info = {"n_points": int(len(pts)), "inlier_ratio": float(len(inl) / len(pts)), "rms_mm": float(np.sqrt(np.mean(res ** 2))),
            "normal_world": n2.tolist(), "angle_to_gravity_deg": float(np.degrees(np.arccos(abs(n2[1]))))}
    log(f"  桌面平面：内点比例 {info['inlier_ratio']:.2f}，残差均方根 {info['rms_mm']:.2f} mm，"
        f"与 ARKit 重力方向夹角 {info['angle_to_gravity_deg']:.2f}°")
    return n2, c, info


def attention_point(session, idx, n, p0):
    """各帧光轴最接近的那个点，再投到桌面上：操作者一直对着桨拍，所以它大致是桨的中心。"""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for k in idx:
        W = session.frames[k].pose_arkit
        o = W[:3, 3] * 1000.0
        d = W[:3, 2]
        M = np.eye(3) - np.outer(d, d)
        A += M
        b += M @ o
    x = np.linalg.solve(A, b)
    return x - ((x - p0) @ n) * n


def table_frame(n, origin, x_hint=None):
    """T_table_from_world：原点在桌面上，z = 桌面法向。"""
    z = n / np.linalg.norm(n)
    x = np.array([1.0, 0.0, 0.0]) if x_hint is None else np.asarray(x_hint, float)
    x = x - (x @ z) * z
    if np.linalg.norm(x) < 1e-6:
        x = np.array([0.0, 0.0, 1.0]) - z[2] * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    Rm = np.stack([x, y, z], axis=0)
    T = np.eye(4)
    T[:3, :3] = Rm
    T[:3, 3] = -Rm @ origin
    return T


# ---------------------------------------------------------------- 按颜色分出物体
def _project(P_world, T_cw, K):
    Pc = P_world @ T_cw[:3, :3].T + T_cw[:3, 3]
    z = Pc[:, 2]
    fx, fy, cx, cy = K
    return np.stack([fx * Pc[:, 0] / z + cx, fy * Pc[:, 1] / z + cy], axis=1), z


def _fill_holes(mask):
    cnt, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(mask)
    cv2.drawContours(out, cnt, -1, 1, thickness=cv2.FILLED)
    return out


# 饱和度判据里"与周围背景比较"用的小块边长（毫米，约一个半弦长）和比例。与手机端 PropDetector 的 localBlock、localRatio 是同一条规则。
LOCAL_BLOCK_MM = 40.0
LOCAL_RATIO = 0.6


def _local_background(sat, roi_s, block, fallback):
    """周围背景的饱和度：把图分成 block×block 的小块，每块取范围内像素的中位数，再取 3×3 邻域里的最大值，插值回原尺寸。

    桨比小块窄，所以桨所在的小块或它的邻块里总有一块以桌面为主，最大值就是桌面的饱和度；
    大片反光区里所有小块都偏低，最大值也偏低，反光区的像素就不会比它低很多。
    """
    h, w = sat.shape
    nby, nbx = -(-h // block), -(-w // block)
    pad = np.full((nby * block, nbx * block), np.nan, np.float32)
    pad[:h, :w] = np.where(roi_s, sat, np.nan)
    blocks = pad.reshape(nby, block, nbx, block).transpose(0, 2, 1, 3).reshape(nby, nbx, -1)
    cnt = np.isfinite(blocks).sum(axis=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(blocks, axis=2)
    med[cnt < 0.25 * block * block] = np.nan
    grid = cv2.dilate(np.where(np.isnan(med), -1.0, med).astype(np.float32), np.ones((3, 3), np.uint8))
    grid[grid < 0] = fallback
    full = cv2.resize(grid, (nbx * block, nby * block), interpolation=cv2.INTER_LINEAR)
    return full[:h, :w]


def _saturation_split(sub_bgr, roi_s, block_px=None):
    """范围内按饱和度分成桌面与物体。返回 (物体掩码 uint8, 记录) 或 (None, 记录)。

    阈值取两类各自中位数的中点：边缘像素是两种颜色的混合，取中点时边缘位置不偏向任何一侧。
    给了 block_px 时再加一个条件：像素的饱和度还要低于周围背景饱和度的 LOCAL_RATIO 倍（见 _local_background）。
    原因：桌面上的大片反光饱和度落在桌面与桨之间，只用全局阈值会把反光和桨连成一块。
    2026-09-21 23:00 和 23:17 两次采集都是这样，手机端已先改成这条规则。
    """
    hsv = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2HSV)
    sat = cv2.GaussianBlur(hsv[..., 1].astype(np.float32), (0, 0), 0.8)
    s_in = sat[roi_s]
    if s_in.size < 2000:
        return None, {"skipped": "roi_too_small"}
    s_table = float(np.median(s_in))                     # 范围里绝大部分是桌面
    low = s_in[s_in < 0.5 * s_table]
    if len(low) < 500 or s_table < 40:
        return None, {"skipped": "no_low_saturation_object", "s_table": s_table}
    s_obj = float(np.median(low))
    thr = 0.5 * (s_table + s_obj)
    keep = (sat < thr) & roi_s
    if block_px:
        keep &= sat < LOCAL_RATIO * _local_background(sat, roi_s, int(block_px), s_table)
    m = keep.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return m, {"s_table": s_table, "s_obj": s_obj, "threshold": thr, "local_block_px": int(block_px) if block_px else None}


def _chroma_split(sub_bgr, roi_s):
    """范围内按"颜色与桌面不同"分出物体。返回 (物体掩码 uint8, 记录) 或 (None, 记录)。

    为什么不只看饱和度：饱和度只量"离灰色多远"，不分方向。2026-09-21 晚上在室内灯光下采的第二份数据里，
    桌面因为反光饱和度降到 56 左右，灰色的桨在暖光加阴影下反而带蓝、饱和度 52 左右，两者的比值在 0.16 到 1.70 之间，
    一半的画面里桨的饱和度不低于桌面，按饱和度分只分出桨毂的孔或半片叶片。下午那份数据里比值是 0.12 到 0.45，所以当时没暴露。
    这里改用色度坐标 r = R/(R+G+B)、g = G/(R+G+B)：它带方向（红棕色的桌面与灰蓝色的桨方向不同），
    对亮度的整体缩放不敏感，所以桌面上的阴影不会被当成物体。
    桌面的色度分布由范围内的像素稳健估计（范围里绝大部分是桌面），像素到这个分布的距离超过阈值的算物体。
    """
    img = cv2.GaussianBlur(sub_bgr, (0, 0), 1.0).astype(np.float32) + 1.0
    tot = img.sum(axis=2)
    X = np.stack([img[..., 2] / tot, img[..., 1] / tot], axis=-1)
    Xin = X[roi_s]
    if len(Xin) < 2000:
        return None, {"skipped": "roi_too_small"}
    med = np.median(Xin, axis=0)
    D = Xin - med
    mad = 1.4826 * np.median(np.abs(D), axis=0) + 1e-4
    core = D[np.linalg.norm(D / mad, axis=1) < 2.5]          # 先按各轴的稳健尺度取出桌面主体，再求主轴方向
    if len(core) < 1000:
        return None, {"skipped": "table_model_failed"}
    _, _, vt = np.linalg.svd(core - core.mean(axis=0), full_matrices=False)
    proj_in = D @ vt.T
    scale = np.maximum(1.4826 * np.median(np.abs(proj_in - np.median(proj_in, axis=0)), axis=0), 0.0015)
    dist = np.linalg.norm(((X - med) @ vt.T) / scale, axis=-1)
    d_in = np.clip(dist[roi_s], 0, 20)
    hist = np.histogram(d_in, bins=80, range=(0, 20))[0].astype(np.float64)
    # Otsu：桌面一簇、物体一簇；物体只占范围的一小部分，阈值限制在 3.5 到 8 个稳健尺度之间
    w = np.cumsum(hist)
    mu = np.cumsum(hist * (np.arange(80) + 0.5) * 0.25)
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mu[-1] * w - mu * w[-1]) ** 2 / (w * (w[-1] - w))
    thr = float(np.clip((np.nanargmax(between[:-1]) + 1) * 0.25, 3.5, 8.0))
    m = ((dist > thr) & roi_s).astype(np.uint8)
    if m.sum() < 500:
        return None, {"skipped": "no_object_by_chroma", "threshold": thr}
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return m, {"method": "chroma", "table_rg": [float(med[0]), float(med[1])], "threshold": thr,
               "s_table": 0.0, "s_obj": 0.0}


# 用哪种判据分出物体："chroma"、"saturation"，或 "auto"（先色度，建不起来再退回饱和度）。
# 两份真机数据各有一种判据明显更好（下午自然光：饱和度；晚上室内灯光：色度），所以每个会话先用一小批帧试两种，
# 取各视角分出的面积更一致、成功帧更多的那种，见 choose_split_method。
SPLIT_METHOD = "auto"
# 板模式（--pose-source board）时由 reconstruct_tabletop.py 设成 board_mask.BoardMasker：SPLIT_METHOD 为 "board" 时
# 按"看到的和应该看到的屏幕画面不一样"分出物体，不靠颜色假设（见 board_mask.py）。ARKit 模式下一直是 None。
BOARD_MASKER = None


def _split(sub_bgr, roi_s, block_px=None, ctx=None):
    """block_px 只有饱和度判据用到（见 _saturation_split）。ctx 只有板判据用到（见 board_mask.BoardMasker）。"""
    if SPLIT_METHOD == "board":
        if BOARD_MASKER is None or ctx is None:
            return None, {"skipped": "board_masker_unavailable"}
        return BOARD_MASKER(ctx, roi_s)
    if SPLIT_METHOD == "saturation":
        m, info = _saturation_split(sub_bgr, roi_s, block_px)
        if m is not None:
            info["method"] = "saturation"
        return m, info
    m, info = _chroma_split(sub_bgr, roi_s)
    if SPLIT_METHOD == "chroma":
        return m, info
    if m is not None:
        return m, info
    m2, info2 = _saturation_split(sub_bgr, roi_s, block_px)
    if m2 is not None:
        info2["method"] = "saturation"
        info2["chroma_failed"] = info.get("skipped")
    return m2, info2


def _block_px(K, z, scale=1.0):
    """LOCAL_BLOCK_MM 在这一帧里相当于多少像素。z 是范围边上各点的深度（mm）。"""
    zf = z[z > 10]
    if len(zf) == 0:
        return None
    return int(np.clip(round(LOCAL_BLOCK_MM * K[0] * scale / float(np.median(zf))), 8, 400))


def _ray_to_plane(uv, fr, n, p0):
    """像素 (u, v) 的视线与桌面平面的交点（世界系 mm）。"""
    fx, fy, cx, cy = fr.intrinsics
    W = fr.pose_arkit.copy()
    W[:3, 3] *= 1000.0
    d = W[:3, :3] @ np.array([(uv[0] - cx) / fx, (uv[1] - cy) / fy, 1.0])
    o = W[:3, 3]
    t = ((p0 - o) @ n) / (d @ n)
    return o + t * d


def _rays_to_plane(uv, fr, n, p0):
    """_ray_to_plane 的批量版：uv (N, 2) 像素 → (N, 3) 世界系 mm。"""
    fx, fy, cx, cy = fr.intrinsics
    W = fr.pose_arkit.copy()
    W[:3, 3] *= 1000.0
    d = np.stack([(uv[:, 0] - cx) / fx, (uv[:, 1] - cy) / fy, np.ones(len(uv))], axis=1) @ W[:3, :3].T
    o = W[:3, 3]
    t = ((p0 - o) @ n) / (d @ n)
    return o + t[:, None] * d


def locate_prop(session, idx, n, p0, centre_guess, search_radius_mm=400.0, R_nominal_mm=None, search_height=True, fixed_height_mm=None,
                methods=("chroma", "saturation"), log=print):
    """各判据各找一遍，取找到帧数多的那一次（见 _locate_prop_once）。methods 默认是两种颜色判据；板模式先只用 ("board",)。"""
    global SPLIT_METHOD
    keep = SPLIT_METHOD
    best = None
    quiet = lambda *a, **k: None                  # noqa: E731
    for method in methods:
        SPLIT_METHOD = method
        loc = _locate_prop_once(session, idx, n, p0, centre_guess, search_radius_mm, R_nominal_mm, search_height, quiet, fixed_height_mm)
        if loc is not None and (best is None or loc["n_frames"] > best["n_frames"]):
            best = dict(loc, method=method)
    SPLIT_METHOD = keep
    if best is None:
        log(("  两种判据" if len(methods) == 2 else f"  判据 {'、'.join(methods)} ") + "都没有在足够多的帧里找到像桨的物体")
        return None
    log(f"  在 {best['n_frames']} 帧里找到像桨的物体（判据：{best['method']}）；桌面上的中心离光轴交点 "
        f"{np.linalg.norm(best['centre_world'] - centre_guess):.0f} mm，半径约 {best['R_est_mm']:.0f} mm")
    return best


def _locate_prop_once(session, idx, n, p0, centre_guess, search_radius_mm=400.0, R_nominal_mm=None, search_height=True, log=print,
                      fixed_height_mm=None):
    """在每帧里按"中性色、细长、实心、不碰画面边"找出像桨的那一块，把它的中心与两端投到桌面（或指定高度的平面）上，
    各帧取中位数，得到桨在桌面上的位置、方向与大致半径。返回 dict 或 None。

    为什么不用各帧光轴的交点当中心：操作者并不总把桨放在画面正中，旁边有别的中性色物体（笔记本电脑）时会选错。
    """
    picks = prop_picks(session, idx, n, p0, centre_guess, search_radius_mm)
    if len(picks) < 6:
        log(f"  只在 {len(picks)} 帧里找到像桨的物体")
        return None
    h_best = 0.0
    if fixed_height_mm is not None:
        h_best = float(fixed_height_mm)
    elif search_height:
        # 桨不一定贴着桌面（翻面采集时可能垫着罐子）。高度不对时，从不同方向看，投到平面上的位置互相对不上；
        # 所以在 0 到 300 mm 里找让各帧最一致的高度：先 5 mm 一档，再在最好的一档附近 1 mm 一档。
        # 留下的帧数不到最多那一档八成的高度不考虑。不到 20 mm 的一律按贴着桌面处理，与原来的做法完全相同。
        def best_of(hs):
            res = [(hh,) + picks_at_height(picks, n, p0, R_nominal_mm, hh) for hh in hs]
            n_max = max(len(r[1]) for r in res)
            ok_ = [r for r in res if len(r[1]) >= max(6, 0.8 * n_max)]
            return min(ok_, key=lambda r: r[3])[0] if ok_ else 0.0
        h_c = best_of(np.arange(0.0, 300.1, 5.0))
        h_f = best_of(np.arange(max(0.0, h_c - 5.0), h_c + 5.1, 1.0))
        h_best = float(h_f) if h_f >= 20.0 else 0.0
    loc = fit_from_picks(picks, n, p0, R_nominal_mm, h_best, log=log)
    if loc is not None:
        loc["picks"] = picks          # 定高之后用 extent_from_picks 重求半径与沿展向的中心（2026-10-10 任务 J）
        log(f"  在 {loc['n_frames']} 帧里找到像桨的物体；桌面上的中心离光轴交点 {np.linalg.norm(loc['centre_world'] - centre_guess):.0f} mm，半径约 {loc['R_est_mm']:.0f} mm")
    return loc


PICK_MIN_LEN_R_BOARD = 1.0      # 板判据下两端距离的下限（倍标称半径）；颜色判据仍是 1.5


def prop_picks(session, idx, n, p0, centre_guess, search_radius_mm=400.0):
    """每帧里像桨的那一块的两端（像素）。返回 [(帧, 端点 1, 端点 2), ...]。"""
    T_tw = table_frame(n, centre_guess)
    T_wt = np.linalg.inv(T_tw)
    th = np.linspace(0, 2 * np.pi, 90, endpoint=False)
    ring = np.stack([search_radius_mm * np.cos(th), search_radius_mm * np.sin(th), np.zeros_like(th)], axis=1)
    ring_w = ring @ T_wt[:3, :3].T + T_wt[:3, 3]
    picks = []
    for k in idx:
        fr = session.frames[k]
        w, h = fr.rgb_size
        img = read_bgr(fr)
        if img is None:
            continue
        sc = 0.25                                             # 找位置用四分之一分辨率就够
        small = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        hs, ws = small.shape[:2]
        uv, z = _project(ring_w, cam_from_world(fr), fr.intrinsics)
        roi = np.zeros((hs, ws), np.uint8)
        front = z > 10
        if front.sum() >= 3:
            cv2.fillPoly(roi, [np.round(uv[front] * sc).astype(np.int32)], 1)
        else:
            roi[:] = 1
        ctx = {"frame": fr, "image": img, "scale": sc, "offset": (0, 0)}
        if SPLIT_METHOD == "board":
            # 找位置只看屏幕外形以内：板外按颜色判桌面上的东西，杂乱的桌面（木纹、键盘、笔、线）会被整片判成物体，
            # 与叶尖连成一块或者比桨大而被选中（2026-09-23 晚整圈采集两份都因此找不到桨）。叶尖伸出外形的部分丢掉，
            # 中心和方向仍由外形以内的部分定；两端距离的筛选留有四分之一半径的余量。
            ctx["table_roi"] = np.zeros((hs, ws), np.uint8)
            ctx["pattern"] = "only"          # 找位置用粗的图案判据（见 board_mask.occlusion_mask）
        m, _ = _split(small, roi > 0, _block_px(fr.intrinsics, z, sc), ctx=ctx)
        if m is None:
            continue
        ncomp, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        best = None
        for c in range(1, ncomp):
            x, y, bw, bh, area = stats[c]
            if area < 400 or x <= 1 or y <= 1 or x + bw >= ws - 1 or y + bh >= hs - 1:
                continue
            cnt, _ = cv2.findContours((lab == c).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cnt = max(cnt, key=cv2.contourArea)
            (rx, ry), (rw, rh), ang = cv2.minAreaRect(cnt)
            long_, short_ = max(rw, rh), max(min(rw, rh), 1.0)
            solidity = area / max(cv2.contourArea(cv2.convexHull(cnt)), 1.0)
            if long_ / short_ < 3.0 or solidity < 0.45:
                continue
            if best is None or area > best[0]:
                box = cv2.boxPoints(((rx, ry), (rw, rh), ang))
                # 长轴两端的中点
                d01 = np.linalg.norm(box[0] - box[1])
                d12 = np.linalg.norm(box[1] - box[2])
                if d01 < d12:
                    e1, e2 = 0.5 * (box[0] + box[1]), 0.5 * (box[2] + box[3])
                else:
                    e1, e2 = 0.5 * (box[1] + box[2]), 0.5 * (box[3] + box[0])
                best = (area, np.array([rx, ry]) / sc, e1 / sc, e2 / sc)
        if best is None:
            continue
        _, c_px, e1_px, e2_px = best
        picks.append((fr, e1_px, e2_px))
    return picks


def picks_at_height(picks, n, p0, R_nominal_mm, hh):
    """把各帧里选中物体的两端投到离桌面 hh 毫米的平面上，按长度和中心筛一遍。返回 (留下的两端, 去掉的帧数, 一致程度)。"""
    ph = p0 + hh * n
    ends = np.array([(_ray_to_plane(e1, fr, n, ph), _ray_to_plane(e2, fr, n, ph)) for fr, e1, e2 in picks])
    length = np.linalg.norm(ends[:, 0] - ends[:, 1], axis=1)
    # 整支桨碰到画面边的帧里，被选中的会是别的细长小物体（长度几十毫米）。按两端距离筛掉：
    # 标称直径已知时留下与它相差不超过四分之一的；不知道时留下接近最长一批的。再去掉中心离群的。
    if R_nominal_mm:
        # 板判据只看屏幕外形以内，叶尖伸出屏幕的部分看不到，两端距离偏短（2026-09-23 晚反面：按手机端的高度 111.5 mm
        # 换算后全部短于 1.5R 被筛掉），所以板判据的下限放到 1R；上限不变。
        lo = (PICK_MIN_LEN_R_BOARD if SPLIT_METHOD == "board" else 1.5) * R_nominal_mm
        keep = (length >= lo) & (length <= 2.5 * R_nominal_mm)
    else:
        keep = length >= 0.8 * np.percentile(length, 90)
    ends_k = ends[keep]
    if len(ends_k) == 0:
        return ends_k, int((~keep).sum()), float("inf")
    mid = 0.5 * (ends_k[:, 0] + ends_k[:, 1])
    dist = np.linalg.norm(mid - np.median(mid, axis=0), axis=1)
    near = dist <= 40.0
    if not near.any():
        return ends_k[near], int((~keep).sum()), float("inf")
    # 一致程度：中心的离散，加上两端距离的离散。平面高度不对时，离得近的帧和离得远的帧量出的长度也不一样。
    ln = length[keep][near]
    spread = float(np.median(dist[near])) + float(np.median(np.abs(ln - np.median(ln))))
    return ends_k[near], int((~keep).sum()), spread


def fit_from_picks(picks, n, p0, R_nominal_mm, h_mm, log=print):
    """按给定高度由各帧的两端定桨心、展向与半径。"""
    ends, n_short, spread = picks_at_height(picks, n, p0, R_nominal_mm, h_mm)
    if n_short:
        log(f"  有 {n_short} 帧里选中的物体长度不像这支桨，已去掉")
    if len(ends) < 6:
        log(f"  只在 {len(ends)} 帧里找到像桨的物体")
        return None
    C = np.median(0.5 * (ends[:, 0] + ends[:, 1]), axis=0)      # 两端投到平面后的中点；画面里矩形的中心受透视影响
    E = ends.reshape(-1, 3) - C
    _, _, vt = np.linalg.svd(E - E.mean(axis=0), full_matrices=False)
    d = vt[0] - (vt[0] @ n) * n
    d /= np.linalg.norm(d)
    R_est = float(np.median(np.abs(E @ d)))
    return {"centre_world": C, "span_dir_world": d, "R_est_mm": R_est, "n_frames": len(ends),
            "height_above_table_mm": float(h_mm), "centre_spread_mm": spread}


EXTENT_LINE_TOL_MM = 40.0     # 两端都要在展向线两侧这么远以内（与 picks_at_height 里"中心离中位数 40 mm 以内"同一个数）
EXTENT_RANK = 2               # 每侧取第几远的端点（2：至少两帧看到桨叶伸到这么远）


def extent_from_picks(picks, n, p0, h_mm, centre_world, span_dir_world, line_tol_mm=EXTENT_LINE_TOL_MM, rank=EXTENT_RANK):
    """高度已知（按掩码定高之后）时，由找位置各帧选中块的两端求两叶各伸到多远，进而求桨心沿展向的位置和半径。
    返回 dict（centre_world、R_est_mm、两侧伸出的距离、用到的端点数），某一侧没有端点时返回 None。不用标称半径。

    为什么不用 fit_from_picks 的"两端到中心距离的中位数"（2026-10-10 任务 J 查明）：找位置只看 iPad 外形以内（见 prop_picks），
    桨垫高 74 到 107 mm 时，从仰角 30° 到 80° 看过去，叶尖沿视线落到板面上的位置在 iPad 外形以外，00:34 的 41 帧里两叶尖
    落在外形以外的分别有 39 帧和 38 帧（中位 101 mm 和 70 mm）。所以绝大多数帧里选中的那一块在外形边上断开，一端或两端
    不是叶尖而是外形边：按真高度投过去，00:34 各帧两端距离中位 168 mm（桨长 279 mm），取中位数得到的半径必然偏短
    （真高度下 86 mm），中心也被拉向 iPad 中心一侧。外形以内桨叶在掩码里是连续的（各 r/R 段覆盖率中位 1.00，暖光和黑格不是原因）。
    断开的一端只会比叶尖近，不会比叶尖远；所以每侧取最远的端点，它来自叶尖恰好落在外形以内（或刚出外形）的那几帧。
    取第 rank 远而不是最远：单独一帧选中的块连着别的东西（低角度时屏幕上桨叶的倒影、外形边上的杂点）时不至于把这一侧拉长。
    只用两端都在展向线两侧 line_tol_mm 以内的块：选错的块（沿屏幕白边的细条、斜着看时连着瓶子的宽块）离线 90 mm 以上。
    中心的横向位置与展向沿用传入的（按掩码定高那一步俯视帧求的），只沿展向挪到两侧伸出距离的中点。
    """
    if not picks:
        return None
    ph = p0 + h_mm * n
    d = span_dir_world - (span_dir_world @ n) * n
    d = d / np.linalg.norm(d)
    q_dir = np.cross(n, d)
    E = np.array([(_ray_to_plane(e1, fr, n, ph), _ray_to_plane(e2, fr, n, ph)) for fr, e1, e2 in picks]) - centre_world
    s, q = E @ d, E @ q_dir
    on_line = np.all(np.abs(q) <= line_tol_mm, axis=1)
    s_ok = s[on_line].ravel()
    a, b = np.sort(s_ok[s_ok > 0])[::-1], np.sort(-s_ok[s_ok < 0])[::-1]
    if len(a) == 0 or len(b) == 0:
        return None
    ext_a, ext_b = float(a[min(rank, len(a)) - 1]), float(b[min(rank, len(b)) - 1])
    shift = 0.5 * (ext_a - ext_b)
    return {"centre_world": centre_world + shift * d, "R_est_mm": 0.5 * (ext_a + ext_b), "extent_a_mm": ext_a, "extent_b_mm": ext_b,
            "shift_mm": float(shift), "n_ends": [int(len(a)), int(len(b))], "n_frames_on_line": int(on_line.sum()),
            "n_frames": len(picks), "height_mm": float(h_mm)}


def hub_height_from_depth(session, idx, n, p0, centre_world, radius_mm=12.0, min_el_deg=45.0, log=print):
    """用 LiDAR 深度量桨毂顶面比桌面高多少（mm）。返回 (中位数, 用到的帧数)；量不出来返回 (None, 0)。

    做法与手机端 SurfaceSampler 相同：从上方看的帧里，把桨心投到深度图上，取周围 radius_mm 范围内各点的世界高度的中位数。
    桨心的水平位置差一两厘米也没关系：毂和叶根有一二十毫米宽。
    为什么要它：只按各帧轮廓的一致性求高度，2026-09-22 用碘伏瓶架桨的那次得到 119 mm，手机用 LiDAR 量的是 90 mm，
    差了 29 mm，后面的外形全在错误的高度范围里，量得直径只有 1.8 in。深度直接量高度更稳。
    """
    vals = []
    for k in idx:
        fr = session.frames[k]
        if fr.pose_arkit is None or min(fr.depth_size) == 0:
            continue
        W = fr.pose_arkit.copy()
        W[:3, 3] *= 1000.0
        cam = W[:3, 3]
        d = centre_world - cam
        el = math.degrees(math.asin(np.clip(-(d @ n) / max(np.linalg.norm(d), 1e-6), -1, 1)))
        if el < min_el_deg:
            continue
        T_cw = cam_from_world(fr)
        fx, fy, cx, cy = fr.depth_intrinsics()
        uv, z = _project(centre_world[None, :], T_cw, (fx, fy, cx, cy))
        if z[0] <= 10:
            continue
        depth = fr.read_depth().astype(np.float64) * 1000.0
        conf = fr.read_conf()
        if conf is not None:
            depth[conf < 1] = 0.0
        h, w = depth.shape
        r = max(1.5, radius_mm * fx / z[0])
        u0, v0 = uv[0]
        us, vs = np.meshgrid(np.arange(int(u0 - r), int(u0 + r) + 1), np.arange(int(v0 - r), int(v0 + r) + 1))
        ok = ((us - u0) ** 2 + (vs - v0) ** 2 <= r * r) & (us >= 0) & (us < w) & (vs >= 0) & (vs < h)
        us, vs = us[ok], vs[ok]
        zz = depth[vs, us]
        good = (zz > 50) & (zz < 1500)
        if good.sum() < 5:
            continue
        P = np.stack([(us[good] - cx) / fx * zz[good], (vs[good] - cy) / fy * zz[good], zz[good]], axis=1)
        Pw = P @ W[:3, :3].T + W[:3, 3]
        vals.append(float(np.median((Pw - p0) @ n)))
    if len(vals) < 5:
        return None, len(vals)
    return float(np.median(vals)), len(vals)


def height_by_masks(session, idx, loc0, n, p0, R_nominal_mm, h0, span_margin=0.4, mask_fn=None, h_range=None, log=print):
    """桨比桌面高多少（mm），由 Vision 的掩码定。返回 (高度, 桨心, 展向, 记录)；掩码不够时高度为 None。

    做法：在候选高度上各取一个与桌面平行的平面。俯视的帧（仰角 55° 以上）里把掩码的像素投到这个平面上，
    得到桨心和展向，它们对高度不敏感；再把展向线投回所有帧的画面里，看落在掩码之内的比例，取比例最高的高度。
    高度不对时，斜着看的帧里展向线会落到桨的上方或下方。

    为什么要它：2026-09-22 用碘伏瓶架桨的真机数据里，各帧轮廓一致性求得 119 mm，LiDAR 在毂顶量得 100 到 106 mm，
    手机端 LiDAR 量得 95 mm，而按画面对上去的高度约 125 mm。LiDAR 对离桌面十几厘米的小物体量得偏低（深度图是稀疏点插值出来的，
    小物体的深度混进了后面的桌面）。掩码不受这个影响。
    mask_fn：给出时用它代替 Vision 求掩码（签名与 _vision_masks 相同），板模式传 _board_masks。
    h_range：(lo, hi) 时在这个范围里分窗搜（2026-10-11，Andy 定）：手机端没有定下桨高时找位置按各帧搜得的起点系统偏低
    （任务 K：71 / 24 / 0 mm，真值 110 / 105 / 72），原来只在起点 ±60 mm 里搜，起点太低会定错。做法是把范围切成若干个窗
    （窗心每 60 mm 一个，各窗与原来一样搜窗心 ±60 mm），每个窗按原来的办法单独做掩码再搜，取比例最高的窗的最高处，再在它附近细搜。
    不能只做一次掩码再全程搜：掩码挑块时用的毂点取搜索起点，裁剪带也按整个范围划，起点离真值远时斜看的帧里毂点落不到桨上、
    挑到别的块，真高度处的比例反而低（00:22 检验：只做一次掩码时真高度 101 mm 处比例 0.36，误取 218 mm 处的 0.52；
    分窗后各窗的掩码都按本窗的毂点挑，真高度所在窗比例 0.9 左右）。None 时与原来相同：起点 ±60 mm，一个窗。
    """
    R = R_nominal_mm or loc0["R_est_mm"]
    T_tw = table_frame(n, loc0["centre_world"], x_hint=loc0["span_dir_world"])
    T_wt = np.linalg.inv(T_tw)
    poly = capsule_polygon(R + 45.0, 0.18 * R + 55.0)
    if h_range is None:
        centres = [float(h0)]
    else:
        centres = [float(c) for c in np.arange(h_range[0] + 30.0, h_range[1] + 0.1, 60.0)]
    masks, cache = {}, {}          # 当前窗的掩码；每换一个窗重做

    def build_masks(hc):
        """窗心 hc 的掩码（裁剪带 hc ±70 mm，挑块的毂点在 hc）；不够时返回原因。"""
        z_lo, z_hi = hc - 70.0, hc + 70.0
        rings = [np.concatenate([poly, np.full((len(poly), 1), z)], axis=1) for z in (z_lo - loc0["height_above_table_mm"],
                                                                                     z_hi - loc0["height_above_table_mm"])]
        ring_w = np.concatenate(rings) @ T_wt[:3, :3].T + T_wt[:3, 3]
        hub_w = np.array([[0.0, 0.0, hc - loc0["height_above_table_mm"]]]) @ T_wt[:3, :3].T + T_wt[:3, 3]
        mk, _ = (mask_fn or _vision_masks)(session, idx, ring_w, hub_w, margin=40, log=lambda *a, **k: None)
        if mk is None or len(mk) < 8:
            return None, None, "no_vision_masks" if mask_fn is None else "too_few_masks"
        # 俯视的帧
        tp = []
        for k in mk:
            az, el, _ = view_angles(session, [k], T_tw)[0]
            if el >= 55.0:
                tp.append(k)
        if len(tp) < 3:
            return None, None, "too_few_top_views"
        return mk, tp, None

    def unpack(k):
        if k not in cache:
            fr = session.frames[k]
            w, h = fr.rgb_size
            cache[k] = _unpack_vision(masks[k], w, h)
        return cache[k]

    def fit(hh):
        """候选高度 hh 上的桨心与展向（世界系）。"""
        ph = p0 + hh * n
        cents, dirs = [], []
        for k in tops:
            fr = session.frames[k]
            m = unpack(k)
            vs, us = np.where(m[::8, ::8] > 0)
            if len(us) < 50:
                continue
            if mask_fn is None:
                P = np.array([_ray_to_plane((u * 8.0, v * 8.0), fr, n, ph) for u, v in zip(us, vs)])
            else:
                # 板判据的掩码带着瓶子，点多，逐点算太慢（2026-09-23 的数据要十几分钟）；公式相同，一次算完。
                # Vision 的路径保持逐点，结果与改动前逐位相同。
                P = _rays_to_plane(np.stack([us * 8.0, vs * 8.0], axis=1), fr, n, ph)
            # 只用离中位点 1.1 R 以内的点：掩码里连着的别的东西不算
            c = np.median(P, axis=0)
            P = P[np.linalg.norm(P - c, axis=1) <= 1.1 * R]
            if len(P) < 50:
                continue
            c = P.mean(axis=0)
            _, _, vt = np.linalg.svd(P - c, full_matrices=False)
            d = vt[0] - (vt[0] @ n) * n
            d /= max(np.linalg.norm(d), 1e-9)
            if dirs and d @ dirs[0] < 0:
                d = -d
            cents.append(c)
            dirs.append(d)
        if len(cents) < 3:
            return None
        c = np.median(np.array(cents), axis=0)
        d = np.mean(np.array(dirs), axis=0)
        d = d - (d @ n) * n
        return c, d / np.linalg.norm(d)

    xs = np.concatenate([np.linspace(-0.9 * R, -span_margin * R, 20), np.linspace(span_margin * R, 0.9 * R, 20)])
    # 板模式：板判据只在 iPad 外形以内判断（_board_masks 里外形以外一律是 0），展向线落在外形以外的点不计。
    # 原来这些点算作"不在掩码里"：俯视帧里叶尖伸出外形，候选高度越高线投得越长，落到外形外的点越多，
    # 俯视帧的比例随高度单调下降，把总分拉向低处。2026-09-23 正面数据上 87.5 与 96.5 mm 两处因此只差 0.012，
    # 增量输出时在两处之间来回跳；只数外形以内的点后是一个峰（98.5 mm，见 notes/workflow_lab/2026-09-25_height_freeze）。
    outline_w = None
    if mask_fn is not None and getattr(BOARD_MASKER, "scene", None) is not None:
        ox, oy = BOARD_MASKER.scene.outer_half
        outline_w = np.array([[-ox, -oy, 0.0], [ox, -oy, 0.0], [ox, oy, 0.0], [-ox, oy, 0.0]])

    def cover(hh, c, d):
        line_w = c[None, :] + xs[:, None] * d[None, :]
        covs = []
        for k in masks:
            fr = session.frames[k]
            w, h = fr.rgb_size
            uv, z = _project(line_w, cam_from_world(fr), fr.intrinsics)
            if (z <= 10).any():
                continue
            ui = np.round(uv[:, 0]).astype(int)
            vi = np.round(uv[:, 1]).astype(int)
            inb = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
            if outline_w is not None:
                ouv, oz = _project(outline_w, cam_from_world(fr), fr.intrinsics)
                if (oz > 10).all():
                    inb &= _inside_convex(uv, ouv)
            if inb.sum() < 10:
                continue
            m = unpack(k)
            covs.append(float(m[vi[inb], ui[inb]].mean()))
        return float(np.mean(covs)) if len(covs) >= 8 else -1.0

    def search(hs):
        out = {}
        for hh in hs:
            f = fit(float(hh))
            if f is not None:
                out[float(hh)] = (cover(float(hh), *f), f)
        return out

    # 逐窗粗搜：每个窗各自做掩码；取比例最高的窗
    windows, skipped = [], {}
    for hc in centres:
        mk, tp, why = build_masks(hc)
        if mk is None:
            skipped[f"{hc:.0f}"] = why
            continue
        masks, tops, cache = mk, tp, {}
        coarse = search(np.arange(max(0.0, hc - 60.0), hc + 60.1, 4.0))
        if not coarse:
            skipped[f"{hc:.0f}"] = "no_fit"
            continue
        best = max(coarse, key=lambda x: coarse[x][0])
        windows.append((coarse[best][0], hc, best, coarse, mk, tp))
        if len(centres) > 1:
            log(f"  按掩码定高分窗粗搜：窗心 {hc:.0f} mm，最高比例 {coarse[best][0]:.2f} 在 {best:.0f} mm（掩码 {len(mk)} 帧，俯视 {len(tp)} 帧）")
    if not windows:
        why = set(skipped.values())
        return None, None, None, {"skipped": skipped[f"{centres[0]:.0f}"] if len(why) == 1 else "no_window", "windows_skipped": skipped}
    best_cov, hc, best, coarse, masks, tops = max(windows, key=lambda w: w[0])
    cache = {}
    if best_cov < 0.3:
        return None, None, None, {"skipped": "line_never_inside_masks", "best_cover": best_cov, "windows_skipped": skipped}
    fine = search(np.arange(best - 3.0, best + 3.1, 1.0))
    best_f = max(fine, key=lambda x: fine[x][0])
    c, d = fine[best_f][1]
    log("  按掩码定高的各候选高度与展向线落在掩码内的比例（粗搜" + (f"，取窗心 {hc:.0f} mm 的窗" if len(centres) > 1 else "") + "）："
        + "，".join(f"{k:.0f} mm {v[0]:.2f}" for k, v in sorted(coarse.items())))
    info = {"coarse": {f"{k:.0f}": round(v[0], 3) for k, v in coarse.items()}, "best_cover": fine[best_f][0],
            "n_masks": len(masks), "n_top_views": len(tops), "screen_outline_only": outline_w is not None,
            "search_range_mm": [float(min(coarse)), float(max(coarse))]}
    if len(centres) > 1:
        info["windows"] = {f"{w[1]:.0f}": {"best_mm": float(w[2]), "best_cover": round(w[0], 3)} for w in windows}
        info["windows_skipped"] = skipped
        info["full_range_mm"] = [float(h_range[0]), float(h_range[1])]
    return best_f, c, d, info


def _inside_convex(uv, poly):
    """各点是否在凸多边形（画面里投影后的 iPad 外形）以内，边上算以内。"""
    e = np.roll(poly, -1, axis=0) - poly
    r = uv[:, None, :] - poly[None, :, :]
    cr = e[None, :, 0] * r[:, :, 1] - e[None, :, 1] * r[:, :, 0]
    return (cr >= 0).all(axis=1) | (cr <= 0).all(axis=1)


def capsule_polygon(half_length, half_width, n_arc=24):
    """桌面坐标系里沿 x 轴的长圆形范围（x 为展向）。"""
    a = np.linspace(-np.pi / 2, np.pi / 2, n_arc)
    right = np.stack([half_length - half_width + half_width * np.cos(a), half_width * np.sin(a)], axis=1)
    left = -right
    return np.concatenate([right, left])


def _vision_masks(session, idx, ring_w, hub_w, margin=60, chunk=24, log=print):
    """用 Vision 给各帧分出桨（见 visionmask.py）。返回 ({帧下标: (x0, y0, 裁剪范围内的 0/1 掩码按位压缩, 形状)}, {帧下标: 原因})；
    工具不可用时返回 (None, {})。

    每帧只把范围的外接矩形（四周各加 margin 像素）交给 Vision：整张画面里键盘、手这些物体更显眼，裁剪后桨是主要物体。
    分批处理并按位压缩，是为了不把一百多张 4K 裁剪图同时放在内存里。
    """
    out, failed = {}, {}
    for c0 in range(0, len(idx), chunk):
        crops, place = {}, {}
        for k in idx[c0:c0 + chunk]:
            fr = session.frames[k]
            w, h = fr.rgb_size
            img = read_bgr(fr)
            if img is None or img.shape[:2] != (h, w):
                continue
            T_cw = cam_from_world(fr)
            uv, z = _project(ring_w, T_cw, fr.intrinsics)
            if (z <= 10).any():
                continue
            huv, _ = _project(hub_w, T_cw, fr.intrinsics)
            x0, y0 = max(0, int(uv[:, 0].min()) - margin), max(0, int(uv[:, 1].min()) - margin)
            x1, y1 = min(w, int(uv[:, 0].max()) + margin), min(h, int(uv[:, 1].max()) + margin)
            if x1 - x0 < 64 or y1 - y0 < 64:
                continue
            crops[f"{k:06d}"] = (img[y0:y1, x0:x1], (huv[0, 0] - x0, huv[0, 1] - y0))
            place[f"{k:06d}"] = (k, x0, y0)
        if not crops:
            continue
        soft, bad = VM.segment(crops, log=log)
        if soft is None:
            return None, {}
        for name, a in soft.items():
            k, x0, y0 = place[name]
            out[k] = (x0, y0, np.packbits(a > 127), a.shape)       # 软掩码的一半处就是边界
        failed.update({place[n][0]: r for n, r in bad.items()})
        log(f"  Vision 分割 {min(c0 + chunk, len(idx))}/{len(idx)}")
    return out, failed


def _board_masks(session, idx, ring_w, hub_w, margin=40, log=print):
    """板判据（BOARD_MASKER）的逐帧掩码，格式与 _vision_masks 相同，给 height_by_masks 用。

    裁剪范围与 _vision_masks 相同：范围的外接矩形四周加 margin 像素。只留包含毂所在位置、或离它最近的那一块
    （桨和垫桨的瓶子连成一块；范围里别的东西，例如笔，不要）。
    """
    out, failed = {}, {}
    for k in idx:
        fr = session.frames[k]
        w, h = fr.rgb_size
        T_cw = cam_from_world(fr)
        uv, z = _project(ring_w, T_cw, fr.intrinsics)
        if (z <= 10).any():
            continue
        x0, y0 = max(0, int(uv[:, 0].min()) - margin), max(0, int(uv[:, 1].min()) - margin)
        x1, y1 = min(w, int(uv[:, 0].max()) + margin), min(h, int(uv[:, 1].max()) + margin)
        if x1 - x0 < 64 or y1 - y0 < 64:
            continue
        img = read_bgr(fr)
        if img is None or img.shape[:2] != (h, w):
            continue
        # 只看屏幕外形以内（与 prop_picks 相同的原因：板外的桌面杂物会连到叶尖上）；外形以外记为不知道
        m, info = BOARD_MASKER({"frame": fr, "image": img, "scale": 1.0, "offset": (x0, y0), "table_roi": np.zeros((y1 - y0, x1 - x0), np.uint8),
                                "pattern": "only"}, np.ones((y1 - y0, x1 - x0), bool))
        if m is None:
            failed[k] = info.get("skipped", "board_mask_failed")
            continue
        huv, _ = _project(hub_w, T_cw, fr.intrinsics)
        unk = info.get("_unknown")
        m_conn = m if unk is None else ((m > 0) | (unk > 0)).astype(np.uint8)
        ncomp, lab, stats, cent = cv2.connectedComponentsWithStats(m_conn, connectivity=8)
        if ncomp <= 1:
            failed[k] = "empty"
            continue
        hx, hy = huv[0, 0] - x0, huv[0, 1] - y0
        hi, wi = int(round(hy)), int(round(hx))
        if 0 <= hi < m.shape[0] and 0 <= wi < m.shape[1] and lab[hi, wi] > 0:
            best = lab[hi, wi]
        else:
            big = [c for c in range(1, ncomp) if stats[c, cv2.CC_STAT_AREA] >= 0.2 * stats[1:, cv2.CC_STAT_AREA].max()]
            best = min(big, key=lambda c: np.hypot(cent[c, 0] - hx, cent[c, 1] - hy))
        keep = ((lab == best) & (m > 0)).astype(np.uint8)
        out[k] = (x0, y0, np.packbits(keep > 0), keep.shape)
    log(f"  板判据掩码 {len(out)}/{len(idx)} 帧")
    return out, failed


def _unpack_vision(entry, w, h):
    x0, y0, bits, shape = entry
    full = np.zeros((h, w), np.uint8)
    full[y0:y0 + shape[0], x0:x0 + shape[1]] = np.unpackbits(bits, count=shape[0] * shape[1]).reshape(shape)
    return full


def support_silhouette(T_cw, K, size, T_wt, support):
    """垫在桨下面的支撑物（当作竖直圆柱，轴过桨心）在这一帧里占的区域，uint8 0/1；算不出时返回 None。

    support：{"radius_mm", "z_top_mm", "z_bottom_mm"}，高度在"桨的坐标平面"里量（见 reconstruct_tabletop.py）。
    凸的物体投到画面上还是凸的，所以取上下两个圆投影后的凸包。四周放大几个像素，抵掉半径和位姿的误差。
    """
    w, h = size
    th = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    r = support["radius_mm"]
    ring = [np.stack([r * np.cos(th), r * np.sin(th), np.full_like(th, z)], axis=1)
            for z in (support["z_top_mm"], support["z_bottom_mm"])]
    P = np.concatenate(ring) @ T_wt[:3, :3].T + T_wt[:3, 3]
    uv, z = _project(P, T_cw, K)
    if (z <= 10).any():
        return None
    hull = cv2.convexHull(np.round(uv).astype(np.int32))
    m = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(m, hull, 1)
    k = int(np.clip(round(2.0 * K[0] / float(np.median(z))), 3, 25))          # 约 2 mm
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))


SUPPORT_PROBE_BELOW_MM = (25.0, 40.0, 55.0)
# 细柱支撑物（2026-10-03，Andy 定翻面时用镀铬笔帽架桨，直径 10 到 12 mm）：原来只认 20 到 200 mm 的宽度，细柱一个也不认，
# 半径按 35 mm 的缺省遮掉，r/R 0.25 以内全部量不了。镜面在板判据里大半像屏幕（黑、白、灰都在“黑白两色的连线上”），
# 高光也是白的，掩码会断成几段，从轴向两边走到第一个空的像素就停，宽度量小或量不到。
# 改法：另量一组“跨过不超过 SUPPORT_GAP_MM 的缺口”的宽度（轴上那一点不在掩码里时，在轴两边 SUPPORT_SNAP_MM 以内找最近的一段），
# 下限放到 SUPPORT_THIN_MIN_MM。这组宽度的中位数小于 SUPPORT_THIN_BELOW_MM 时按细柱处理，用这组宽度；否则照原来的做法，
# 粗的支撑物（碘伏瓶）原来量得出时结果与原来逐位相同；原来量不出（掩码断开）而这组宽度够数时用这组宽度，不再按 35 mm。
SUPPORT_THIN_MIN_MM = 6.0
SUPPORT_THIN_BELOW_MM = 20.0
SUPPORT_GAP_MM = 5.0
SUPPORT_SNAP_MM = 5.0
# 量得的直径超过支撑物要求（README §3.3：桨下面 45 mm 以内的一段不超过 60 mm）时不可信（2026-10-04 加）：
# 10-04 18:09 的笔帽会话里量得半径 93.8 mm，按它遮掉支撑物后所有视角都对不上，流水线在第 5 步停下。原因有两个：
# 侧视的帧里 iPad 外形以外用的是 Vision 掩码，人站在桨后面时身体、手臂也算前景，量的那一行连着它们；
# 掩码求的桨心是掩码点的平均，叶尖伸出 iPad 外形的那一边被切掉，桨心沿展向偏了约 27 mm，量的那一行不过笔帽。
# 这时改为：每帧在量的那一行上取跨过 SUPPORT_GAP_MM 以内缺口连成的各段，取宽度在 SUPPORT_THIN_MIN_MM 到 SUPPORT_MAX_DIAMETER_MM
# 之间、离轴最近（SUPPORT_SEARCH_MM 以内）的一段；各帧这一段离轴的距离取中位数，只留离中位数 SUPPORT_OFFSET_TOL_MM 以内的帧，宽度取八成分位。
SUPPORT_MAX_DIAMETER_MM = 60.0
SUPPORT_SEARCH_MM = 45.0
SUPPORT_OFFSET_TOL_MM = 8.0


def support_side_frames(session, idx, T_tw, max_el_deg=50.0):
    """量支撑物半径用得上的帧：相机方位与展向接近垂直（|sin 方位| >= 0.8）、仰角不到 max_el_deg。"""
    out = []
    for k in idx:
        T_cw = cam_from_world(session.frames[k])
        cw = -T_cw[:3, :3].T @ T_cw[:3, 3]
        ct = T_tw[:3, :3] @ cw + T_tw[:3, 3]
        az = math.atan2(ct[1], ct[0])
        el = math.atan2(ct[2], math.hypot(ct[0], ct[1]))
        if abs(math.sin(az)) >= 0.8 and el <= math.radians(max_el_deg):
            out.append(k)
    return out


def measure_support_radius(session, vision, T_tw, support, log=print):
    """由 Vision 的掩码量支撑物的半径（mm）；量不出来返回 None。

    只用从侧面、低处看的帧（相机方位与展向接近垂直，仰角不到 50°）：这时两片桨叶在画面里伸向左右，
    支撑物顶面以下 25 mm 处那一行只有支撑物。从这一点沿垂直于轴的方向向两侧走到掩码的边，得到宽度。
    Vision 没有把支撑物分进来的帧，这一点不在掩码里，不参与。

    "顶面"是 support["z_top_mm"]，即桨的中间高度。原来在顶面以下 12、25、40 mm 量：桨高求对时，内段叶片的下沿
    在中间高度以下约 10 mm，12 mm 那一档在侧视帧里会量到叶片（2026-09-23 正面指定桨高 100 mm 那次量成 52.9 mm）。
    现在在 25、40、55 mm 量；低于支撑物底面以上 5 mm 的一档不量。掩码要够高才量得到，见 colour_views 里量半径的那段。
    """
    T_wt = np.linalg.inv(T_tw)
    widths, bridged = [], []
    # 瓶子有瓶盖、瓶颈、瓶身，粗细不同：在顶面以下几个高度各量一次，取最宽的一档
    for below in SUPPORT_PROBE_BELOW_MM:
        z_probe = support["z_top_mm"] - below
        if z_probe < support["z_bottom_mm"] + 5.0:
            continue
        w_, b_ = _support_widths_at(session, vision, T_tw, T_wt, z_probe, with_bridged=True)
        widths += w_
        bridged += b_
    thin = [x for x in bridged if SUPPORT_THIN_MIN_MM <= x <= 200.0]
    if thin or widths:
        q = lambda v: "、".join(f"{x:.0f}" for x in np.percentile(v, [10, 50, 90])) if v else "—"
        log(f"  支撑物宽度（mm，一成、中位、九成）：从轴向两边走到掩码边 {q(widths)}（{len(widths)} 个）；跨过缺口 {q(thin)}（{len(thin)} 个）")
    r = None
    if len(thin) >= 5 and float(np.median(thin)) < SUPPORT_THIN_BELOW_MM:
        support["thin"] = True
        support["thin_widths_median_mm"] = float(np.median(thin))
        support["thin_widths_n"] = len(thin)
        r = 0.5 * float(np.percentile(thin, 80))
    else:
        widths = [x for x in widths if 20.0 <= x <= 200.0]
        if len(widths) < 5:
            if len(thin) >= 5:
                support["bridged"] = True
                r = 0.5 * float(np.percentile(thin, 80))
        else:
            r = 0.5 * float(np.percentile(widths, 80))
    if r is None or 2.0 * r <= SUPPORT_MAX_DIAMETER_MM:
        return r
    # 超出要求：离轴最近、宽度合理的一段（2026-10-04）
    segs = []
    for below in SUPPORT_PROBE_BELOW_MM:
        z_probe = support["z_top_mm"] - below
        if z_probe < support["z_bottom_mm"] + 5.0:
            continue
        segs += _support_segments_at(session, vision, T_tw, T_wt, z_probe)
    if len(segs) < 5:
        log(f"  支撑物量得直径 {2 * r:.0f} mm，超过 {SUPPORT_MAX_DIAMETER_MM:.0f} mm 的要求；离轴最近的合理宽度只有 {len(segs)} 个，照旧")
        return r
    offs = np.array([o for _, o in segs])
    o_med = float(np.median(offs))
    keep = [w_ for w_, o in segs if abs(o - o_med) <= SUPPORT_OFFSET_TOL_MM]
    r_new = 0.5 * float(np.percentile(keep, 80))
    support["nearest_segment"] = {"rejected_radius_mm": r, "n_frames": len(segs), "n_kept": len(keep),
                                  "axis_offset_median_mm": o_med, "widths_median_mm": float(np.median(keep))}
    log(f"  支撑物量得直径 {2 * r:.0f} mm，超过 {SUPPORT_MAX_DIAMETER_MM:.0f} mm 的要求（掩码连着支撑物后面的东西）；"
        f"改按每帧离轴最近、宽 {SUPPORT_THIN_MIN_MM:g} 到 {SUPPORT_MAX_DIAMETER_MM:g} mm 的一段：{len(segs)} 帧，离轴中位 {o_med:+.1f} mm，"
        f"留下 {len(keep)} 帧，宽度中位 {np.median(keep):.1f} mm，半径取 {r_new:.1f} mm")
    if float(np.median(keep)) < SUPPORT_THIN_BELOW_MM:
        support["thin"] = True
        support["thin_widths_median_mm"] = float(np.median(keep))
        support["thin_widths_n"] = len(keep)
    return r_new


def _support_segments_at(session, vision, T_tw, T_wt, z_probe):
    """侧视的帧里，量的那一行上跨过 SUPPORT_GAP_MM 以内缺口连成的各段中，宽度在 SUPPORT_THIN_MIN_MM 到 SUPPORT_MAX_DIAMETER_MM 之间、
    中心离轴最近（SUPPORT_SEARCH_MM 以内）的一段：返回 [(宽度 mm, 中心离轴的带符号距离 mm)]，每帧至多一个。"""
    axis_t = np.array([[0.0, 0.0, z_probe], [0.0, 0.0, z_probe - 10.0]])
    axis_w = axis_t @ T_wt[:3, :3].T + T_wt[:3, 3]
    out = []
    for k, entry in vision.items():
        fr = session.frames[k]
        T_cw = cam_from_world(fr)
        cw = -T_cw[:3, :3].T @ T_cw[:3, 3]
        ct = T_tw[:3, :3] @ cw + T_tw[:3, 3]
        az = math.atan2(ct[1], ct[0])
        el = math.atan2(ct[2], math.hypot(ct[0], ct[1]))
        if abs(math.sin(az)) < 0.8 or el > math.radians(50):
            continue
        w, h = fr.rgb_size
        uv, z = _project(axis_w, T_cw, fr.intrinsics)
        if (z <= 10).any():
            continue
        u0, v0 = float(uv[0, 0]), float(uv[0, 1])
        if not (0 <= u0 < w and 0 <= v0 < h):
            continue
        mask = _unpack_vision(entry, w, h)
        d = uv[1] - uv[0]
        d /= max(np.linalg.norm(d), 1e-6)
        perp = np.array([-d[1], d[0]])
        mm_px = fr.intrinsics[0] / z[0]
        reach = int((SUPPORT_SEARCH_MM + SUPPORT_MAX_DIAMETER_MM) * mm_px)
        ts = np.arange(-reach, reach + 1)
        xs = np.round(u0 + ts * perp[0]).astype(int)
        ys = np.round(v0 + ts * perp[1]).astype(int)
        inside = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        on = np.zeros(len(ts), bool)
        on[inside] = mask[ys[inside], xs[inside]] > 0
        idx = np.flatnonzero(on)
        if len(idx) == 0:
            continue
        gap = max(1, int(round(SUPPORT_GAP_MM * mm_px)))
        breaks = np.flatnonzero(np.diff(idx) > gap + 1)
        starts = np.concatenate([[idx[0]], idx[breaks + 1]])
        ends = np.concatenate([idx[breaks], [idx[-1]]])
        best = None
        for a, b in zip(starts, ends):
            if a == 0 or b == len(ts) - 1:
                continue          # 碰到搜索范围的边：不知道多宽
            wid = (b - a + 1) / mm_px
            off = (0.5 * (ts[a] + ts[b])) / mm_px
            if not (SUPPORT_THIN_MIN_MM <= wid <= SUPPORT_MAX_DIAMETER_MM) or abs(off) > SUPPORT_SEARCH_MM:
                continue
            if best is None or abs(off) < abs(best[1]):
                best = (wid, off)
        if best is not None:
            out.append(best)
    return out


def _bridged_width_px(mask, u0, v0, perp, reach, gap_px, snap_px):
    """沿 perp 方向过 (u0, v0) 的一条线上，掩码里跨过不超过 gap_px 个空像素连成的一段的长度（像素）。
    轴上那一点不在掩码里时取离它 snap_px 以内最近的一段；没有时为 None。"""
    h, w = mask.shape
    ts = np.arange(-reach, reach + 1)
    xs = np.round(u0 + ts * perp[0]).astype(int)
    ys = np.round(v0 + ts * perp[1]).astype(int)
    inside = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    on = np.zeros(len(ts), bool)
    on[inside] = mask[ys[inside], xs[inside]] > 0
    idx = np.flatnonzero(on)
    if len(idx) == 0:
        return None
    # 连成几段：相邻两个在掩码里的点之间空着不超过 gap_px 个像素就算同一段
    breaks = np.flatnonzero(np.diff(idx) > gap_px + 1)
    starts = np.concatenate([[idx[0]], idx[breaks + 1]])
    ends = np.concatenate([idx[breaks], [idx[-1]]])
    c = reach                        # t = 0 的下标
    dist = np.where((starts <= c) & (ends >= c), 0, np.minimum(np.abs(starts - c), np.abs(ends - c)))
    j = int(np.argmin(dist))
    if dist[j] > snap_px:
        return None
    return int(ends[j] - starts[j] + 1)


def _support_widths_at(session, vision, T_tw, T_wt, z_probe, with_bridged=False):
    axis_t = np.array([[0.0, 0.0, z_probe], [0.0, 0.0, z_probe - 10.0]])
    axis_w = axis_t @ T_wt[:3, :3].T + T_wt[:3, 3]
    widths, bridged = [], []
    for k, entry in vision.items():
        fr = session.frames[k]
        T_cw = cam_from_world(fr)
        cw = -T_cw[:3, :3].T @ T_cw[:3, 3]
        ct = T_tw[:3, :3] @ cw + T_tw[:3, 3]
        az = math.atan2(ct[1], ct[0])
        el = math.atan2(ct[2], math.hypot(ct[0], ct[1]))
        if abs(math.sin(az)) < 0.8 or el > math.radians(50):
            continue
        w, h = fr.rgb_size
        uv, z = _project(axis_w, T_cw, fr.intrinsics)
        if (z <= 10).any():
            continue
        mask = _unpack_vision(entry, w, h)
        u0, v0 = int(round(uv[0, 0])), int(round(uv[0, 1]))
        if not (0 <= u0 < w and 0 <= v0 < h):
            continue
        d = uv[1] - uv[0]
        d /= max(np.linalg.norm(d), 1e-6)
        perp = np.array([-d[1], d[0]])
        reach = int(120.0 * fr.intrinsics[0] / z[0])
        if with_bridged:
            mm_px = fr.intrinsics[0] / z[0]
            bw = _bridged_width_px(mask, u0, v0, perp, reach, max(1, int(round(SUPPORT_GAP_MM * mm_px))),
                                   int(round(SUPPORT_SNAP_MM * mm_px)))
            if bw is not None:
                bridged.append(bw * z[0] / fr.intrinsics[0])
        if mask[v0, u0] == 0:
            continue
        span = 0
        for sgn in (1, -1):
            t = 0
            while t < reach:
                x, y = int(round(u0 + sgn * t * perp[0])), int(round(v0 + sgn * t * perp[1]))
                if not (0 <= x < w and 0 <= y < h) or mask[y, x] == 0:
                    break
                t += 1
            span += t
        widths.append(span * z[0] / fr.intrinsics[0])
    return (widths, bridged) if with_bridged else widths


def colour_views(session, idx, T_tw, roi_poly_table, core_radius_mm=10.0, grabcut=True, band_mm=1.5, debug_dir=None,
                 mask_source="colour", support=None, vision_crop=None, roi_height_mm=30.0, constraints=None, log=print):
    """每帧：把桌面上的范围 roi_poly_table（桌面坐标系里的多边形，以毂为原点）投到图上；范围内分出物体，
    只留与毂处相连的那一块。返回 views（与 silhouette.prepare_views 同格式）与每帧记录。

    mask_source："colour" 按颜色分成桌面与物体（_split）；"vision" 用 macOS 的前景物体分割（_vision_masks），
    工具不可用时退回按颜色分割。用 Vision 时默认不再做 GrabCut：GrabCut 靠的也是颜色模型，正是这些光照下不可靠的东西。

    constraints：seg_constraints.SpanBand（2026-10-10 任务 I）。板模式用 Vision 时，屏幕范围以外的掩码只留带子里的、LiDAR 判为远的记为不知道；
    视角里记下紧挨着被去掉部分的掩码像素（view["cut_px"]），叶尖定准据此不用叶尖处被截过的视角。None 时与原来完全相同。

    support：桨下面垫着支撑物（罐子）时给出，见 support_silhouette。支撑物在画面里占的区域记为"不知道"，
    与范围之外同样处理：掩码里支撑物和桨连成一块，那里的边界不是桨的边界。"radius_mm" 为 None 时由 Vision 的掩码量，量不出来取 35 mm。
    """
    T_wt = np.linalg.inv(T_tw)
    # 范围是一块有厚度的板：平面上的长圆形与它抬高 roi_height_mm 的一份，投到画面里取两者的凸包。
    # 只用平面上的一层时，平视的帧里范围只是平面高度上的一条细带，桨本身在带子之外，被当成范围外（2026-09-22 架桨的数据）。
    ring = np.concatenate([np.concatenate([roi_poly_table, np.full((len(roi_poly_table), 1), z)], axis=1)
                           for z in (0.0, roi_height_mm)])
    ring_w = ring @ T_wt[:3, :3].T + T_wt[:3, 3]
    th = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    core_z = 4.0 if support is None else support["z_top_mm"] + 6.0        # 垫高时毂在支撑物顶面以上，核心盘要放在毂上
    core = np.stack([core_radius_mm * np.cos(th), core_radius_mm * np.sin(th), np.full_like(th, core_z)], axis=1)
    core_w = core @ T_wt[:3, :3].T + T_wt[:3, 3]
    vision, vision_failed = None, {}
    if mask_source == "vision":
        # 交给 Vision 的裁剪范围要紧贴桨：vision_crop = (多边形, z 下限, z 上限, 边距像素)。
        # 2026-09-22 用碘伏瓶架桨的数据：裁剪范围宽（范围多边形加 60 像素）时，平视的帧里 Vision 分出的是瓶子，桨一点没有；
        # 裁到桨上下各 20 mm 的一条带子、边距 20 像素后，同样的帧分出的就是桨。斜视的帧也少带进瓶身。
        if vision_crop is None:
            vision_crop = (roi_poly_table, -5.0, 30.0, 40)
        vpoly, zlo, zhi, vmargin = vision_crop
        vrings = [np.concatenate([vpoly, np.full((len(vpoly), 1), z)], axis=1) for z in (zlo, zhi)]
        vring_w = np.concatenate(vrings) @ T_wt[:3, :3].T + T_wt[:3, 3]
        hub_w = np.array([[0.0, 0.0, 0.5 * (zlo + zhi)]]) @ T_wt[:3, :3].T + T_wt[:3, 3]
        vision, vision_failed = _vision_masks(session, idx, vring_w, hub_w, margin=vmargin, log=log)
        if vision is None:
            log("  Vision 分割不可用，退回按颜色分割")
    board_split = vision is None and SPLIT_METHOD == "board" and BOARD_MASKER is not None
    band_w = None
    if board_split:
        # 板判据在桌面上（iPad 外形以外）只在紧贴桨的一条带子里找物体：范围里桌面上的笔、线、电脑在斜着看的画面里会投进宽的范围，
        # 与叶尖连成一块。带子与交给 Vision 的裁剪范围相同（vision_crop）。
        bpoly, bzlo, bzhi, _ = vision_crop if vision_crop is not None else (roi_poly_table, -5.0, 30.0, 40)
        band_w = np.concatenate([np.concatenate([bpoly, np.full((len(bpoly), 1), z)], axis=1) for z in (bzlo, bzhi)]) @ T_wt[:3, :3].T + T_wt[:3, 3]
        if support is not None and support.get("radius_mm") is None:
            # 量支撑物要看到桨下面的一段瓶身：带子下沿放到顶面以下 65 mm（最低一档在 55 mm）
            tall_w = np.concatenate([np.concatenate([bpoly, np.full((len(bpoly), 1), z)], axis=1)
                                     for z in (min(bzlo, support["z_top_mm"] - max(SUPPORT_PROBE_BELOW_MM) - 10.0), bzhi)]) @ T_wt[:3, :3].T + T_wt[:3, 3]
            hub_b = np.array([[0.0, 0.0, 0.5 * (bzlo + bzhi)]]) @ T_wt[:3, :3].T + T_wt[:3, 3]
            bmasks, _ = _board_masks(session, idx, tall_w, hub_b, margin=20, log=lambda *a, **k: None)
            r_meas = measure_support_radius(session, bmasks, T_tw, support, log=log) if bmasks else None
            support["radius_mm"] = (r_meas + 4.0) if r_meas else 35.0
            support["radius_measured_mm"] = r_meas
            log(f"  支撑物半径：" + (f"由板判据的掩码量得 {r_meas:.1f} mm，加 4 mm 余量" if r_meas else "板判据的掩码里量不出来，取 35 mm")
                + (f"（细柱：跨过 {SUPPORT_GAP_MM:g} mm 以内缺口量的宽度中位 {support['thin_widths_median_mm']:.1f} mm，"
                   f"{support['thin_widths_n']} 个）" if support.get("thin") else "")
                + ("（掩码断开，按跨过缺口量的宽度）" if support.get("bridged") else ""))
    if support is not None and support.get("radius_mm") is None:
        vis_meas = vision
        if vision is not None:
            # 交给 Vision 分桨的裁剪带只到桨下 20 mm，量支撑物的几档（顶面以下 25 到 55 mm）不在里面：
            # 对侧视的帧另用一条往下放到顶面以下 65 mm 的带子再分一次，只用来量半径。
            vpoly, zlo, zhi, vmargin = vision_crop
            z_low = min(zlo, support["z_top_mm"] - max(SUPPORT_PROBE_BELOW_MM) - 10.0)
            tall_w = np.concatenate([np.concatenate([vpoly, np.full((len(vpoly), 1), z)], axis=1) for z in (z_low, zhi)]) @ T_wt[:3, :3].T + T_wt[:3, 3]
            side = support_side_frames(session, idx, T_tw)
            vis_meas, _ = _vision_masks(session, side, tall_w, hub_w, margin=vmargin, log=lambda *a, **k: None) if side else (None, {})
            vis_meas = vis_meas or vision
        r_meas = measure_support_radius(session, vis_meas, T_tw, support, log=log) if vis_meas else None
        support["radius_mm"] = (r_meas + 4.0) if r_meas else 35.0
        support["radius_measured_mm"] = r_meas
        log(f"  支撑物半径：" + (f"由掩码量得 {r_meas:.1f} mm（顶面以下 {'、'.join(f'{b:.0f}' for b in SUPPORT_PROBE_BELOW_MM)} mm 处的宽度），加 4 mm 余量"
                                if r_meas else "掩码里量不出来，取 35 mm")
            + (f"（细柱：跨过 {SUPPORT_GAP_MM:g} mm 以内缺口量的宽度中位 {support['thin_widths_median_mm']:.1f} mm，"
               f"{support['thin_widths_n']} 个）" if support.get("thin") else "")
            + ("（掩码断开，按跨过缺口量的宽度）" if support.get("bridged") else ""))
    if constraints is not None and not (vision is not None and BOARD_MASKER is not None):
        constraints = None              # 两层约束只在板模式用 Vision 时做（屏幕以外的部分由 Vision 分）
    outline_w = None
    if constraints is not None:
        ox, oy = BOARD_MASKER.scene.outer_half
        th_ipad = BOARD_MASKER.scene.thickness
        outline_w = np.array([[sx * ox, sy * oy, zz] for zz in (0.0, -th_ipad) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    views, infos = [], []
    for n_done, k in enumerate(idx):
        fr = session.frames[k]
        T_cw = cam_from_world(fr)
        K = fr.intrinsics
        w, h = fr.rgb_size
        img = read_bgr(fr)
        if img is None or img.shape[:2] != (h, w):
            continue
        uv, z = _project(ring_w, T_cw, K)
        if (z <= 10).any():
            continue
        removed_s, far_add = None, None
        roi = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(roi, cv2.convexHull(np.round(uv).astype(np.int32)), 1)
        if roi.sum() < 5000:
            continue
        x0, y0, bw, bh = cv2.boundingRect(roi)
        sub = img[y0:y0 + bh, x0:x0 + bw]
        roi_s = roi[y0:y0 + bh, x0:x0 + bw] > 0
        unk = None
        if vision is not None and BOARD_MASKER is not None:
            # 板模式用 Vision：屏幕以内按板判据（Vision 在俯视的帧里会把一整块黑白板当成前景），
            # 外形以外和外形边上用 Vision（杂乱桌面上颜色判据会把键盘、线和叶尖连成一块）。Vision 没分出来的帧只用板判据。
            vm = _unpack_vision(vision[k], w, h)[y0:y0 + bh, x0:x0 + bw] & roi_s.astype(np.uint8) if k in vision else None
            ctx_b = {"frame": fr, "image": img, "scale": 1.0, "offset": (x0, y0), "outside_mask": vm}
            far_add = None
            if constraints is not None and constraints.active:
                # 屏幕范围以外的两层约束（propscan/seg_constraints.py）：只改交给板判据的 Vision 掩码，屏幕以内仍按板判据
                crec = {}
                band_s = constraints.band_image(T_cw, K, (x0, y0, bw, bh)) if constraints.band else None
                far_s = constraints.depth_far(fr, (x0, y0, bw, bh)) if constraints.depth else None
                if vm is not None:
                    vm0 = vm
                    if band_s is not None:
                        vm = vm & band_s
                        crec["band_removed_px"] = int((vm0 > vm).sum())
                    if far_s is not None:
                        far_add = (vm > 0) & far_s
                        vm = vm & (~far_s).astype(np.uint8)
                    removed_s = (vm0 > 0) & (vm == 0)
                    ctx_b["outside_mask"] = vm
                elif band_s is not None:
                    ctx_b["table_roi"] = band_s          # Vision 没分出来的帧：板外按桌面颜色找，也只在带子里找
                    removed_s = None
                if constraints.depth:
                    crec["depth"] = "none" if far_s is None else "ok"
            m, rec = BOARD_MASKER(ctx_b, roi_s)
            unk = rec.pop("_unknown", None)
            if constraints is not None and constraints.active:
                # 只算 iPad 外形以外的：外形以内仍按板判据（Vision 在那里常把整块板当成前景，带子去掉的不算截断）
                ouv, oz = _project(outline_w, T_cw, K)
                outside = np.ones((bh, bw), bool)
                if (oz > 10).all():
                    outl = np.zeros((bh, bw), np.uint8)
                    cv2.fillConvexPoly(outl, cv2.convexHull(np.round(ouv - [x0, y0]).astype(np.int32)), 1)
                    outside = outl == 0
                kept = (m > 0) if m is not None else np.zeros((bh, bw), bool)
                if removed_s is not None:
                    removed_s &= outside & ~kept
                if far_add is not None:
                    # 深度判为远的板外前景记为"不知道"（不是"不是物体"）
                    far_add &= outside & ~kept
                    crec["depth_unknown_px"] = int(far_add.sum())
                    if far_add.any():
                        unk = far_add.astype(np.uint8) if unk is None else ((unk > 0) | far_add).astype(np.uint8)
                rec["constraints"] = crec
            if unk is not None:
                roi[y0:y0 + bh, x0:x0 + bw][unk > 0] = 0
                roi_s = roi[y0:y0 + bh, x0:x0 + bw] > 0
                rec["unknown_px"] = int(unk.sum())
            if vm is None:
                rec["vision_failed"] = vision_failed.get(k, "not_processed")
        elif vision is not None:
            if k not in vision:
                infos.append({"index": fr.index, "skipped": "vision_" + vision_failed.get(k, "not_processed")})
                continue
            m = _unpack_vision(vision[k], w, h)[y0:y0 + bh, x0:x0 + bw] & roi_s.astype(np.uint8)
            rec = {"method": "vision"}
        else:
            ctx = {"frame": fr, "image": img, "scale": 1.0, "offset": (x0, y0)}
            if band_w is not None:
                buv, bz = _project(band_w, T_cw, K)
                if (bz > 10).all():
                    band = np.zeros((h, w), np.uint8)
                    cv2.fillConvexPoly(band, cv2.convexHull(np.round(buv).astype(np.int32)), 1)
                    ctx["table_roi"] = band[y0:y0 + bh, x0:x0 + bw]
            m, rec = _split(sub, roi_s, _block_px(K, z), ctx=ctx)
            unk = rec.pop("_unknown", None)
            if unk is not None:
                # 板判据判断不了的地方：当作看不到（范围外），不当作没有物体
                roi[y0:y0 + bh, x0:x0 + bw][unk > 0] = 0
                roi_s = roi[y0:y0 + bh, x0:x0 + bw] > 0
                rec["unknown_px"] = int(unk.sum())
        if m is None:
            infos.append({"index": fr.index, **rec})
            continue
        # 只留与毂处相连的那一块（毂与两叶连成一体）
        uvc, _ = _project(core_w, T_cw, K)
        core_m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(core_m, [np.round(uvc).astype(np.int32)], 1)
        core_s = core_m[y0:y0 + bh, x0:x0 + bw] > 0
        unk_s = None
        if unk is not None:
            unk_s = unk > 0
            m = (m > 0) | unk_s                 # 判断不了的一圈当作连通的：叶尖越过 iPad 外形时中间隔着它
            m = m.astype(np.uint8)
        ncomp, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        best, best_area = 0, 0
        for c in range(1, ncomp):
            if stats[c, cv2.CC_STAT_AREA] > best_area and (core_s & (lab == c)).any():
                best, best_area = c, stats[c, cv2.CC_STAT_AREA]
        if best == 0:
            infos.append({"index": fr.index, "skipped": "no_component_at_hub"})
            continue
        mask_s = (lab == best).astype(np.uint8)
        if unk_s is not None:
            mask_s[unk_s] = 0
            best_area = int(mask_s.sum())
        mask_s = _fill_holes(mask_s)          # 毂孔里露出的桌面不算洞：外形只要外轮廓
        sup = support_silhouette(T_cw, K, (w, h), T_wt, support) if support is not None else None
        cut_s = None
        if sup is not None:
            cut_s = mask_s & sup[y0:y0 + bh, x0:x0 + bw]           # 下面切掉的部分，recentre_support 要还原
            # 支撑物所在的竖直圆柱在画面里占的区域直接当作"不是物体"，不是"不知道"。
            # 2026-09-22 用碘伏瓶架桨的真机数据：Vision 多数帧把瓶子和桨分成一个物体；记为"不知道"时，瓶子在粗外形和位姿修正里
            # 仍是各视角都一致的实心柱子，位姿修正沿着它的轴向无约束（高度修正到 −59 mm），粗外形只剩瓶子（R ≈ 21 mm）。
            # 当作"不是物体"会把毂和 r 小于圆柱半径的叶根一起去掉，那一段本来就量不了（站位从 r/R 0.15 起）。
            mask_s &= (1 - sup[y0:y0 + bh, x0:x0 + bw])
            best_area = int(mask_s.sum())
        # 物体伸到范围边上：别的东西连进来了，或桨的一部分在画面外
        edge = cv2.dilate(mask_s, np.ones((3, 3), np.uint8)) & (~roi_s).astype(np.uint8)
        touches = bool(edge.any())
        mask = np.zeros((h, w), np.uint8)
        mask[y0:y0 + bh, x0:x0 + bw] = mask_s
        info = {"index": fr.index, **rec, "area_px": int(best_area), "touches_roi": touches}
        cut_px = None
        if constraints is not None and constraints.active:
            rem = removed_s if removed_s is not None else None
            if far_add is not None:
                rem = far_add if rem is None else (rem | far_add)
            cut_px = SC.cut_pixels(mask_s, rem, x0, y0)
            info.setdefault("constraints", {})["cut_px"] = int(len(cut_px))
        if support is not None:
            info["support_masked"] = sup is not None
        if sup is not None:
            touches = False          # 瓶身伸出范围是正常的，不算"别的东西连进来了"
            info["touches_roi"] = False
        if grabcut and vision is None and rec.get("method") != "board":
            # 板判据的边界已由"应有的屏幕画面"定出，GrabCut 的颜色模型在黑白格背景上反而不可靠，不做
            dist = float(np.median(z))
            bp = int(np.clip(round(band_mm * K[0] / max(dist, 1.0)), 4, 40))
            mask, gi = SIL.refine_mask(img, mask, band_px=bp, iters=2, roi_margin_px=30)
            mask = _fill_holes(mask)
            info.update({"band_px": bp, "grabcut": gi.get("grabcut", False)})
        if debug_dir is not None and n_done % 6 == 0:
            vis = img.copy()
            cnt, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(vis, cnt, -1, (0, 255, 0), 2)
            cv2.polylines(vis, [cv2.convexHull(np.round(uv).astype(np.int32))], True, (0, 160, 255), 2)
            if sup is not None:
                cs, _ = cv2.findContours(sup, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(vis, cs, -1, (255, 0, 255), 2)
            if unk_s is not None and unk_s.any():
                cu, _ = cv2.findContours(unk_s.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(vis, cu, -1, (0, 255, 255), 2, offset=(x0, y0))       # 黄线：判断不了的区域
            vis = cv2.resize(vis, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(Path(debug_dir) / f"mask_{fr.index:06d}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
        # 范围之外一律当作"不知道"：带符号距离在范围外置为 NaN，取样到它的点按"这一帧没看到"处理。
        # 画面边上也一样：桨伸出画面的部分看不到，不能当成"不是物体"。
        sdf = SIL.signed_distance_px(mask)
        sdf[roi == 0] = np.nan
        view = {"k": k, "T": T_cw, "K": K, "size": (w, h), "sdf": sdf, "info": info}
        if cut_px is not None:
            view["cut_px"] = cut_px
        if sup is not None:
            # 记下支撑物的区域：粗外形和位姿修正用"不是物体"的版本；求叶尖和各站位前后缘点之前由 apply_support_mask 改成"不知道"。
            # 顺着展向看的帧里，近处叶根在画面里落到支撑物的区域上，当作"不是物体"会把 r/R 0.35 到 0.40 的弦长削掉一半
            # （2026-09-22 架桨的数据）；改成"不知道"后这些帧对那一段不作数，由别的视角定。
            view["support_bits"] = np.packbits(sup)
            # 切掉圆柱之前的掩码与范围外的区域：叶尖定准后圆柱挪到两叶尖中点下面，由 recentre_support 按新位置重算
            full = mask.copy()
            full[y0:y0 + bh, x0:x0 + bw] |= cut_s
            view["support_restore"] = {"mask": np.packbits(full > 0), "unknown": np.packbits(roi == 0)}
        views.append(view)
        infos.append(info)
        if (n_done + 1) % 10 == 0 or n_done + 1 == len(idx):
            log(f"  颜色分割 {n_done + 1}/{len(idx)}")
    return views, infos


def apply_support_mask(views):
    """把各视角里支撑物占的区域改记为"不知道"（就地修改）。求叶尖和各站位前后缘点之前调用；粗外形与位姿修正不调用。返回改了的视角数。"""
    if SIL.GPU is not None and SIL.GPU.handles(views):
        return SIL.GPU.apply_support_mask(views)
    n = 0
    for v in views:
        bits = v.pop("support_bits", None)
        if bits is None:
            continue
        w, h = v["size"]
        v["sdf"][np.unpackbits(bits, count=w * h).reshape(h, w) > 0] = np.nan
        n += 1
    return n


def recentre_support(views, T_tw, hub_xy, support):
    """支撑物圆柱挪到两叶尖中点下面，按新位置重算各视角看不到的区域（就地修改）。返回改了的视角数。

    colour_views 按找桨步骤给的桨心放圆柱；那个桨心偏离两叶尖中点时（2026-09-23 正面偏了 15.4 mm），
    看不到的区域整体偏向一叶，两叶在内段用到的视角数不同，真实瓶子在另一侧还露出一条被当成叶片（abgap_2026-09-23.md 第 3.2 节）。
    做法：取 colour_views 存下的切掉圆柱之前的掩码（support_restore），重算带符号距离，范围外与新圆柱所在的区域记为"不知道"。
    hub_xy：两叶尖中点在桌面坐标系 T_tw 里的 xy。粗外形和位姿修正已经做完，不受影响。新位置投不到画面上的视角保持原样。
    """
    T_shift = np.eye(4)
    T_shift[:2, 3] = np.asarray(hub_xy, float)[:2]
    T_wt_new = np.linalg.inv(T_tw) @ T_shift
    if SIL.GPU is not None and SIL.GPU.handles(views):
        return SIL.GPU.recentre_support(views, T_wt_new, support)        # 同一计算，距离图在 GPU 上重建
    n = 0
    for v in views:
        rs = v.pop("support_restore", None)
        if rs is None:
            continue
        w, h = v["size"]
        sup = support_silhouette(v["T"], v["K"], (w, h), T_wt_new, support)
        if sup is None:
            continue
        sdf = SIL.signed_distance_px(np.unpackbits(rs["mask"], count=w * h).reshape(h, w))
        sdf[np.unpackbits(rs["unknown"], count=w * h).reshape(h, w) > 0] = np.nan
        sdf[sup > 0] = np.nan
        v["sdf"] = sdf
        n += 1
    return n


SPAN_TILT_SEARCH_DEG = tuple(float(g) for g in range(-8, 9) if g != 0)   # 展向线按桨倾斜试的角度（绕弦向）
SPAN_TILT_MIN_GAIN = 0.05                                                    # 平均比例至少高这么多才按倾斜的线


def _span_covers(views, T_wt, xs, z_line, tol_mm):
    """各视角里展向线（桌面系 y = 0、高度 z_line（与 xs 同长））落在掩码内的比例：两片桨叶各算、取小的；线大多在画面外时为 None。"""
    line_w = np.stack([xs, np.zeros_like(xs), z_line], axis=1) @ T_wt[:3, :3].T + T_wt[:3, 3]
    covers = []
    for v in views:
        w, h = v["size"]
        uv, z = _project(line_w, v["T"], v["K"])
        ui = np.round(uv[:, 0]).astype(int)
        vi = np.round(uv[:, 1]).astype(int)
        inb = (z > 10) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
        if inb.sum() < 8:
            covers.append(None)          # 线大多在画面外：不判断
            continue
        vals = v["sdf"][vi[inb], ui[inb]]
        seen = np.isfinite(vals)
        # 允许 tol_mm 的偏差：桨放得不平（绕展向或沿展向歪几度）时，平视的帧里展向线会略偏出薄薄的掩码
        tol_px = tol_mm * v["K"][0] / float(np.median(z[inb]))
        side = xs[inb] < 0
        # 两片桨叶各自算：Vision 常把对着亮背景的那一片漏掉，只算整体的话漏掉一片的视角也能过，
        # 外形取交集，这样的视角一多整片桨叶就被雕掉（2026-09-22 架桨的数据：低圈的视角把一片桨叶雕没了）
        covs = []
        for sel in (side, ~side):
            m = seen & sel
            covs.append(float((vals[m] > -tol_px).mean()) if m.sum() >= 4 else None)
        covers.append(min(c for c in covs if c is not None) if any(c is not None for c in covs) else None)
    return covers


def filter_views_by_span(views, T_tw, R_mm, z_mid_mm, min_cover=0.6, x_range=(0.3, 0.85), tol_mm=6.0, tilt_search=True, log=print):
    """去掉与桨的位置对不上的视角：把展向线（桌面坐标系里 y = 0、z = z_mid_mm，|x| 在 x_range × R 之间）投到画面里，
    落在掩码之内的比例不到 min_cover 的视角不用。

    为什么要它：掩码面积对得上不等于掩码对得上。2026-09-22 用碘伏瓶架桨的数据里，平视和沿着展向看的帧 Vision 分出的是键盘、
    瓶子或桨的一部分，面积与别的视角相当，却把外形整个雕掉。桨的位置由 height_by_masks 从多数视角定下，少数对不上的就是分错的。

    桨绕弦向歪（一片叶尖高、一片低，2026-10-03 加）：歪 4° 时 0.85R 处叶片比桨心高或低 8 mm，超过 tol_mm，侧面低处的视角
    会被当成“对不上”去掉。tilt_search 时另把展向线按 −8° 到 8° 每 1° 斜着放，各视角比例的平均比水平的线高
    SPAN_TILT_MIN_GAIN 以上就按最好的那个角度判；否则仍按水平的线（桨不歪时结果与原来相同）。用到的角度记在每个视角的
    info["span_tilt_deg"]，日志有一行。
    """
    if len(views) < 8:
        return views
    T_wt = np.linalg.inv(T_tw)
    xs = np.concatenate([np.linspace(-x_range[1] * R_mm, -x_range[0] * R_mm, 16), np.linspace(x_range[0] * R_mm, x_range[1] * R_mm, 16)])
    covers = _span_covers(views, T_wt, xs, np.full_like(xs, z_mid_mm), tol_mm)
    tilt_used = 0.0
    if tilt_search:
        def mean_cover(cs):
            vals = [c for c in cs if c is not None]
            return float(np.mean(vals)) if vals else -1.0
        base = mean_cover(covers)
        best = (base, 0.0, covers)
        for g in SPAN_TILT_SEARCH_DEG:
            cs = _span_covers(views, T_wt, xs, z_mid_mm + xs * math.tan(math.radians(g)), tol_mm)
            mc = mean_cover(cs)
            if mc > best[0]:
                best = (mc, g, cs)
        if best[1] != 0.0 and best[0] >= base + SPAN_TILT_MIN_GAIN:
            tilt_used, covers = best[1], best[2]
            log(f"  展向线按桨绕弦向歪 {tilt_used:+.0f}° 斜着放（落在掩码内的平均比例 {base:.2f} → {best[0]:.2f}）")
    keep = [c is None or c >= min_cover for c in covers]
    for v, c in zip(views, covers):
        v["info"]["span_cover"] = c
        if tilt_used:
            v["info"]["span_tilt_deg"] = tilt_used
    n_drop = sum(1 for k in keep if not k)
    if n_drop:
        log(f"  有 {n_drop} 个视角的掩码与桨的位置对不上（展向线落在掩码内的比例不到 {min_cover:.1f}），已去掉；剩 {len(views) - n_drop} 个")
    return [v for v, k in zip(views, keep) if k]


# ---------------------------------------------------------------- 粗外形与桨坐标系
def _normalised_areas(views, T_tw):
    """各视角掩码的物方面积，除以 max(sin 仰角, 0.3)。"""
    val = []
    for v in views:
        T = v["T"]
        cw = -T[:3, :3].T @ T[:3, 3]
        ct = T_tw[:3, :3] @ cw + T_tw[:3, 3]
        d = float(np.linalg.norm(ct))
        el = math.atan2(ct[2], math.hypot(ct[0], ct[1]))
        val.append(v["info"].get("area_px", 0) * (d / v["K"][0]) ** 2 / max(math.sin(el), 0.3))
    return np.array(val)


def choose_split_method(session, idx, T_tw, roi_poly_table, n_sample=14, methods=("chroma", "saturation"), log=print):
    """用一小批帧试各判据，设定 SPLIT_METHOD。评分 = 成功帧的比例 − 各视角物方面积的离散程度（稳健变异系数）。
    methods 默认是两种颜色判据；板模式传 ("board", "chroma", "saturation")，板判据在试的帧里全部成功、面积也一致时优先用它。"""
    global SPLIT_METHOD
    sample = [idx[i] for i in np.linspace(0, len(idx) - 1, min(n_sample, len(idx))).round().astype(int)]
    quiet = lambda *a, **k: None                  # noqa: E731
    scores = {}
    for method in methods:
        SPLIT_METHOD = method
        views, _ = colour_views(session, sample, T_tw, roi_poly_table, grabcut=False, log=quiet)
        if len(views) < 4:
            scores[method] = (-1.0, len(views), None)
            continue
        a = _normalised_areas(views, T_tw)
        med = float(np.median(a))
        cv_r = float(1.4826 * np.median(np.abs(a - med)) / max(med, 1e-6))
        scores[method] = (len(views) / len(sample) - cv_r, len(views), cv_r)
        del views
    # 饱和度判据不受桌面阴影影响（阴影只改变亮度），色度判据在日光下会把偏蓝的阴影也算成物体：
    # 第一份数据上色度判据的桨叶角差 4.7°，饱和度判据是 1.9° 到 3.3°。所以饱和度判据在试的帧里全部成功、
    # 面积也一致时优先用它，否则取评分高的。这条规则只由 2026-09-21 的两份数据定出，样本很少。
    if "board" in scores:
        # 板模式：只要板判据在多数试的帧里分得出东西就用它。面积一致不能当依据：颜色判据会把整块黑白板当成物体，
        # 各视角面积反而很一致（2026-09-23 14:05 的数据饱和度判据面积离散 0.02，分出的是整块 iPad）；
        # 板判据分出的是桨加瓶子，斜着看时瓶身露出得多，面积离散 0.30。
        if scores["board"][1] >= 0.6 * len(sample):
            SPLIT_METHOD = "board"
        else:
            SPLIT_METHOD = max(scores, key=lambda k: scores[k][0])
    else:
        sat = scores["saturation"]
        if sat[1] == len(sample) and sat[2] is not None and sat[2] <= 0.25:
            SPLIT_METHOD = "saturation"
        else:
            SPLIT_METHOD = max(scores, key=lambda k: scores[k][0])
    name = {"chroma": "色度（颜色与桌面不同）", "saturation": "饱和度（比桌面更接近灰色）", "board": "板（与应有的屏幕画面不同）"}
    parts = "；".join(f"{name[k]}：{v[1]}/{len(sample)} 帧成功" + ("" if v[2] is None else f"，面积离散 {v[2]:.2f}") for k, v in scores.items())
    log(f"  分出物体的判据：试了 {len(sample)} 帧，{parts}。选用{name[SPLIT_METHOD]}")
    return SPLIT_METHOD, {k: {"score": v[0], "n_ok": v[1], "area_cv": v[2]} for k, v in scores.items()}


def filter_views_by_area(views, T_tw, low=0.5, high=1.8, log=print):
    """去掉掩码面积明显不对的视角。

    外形是各视角的交集，一个视角的掩码只分出一小块（反光、桨与桌面颜色接近），整支桨就会被它削掉；
    这样的视角超过容许的离群比例时，粗外形一个点都不剩（2026-09-21 第二次真机采集就是这样）。
    做法：掩码面积换成物方面积（像素面积 ×（距离 / 焦距）²），再除以 max(sin 仰角, 0.3) 抵掉俯视与侧视的差别，
    与各视角的中位数相比，落在 [low, high] 倍之外的去掉。
    """
    if len(views) < 8:
        return views
    val, els = [], []
    for v in views:
        T = v["T"]
        cw = -T[:3, :3].T @ T[:3, 3]
        ct = T_tw[:3, :3] @ cw + T_tw[:3, 3]
        d = float(np.linalg.norm(ct))
        el = math.atan2(ct[2], math.hypot(ct[0], ct[1]))
        val.append(v["info"].get("area_px", 0) * (d / v["K"][0]) ** 2 / max(math.sin(el), 0.3))
        els.append(math.degrees(el))
    val, els = np.array(val), np.array(els)
    # 平视的帧也按同一条规则筛：物方面积已除以 max(sin 仰角, 0.3)，侧着看时叶片投影的高度（弦长 × sin 桨叶角加厚度）
    # 乘以这个系数后与俯视时的面积相当。2026-09-22 用碘伏瓶架桨的数据里曾把平视的帧免筛，结果 Vision 只分出瓶子、
    # 去掉支撑物后掩码为空的几帧留了下来，把外形整个雕没了。
    med = float(np.median(val))
    keep = (val >= low * med) & (val <= high * med)
    if (~keep).any():
        log(f"  有 {int((~keep).sum())} 个视角的掩码面积与其他视角相差太多（不到 {low} 倍或超过 {high} 倍），已去掉；"
            f"剩 {int(keep.sum())} 个。物方面积中位约 {med:.0f} mm²")
    return [v for v, k in zip(views, keep) if k]


def coarse_hull(views, T_tw, half_length, half_width, h_max=30.0, voxel=1.5, outlier_frac=0.08, tol_px=1.0, log=print):
    """桌面坐标系里的粗外形点（N,3），范围是沿 x 轴的长方形。一个点在超过 outlier_frac 的帧里落在物体之外就去掉。"""
    T_wt = np.linalg.inv(T_tw)
    xs = np.arange(-half_length, half_length + 1e-9, voxel)
    ys = np.arange(-half_width, half_width + 1e-9, voxel)
    zs = np.arange(1.0, h_max + 1e-9, voxel)
    keep = []
    kth = max(1, int(round(outlier_frac * len(views))))
    gpu = SIL.GPU is not None and SIL.GPU.handles(views)
    if gpu:
        # 同一计算：各层所有点一次交给 GPU，返回每点第 kth 小的值与看到的视角数
        raw_all, seen_all = SIL.GPU.coarse_hull_vals(views, T_wt, xs, ys, zs, kth)
    for iz, zv in enumerate(zs):
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        P = np.stack([X.ravel(), Y.ravel(), np.full(X.size, zv)], axis=1)
        if gpu:
            seen = seen_all[iz]
            part = raw_all[iz] + tol_px
            good = (part >= 0) & (seen >= max(kth + 3, int(0.4 * len(views))))
            keep.append(P[good])
            continue
        Pw = P @ T_wt[:3, :3].T + T_wt[:3, 3]
        vals = np.full((len(views), len(P)), np.inf, np.float32)
        for n, v in enumerate(views):
            s, _ = SIL._sample_view(v, Pw)
            ok = np.isfinite(s)
            vals[n, ok] = s[ok]
        seen = np.isfinite(vals).sum(axis=0)
        part = np.partition(vals, kth, axis=0)[kth] + tol_px
        good = (part >= 0) & (seen >= max(kth + 3, int(0.4 * len(views))))
        keep.append(P[good])
    pts = np.concatenate(keep) if keep else np.zeros((0, 3))
    log(f"  粗外形：体素 {voxel} mm，保留 {len(pts)} 个点")
    return pts


TIP_APEX_BAND_MM = 2.0          # 叶尖最外点：每端取沿展向离毂最远 2 mm 以内的粗外形点
TIP_APEX_QUANTILE = 99.8        # “最远”按这一端沿展向坐标的 99.8% 分位算，个别离群体素不决定取哪些点
TIP_MIN_VIEWS = 20              # 叶尖定准每端至少这么多个可用视角
TIP_MAX_VIEW_RATIO = 2.0        # 两端可用视角数相差不超过一倍
TIP_HEIGHT_SEARCH_MM = 2.0      # 叶尖高度 ± 这么多毫米内按可用视角最多再选一次
TIP_HEIGHT_RULE = "peak"        # 选高度的规则："peak"（缺省，改法 V8，2026-09-26 并入）或 "grid1mm"（9-24 到 9-26 的原规则，留作对照）
TIP_PEAK_STEP_MM = 0.5          # "peak"：候选高度的间隔
TIP_HEIGHT_STEP_MM = 1.0        # "grid1mm"：候选高度的间隔


def tip_apex_points(xy, rho, mid, band_mm=TIP_APEX_BAND_MM, quantile=TIP_APEX_QUANTILE):
    """粗外形两端的叶尖最外点：每端取沿展向离毂最远 band_mm 以内的点，求桌面坐标 xy 的平均。

    xy：粗外形点的桌面坐标 (N,2)；rho：沿展向的坐标（A 端为正）；mid：毂所在的 rho，按它把点分到两端。
    “最远”取这一端沿展向坐标的 quantile 分位（A 端 99.8%，B 端 0.2%）而不取最大值，个别离群体素不决定取哪些点；
    分位点以外的点照样算进平均。返回 ((A 点, 点数), (B 点, 点数))；一端没有点时为 (None, 0)。
    """
    out = []
    for sign in (1.0, -1.0):
        side = (rho - mid) * sign > 0
        if not side.any():
            out.append((None, 0))
            continue
        s = rho[side] * sign
        top = s >= float(np.percentile(s, quantile)) - band_mm
        out.append((xy[side][top].mean(axis=0), int(top.sum())))
    return out[0], out[1]


def align_from_hull(pts_table, T_tw, hub_halfwidth_mm=12.0):
    """由粗外形定桨坐标系。返回 (T_prop_from_world, R_mm, info, (叶尖 A 最外点, 叶尖 B 最外点, 叶尖高度))。

    桨系：X = 桌面法向（推力轴，朝上），Z = 展向，Y = Z × X；原点在粗外形两端分位点的中点、桌面高度，
    叶尖定准之后由 shift_prop_frame 移到两叶尖中点。

    返回的两个叶尖点是粗外形两端的“叶尖最外点”（tip_apex_points），refine_tips 沿这两点的连线找叶尖。
    原来返回“毂中心 ± R × 主方向”：2026-09-23 APC 11x5 反面两个叶尖的最外点在这条线两侧各偏约 5 mm，
    线在离叶尖 5 到 9 mm 处从叶片侧边穿出，叶尖定在侧边上，直径量短 4.3%，原点偏向一叶 2.9 mm（DESIGN.md §13.29）。
    info 里 tip_on_span_line_xy_table 保留原来那两个点，供对照。
    """
    xy = pts_table[:, :2]
    c0 = xy.mean(axis=0)
    w_eig, v_eig = np.linalg.eigh(np.cov((xy - c0).T))
    d = v_eig[:, np.argmax(w_eig)]
    if d[0] < 0:
        d = -d
    rho = (xy - c0) @ d
    lo, hi = np.percentile(rho, 0.2), np.percentile(rho, 99.8)
    mid = 0.5 * (lo + hi)
    R = 0.5 * (hi - lo)
    perp = np.array([-d[1], d[0]])
    near = np.abs(rho - mid) < hub_halfwidth_mm
    off = float(np.median((xy[near] - c0) @ perp)) if near.any() else 0.0
    hub_xy = c0 + mid * d + off * perp
    Zp = np.array([d[0], d[1], 0.0])
    Xp = np.array([0.0, 0.0, 1.0])
    Yp = np.cross(Zp, Xp)
    Rm = np.stack([Xp, Yp, Zp], axis=0)
    T_pt = np.eye(4)
    T_pt[:3, :3] = Rm
    T_pt[:3, 3] = -Rm @ np.array([hub_xy[0], hub_xy[1], 0.0])
    tipA = hub_xy + R * d
    tipB = hub_xy - R * d
    hA = float(np.median(pts_table[rho > hi - 4.0, 2])) if (rho > hi - 4.0).any() else 3.0
    hB = float(np.median(pts_table[rho < lo + 4.0, 2])) if (rho < lo + 4.0).any() else 3.0
    (apexA, nA), (apexB, nB) = tip_apex_points(xy, rho, mid)
    if apexA is None:
        apexA = tipA
    if apexB is None:
        apexB = tipB
    da = apexA - apexB
    line_vs_span = math.degrees(math.atan2(d[0] * da[1] - d[1] * da[0], float(d @ da)))
    info = {"span_dir_table": d.tolist(), "hub_xy_table": hub_xy.tolist(), "R_coarse_mm": float(R),
            "tip_height_mm": [hA, hB], "hull_height_p95_mm": float(np.percentile(pts_table[:, 2], 95)),
            "tip_apex_xy_table": [apexA.tolist(), apexB.tolist()], "tip_apex_n_points": [nA, nB],
            "tip_apex_lateral_mm": [float((apexA - hub_xy) @ perp), float((apexB - hub_xy) @ perp)],
            "tip_apex_line_vs_span_deg": float(line_vs_span),
            "tip_apex_rule": f"每端沿展向 {TIP_APEX_QUANTILE}% 分位往里 {TIP_APEX_BAND_MM} mm 以内的粗外形点的 xy 平均",
            "tip_on_span_line_xy_table": [tipA.tolist(), tipB.tolist()]}
    return T_pt @ T_tw, float(R), info, (apexA, apexB, 0.5 * (hA + hB))


def _tip_chords(views, T_wt, h, A0, B0, exclude=None):
    """叶尖定准在高度 h 上沿 A0、B0 连线求两端边界（B 端是 P、A 端是 Q）。求不出时给视角数为 0 的记录。

    exclude：{"A": 视角下标集合, "B": ...}，这一端不用的视角（叶尖处掩码被分割约束截过，见 seg_constraints.tip_cut_views）。
    两端各自独立求（chord_ends_by_median 的 from_outside、partial 模式下每个视角对两端的贡献互不相关），所以有排除时按两组视角各求一次，
    A 端取第一组的 Q、B 端取第二组的 P。没有排除时与原来相同。
    """
    def run(vs):
        res = SIL.chord_ends_by_median(vs, T_wt, h, B0, A0, reach_mm=8.0, min_slope=0.5, from_outside=True,
                                       min_views=1, partial=True) if vs else None
        return res if res is not None else {"n_P": 0, "n_Q": 0, "c_mm": None}
    if not exclude or not (exclude.get("A") or exclude.get("B")):
        return run(views)
    ra = run([v for i, v in enumerate(views) if i not in exclude.get("A", ())])
    rb = run([v for i, v in enumerate(views) if i not in exclude.get("B", ())])
    out = {"n_P": rb["n_P"], "n_Q": ra["n_Q"], "c_mm": None, "c0_mm": ra.get("c0_mm")}
    if rb.get("P_xy") is not None:
        out.update(P_xy=rb["P_xy"], spread_P_mm=rb.get("spread_P_mm"))
    if ra.get("Q_xy") is not None:
        out.update(Q_xy=ra["Q_xy"], spread_Q_mm=ra.get("spread_Q_mm"))
    if out.get("P_xy") is not None and out.get("Q_xy") is not None:
        out["c_mm"] = float(np.linalg.norm(np.asarray(out["Q_xy"]) - np.asarray(out["P_xy"])))
        out["spread_mm"] = math.hypot(out["spread_P_mm"], out["spread_Q_mm"])
    return out


def refine_tips(views, T_tw, tipA_xy, tipB_xy, height_mm, min_views=TIP_MIN_VIEWS, max_ratio=TIP_MAX_VIEW_RATIO,
                height_search_mm=TIP_HEIGHT_SEARCH_MM, height_step_mm=None, rule=TIP_HEIGHT_RULE, exclude=None):
    """把两个叶尖的位置定准：用与前后缘相同的办法（逐帧定边界线、求公共点），搜索线过 tipA_xy、tipB_xy 两点，
    从每点外 8 mm 向内找。返回 (tipA, tipB, 记录)。两端都求不出时两端都退回输入点，仍返回结果。

    tipA_xy、tipB_xy：align_from_hull 给的两端叶尖最外点（桌面坐标系 xy）。两端共用一个高度。
    高度，rule="peak"（缺省，改法 V8，Andy 2026-09-26 定并入）：
      在 height_mm ± height_search_mm 内每 height_step_mm（缺省 TIP_PEAK_STEP_MM = 0.5 mm）试一次，
      数每格“较少一端的可用视角”；取最多的一格（相同时取离 height_mm 近的，再相同取较低的）。
      这一格不在两头时，用它与左右两格拟合抛物线求顶点：格 + 0.5·(左 − 右)/(左 − 2·中 + 右)·间隔
      （分母为 0 时不挪；挪动限在 ±1 格以内，实际不会超过半格）。在这个连续高度上再求一次两端叶尖。
      原因：叶尖圆头处量得的 R 随切片高度变，约 0.53 mm/mm；原规则 1 mm 一格，反面会话“较少一端”的峰落在两格之间，
      一两个视角进出就在两格间翻转，直径跳 0.37%（notes/workflow_lab/2026-09-25_back_tip_two_solutions）。
      Swift 的 ReconSteps.refineTips 按同样的数值写法实现，改这里要同步改那边。
    高度，rule="grid1mm"（9-24 到 9-26 的原规则，留作对照）：每 height_step_mm（缺省 TIP_HEIGHT_STEP_MM = 1 mm）试一次，
      取两端里较少一端可用视角最多的高度；相同时取两端之和多的，再相同取离 height_mm 近的。直接用这一格的结果。
    可用视角是边界线够陡、参与求点的视角（chord_ends_by_median 的 n_P、n_Q）。
    exclude：{"A": 视角下标集合, "B": ...}（2026-10-10 任务 I）：叶尖处掩码被分割约束截过的视角，这一端不用（见 _tip_chords）。
    保底检查：每端至少 min_views 个可用视角，且不少于另一端的 1/max_ratio。不满足的一端退回输入点
    （粗外形叶尖最外点），原因记在记录的 fallback 里，由调用方写日志。原来每端 5 个就算数：9-23 反面一端只有 8 条边界线、
    其中一条来自掩码缺口，多了这一帧就让那一端的叶尖向内跳了 2.9 mm（DESIGN.md §13.29）。
    记录：n_P、n_Q 是 B、A 两端的可用视角数（与 chord_ends_by_median 相同），另有 n_A、n_B、height_mm（求叶尖用的高度，
    "peak" 时是连续值）、height_hull_mm、height_rule、height_grid_mm（选中的一格）、height_step_mm、
    height_candidates（各格的 height_mm、n_A、n_B、min_n、spread_mm）、fallback（每端 None 或原因）、
    tipA_line_xy、tipB_line_xy（沿线求得、退回前的点）、tipA_beyond_apex_mm、tipB_beyond_apex_mm（求得的点比输入点沿连线往外多少）。
    """
    if rule not in ("peak", "grid1mm"):
        raise ValueError(f"refine_tips：不认识的规则 {rule!r}")
    if height_step_mm is None:
        height_step_mm = TIP_PEAK_STEP_MM if rule == "peak" else TIP_HEIGHT_STEP_MM
    T_wt = np.linalg.inv(T_tw)
    A0 = np.asarray(tipA_xy, float)[:2]
    B0 = np.asarray(tipB_xy, float)[:2]
    steps = int(round(height_search_mm / height_step_mm)) if height_step_mm > 0 else 0
    cands = []
    for k in range(-steps, steps + 1):
        h = float(height_mm) + k * height_step_mm
        cands.append((h, _tip_chords(views, T_wt, h, A0, B0, exclude)))
    if rule == "grid1mm":
        h_grid, res = max(cands, key=lambda c: (min(c[1]["n_P"], c[1]["n_Q"]), c[1]["n_P"] + c[1]["n_Q"], -abs(c[0] - height_mm)))
        h_best = h_grid
    else:
        ns = [min(int(r["n_P"]), int(r["n_Q"])) for _, r in cands]
        i = max(range(len(cands)), key=lambda j: (ns[j], -abs(cands[j][0] - height_mm)))
        h_grid = cands[i][0]
        h_best = h_grid
        if 0 < i < len(cands) - 1:
            y0, y1, y2 = ns[i - 1], ns[i], ns[i + 1]
            den = y0 - 2 * y1 + y2
            off = 0.5 * (y0 - y2) / den if den < 0 else 0.0
            h_best = h_grid + min(max(off, -1.0), 1.0) * height_step_mm
        res = _tip_chords(views, T_wt, h_best, A0, B0, exclude)
    n = {"A": int(res["n_Q"]), "B": int(res["n_P"])}
    got = {"A": res.get("Q_xy"), "B": res.get("P_xy")}
    base = {"A": A0, "B": B0}
    e = (A0 - B0) / max(float(np.linalg.norm(A0 - B0)), 1e-9)
    fallback, tips, beyond = {}, {}, {}
    for end, other in (("A", "B"), ("B", "A")):
        reason = None
        if got[end] is None:
            reason = f"没有求出（可用视角 {n[end]} 个）"
        elif n[end] < min_views:
            reason = f"可用视角只有 {n[end]} 个，少于 {min_views} 个"
        elif n[end] * max_ratio < n[other]:
            reason = f"可用视角 {n[end]} 个，不到另一端 {n[other]} 个的 1/{max_ratio:g}"
        fallback[end] = reason
        if got[end] is not None:
            beyond[end] = float((np.asarray(got[end]) - base[end]) @ e) * (1.0 if end == "A" else -1.0)
        tips[end] = base[end].copy() if reason else np.asarray(got[end], float)
    rec = dict(res)
    if exclude:
        rec["n_excluded_cut"] = {"A": len(exclude.get("A", ())), "B": len(exclude.get("B", ()))}
    rec.update({"n_A": n["A"], "n_B": n["B"], "height_mm": float(h_best), "height_hull_mm": float(height_mm),
                "height_rule": rule, "height_grid_mm": float(h_grid), "height_step_mm": float(height_step_mm),
                "height_candidates": [{"height_mm": h, "n_A": int(r["n_Q"]), "n_B": int(r["n_P"]),
                                       "min_n": min(int(r["n_P"]), int(r["n_Q"])), "spread_mm": r.get("spread_mm")}
                                      for h, r in cands],
                "fallback": fallback, "min_views": min_views, "max_view_ratio": max_ratio,
                "tipA_line_xy": got["A"], "tipB_line_xy": got["B"],
                "tipA_beyond_apex_mm": beyond.get("A"), "tipB_beyond_apex_mm": beyond.get("B")})
    return tips["A"], tips["B"], rec


def shift_prop_frame(T_prop_from_world, T_tw, tipA_xy, tipB_xy):
    """叶尖定准之后，把桨系原点移到两叶尖中点、展向改成两叶尖连线。"""
    d = tipA_xy - tipB_xy
    R = 0.5 * float(np.linalg.norm(d))
    d = d / np.linalg.norm(d)
    hub = 0.5 * (tipA_xy + tipB_xy)
    Zp = np.array([d[0], d[1], 0.0])
    Xp = np.array([0.0, 0.0, 1.0])
    Yp = np.cross(Zp, Xp)
    Rm = np.stack([Xp, Yp, Zp], axis=0)
    T_pt = np.eye(4)
    T_pt[:3, :3] = Rm
    T_pt[:3, 3] = -Rm @ np.array([hub[0], hub[1], 0.0])
    return T_pt @ T_tw, R


# ---------------------------------------------------------------- 与叶尖无关的桨轴核对（保底检查）

HUB_HOLE_MIN_EL_DEG = 60.0      # 只用从上往下看的帧
HUB_HOLE_MAX_FRAMES = 40
HUB_AXIS_WARN_MM = 1.0          # 两叶尖中点离桨轴沿展向超过这个值时报警
HUB_HOLE_MAX_REPROJ_PX = 20.0   # 交会的重投影残差中位超过这个值时认为没找准
HUB_HOLE_MAX_OFFSET_MM = 15.0   # 交会点离两叶尖中点（水平）或离预测的毂顶高度超过这个值时认为找错了东西


def _find_hub_hole(crop, scale=1.0):
    """在以预测的毂心为中心的裁剪图里找毂中心孔：离中心 90 px 以内最暗的一块，拟合椭圆。
    返回 (x, y, 长轴, 短轴, 角度) 或 None；像素值按 4K 原图定，scale 是图宽 / 3840。"""
    H = crop.shape[0] // 2
    g = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    yy, xx = np.mgrid[0:crop.shape[0], 0:crop.shape[1]]
    r_near = 90.0 * scale
    near = (xx - H) ** 2 + (yy - H) ** 2 < r_near ** 2
    thr = np.percentile(g[near], 4) + 12
    m = ((g <= thr) & near).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    best = max(range(1, n), key=lambda i: st[i, cv2.CC_STAT_AREA] - 0.5 * math.hypot(cen[i][0] - H, cen[i][1] - H))
    cnts, _ = cv2.findContours((lab == best).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    cnt = max(cnts, key=len)
    if len(cnt) < 8:
        return None
    (ex, ey), (ea, eb), ang = cv2.fitEllipse(cnt)
    return ex, ey, ea, eb, ang


def _triangulate_rays(recs):
    """离各条视线都近的点（世界系，mm）与各帧重投影残差（px）。recs 每项有 T（cam_from_world）、K、u、v。"""
    A, b = [], []
    for r in recs:
        T = r["T"]
        fx, fy, cx, cy = r["K"]
        c = -T[:3, :3].T @ T[:3, 3]
        d = T[:3, :3].T @ np.array([(r["u"] - cx) / fx, (r["v"] - cy) / fy, 1.0])
        d /= np.linalg.norm(d)
        P = np.eye(3) - np.outer(d, d)
        A.append(P)
        b.append(P @ c)
    x, *_ = np.linalg.lstsq(np.concatenate(A), np.concatenate(b), rcond=None)
    res = []
    for r in recs:
        T = r["T"]
        fx, fy, cx, cy = r["K"]
        Pc = T[:3, :3] @ x + T[:3, 3]
        res.append(math.hypot(fx * Pc[0] / Pc[2] + cx - r["u"], fy * Pc[1] / Pc[2] + cy - r["v"]))
    return x, np.array(res)


def hub_axis_check(session, views, T_tw, T_pw, R_mm, pts_table=None, z_guess_mm=None, exclude_k=(), debug_dir=None):
    """与叶尖无关的桨轴核对：在从上往下看的帧里找桨毂中心孔，拟合椭圆取中心，把各帧的视线交会成一个三维点，
    报两叶尖中点（桨系原点）离它多远。只核对，不改原点。做法来自 2026-09-24 诊断的 hub_hole.py（DESIGN.md §13.29）。

    views：选用的视角（用它们的位姿 T，位姿慢漂移修正后的也在里面）；exclude_k：不用的视角（板模式下按 ARKit 补出位姿的帧）。
    T_tw：桌面坐标系；T_pw：叶尖定准后的桨系（X 高度，Y 横向，Z 沿展向、A 叶为正）；R_mm：量得的半径（两叶尖距的一半）。
    pts_table：粗外形点，用来估毂顶高度（毂心 8 mm 以内粗外形的 95 分位高度），定每帧的裁剪位置；没有时用 z_guess_mm。
    帧：views 里相机相对毂心仰角不低于 60° 的，最多 40 个。
    只对有通孔、从上面看得到孔的桨有效。找不到孔、帧数不够或交会结果不合理时返回 ok 为 False 和原因，不抛异常。
    """
    try:
        return _hub_axis_check(session, views, T_tw, T_pw, R_mm, pts_table, z_guess_mm, exclude_k, debug_dir)
    except Exception as e:                               # 保底检查本身出错不能让流水线失败
        return {"ok": False, "reason": f"出错：{type(e).__name__}: {e}"}


def _hub_axis_check(session, views, T_tw, T_pw, R_mm, pts_table, z_guess_mm, exclude_k, debug_dir):
    T_wt = np.linalg.inv(T_tw)
    hub_t = (T_tw @ np.linalg.inv(T_pw))[:3, 3].copy()        # 桨系原点在桌面系里的位置（z = 0）
    z_src = "given"
    if pts_table is not None and len(pts_table):
        # 毂心 8 mm 以内：孔本身（直径约 5 mm）在粗外形里是空的，只取孔周围的毂顶面
        near = np.hypot(pts_table[:, 0] - hub_t[0], pts_table[:, 1] - hub_t[1]) < 8.0
        if near.sum() >= 3:
            z_guess_mm = float(np.percentile(pts_table[near, 2], 95))
            z_src = "hull"
    if z_guess_mm is None:
        return {"ok": False, "reason": "没有毂顶高度的估计"}
    hub_t[2] = z_guess_mm
    hub_w = T_wt[:3, :3] @ hub_t + T_wt[:3, 3]
    exclude_k = set(exclude_k or ())
    cands = []
    for v in views:
        if v["k"] in exclude_k:
            continue
        T = v["T"]
        c = -T[:3, :3].T @ T[:3, 3]
        ct = T_tw[:3, :3] @ c + T_tw[:3, 3] - hub_t
        el = math.degrees(math.atan2(ct[2], math.hypot(ct[0], ct[1])))
        if el >= HUB_HOLE_MIN_EL_DEG:
            cands.append((el, math.degrees(math.atan2(ct[1], ct[0])), v))
    # 选用的视角已按方位、仰角分格挑过，这里全用，按仰角从高到低排（后面分两半交会时按仰角高低分）
    cands.sort(key=lambda x: -x[0])
    picked = cands[:HUB_HOLE_MAX_FRAMES]
    out = {"ok": False, "n_candidates": len(cands), "n_picked": len(picked), "hub_top_guess_table_mm": z_guess_mm,
           "hub_top_guess_source": z_src, "min_elevation_deg": HUB_HOLE_MIN_EL_DEG}
    recs, tiles = [], []
    for el, az, v in picked:
        fr = session.frames[v["k"]]
        T, (fx, fy, cx, cy) = v["T"], v["K"]
        w_img, h_img = v["size"]
        scale = w_img / 3840.0
        Pc = T[:3, :3] @ hub_w + T[:3, 3]
        if Pc[2] <= 1.0:
            continue
        u0, v0 = fx * Pc[0] / Pc[2] + cx, fy * Pc[1] / Pc[2] + cy
        H = int(round(160 * scale))
        x0, y0 = int(round(u0)) - H, int(round(v0)) - H
        if x0 < 0 or y0 < 0 or x0 + 2 * H > w_img or y0 + 2 * H > h_img:
            continue
        img = read_bgr(fr)
        if img is None:
            continue
        crop = img[y0:y0 + 2 * H, x0:x0 + 2 * H]
        found = _find_hub_hole(crop, scale)
        if found is None:
            continue
        ex, ey, ea, eb, ang = found
        rec = {"k": v["k"], "frame": fr.index, "el": el, "az": az, "u": x0 + ex, "v": y0 + ey, "T": T, "K": (fx, fy, cx, cy),
               "dia_mm": 0.5 * (ea + eb) * Pc[2] / fx, "roundness": min(ea, eb) / max(ea, eb)}
        recs.append(rec)
        if debug_dir is not None:
            vis = crop.copy()
            cv2.ellipse(vis, ((ex, ey), (ea, eb), ang), (0, 255, 0), 1)
            cv2.drawMarker(vis, (int(round(u0 - x0)), int(round(v0 - y0))), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 12, 2)
            cv2.putText(vis, f"{fr.index} el{el:.0f}", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            tiles.append((rec["frame"], vis))
    good = [r for r in recs if r["roundness"] > 0.75 and 2.0 < r["dia_mm"] < 9.0]
    out.update({"n_detected": len(recs), "n_round": len(good)})
    if len(good) < 4:
        out["reason"] = f"只在 {len(good)} 帧里找到像毂中心孔的暗圆（要 4 帧；候选 {len(picked)} 帧）"
        return out
    x, res = _triangulate_rays(good)
    keep = [r for r, e in zip(good, res) if e < max(3.0, 3 * float(np.median(res)))]
    if len(keep) < 4:
        out["reason"] = f"交会后残差合理的只有 {len(keep)} 帧"
        return out
    x, res = _triangulate_rays(keep)
    p = T_pw[:3, :3] @ x + T_pw[:3, 3]                  # 桨系：X 高度，Y 横向，Z 沿展向（A 叶为正）
    xt = T_tw[:3, :3] @ x + T_tw[:3, 3]
    halves = []
    half = len(keep) // 2
    for part in (keep[:half], keep[half:]):              # 按仰角高低分两半各交会一次，看结果稳不稳
        if len(part) >= 3:
            xp, _ = _triangulate_rays(part)
            halves.append(float((T_pw[:3, :3] @ xp + T_pw[:3, 3])[2]))
    reproj = float(np.median(res))
    out.update({"n_used": len(keep), "frames_used": [r["frame"] for r in keep], "reproj_px_median": reproj,
                "hole_diameter_mm_median": float(np.median([r["dia_mm"] for r in keep])),
                "hole_world_mm": x.tolist(), "hole_table_mm": xt.tolist(), "hole_prop_mm": p.tolist(),
                "tips_mid_minus_axis_span_mm": float(-p[2]), "tips_mid_minus_axis_lateral_mm": float(-p[1]),
                "tipA_from_axis_mm": float(R_mm - p[2]), "tipB_from_axis_mm": float(R_mm + p[2]),
                "halves_axis_span_mm": halves, "warn_limit_mm": HUB_AXIS_WARN_MM})
    problems = []
    if reproj > HUB_HOLE_MAX_REPROJ_PX:
        problems.append(f"重投影残差中位 {reproj:.1f} px，超过 {HUB_HOLE_MAX_REPROJ_PX:.0f} px")
    if math.hypot(p[1], p[2]) > HUB_HOLE_MAX_OFFSET_MM:
        problems.append(f"交会点离两叶尖中点 {math.hypot(p[1], p[2]):.1f} mm，超过 {HUB_HOLE_MAX_OFFSET_MM:.0f} mm")
    if abs(xt[2] - z_guess_mm) > HUB_HOLE_MAX_OFFSET_MM:
        problems.append(f"交会点高度 {xt[2]:.1f} mm，离预测的毂顶 {z_guess_mm:.1f} mm 超过 {HUB_HOLE_MAX_OFFSET_MM:.0f} mm")
    if debug_dir is not None and tiles:
        used = set(out["frames_used"])
        ims = [vis for f, vis in tiles if f in used][:24] or [vis for f, vis in tiles][:24]
        while len(ims) % 6:
            ims.append(np.zeros_like(ims[0]))
        sheet = np.vstack([np.hstack(ims[i:i + 6]) for i in range(0, len(ims), 6)])
        cv2.imwrite(str(Path(debug_dir) / "hub_hole.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if problems:
        out["reason"] = "；".join(problems)
        return out
    out["ok"] = True
    out["warn"] = bool(abs(p[2]) > HUB_AXIS_WARN_MM)
    return out
