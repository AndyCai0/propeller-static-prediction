"""桌面板位姿：检测、以最近可见帧补位姿、与原始 ARKit 作同坐标系核对。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .board import BoardPoseEstimator


def rotation_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def bridge_pose(board_anchor, arkit_anchor, arkit_current):
    """三者均为相机到世界、平移米；以 ARKit 相对运动连接到板坐标系。"""
    return board_anchor @ np.linalg.inv(arkit_anchor) @ arkit_current


def _spread_order(indices, n_max):
    """从候选帧里均匀取最多 n_max 帧，按"先稀后密"的顺序排：前面的帧在时间上分得开，够数就可以停。"""
    if not indices:
        return []
    pos = np.unique(np.linspace(0, len(indices) - 1, min(len(indices), n_max)).round().astype(int))
    cand = [indices[i] for i in pos]
    return cand[0::3] + cand[1::3] + cand[2::3]


def estimate_marker_inset(session, indices, estimator, n_frames=40, min_markers=16, log=print):
    """估计本会话标记黑框每条边向内缩的毫米数。返回 (缩进 mm, 记录)；可用的帧不到 5 张时缩进取 0。

    2026-09-23 14:05 第一次带 iPad 板的真机数据里，每帧同一角点的残差方向一致，按角点平均后四角都指向标记中心，
    即每个标记看起来比 22 mm 小约 0.4 mm。换角点提取方法（不细化、亚像素窗 3/5/9、轮廓、AprilTag）都是 0.18 到 0.32 mm，
    所以是屏幕显示或成像使黑格的边向内缩了一点，不是提取方法的问题。不补偿时 PnP 的 RMS 中位 2.6 px，一帧都过不了 2 px。
    做法：取最多 3 倍 n_frames 张均匀分布的候选帧，检出不少于 min_markers 个标记的帧里取够 n_frames 张，
    每帧用单应求一个缩进量（BoardPoseEstimator.marker_inset），取中位数。运动模糊大的帧缩进量偏大，中位数不受少数这样的帧影响。
    """
    per = []
    for k in _spread_order(indices, 3 * n_frames):
        fr = session.frames[k]
        corners, ids = estimator.detect(fr.read_gray())
        if len(ids) < min_markers:
            continue
        s = estimator.marker_inset(corners, ids)
        if s is not None and np.isfinite(s):
            per.append({"frame_index": fr.index, "session_offset": k, "n_markers": len(ids), "inset_mm": s})
        if len(per) >= n_frames:
            break
    vals = np.array([r["inset_mm"] for r in per])
    info = {"method": "per-frame homography residual along each corner's inward direction, median over frames",
            "n_frames": len(per), "min_markers": min_markers, "frames": per}
    if len(per) < 5:
        info["skipped"] = "fewer_than_5_frames_with_enough_markers"
        log(f"  标记向内偏差：检出不少于 {min_markers} 个标记的帧只有 {len(per)} 张，不补偿")
        return 0.0, info
    s = float(np.median(vals))
    info.update(inset_mm=s, p10_mm=float(np.percentile(vals, 10)), p90_mm=float(np.percentile(vals, 90)))
    log(f"  标记向内偏差：{len(per)} 帧估计，每条边向内 {s:.3f} mm（10% 到 90% 分位 {info['p10_mm']:.3f} 到 {info['p90_mm']:.3f} mm），"
        f"即每个 {estimator.marker_mm:g} mm 的标记看起来小 {2 * s:.2f} mm")
    return s, info


DISTORTION_CHECK_MAX_FRAMES = 160      # 畸变核对最多用的帧数（标定 80、核对 80），见 distortion_check 的说明


def distortion_check(records_det, estimator, inset_mm, log=print):
    """只作诊断：用本会话的板帧估计镜头的径向畸变 k1 k2，看 PnP 残差能降多少。不改变位姿。

    各帧的焦距随对焦略有不同（这份数据 2621 到 2648 px），所以先按各帧自己的内参把角点换成归一化坐标，
    再用一个共同的参考内参（固定焦距与主点）标定，只估 k1 k2。一半的帧标定，另一半核对。

    cv2.calibrateCamera 的求解时间和内存随视图数急剧增长（每个视图 6 个外参一起解：3000 帧时矩阵 18000×18000，
    要几个小时和几 GB 内存；2026-09-23 晚整圈采集 3683 帧就卡在这一步）。所以最多取 DISTORTION_CHECK_MAX_FRAMES 帧，
    按时间均匀抽样，标定与核对各占一半。这一步只作诊断，抽样不改变位姿。
    """
    import cv2
    rows = [r for r in records_det if len(r["ids"]) >= 16]
    n_with_16 = len(rows)
    if len(rows) < 20:
        return {"skipped": "fewer_than_20_frames_with_16_markers"}
    if len(rows) > DISTORTION_CHECK_MAX_FRAMES:
        pick = np.unique(np.linspace(0, len(rows) - 1, DISTORTION_CHECK_MAX_FRAMES).round().astype(int))
        rows = [rows[i] for i in pick]
    f_ref, cx_ref, cy_ref = (float(np.median([r["K"][i] for r in rows])) for i in (0, 2, 3))
    Kref = np.array([[f_ref, 0, cx_ref], [0, f_ref, cy_ref], [0, 0, 1.0]])
    shift = np.column_stack([np.array([[1.0, -1.0], [-1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]]) * inset_mm, np.zeros(4)])

    def obj(r):
        return np.concatenate([estimator.nominal[i] + shift for i in r["ids"]]).astype(np.float32)

    def to_ref(r):
        fx, fy, cx, cy = r["K"]
        P = np.concatenate(r["corners"]).reshape(-1, 2)
        n = (P - [cx, cy]) / [fx, fy]
        return (n * f_ref + Kref[:2, 2]).astype(np.float32)
    cal, test = rows[0::2], rows[1::2]
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_FOCAL_LENGTH | cv2.CALIB_FIX_PRINCIPAL_POINT
             | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3 | cv2.CALIB_FIX_ASPECT_RATIO)
    size = (int(round(2 * Kref[0, 2])), int(round(2 * Kref[1, 2])))
    rms_cal, _, D, _, _ = cv2.calibrateCamera([obj(r) for r in cal], [to_ref(r) for r in cal], size, Kref.copy(),
                                              np.zeros(5), flags=flags)
    D = D.ravel()[:5]
    D[2:] = 0.0
    # 只估 k1：k1 k2 一起估时 k2 为负，外推到画面四角（归一化半径 0.84）会反折，去畸变时不可靠
    rms1, _, D1, _, _ = cv2.calibrateCamera([obj(r) for r in rows], [to_ref(r) for r in rows], size, Kref.copy(),
                                            np.zeros(5), flags=flags | cv2.CALIB_FIX_K2)
    D1 = D1.ravel()[:5]
    D1[1:] = 0.0

    def rms_of(r, dist):
        fx, fy, cx, cy = r["K"]
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        O = obj(r).astype(np.float64)
        P = np.concatenate(r["corners"]).reshape(-1, 2)
        ok, rv, tv = cv2.solvePnP(O, P, K, dist, flags=cv2.SOLVEPNP_IPPE)
        ok, rv, tv = cv2.solvePnP(O, P, K, dist, rvec=rv, tvec=tv, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        pr, _ = cv2.projectPoints(O, rv, tv, K, dist)
        return float(np.sqrt(np.mean(np.sum((pr.reshape(-1, 2) - P) ** 2, axis=1))))
    r0 = np.array([rms_of(r, None) for r in test])
    r1 = np.array([rms_of(r, D) for r in test])
    r2 = np.array([rms_of(r, D1) for r in test])
    shift_px = {str(rp): float(rp * (D[0] * (rp / f_ref) ** 2 + D[1] * (rp / f_ref) ** 4)) for rp in (300, 600, 900)}
    info = {"k1": float(D[0]), "k2": float(D[1]), "f_ref_px": f_ref, "n_calibration_frames": len(cal), "n_test_frames": len(test),
            "n_frames_with_16_markers": n_with_16, "max_frames": DISTORTION_CHECK_MAX_FRAMES,
            "test_rms_median_pinhole_px": float(np.median(r0)), "test_rms_median_k1k2_px": float(np.median(r1)),
            "test_frac_within_2px_pinhole": float(np.mean(r0 <= 2.0)), "test_frac_within_2px_k1k2": float(np.mean(r1 <= 2.0)),
            "radial_shift_px_at_radius": shift_px, "applied": False,
            "k1_only": float(D1[0]), "test_rms_median_k1_only_px": float(np.median(r2)),
            "test_frac_within_2px_k1_only": float(np.mean(r2 <= 2.0))}
    log(f"  镜头畸变核对（只作诊断，位姿仍按无畸变针孔模型；标记不少于 16 个的 {n_with_16} 帧里均匀取 {len(rows)} 帧，"
        f"标定 {len(cal)}、核对 {len(test)}）：k1 {D[0]:+.3f}、k2 {D[1]:+.3f}；核对帧 PnP RMS 中位 "
        f"{np.median(r0):.2f} → {np.median(r1):.2f} px，离像心 600 px 处径向偏移约 {shift_px['600']:.1f} px")
    return info


def solve_board_poses(session, indices, board, out, max_rms_px=None, min_markers=4, compensate_inset=True,
                      inset_frames=40, inset_min_markers=16, undistort=False, bridge="none", gate=None, log=print):
    """在原图上检测所有候选帧，完成后才替换内存中的相机到世界矩阵。

    bridge（2026-10-25，Andy 定）：没有通过门槛的帧怎么办。
      "none"（默认）：不补。这些帧的记录里写 source = "rejected"、used_for_reconstruction = false，不写板世界系矩阵，
        内存里的位姿保持 ARKit 原值并标 fr.board_rejected = True；调用方按返回报告的 accepted_session_offsets 把它们从候选帧里去掉，
        所以它们不进入选帧与重建。全程没有合格板帧仍停止。
      "arkit"（对照，2026-10-25 之前的做法）：从时间上最近的合格板帧按 ARKit 相对运动补出，source = "arkit_bridged"。

    找桨、选帧也需要位姿，所以检测范围是追踪正常的候选帧，不仅是最终取截面的帧。
    原始文件不改；pose_arkit 字段在此之后保存板世界系位姿（仍为米、OpenCV 相机轴）。
    compensate_inset 为真时先估计标记黑框的向内偏差（estimate_marker_inset），所有帧按补偿后的四角解位姿。
    undistort 为真时（默认否，未经几何验收）：用本会话的板帧估计镜头径向畸变 k1（distortion_check），位姿按带畸变的模型重解，
    并在每帧上记下 undistort，之后流水线读图时先去畸变（tabletop.read_bgr），投影照旧按针孔模型，前后一致。
    只在位姿里加畸变、图不去畸变是不行的：这份数据上叶尖处的投影误差会从约 5 px 变成约 13 px（README §4.7b）。
    max_rms_px 为 None 时门槛按本会话的残差分布定：中位数加 3 倍稳健标准差，再限制在 2 到 4 px 之间（2026-09-23 定）。
    原因：真机数据补偿向内偏差后 RMS 中位约 2 px，主要是角点噪声和运动模糊，固定 2 px 会把一半以上的帧改成按 ARKit 相对运动补出，
    反而把 ARKit 的漂移带回来；残差明显高于本会话大多数帧的（运动模糊大的）才拒绝。给了数值就按数值。
    gate（2026-11-20）：None 为上面的做法（旧会话，结果不变）；"v1" 为 board_gate_v1（propscan/board_gate.py，与手机采集时同一套规则：
    1/4 缩小图检测、原图细化角点、固定向内偏差 0.22 mm、固定门槛 4.0 px、至少 4 个标记、相机在板上方），
    meta.json 标了 board_gate_v1 的会话由调用方传入；这时不估计向内偏差、不用自适应门槛，max_rms_px、min_markers、
    compensate_inset 不能另给，undistort 不能用（会改掉判定）。
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if gate == "v1":
        return _solve_board_poses_v1(session, indices, board, out, max_rms_px=max_rms_px, min_markers=min_markers,
                                     compensate_inset=compensate_inset, undistort=undistort, bridge=bridge, log=log)
    if gate is not None:
        raise ValueError(f"gate 只能是 None 或 v1，不是 {gate!r}")
    estimator = BoardPoseEstimator(board, min_markers=min_markers)
    inset_mm, inset_info = 0.0, {"skipped": "disabled"}
    if compensate_inset:
        inset_mm, inset_info = estimate_marker_inset(session, indices, estimator, n_frames=inset_frames,
                                                     min_markers=inset_min_markers, log=log)
        estimator.set_inset(inset_mm)
    original = {k: session.frames[k].pose_arkit.copy() for k in indices}
    solved, records, dets, det_by_k = {}, {}, [], {}
    for j, k in enumerate(indices):
        fr = session.frames[k]
        T, count, rms = estimator.estimate(fr.read_gray(), *fr.intrinsics)
        detail = getattr(estimator, "last_detail", None)
        detail = detail if isinstance(detail, dict) else {}
        reason = None
        if T is None:
            reason = "insufficient_markers_or_pnp_failed"
        elif not np.isfinite(T).all() or rms is None or not np.isfinite(rms):
            reason = "nonfinite_pose"
        elif max_rms_px is not None and rms > max_rms_px:
            reason = "reprojection_rms_exceeded"
        else:
            W = np.linalg.inv(T)
            if W[2, 3] <= 0:
                reason = "camera_below_board"
            else:
                W[:3, 3] /= 1000.0
                solved[k] = W
        records[k] = {"frame_index": fr.index, "session_offset": k, "t_sec": fr.t_sec,
                      "n_markers": count, "reprojection_rms_px": rms, "rejection_reason": reason,
                      "detected_T_cam_from_board_mm": T.tolist() if T is not None else None}
        T0 = detail.get("T_uncompensated")
        if T is not None and T0 is not None:
            # 补偿前后的差别：相机中心的距离与相对转角，只作核对
            c1 = -T[:3, :3].T @ T[:3, 3]
            c0 = -T0[:3, :3].T @ T0[:3, 3]
            records[k].update(reprojection_rms_px_uncompensated=detail.get("rms_uncompensated"),
                              inset_camera_shift_mm=float(np.linalg.norm(c1 - c0)),
                              inset_rotation_change_deg=rotation_deg(T[:3, :3] @ T0[:3, :3].T))
        if detail.get("ids"):
            dets.append({"ids": list(detail["ids"]), "corners": detail["corners"], "K": tuple(fr.intrinsics)})
            # 检出的角点留在内存里（不写文件）：板模式找遮挡物时用来求逐帧的对准改正（board_mask.py）
            fr.board_detection = (detail["corners"], list(detail["ids"]))
            det_by_k[k] = (detail["corners"], list(detail["ids"]))
        if (j + 1) % 25 == 0 or j + 1 == len(indices):
            log(f"  标记板检测 {j + 1}/{len(indices)}，通过 {len(solved)} 帧")
    rms_all = np.array([r["reprojection_rms_px"] for r in records.values() if r["reprojection_rms_px"] is not None])
    rms0_all = np.array([r["reprojection_rms_px_uncompensated"] for r in records.values()
                         if r.get("reprojection_rms_px_uncompensated") is not None])
    rms_summary = None
    rms_rule = "user" if max_rms_px is not None else "adaptive: clip(median + 3 * robust_sd, 2, 4) px"
    if max_rms_px is None:
        # 自适应门槛：按本会话的残差分布定，再按它剔除
        if len(rms_all):
            med_a = float(np.median(rms_all))
            mad_a = float(1.4826 * np.median(np.abs(rms_all - med_a)))
            max_rms_px = float(min(4.0, max(2.0, med_a + 3 * mad_a)))
        else:
            max_rms_px = 2.0
        for k in list(solved):
            if records[k]["reprojection_rms_px"] is not None and records[k]["reprojection_rms_px"] > max_rms_px:
                del solved[k]
                records[k]["rejection_reason"] = "reprojection_rms_exceeded"
        log(f"  板位姿门槛按本会话残差分布定为 {max_rms_px:.2f} px（中位数加 3 倍稳健标准差，限制在 2 到 4 px；--board-max-rms-px 可指定），"
            f"通过 {len(solved)} 帧")
    if len(rms_all):
        med = float(np.median(rms_all))
        mad = float(1.4826 * np.median(np.abs(rms_all - med)))
        rms_summary = {"rule": rms_rule, "n_solved": int(len(rms_all)), "median_px": med, "p10_px": float(np.percentile(rms_all, 10)),
                       "p90_px": float(np.percentile(rms_all, 90)), "robust_sd_px": mad,
                       "frac_within_max_rms": float(np.mean(rms_all <= max_rms_px)),
                       "median_uncompensated_px": float(np.median(rms0_all)) if len(rms0_all) else None,
                       "within_max_rms_uncompensated": int(np.sum(rms0_all <= max_rms_px)) if len(rms0_all) else None}
        log(f"  板位姿重投影 RMS：中位 {med:.2f} px（10% 到 90% 分位 {rms_summary['p10_px']:.2f} 到 {rms_summary['p90_px']:.2f}），"
            f"不超过 {max_rms_px:g} px 的 {int(np.sum(rms_all <= max_rms_px))}/{len(rms_all)} 帧"
            + (f"；不补偿时中位 {rms_summary['median_uncompensated_px']:.2f} px、{rms_summary['within_max_rms_uncompensated']} 帧"
               if len(rms0_all) else ""))
        if rms_summary["frac_within_max_rms"] < 0.6:
            log(f"  超过门槛的帧较多：门槛没有自动放宽。按残差分布，中位加 3 倍稳健标准差是 {med + 3 * mad:.2f} px；"
                "见 README §4.7b 的分析（残差主要来自角点噪声、运动模糊和镜头畸变），需要时用 --board-max-rms-px 指定")
    dist_info = None
    try:
        dist_info = distortion_check(dets, estimator, inset_mm, log=log)
    except Exception as e:                    # 诊断失败不影响位姿
        dist_info = {"skipped": f"error: {e}"}
    if undistort:
        if not dist_info or "k1_only" not in dist_info:
            log("  --board-undistort：镜头畸变估计不出来，不去畸变")
        else:
            import cv2
            D = np.array([dist_info["k1_only"], 0.0, 0.0, 0.0, 0.0])
            estimator.dist = D
            solved = {}
            for k in indices:
                rec = records[k]
                if k not in det_by_k or len(det_by_k[k][1]) < min_markers:
                    continue
                fr = session.frames[k]
                T, rms = estimator.solve(det_by_k[k][0], det_by_k[k][1], *fr.intrinsics)
                reason = None
                if T is None or not np.isfinite(T).all() or rms is None or not np.isfinite(rms):
                    reason = "nonfinite_pose"
                elif rms > max_rms_px:
                    reason = "reprojection_rms_exceeded"
                else:
                    W = np.linalg.inv(T)
                    if W[2, 3] <= 0:
                        reason = "camera_below_board"
                    else:
                        W[:3, 3] /= 1000.0
                        solved[k] = W
                rec.update(reprojection_rms_px_pinhole=rec["reprojection_rms_px"], reprojection_rms_px=rms,
                           rejection_reason=reason, detected_T_cam_from_board_mm=T.tolist() if T is not None else None)
            for fr in session.frames:
                fr.undistort = D
                det = getattr(fr, "board_detection", None)
                if det is not None:
                    fx, fy, cx, cy = fr.intrinsics
                    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
                    fr.board_detection = ([cv2.undistortPoints(c.reshape(-1, 1, 2), K, D, P=K).reshape(4, 2) for c in det[0]], det[1])
            dist_info["applied"] = True
            dist_info["applied_model"] = "k1 only"
            rr = np.array([r["reprojection_rms_px"] for r in records.values() if r.get("reprojection_rms_px") is not None])
            dist_info.update(rms_median_after_px=float(np.median(rr)), n_within_max_rms_after=len(solved))
            log(f"  --board-undistort：按 k1 {D[0]:+.4f} 去畸变重解位姿，RMS 中位 {np.median(rr):.2f} px，不超过 {max_rms_px:g} px 的 "
                f"{len(solved)} 帧；之后读图先去畸变")
    if not solved:
        (out / "board_poses.json").write_text(json.dumps(
            {"status": "no_accepted_board_pose", "max_rms_px": max_rms_px, "marker_edge_inset_mm": inset_mm,
             "marker_edge_inset": inset_info, "rms_summary": rms_summary, "distortion_check": dist_info,
             "frames": list(records.values())}, ensure_ascii=False, indent=2), encoding="utf-8")
        raise ValueError("没有通过验收的板位姿，不能建立板坐标系；请核对板文件、遮挡、尺寸和清晰度")
    if bridge not in ("none", "arkit"):
        raise ValueError(f"bridge 只能是 none 或 arkit，不是 {bridge!r}")
    anchors = sorted(solved, key=lambda k: (session.frames[k].t_sec, k))
    first = anchors[0]
    # 只用第一张合格帧消掉两套世界坐标系的任意原点与方向，不用整段拟合消掉慢漂移。
    board_from_arkit = solved[first] @ np.linalg.inv(original[first])
    n_rejected = 0
    for k in indices:
        fr = session.frames[k]
        rec = records[k]
        rec["used_for_reconstruction"] = k in solved or bridge == "arkit"
        if k in solved:
            W = solved[k]
            rec.update(source="board", anchor_frame_index=fr.index, anchor_dt_sec=0.0)
        elif bridge == "arkit":
            near = min(anchors, key=lambda a: (abs(session.frames[a].t_sec - fr.t_sec), a))
            W = bridge_pose(solved[near], original[near], original[k])
            rec.update(source="arkit_bridged", anchor_frame_index=session.frames[near].index,
                       anchor_dt_sec=float(abs(session.frames[near].t_sec - fr.t_sec)))
        else:
            # 不补：这一帧不进入选帧与重建。位姿不换到板世界系（保持 ARKit 原值），记录里只留检测结果与拒绝原因。
            rec.update(source="rejected", anchor_frame_index=None, anchor_dt_sec=None)
            fr.board_rejected = True
            n_rejected += 1
            continue
        aligned = board_from_arkit @ original[k]
        delta = (aligned[:3, 3] - W[:3, 3]) * 1000.0
        rec["arkit_minus_board_translation_mm"] = delta.tolist()
        rec["arkit_minus_board_rotation_deg"] = rotation_deg(aligned[:3, :3] @ W[:3, :3].T)
        rec["T_board_from_cam_m"] = W.tolist()
        T = np.linalg.inv(W)
        T[:3, 3] *= 1000.0
        rec["T_cam_from_board_mm"] = T.tolist()
        fr.pose_arkit = W
    report = {"status": "ok", "board": board, "min_markers": min_markers, "max_rms_px": max_rms_px, "max_rms_rule": rms_rule, "undistort": bool(undistort),
              "marker_edge_inset_mm": inset_mm, "marker_edge_inset": inset_info, "rms_summary": rms_summary,
              "distortion_check": dist_info, "bridge": bridge,
              "n_board": len(solved), "n_arkit_bridged": (len(indices) - len(solved)) if bridge == "arkit" else 0,
              "n_rejected": n_rejected, "n_candidates": len(indices),
              "rejection_reasons": {reason: sum(1 for k in indices if k not in solved and records[k].get("rejection_reason") == reason)
                                    for reason in sorted({records[k].get("rejection_reason") or "unknown" for k in indices if k not in solved})},
              "accepted_session_offsets": sorted(int(k) for k in solved),
              "alignment_anchor_frame_index": session.frames[first].index,
              "T_board_from_arkit_m": board_from_arkit.tolist(),
              "drift_definition": "ARKit aligned at first accepted board frame minus board pose; translation in board axes; bridged frames are not independent drift measurements",
              "frames": [records[k] for k in indices]}
    (out / "board_poses.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_drift_plot(report, out / "arkit_board_drift.png")
    if any("inset_camera_shift_mm" in r for r in report["frames"]):
        write_inset_plot(report, out / "board_inset_effect.png")
    if bridge == "arkit":
        log(f"  板位姿 {len(solved)} 帧；ARKit 相对运动补 {len(indices) - len(solved)} 帧（--board-bridge arkit，对照）；原始文件未改")
    else:
        reasons = "，".join(f"{r} {n}" for r, n in report["rejection_reasons"].items()) or "无"
        log(f"  板位姿 {len(solved)} 帧；不合格 {n_rejected} 帧不补、不进入选帧与重建（--board-bridge none；原因：{reasons}）；原始文件未改")
    return report


def _solve_board_poses_v1(session, indices, board, out, max_rms_px=None, min_markers=4, compensate_inset=True,
                          undistort=False, bridge="none", log=print):
    """solve_board_poses 的 board_gate_v1 分支（2026-11-20）：判定与手机采集时完全相同（propscan/board_gate.py），
    合格的帧用同一次解出的位姿；不合格的帧按 bridge 处理（与旧做法相同）。报告的键与旧做法相同，另加 gate、gate_constants，
    rejection_reasons 按四种原因分开记（标记不够、PnP 失败、残差超门槛、相机在板下方）。"""
    from . import board_gate as BG
    if max_rms_px is not None or min_markers != BG.MIN_MARKERS or not compensate_inset:
        raise ValueError(f"{BG.NAME} 的门槛与向内偏差是固定的（{BG.MAX_RMS_PX} px、{BG.MIN_MARKERS} 个标记、{BG.INSET_MM} mm），"
                         "不能另给 --board-max-rms-px、--board-min-markers、--no-board-inset；要对照请用 --board-gate legacy")
    if undistort:
        raise ValueError(f"{BG.NAME} 不能与 --board-undistort 一起用（去畸变会改掉判定）；要对照请用 --board-gate legacy")
    if bridge not in ("none", "arkit"):
        raise ValueError(f"bridge 只能是 none 或 arkit，不是 {bridge!r}")
    estimator = BoardPoseEstimator(board, min_markers=BG.MIN_MARKERS)
    gate = BG.BoardGateV1(estimator)
    inset_mm = BG.INSET_MM
    inset_info = {"skipped": f"{BG.NAME}: fixed {BG.INSET_MM} mm"}
    max_rms_px = BG.MAX_RMS_PX
    log(f"  板位姿判定按 {BG.NAME}（与手机采集时相同）：1/{BG.DOWNSCALE} 缩小图检测、原图细化角点、向内偏差 {BG.INSET_MM} mm、"
        f"RMS 不超过 {BG.MAX_RMS_PX} px、至少 {BG.MIN_MARKERS} 个标记、相机在板上方")
    original = {k: session.frames[k].pose_arkit.copy() for k in indices}
    solved, records, dets = {}, {}, []
    for j, k in enumerate(indices):
        fr = session.frames[k]
        r = gate.evaluate(fr.read_gray(), *fr.intrinsics)
        T = r["T"]
        if r["ok"]:
            W = np.linalg.inv(T)
            W[:3, 3] /= 1000.0
            solved[k] = W
        records[k] = {"frame_index": fr.index, "session_offset": k, "t_sec": fr.t_sec,
                      "n_markers": r["n_markers"], "reprojection_rms_px": r["rms_px"], "rejection_reason": r["reason"],
                      "detected_T_cam_from_board_mm": T.tolist() if T is not None else None}
        if r["ids"]:
            dets.append({"ids": list(r["ids"]), "corners": r["corners"], "K": tuple(fr.intrinsics)})
            fr.board_detection = (r["corners"], list(r["ids"]))
        if (j + 1) % 25 == 0 or j + 1 == len(indices):
            log(f"  标记板检测 {j + 1}/{len(indices)}，通过 {len(solved)} 帧")
    rms_all = np.array([r["reprojection_rms_px"] for r in records.values() if r["reprojection_rms_px"] is not None])
    rms_summary = None
    rms_rule = f"{BG.NAME}: fixed {BG.MAX_RMS_PX} px"
    if len(rms_all):
        med = float(np.median(rms_all))
        mad = float(1.4826 * np.median(np.abs(rms_all - med)))
        rms_summary = {"rule": rms_rule, "n_solved": int(len(rms_all)), "median_px": med, "p10_px": float(np.percentile(rms_all, 10)),
                       "p90_px": float(np.percentile(rms_all, 90)), "robust_sd_px": mad,
                       "frac_within_max_rms": float(np.mean(rms_all <= max_rms_px))}
        log(f"  板位姿重投影 RMS：中位 {med:.2f} px（10% 到 90% 分位 {rms_summary['p10_px']:.2f} 到 {rms_summary['p90_px']:.2f}），"
            f"不超过 {max_rms_px:g} px 的 {int(np.sum(rms_all <= max_rms_px))}/{len(rms_all)} 帧")
    dist_info = None
    try:
        dist_info = distortion_check(dets, estimator, inset_mm, log=log)
    except Exception as e:                    # 诊断失败不影响位姿
        dist_info = {"skipped": f"error: {e}"}
    if not solved:
        (out / "board_poses.json").write_text(json.dumps(
            {"status": "no_accepted_board_pose", "gate": BG.NAME, "gate_constants": BG.constants(), "max_rms_px": max_rms_px,
             "marker_edge_inset_mm": inset_mm, "marker_edge_inset": inset_info, "rms_summary": rms_summary, "distortion_check": dist_info,
             "frames": list(records.values())}, ensure_ascii=False, indent=2), encoding="utf-8")
        raise ValueError("没有通过验收的板位姿，不能建立板坐标系；请核对板文件、遮挡、尺寸和清晰度")
    anchors = sorted(solved, key=lambda k: (session.frames[k].t_sec, k))
    first = anchors[0]
    board_from_arkit = solved[first] @ np.linalg.inv(original[first])
    n_rejected = 0
    for k in indices:
        fr = session.frames[k]
        rec = records[k]
        rec["used_for_reconstruction"] = k in solved or bridge == "arkit"
        if k in solved:
            W = solved[k]
            rec.update(source="board", anchor_frame_index=fr.index, anchor_dt_sec=0.0)
        elif bridge == "arkit":
            near = min(anchors, key=lambda a: (abs(session.frames[a].t_sec - fr.t_sec), a))
            W = bridge_pose(solved[near], original[near], original[k])
            rec.update(source="arkit_bridged", anchor_frame_index=session.frames[near].index,
                       anchor_dt_sec=float(abs(session.frames[near].t_sec - fr.t_sec)))
        else:
            rec.update(source="rejected", anchor_frame_index=None, anchor_dt_sec=None)
            fr.board_rejected = True
            n_rejected += 1
            continue
        aligned = board_from_arkit @ original[k]
        delta = (aligned[:3, 3] - W[:3, 3]) * 1000.0
        rec["arkit_minus_board_translation_mm"] = delta.tolist()
        rec["arkit_minus_board_rotation_deg"] = rotation_deg(aligned[:3, :3] @ W[:3, :3].T)
        rec["T_board_from_cam_m"] = W.tolist()
        T = np.linalg.inv(W)
        T[:3, 3] *= 1000.0
        rec["T_cam_from_board_mm"] = T.tolist()
        fr.pose_arkit = W
    reasons = {reason: sum(1 for k in indices if k not in solved and records[k].get("rejection_reason") == reason)
               for reason in BG.REASONS}
    report = {"status": "ok", "gate": BG.NAME, "gate_constants": BG.constants(), "board": board, "min_markers": BG.MIN_MARKERS,
              "max_rms_px": max_rms_px, "max_rms_rule": rms_rule, "undistort": False,
              "marker_edge_inset_mm": inset_mm, "marker_edge_inset": inset_info, "rms_summary": rms_summary,
              "distortion_check": dist_info, "bridge": bridge,
              "n_board": len(solved), "n_arkit_bridged": (len(indices) - len(solved)) if bridge == "arkit" else 0,
              "n_rejected": n_rejected, "n_candidates": len(indices),
              "rejection_reasons": reasons,
              "accepted_session_offsets": sorted(int(k) for k in solved),
              "alignment_anchor_frame_index": session.frames[first].index,
              "T_board_from_arkit_m": board_from_arkit.tolist(),
              "drift_definition": "ARKit aligned at first accepted board frame minus board pose; translation in board axes; bridged frames are not independent drift measurements",
              "frames": [records[k] for k in indices]}
    (out / "board_poses.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_drift_plot(report, out / "arkit_board_drift.png")
    text = "，".join(f"{r} {n}" for r, n in reasons.items())
    if bridge == "arkit":
        log(f"  板位姿 {len(solved)} 帧（{BG.NAME}）；ARKit 相对运动补 {len(indices) - len(solved)} 帧（--board-bridge arkit，对照；原因：{text}）")
    else:
        log(f"  板位姿 {len(solved)} 帧（{BG.NAME}）；不合格 {n_rejected} 帧不补、不进入选帧与重建（原因：{text}）；原始文件未改")
    return report


def mark_selected(report, selected_indices, out, chord_aligned=()):
    """chord_aligned：两遍法后加的贴弦帧（session 下标），另记 chord_aligned = true，也算 selected_for_reconstruction。"""
    selected = set(selected_indices)
    extra = set(chord_aligned)
    for row in report["frames"]:
        row["selected_for_reconstruction"] = row["session_offset"] in selected or row["session_offset"] in extra
        if extra:
            row["chord_aligned"] = row["session_offset"] in extra
    (Path(out) / "board_poses.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def write_drift_plot(report, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in report["frames"] if "arkit_minus_board_translation_mm" in r]     # 不补的帧（source = rejected）没有差值
    t = np.array([r["t_sec"] for r in rows])
    t -= min(t)
    direct = np.array([r["source"] == "board" for r in rows])
    delta = np.array([r["arkit_minus_board_translation_mm"] for r in rows])
    angle = np.array([r["arkit_minus_board_rotation_deg"] for r in rows])
    fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True, constrained_layout=True)
    for i, ax in enumerate(axes):
        values = delta[:, i] if i < 3 else angle
        ax.plot(t[direct], values[direct], ".", label="board detected")
        ax.plot(t[~direct], values[~direct], "x", color="0.65", label="ARKit bridge (not independent)")
        ax.set_ylabel(("XYZ"[i] + " (mm)") if i < 3 else "angle (deg)")
        ax.grid(alpha=0.3)
    axes[0].legend()
    axes[0].set_title("ARKit minus board pose; aligned at first accepted board frame")
    axes[-1].set_xlabel("Time from first candidate frame (s)")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_inset_plot(report, path):
    """补偿标记向内偏差前后：重投影 RMS、相机中心的距离、相对转角，按时间画。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in report["frames"] if "inset_camera_shift_mm" in r]
    t = np.array([r["t_sec"] for r in rows])
    t -= t.min()
    rms1 = np.array([r["reprojection_rms_px"] for r in rows])
    rms0 = np.array([r["reprojection_rms_px_uncompensated"] for r in rows])
    shift = np.array([r["inset_camera_shift_mm"] for r in rows])
    rot = np.array([r["inset_rotation_change_deg"] for r in rows])
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, constrained_layout=True)
    axes[0].plot(t, rms0, ".", color="0.6", label=f"nominal corners (median {np.median(rms0):.2f} px)")
    axes[0].plot(t, rms1, ".", color="C0", label=f"inset {report['marker_edge_inset_mm']:.3f} mm compensated (median {np.median(rms1):.2f} px)")
    axes[0].axhline(report["max_rms_px"], color="C3", lw=1, label=f"threshold {report['max_rms_px']:g} px")
    top = max(3.0 * report["max_rms_px"], 1.2 * float(np.percentile(np.r_[rms0, rms1], 95)))
    n_clip = int(np.sum(np.r_[rms0, rms1] > top))
    axes[0].set_ylim(0, top)
    axes[0].set_ylabel("reprojection RMS (px)")
    if n_clip:
        axes[0].set_title(f"{n_clip} points above {top:.1f} px not shown", fontsize=9)
    axes[0].legend(fontsize=8)
    axes[1].plot(t, shift, ".", color="C1")
    axes[1].set_ylabel("camera centre shift (mm)")
    axes[1].set_title(f"compensated minus nominal: median {np.median(shift):.2f} mm, max {shift.max():.2f} mm", fontsize=9)
    axes[2].plot(t, rot, ".", color="C2")
    axes[2].set_ylabel("rotation change (deg)")
    axes[2].set_title(f"median {np.median(rot):.3f} deg, max {rot.max():.3f} deg", fontsize=9)
    axes[-1].set_xlabel("Time from first candidate frame (s)")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.savefig(path, dpi=150)
    plt.close(fig)
