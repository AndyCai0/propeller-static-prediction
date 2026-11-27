#!/usr/bin/env python3
"""把一份桌面模式会话导出成手机端实时提示算法的回放数据，给 Core/Tests/run_guide_replay.sh 用。

用途：实时提示（找桨、桌面高度、视角覆盖）的核心代码在 Core/Sources/CaptureGuide.swift，两端共用。
没有真机时，用录好的帧在 Mac 上按时间顺序回放，并与本流水线（tabletop.py）在同一份数据上的结果比较。

输出目录里：
  frames.json      每帧的原始 ARKit 位姿（列主序 16 个数）、内参、时间、估计运动模糊、是否追踪正常
  rgb.bin          每帧 320 像素宽的彩色小图，uint8 RGB，行主序
  sat0.bin         第 0 帧按 OpenCV 算出的饱和度，用来核对 Swift 端的饱和度公式
  depth.bin / conf.bin   每帧深度（float32 米）与置信度（uint8）
  reference.json   本流水线的桌面平面、桨的位置与覆盖统计
  board_anchors.json  （--board-anchors，2026-10-04）每帧的 ArUco 板位姿，做法与手机端 BoardAnchorSolver 相同：原图灰度缩到 1/4
                   （每 4×4 个像素取平均），检测标记、IPPE 加迭代 PnP，不补偿标记向内偏差；换到这一帧的 ARKit 世界系，
                   记板原点、板 x 轴与法向（米）、标记数、重投影 RMS（折算到原图像素）。回放 run_guide_replay.sh --board-anchors 用它重新锚定

用法：python3 tools/dump_guide_testdata.py <会话目录> --out <输出目录> [--every 1] [--board-anchors [--anchors-only]]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from propscan.session import Session  # noqa: E402
from propscan import tabletop as TT  # noqa: E402

GRID_W = 320
ANCHOR_FACTOR = 4


def write_board_anchors(sess, ks, out, factor=ANCHOR_FACTOR):
    """每帧在 1/factor 的灰度图上解 ArUco 板位姿（与手机端 BoardAnchorSolver 相同），写 board_anchors.json。"""
    from propscan.board import BoardPoseEstimator
    est = BoardPoseEstimator(sess.meta["board"], min_markers=4)
    rows = []
    for j, k in enumerate(ks):
        fr = sess.frames[k]
        if fr.pose_arkit is None:
            continue
        g = fr.read_gray()
        h, w = g.shape[:2]
        small = cv2.resize(g, (w // factor, h // factor), interpolation=cv2.INTER_AREA)
        s = 1.0 / factor
        fx, fy, cx, cy = fr.intrinsics
        T, n, rms = est.estimate(small, fx * s, fy * s, (cx + 0.5) * s - 0.5, (cy + 0.5) * s - 0.5)
        if T is None:
            continue
        Tb = T.copy()
        Tb[:3, 3] /= 1000.0
        W = fr.pose_arkit @ Tb            # 板 → 世界（pose_arkit 已是 OpenCV 相机轴到 ARKit 世界）
        rows.append({"source_index": fr.index, "t": fr.t_sec, "origin": W[:3, 3].tolist(), "x_axis": W[:3, 0].tolist(),
                     "normal": W[:3, 2].tolist(), "markers": int(n), "rms_px": float(rms) * factor})
        if (j + 1) % 200 == 0:
            print(f"  板位姿 {j + 1}/{len(ks)}，解出 {len(rows)}")
    (out / "board_anchors.json").write_text(json.dumps(rows))
    print(f"板位姿：{len(ks)} 帧里解出 {len(rows)} 帧，写到 {out / 'board_anchors.json'}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--prop-model", default=None)
    ap.add_argument("--board-anchors", action="store_true", help="另写每帧的 ArUco 板位姿（重新锚定的回放用）")
    ap.add_argument("--anchors-only", action="store_true", help="只写 board_anchors.json（输出目录里已有其余回放数据）")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sess = Session(args.session)
    if args.anchors_only:
        ks = [k for k in range(0, len(sess.frames), args.every) if min(sess.frames[k].depth_size) > 0]
        write_board_anchors(sess, ks, out)
        return 0
    raw_info = TT.load_raw_info(sess)
    ok = TT.tracked_frames(sess, raw_info)
    ok_set = set(ok)

    depth_med = []
    for fr in sess.frames[::max(1, len(sess.frames) // 20)]:
        d = fr.read_depth()
        if (d > 0).any():
            depth_med.append(float(np.median(d[d > 0])) * 1000.0)
    dist = float(np.median(depth_med)) if depth_med else 250.0
    blur = TT.estimate_blur_px(sess, raw_info, dist)

    # 本流水线的结果
    n, p0, plane_info = TT.fit_table_plane(sess, ok)
    centre = TT.attention_point(sess, ok, n, p0)
    sharp_first = sorted(ok, key=lambda k: blur[k])[:max(60, len(ok) // 3)]
    model = args.prop_model or sess.meta.get("prop_model", "")
    m = re.search(r"(\d+(?:\.\d+)?)\s*[xX×]", model or "")
    R_nom = float(m.group(1)) * 25.4 / 2 if m else None
    loc = TT.locate_prop(sess, sorted(sharp_first)[::max(1, len(sharp_first) // 40)], n, p0, centre, R_nominal_mm=R_nom)
    if loc is None:
        # 流水线没有找到桨：照样导出帧，回放只列出手机端算法自己的结果，不做对照。
        print("本流水线没有找到桨，只导出帧，不给对照")
        ref = {"table_normal_world": n.tolist(), "table_point_world_m": (p0 / 1000.0).tolist(), "plane": plane_info,
               "R_nominal_m": None if R_nom is None else R_nom / 1000.0, "no_reference": True}
    else:
        R_cov = R_nom or loc["R_est_mm"]
        T_tw = TT.table_frame(n, loc["centre_world"], x_hint=loc["span_dir_world"])
        ref = {"table_normal_world": n.tolist(), "table_point_world_m": (p0 / 1000.0).tolist(), "plane": plane_info,
               "centre_world_m": (loc["centre_world"] / 1000.0).tolist(), "span_dir_world": loc["span_dir_world"].tolist(),
               "R_est_m": loc["R_est_mm"] / 1000.0, "R_nominal_m": None if R_nom is None else R_nom / 1000.0,
               "n_frames_located": loc["n_frames"],
               "coverage_blur5": TT.coverage_report(sess, ok, blur, T_tw, R_cov, max_blur_px=5.0),
               "coverage_no_blur_limit": TT.coverage_report(sess, ok, blur, T_tw, R_cov, max_blur_px=None)}

    frames = []
    # 没有深度的帧（实时采集开头几帧 ARKit 还没给出深度）不导出：回放数据里每帧的深度大小要相同。
    ks = [k for k in range(0, len(sess.frames), args.every) if min(sess.frames[k].depth_size) > 0]
    with open(out / "rgb.bin", "wb") as f_rgb, open(out / "depth.bin", "wb") as f_d, open(out / "conf.bin", "wb") as f_c:
        for j, k in enumerate(ks):
            fr = sess.frames[k]
            img = cv2.imread(str(fr.stem.with_suffix(".jpg")), cv2.IMREAD_COLOR)
            w, h = fr.rgb_size
            gh = int(round(GRID_W * h / w))
            small = cv2.resize(img, (GRID_W, gh), interpolation=cv2.INTER_AREA)
            f_rgb.write(cv2.cvtColor(small, cv2.COLOR_BGR2RGB).tobytes())
            if j == 0:
                cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[..., 1].tofile(str(out / "sat0.bin"))
            f_d.write(fr.read_depth().astype("<f4").tobytes())
            conf = fr.read_conf()
            f_c.write((conf if conf is not None else np.full(fr.depth_size[::-1], 2, np.uint8)).tobytes())
            head = json.loads(fr.json_path.read_text())
            frames.append({"index": fr.index, "t": fr.t_sec, "pose": head.get("pose_arkit"), "K": list(fr.intrinsics),
                           "rgb_size": list(fr.rgb_size), "depth_size": list(fr.depth_size), "grid": [GRID_W, gh],
                           "tracked": k in ok_set, "blur_px": None if not np.isfinite(blur[k]) else float(blur[k])})
            if (j + 1) % 100 == 0:
                print(f"  {j + 1}/{len(ks)}")
    (out / "frames.json").write_text(json.dumps(frames))
    (out / "reference.json").write_text(json.dumps(ref, ensure_ascii=False, indent=1))
    if args.board_anchors and sess.meta.get("board"):
        write_board_anchors(sess, ks, out)
    print(f"写出 {len(frames)} 帧到 {out}")
    if ref.get("no_reference"):
        return 0
    for line in TT.coverage_lines(ref["coverage_no_blur_limit"]):
        print("  不按模糊筛选：" + line)
    for line in TT.coverage_lines(ref["coverage_blur5"]):
        print("  模糊不超过 5 像素：" + line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
