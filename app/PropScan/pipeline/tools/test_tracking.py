#!/usr/bin/env python3
"""检验 propscan/track.py 的收敛范围：拿一个已经重建过的会话，把已知位姿人为扰动后当初值，看深度配准能不能拉回来。

扰动量对应"相邻帧之间的运动"：10 fps 手持绕行时约 1–2°、1–2 cm。这里试三档。
只说明初值在这个范围内时配准能收敛到什么程度；没有在连续的真实序列上运行过整个补位姿流程。

用法：test_tracking.py <session_dir> <pipeline_out_dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from propscan.session import Session  # noqa: E402
from propscan import geometry as G  # noqa: E402
from propscan.track import track_frame, baseline_rmse  # noqa: E402


def main():
    sess = Session(sys.argv[1])
    out = Path(sys.argv[2])
    poses = {p["index"]: p["T_cam_from_board"] for p in json.loads((out / "poses_refined.json").read_text())}
    mesh = o3d.io.read_triangle_mesh(str(out / "mesh_board_frame.ply"))
    mesh.compute_vertex_normals()
    target = o3d.geometry.PointCloud(mesh.vertices)
    target.normals = mesh.vertex_normals
    target = target.voxel_down_sample(1.0)
    box_min, box_max = G.fuse_box(dict(G.DEFAULT_FIXTURE))
    conf_min = 2 if sess.route == "rear" else 0
    rng = np.random.default_rng(7)
    ok_all = True
    board_T = [None if poses.get(fr.index) is None else np.array(poses[fr.index]) for fr in sess.frames]
    base = baseline_rmse(sess, board_T, target, box_min, box_max, conf_min)
    line = 1.3 * base
    print(f"已有位姿帧的配准残差中位 {base:.3f} mm，接受线 {line:.3f} mm")
    for rot_deg, shift_mm in ((1.0, 5.0), (2.0, 10.0), (4.0, 20.0)):
        errs = []
        for k in range(0, len(sess.frames), 3):
            fr = sess.frames[k]
            T_true = poses.get(fr.index)
            if T_true is None:
                continue
            T_true = np.array(T_true)
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            Rp, _ = cv2.Rodrigues(axis * np.radians(rot_deg))
            d = rng.normal(size=3)
            d *= shift_mm / np.linalg.norm(d)
            P = np.eye(4)
            P[:3, :3] = Rp
            P[:3, 3] = d
            T_init = P @ T_true                       # 在相机系里扰动
            T, rec = track_frame(fr, T_init, target, box_min, box_max, conf_min)
            if T is None:
                errs.append((np.inf, np.inf, 0.0, np.inf))
                continue
            dR = T[:3, :3] @ T_true[:3, :3].T
            ang = np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
            cT = -T[:3, :3].T @ T[:3, 3]
            c0 = -T_true[:3, :3].T @ T_true[:3, 3]
            errs.append((float(ang), float(np.linalg.norm(cT - c0)), rec["fitness"], rec["rmse_mm"]))
        e = np.array(errs)
        good = (e[:, 0] < 0.2) & (e[:, 1] < 1.0)
        accepted = (e[:, 3] <= line) & (e[:, 2] >= 0.6)
        wrong_accepted = int((accepted & ~good).sum())
        print(f"扰动 {rot_deg:.0f}° / {shift_mm:.0f} mm：{len(e)} 帧，收敛到正确位姿 {int(good.sum())} 帧，按接受线收下 {int(accepted.sum())} 帧，"
              f"其中收错 {wrong_accepted} 帧；收下的帧转角误差最大 {e[accepted, 0].max() if accepted.any() else float('nan'):.3f}°，"
              f"相机位置误差最大 {e[accepted, 1].max() if accepted.any() else float('nan'):.3f} mm")
        if wrong_accepted > 0 or (rot_deg <= 2.0 and accepted.mean() < 0.6):
            ok_all = False
    print("TRACKING TEST", "PASS" if ok_all else "FAIL", "（判据：三档都不收错位姿；1° 与 2° 两档各收下六成以上的帧）")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
