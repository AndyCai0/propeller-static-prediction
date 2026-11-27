#!/usr/bin/env python3
"""把一个会话的彩色帧和已解出的位姿导出成 COLMAP 的已知位姿模型，供照片方法对照。

为什么要这样导出：摄影测量在单色物体上最先失败的是"靠特征点求相机位姿"这一步。这里位姿来自标记板与 ICP 精修，
COLMAP 不需要再求位姿，只做三角化与稠密重建。稠密匹配在没有纹理的桨面上仍然会弱，所以要拿画网格与不画网格的
两个会话分别导出来比较。

输出目录：
  images/NNNNNN.jpg          彩色帧（复制）
  masks/NNNNNN.jpg.png       可选，轮廓法的物体掩码（白 = 参与匹配），COLMAP 的 --ImageReader.mask_path 用
  sparse/0/cameras.txt       每帧一个 PINHOLE 相机（ARKit 每帧内参略有不同）
  sparse/0/images.txt        位姿：世界系 = 标记板坐标系，单位 mm；COLMAP 约定世界→相机
  sparse/0/points3D.txt      空
  NEXT_STEPS.txt             接下来的命令

COLMAP 的 patch_match_stereo 需要 CUDA，这台 Mac 上不能运行；Mac 上的稠密重建用 OpenMVS（CPU 可用）。
本机没有安装 COLMAP 与 OpenMVS，导出的文件只核对过格式，后续命令没有运行过。

用法：export_colmap.py <session_dir> <pipeline_out_dir> <dest_dir> [--masks] [--max-frames 120]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from propscan.session import Session  # noqa: E402


def rot_to_quat(R):
    """3x3 → (qw, qx, qy, qz)，Hamilton 约定，COLMAP 用的就是这个。"""
    m00, m01, m02 = R[0]
    m10, m11, m12 = R[1]
    m20, m21, m22 = R[2]
    K = np.array([[m00 - m11 - m22, 0, 0, 0],
                  [m01 + m10, m11 - m00 - m22, 0, 0],
                  [m02 + m20, m12 + m21, m22 - m00 - m11, 0],
                  [m21 - m12, m02 - m20, m10 - m01, m00 + m11 + m22]]) / 3.0
    w, v = np.linalg.eigh(K)
    q = v[[3, 0, 1, 2], np.argmax(w)]
    return q if q[0] >= 0 else -q


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session_dir")
    ap.add_argument("pipeline_out")
    ap.add_argument("dest")
    ap.add_argument("--masks", action="store_true", help="同时导出轮廓法的物体掩码（需要 mesh_board_frame.ply）")
    ap.add_argument("--max-frames", type=int, default=120)
    args = ap.parse_args(argv)

    sess = Session(args.session_dir)
    out = Path(args.pipeline_out)
    pose_file = out / "poses_refined.json"
    if not pose_file.exists():
        pose_file = out / "poses.json"
    poses = {p["index"]: p.get("T_cam_from_board") for p in json.loads(pose_file.read_text())}
    idx = [k for k, fr in enumerate(sess.frames) if poses.get(fr.index) is not None]
    if len(idx) > args.max_frames:
        step = len(idx) / args.max_frames
        idx = [idx[int(i * step)] for i in range(args.max_frames)]
    if not idx:
        print("没有带位姿的帧")
        return 2

    dest = Path(args.dest)
    (dest / "images").mkdir(parents=True, exist_ok=True)
    (dest / "sparse" / "0").mkdir(parents=True, exist_ok=True)

    masks = {}
    if args.masks:
        import open3d as o3d
        from propscan import silhouette as SIL
        mesh_b = o3d.io.read_triangle_mesh(str(out / "mesh_board_frame.ply"))
        board_T = [None] * len(sess.frames)
        for k in idx:
            board_T[k] = np.array(poses[sess.frames[k].index])
        views = SIL.prepare_views(sess, board_T, mesh_b, max_frames=len(idx), keep_masks=True)
        masks = {v["k"]: v["mask"] for v in views}
        (dest / "masks").mkdir(exist_ok=True)

    cams, imgs = [], []
    for n, k in enumerate(idx, start=1):
        fr = sess.frames[k]
        name = f"{fr.index:06d}.jpg"
        shutil.copyfile(fr.stem.with_suffix(".jpg"), dest / "images" / name)
        fx, fy, cx, cy = fr.intrinsics
        w, h = fr.rgb_size
        # COLMAP 的主点以图像左上角为原点、像素中心在 +0.5；本项目内参按像素中心在整数坐标，所以加 0.5
        cams.append(f"{n} PINHOLE {w} {h} {fx:.6f} {fy:.6f} {cx + 0.5:.6f} {cy + 0.5:.6f}")
        T = np.array(poses[fr.index], dtype=np.float64)
        q = rot_to_quat(T[:3, :3])
        t = T[:3, 3]
        imgs.append(f"{n} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f} {t[0]:.6f} {t[1]:.6f} {t[2]:.6f} {n} {name}\n")
        if k in masks:
            cv2.imwrite(str(dest / "masks" / (name + ".png")), masks[k] * 255)
    (dest / "sparse" / "0" / "cameras.txt").write_text("# Camera list: CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]\n" + "\n".join(cams) + "\n")
    (dest / "sparse" / "0" / "images.txt").write_text(
        "# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME, then an empty POINTS2D line\n" + "\n".join(imgs) + "\n")
    (dest / "sparse" / "0" / "points3D.txt").write_text("")
    mask_opt = " --ImageReader.mask_path masks" if masks else ""
    (dest / "NEXT_STEPS.txt").write_text(f"""已导出 {len(idx)} 帧。世界系 = 标记板坐标系（mm）。以下命令没有在本机运行过（本机未安装 COLMAP 与 OpenMVS）。

cd {dest}
colmap feature_extractor --database_path db.db --image_path images{mask_opt}
colmap exhaustive_matcher --database_path db.db
# 注意：feature_extractor 会给图像重新编号。point_triangulator 要求 sparse/0/images.txt 里的 IMAGE_ID 与数据库一致，
# 两者都按文件名顺序从 1 编号，通常一致；不一致时按 COLMAP 文档 "Reconstruct sparse/dense model from known camera poses" 调整。
colmap point_triangulator --database_path db.db --image_path images --input_path sparse/0 --output_path sparse/tri
# 有 CUDA 的机器：
colmap image_undistorter --image_path images --input_path sparse/tri --output_path dense
colmap patch_match_stereo --workspace_path dense
colmap stereo_fusion --workspace_path dense --output_path dense/fused.ply
# 这台 Mac（无 CUDA）：用 OpenMVS
InterfaceCOLMAP -i . -o scene.mvs --image-folder images
DensifyPointCloud scene.mvs
ReconstructMesh scene_dense.mvs
# 得到的网格仍在标记板坐标系里，回到流水线取截面：
{Path(__file__).resolve().parent}/sections_from_mesh.py <网格文件> --pipeline-out {out} --frame board --label colmap
""")
    print(f"导出 {len(idx)} 帧到 {dest}" + ("（含掩码）" if masks else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
