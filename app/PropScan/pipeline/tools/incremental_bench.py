#!/usr/bin/env python3
"""逐帧用时的单独测量（incremental_reconstruct.py 的配套工具）：在机器空闲时，对一小批帧逐项计时。

几何（桨坐标系、桨高、支撑物半径、选中的帧）取自一次增量运行的最后一次输出（<run>/timeline.jsonl 与 <run>/final/compare.json），
各步调用与增量原型相同的 propscan 函数。量的项：
  帧头解析、4K 灰度图解码、ArUco 检测、PnP、深度中位数（每帧都做）；
  找桨取点（四分之一分辨率板判据）、求桨高的板判据掩码（全分辨率）、Vision 分割（单张调用与 24 张一批）、
  逐帧掩码（板判据 + 连通块，Vision 结果已有）、裁剪范围里的带符号距离图（选中的视角）。
Vision 另把一次调用拆成：写裁剪图 JPEG、小程序运行（含启动与模型加载）、读回 PNG。

用法：
  incremental_bench.py <session_dir> --run <增量输出目录> --out <json> [--n 20]
环境变量 PROPSCAN_CV_THREADS=default 时 OpenCV 用默认并行（GCD），否则单线程（与增量原型相同）。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import incremental_reconstruct as IR  # noqa: E402  （导入时按环境变量设 OpenCV 线程）
from propscan.session import Session  # noqa: E402
from propscan import tabletop as TT  # noqa: E402
from propscan import board_mask as BM  # noqa: E402
from propscan import visionmask as VM  # noqa: E402
from propscan import silhouette as SIL  # noqa: E402
from propscan.board import BoardPoseEstimator  # noqa: E402

ORIG_READ = TT.read_bgr.__wrapped__
ORIG_SEG = VM.segment.__wrapped__
ORIG_SDF = SIL.signed_distance_px.__wrapped__


def stats(ms):
    a = np.array(ms, float)
    return {"n": len(a), "mean_ms": float(a.mean()), "median_ms": float(np.median(a)), "p95_ms": float(np.percentile(a, 95)),
            "max_ms": float(a.max())}


def tick():
    return time.perf_counter()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("session_dir")
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--server", default=None, help="incremental_vision_server.swift 编译出的可执行文件；给了就另量常驻小程序")
    a = ap.parse_args(argv)
    run = Path(a.run)
    TT.read_bgr = ORIG_READ
    VM.segment = ORIG_SEG
    SIL.signed_distance_px = ORIG_SDF
    tl = [json.loads(l) for l in open(run / "timeline.jsonl")]
    last = [r for r in tl if r.get("summary") and not r.get("strict")][-1]
    comp = json.loads((run / "final" / "compare.json").read_text())
    board = json.loads((run / "board_from_meta.json").read_text())
    sess = Session(a.session_dir)
    T_tw2 = np.array(last["T_tw2"])
    T_wt = np.linalg.inv(T_tw2)
    inset = last["inset_mm"]
    R_est = last["locate"]["R_est_mm"]
    R_nom = comp["meta"]["diameter_nominal_in"] * 25.4 / 2
    sup = comp["meta"]["support"]
    support = None if sup is None else {"radius_mm": sup["radius_mm"], "z_top_mm": sup["z_top_mm"], "z_bottom_mm": sup["z_bottom_mm"], "forced": False}
    sel = [r["index"] for r in json.loads((run / "final" / "tabletop_masks.json").read_text())]
    by_index = {fr.index: k for k, fr in enumerate(sess.frames)}
    ks = [by_index[i] for i in sel][:: max(1, len(sel) // a.n)][: a.n]
    ks_all = [by_index[i] for i in sel]
    est = BoardPoseEstimator(board, min_markers=4)
    est.set_inset(inset)
    scene = BM.BoardScene(board)
    TT.BOARD_MASKER = BM.BoardMasker(scene, inset_mm=inset)
    res = {"cv_threads": cv2.getNumThreads(), "cv_threads_note": IR.CV_THREADS_NOTE, "n_frames": len(ks),
           "frames": [sess.frames[k].index for k in ks]}
    load = os.getloadavg()
    res["loadavg_start"] = load
    T = {k: [] for k in ("header_json", "read_gray_4k", "aruco_detect", "pnp", "depth_median", "read_bgr_4k", "prop_picks_quarter",
                         "board_masks_height_full", "colour_views_one_frame", "board_masker_in_colour_views", "sdf_crop",
                         "vision_1crop_call", "vision_jpeg_write", "vision_tool_run_1", "vision_png_read")}
    # ---- 每帧都做的几步（只用检出标记够 4 个的帧：选中的帧里有少数是按 ARKit 相对运动补位姿的，这里要从板解位姿）
    used = []
    for k in ks + [x for x in ks_all if x not in ks]:
        if len(used) >= len(ks):
            break
        fr = sess.frames[k]
        t = tick(); json.loads(fr.json_path.read_text()); T["header_json"].append(1000 * (tick() - t))
        t = tick(); g = fr.read_gray(); T["read_gray_4k"].append(1000 * (tick() - t))
        t = tick(); c, ids = est.detect(g); T["aruco_detect"].append(1000 * (tick() - t))
        if len(ids) < 4:
            continue
        used.append(k)
        t = tick()
        Tcb, rms = est.solve(c, ids, *fr.intrinsics)
        T["pnp"].append(1000 * (tick() - t))
        t = tick(); d = fr.read_depth(); float(np.median(d[d > 0])); T["depth_median"].append(1000 * (tick() - t))
        W = np.linalg.inv(Tcb)
        W[:3, 3] /= 1000.0
        fr.pose_arkit = W                                  # 板世界系位姿（只在内存里改）
        fr.board_detection = (c, list(ids))
        t = tick(); ORIG_READ(fr); T["read_bgr_4k"].append(1000 * (tick() - t))
    ks = used
    res["frames"] = [sess.frames[k].index for k in ks]
    n, p0 = np.array([0.0, 0.0, 1.0]), np.zeros(3)
    centre = np.array(last["locate"]["centre_world"])
    # ---- 找桨取点（四分之一分辨率）
    TT.SPLIT_METHOD = "board"
    for k in ks:
        t = tick(); TT.prop_picks(sess, [k], n, p0, centre); T["prop_picks_quarter"].append(1000 * (tick() - t))
    TT.SPLIT_METHOD = "auto"
    # ---- 求桨高的板判据掩码（与 height_by_masks 相同的范围：长圆形上下各 70 mm）
    h0 = last["height"]["h_cons"]
    loc_c = np.array(last["locate"]["centre_world"])
    T_probe = TT.table_frame(n, loc_c, x_hint=T_tw2[0, :3])
    poly = TT.capsule_polygon(R_nom + 45.0, 0.18 * R_nom + 55.0)
    hl = loc_c @ n
    rings = [np.concatenate([poly, np.full((len(poly), 1), z)], axis=1) for z in (h0 - hl - 70.0, h0 - hl + 70.0)]
    Tpw = np.linalg.inv(T_probe)
    ring_h = np.concatenate(rings) @ Tpw[:3, :3].T + Tpw[:3, 3]
    hub_h = np.array([[0.0, 0.0, h0 - hl]]) @ Tpw[:3, :3].T + Tpw[:3, 3]
    for k in ks:
        t = tick(); TT._board_masks(sess, [k], ring_h, hub_h, margin=40, log=IR.quiet); T["board_masks_height_full"].append(1000 * (tick() - t))
    # ---- Vision：单张一次调用 vs 24 张一批；再把单张调用拆开
    R_cov = R_nom
    z_mid = IR.PLANE_BELOW if support is not None else 6.0
    vpoly = TT.capsule_polygon(R_cov + 20.0, 0.16 * R_cov + 20.0)
    vring_w = np.concatenate([np.concatenate([vpoly, np.full((len(vpoly), 1), z)], axis=1) for z in (z_mid - 20, z_mid + 20)]) @ T_wt[:3, :3].T + T_wt[:3, 3]
    hub_w = np.array([[0.0, 0.0, z_mid]]) @ T_wt[:3, :3].T + T_wt[:3, 3]
    crops = {}
    for k in ks:
        fr = sess.frames[k]
        w, h = fr.rgb_size
        img = ORIG_READ(fr)
        T_cw = TT.cam_from_world(fr)
        uv, z = TT._project(vring_w, T_cw, fr.intrinsics)
        huv, _ = TT._project(hub_w, T_cw, fr.intrinsics)
        x0, y0 = max(0, int(uv[:, 0].min()) - 20), max(0, int(uv[:, 1].min()) - 20)
        x1, y1 = min(w, int(uv[:, 0].max()) + 20), min(h, int(uv[:, 1].max()) + 20)
        crops[f"{k:06d}"] = (img[y0:y1, x0:x1], (huv[0, 0] - x0, huv[0, 1] - y0))
    res["vision_crop_px_mean"] = float(np.mean([c[0].shape[0] * c[0].shape[1] for c in crops.values()]))
    VM.build_tool(print)
    for name, cr in crops.items():
        t = tick(); ORIG_SEG({name: cr}, log=print); T["vision_1crop_call"].append(1000 * (tick() - t))
    names = list(crops)
    batch_ms = []
    for c0 in range(0, len(names), 24):
        sub = {nm: crops[nm] for nm in names[c0:c0 + 24]}
        t = tick(); ORIG_SEG(sub, log=print); batch_ms.append((1000 * (tick() - t), len(sub)))
    res["vision_batch_call"] = {"calls": [{"ms": m, "n_crops": nn} for m, nn in batch_ms],
                                "per_crop_ms": float(sum(m for m, _ in batch_ms) / sum(nn for _, nn in batch_ms))}
    tool = str(VM.build_tool(print))
    for name, (img, hub) in list(crops.items())[: min(10, len(crops))]:
        with tempfile.TemporaryDirectory(prefix="propscan_bench_") as tmp:
            din, dout = Path(tmp) / "in", Path(tmp) / "out"
            din.mkdir()
            dout.mkdir()
            t = tick()
            cv2.imwrite(str(din / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 97])
            (din / "crops.json").write_text(json.dumps({name: {"w": int(img.shape[1]), "h": int(img.shape[0]), "hub": [float(hub[0]), float(hub[1])]}}))
            T["vision_jpeg_write"].append(1000 * (tick() - t))
            t = tick(); subprocess.run([tool, str(din), str(dout)], capture_output=True, text=True); T["vision_tool_run_1"].append(1000 * (tick() - t))
            t = tick(); cv2.imread(str(dout / f"{name}.png"), cv2.IMREAD_GRAYSCALE); T["vision_png_read"].append(1000 * (tick() - t))
    # 小程序只启动、不处理图（空的 crops.json）：进程启动与 Vision 框架加载之外的开销下限
    empty = []
    for _ in range(5):
        with tempfile.TemporaryDirectory(prefix="propscan_bench_") as tmp:
            din, dout = Path(tmp) / "in", Path(tmp) / "out"
            din.mkdir()
            dout.mkdir()
            (din / "crops.json").write_text("{}")
            t = tick(); subprocess.run([tool, str(din), str(dout)], capture_output=True, text=True); empty.append(1000 * (tick() - t))
    res["vision_tool_empty_run"] = stats(empty)
    # 常驻小程序（incremental_vision_server.swift，编译到 --server 给的路径）：只启动一次，逐张送图
    if a.server and Path(a.server).exists():
        with tempfile.TemporaryDirectory(prefix="propscan_bench_srv_") as tmp:
            t = tick()
            p = subprocess.Popen([a.server], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
            start_ms = 1000 * (tick() - t)
            wall, inner, same = [], [], []
            ref_soft = {}
            for c0 in range(0, len(names), 24):
                s_, _ = ORIG_SEG({nm: crops[nm] for nm in names[c0:c0 + 24]}, log=print)
                ref_soft.update(s_)
            for i, (name, (img, hub)) in enumerate(crops.items()):
                t = tick()
                jp, pn = Path(tmp) / f"{name}.jpg", Path(tmp) / f"{name}.png"
                cv2.imwrite(str(jp), img, [cv2.IMWRITE_JPEG_QUALITY, 97])
                p.stdin.write(json.dumps({"name": name, "jpg": str(jp), "png": str(pn), "w": float(img.shape[1]), "h": float(img.shape[0]),
                                          "hub": [float(hub[0]), float(hub[1])]}) + "\n")
                p.stdin.flush()
                r = json.loads(p.stdout.readline())
                m = cv2.imread(str(pn), cv2.IMREAD_GRAYSCALE) if r.get("ok") else None
                wall.append(1000 * (tick() - t))
                inner.append(r.get("ms", float("nan")))
                if m is not None and name in ref_soft:
                    same.append(bool(np.array_equal(m, ref_soft[name])))
            p.stdin.write("\n")
            p.stdin.flush()
            p.wait(timeout=30)
        res["vision_server"] = {"start_ms": start_ms, "first_request_wall_ms": wall[0], "wall_after_first": stats(wall[1:]) if len(wall) > 1 else None,
                                "in_process_after_first": stats(inner[1:]) if len(inner) > 1 else None,
                                "first_request_in_process_ms": inner[0], "masks_identical_to_vision_mask_tool": same}
    # ---- 逐帧掩码（Vision 结果已有）：colour_views 一帧，量其中板判据的用时
    vis = {}
    for c0 in range(0, len(names), 24):
        sub = {nm: crops[nm] for nm in names[c0:c0 + 24]}
        soft, _ = ORIG_SEG(sub, log=print)
        for nm, m in soft.items():
            k = int(nm)
            fr = sess.frames[k]
            T_cw = TT.cam_from_world(fr)
            uv, z = TT._project(vring_w, T_cw, fr.intrinsics)
            x0, y0 = max(0, int(uv[:, 0].min()) - 20), max(0, int(uv[:, 1].min()) - 20)
            vis[k] = (x0, y0, np.packbits(m > 127), m.shape)
    orig_vm = TT._vision_masks
    TT._vision_masks = lambda session, idx, ring_w, hub_w, margin=60, chunk=24, log=print: ({k: vis[k] for k in idx if k in vis}, {})
    inner = TT.BOARD_MASKER
    bm_ms = []

    def timed_masker(ctx, roi_s):
        t = tick()
        r = inner(ctx, roi_s)
        bm_ms.append(1000 * (tick() - t))
        return r
    timed_masker.scene = inner.scene
    TT.BOARD_MASKER = timed_masker
    half_len, half_wid = max(R_est, R_nom) + 45.0, 0.18 * R_est + 55.0     # 范围长度按标称半径为下限（2026-10-10 任务 I 后，与 reconstruct_tabletop.py 相同）
    roi_poly = TT.capsule_polygon(half_len, half_wid)
    h_hull = 45.0 if support is not None else 30.0
    vcrop = (vpoly, z_mid - 20.0, z_mid + 20.0, 20)
    views_all = []
    for k in ks:
        t = tick()
        views, infos = TT.colour_views(sess, [k], T_tw2, roi_poly, grabcut=False, mask_source="vision", support=dict(support) if support else None,
                                       vision_crop=vcrop, roi_height_mm=h_hull, log=IR.quiet)
        T["colour_views_one_frame"].append(1000 * (tick() - t))
        views_all += views
    T["board_masker_in_colour_views"] = bm_ms
    TT._vision_masks = orig_vm
    TT.BOARD_MASKER = inner
    # ---- 裁剪范围里的带符号距离图（选中视角在每次重解时都要重建）
    crop_px = []
    for v in views_all:
        fin = np.isfinite(v["sdf"])
        ys, xs = np.nonzero(fin)
        hh, ww = v["sdf"].shape
        X0, Y0, X1, Y1 = max(0, xs.min() - 4), max(0, ys.min() - 4), min(ww, xs.max() + 5), min(hh, ys.max() + 5)
        m = np.ascontiguousarray((v["sdf"][Y0:Y1, X0:X1] > 0).astype(np.uint8))
        crop_px.append(m.size)
        t = tick(); ORIG_SDF(m); T["sdf_crop"].append(1000 * (tick() - t))
    res["view_crop_px_mean"] = float(np.mean(crop_px)) if crop_px else None
    res["timings"] = {k: stats(v) for k, v in T.items() if v}
    res["loadavg_end"] = os.getloadavg()
    Path(a.out).write_text(json.dumps(res, indent=2, ensure_ascii=False))
    for k, v in res["timings"].items():
        print(f"{k:32s} n {v['n']:3d} mean {v['mean_ms']:9.1f} ms  median {v['median_ms']:9.1f}  max {v['max_ms']:9.1f}")
    print("vision batch per crop", res["vision_batch_call"]["per_crop_ms"], "empty run", res["vision_tool_empty_run"])
    print("load", res["loadavg_start"], res["loadavg_end"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
