#!/usr/bin/env python3
"""PropScan 重建流水线命令行入口（FEATURES.md §4 的八步）。

用法：
  reconstruct.py <session_dir> --ref-pe0 <file> --ref-uiuc <file> --out <dir>
省略 --ref-pe0 / --ref-uiuc 时按 meta.json 的 prop_model 在数据集目录里猜文件名。

进度行格式（Mac 端解析）：PROGRESS <step>/<total> <文字>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).resolve().parent))
from propscan import __version__  # noqa: E402
from propscan.session import Session  # noqa: E402
from propscan.poses import solve_poses  # noqa: E402
from propscan.fusion import fuse_session  # noqa: E402
from propscan.refine import refine_poses_icp  # noqa: E402
from propscan import fine_tsdf as FT  # noqa: E402
from propscan import geometry as G  # noqa: E402
from propscan import refs as RF  # noqa: E402
from propscan import report as RP  # noqa: E402
from propscan import silhouette as SIL  # noqa: E402
from propscan.track import recover_missing_poses  # noqa: E402

TOTAL = 8


def write_board_from_meta(board, out: Path, log):
    """meta.json 的 board（cols、rows、marker_mm、gap_mm、dict）→ 输出目录里的 board_from_meta.json，
    格式与 fixture/make_board.py 写出的板几何相同（propscan.board.board_json），供 reconstruct_tabletop.py --board 读。
    缺字段或类型不对时记日志并返回 None。"""
    from propscan.board import board_json
    if not isinstance(board, dict) or board.get("type", "aruco_grid") != "aruco_grid":
        log(f"meta.json 的 pose_source 是 board，但 board 字段不是 aruco_grid 网格板：{board!r}")
        return None
    try:
        cols, rows = int(board["cols"]), int(board["rows"])
        marker_mm, gap_mm = float(board["marker_mm"]), float(board["gap_mm"])
    except (KeyError, TypeError, ValueError):
        log(f"meta.json 的 pose_source 是 board，但 board 字段缺 cols、rows、marker_mm 或 gap_mm：{board!r}")
        return None
    cfg = board_json(cols, rows, marker_mm, gap_mm, str(board.get("dict", "DICT_4X4_50")))
    cfg["source"] = "meta.json board（reconstruct.py 按会话记录生成）"
    cfg["meta_board"] = board
    path = out / "board_from_meta.json"
    path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"  meta.json 记着桌面上有标记板（{board.get('name') or '未命名'}，{cols}×{rows}，标记 {marker_mm:g} mm，"
        f"间距 {gap_mm:g} mm），改用标记板位姿；板几何写到 {path}")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session_dir")
    ap.add_argument("--prop-model", nargs="+", default=None,
                    help="型号，可以带空格；只有桌面模式用到：meta.json 里没填型号时用它找参照文件和标称直径")
    ap.add_argument("--ref-pe0", default=None)
    ap.add_argument("--ref-uiuc", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pe0-root", default=str(RF.PE0_ROOT))
    ap.add_argument("--uiuc-root", default=str(RF.UIUC_ROOT))
    ap.add_argument("--voxel-mm", type=float, default=0.3)
    ap.add_argument("--trunc-mm", type=float, default=1.5)
    ap.add_argument("--min-markers", type=int, default=4)
    ap.add_argument("--max-rms-px", type=float, default=2.0)
    ap.add_argument("--chain-window-sec", type=float, default=3.0, help="ARKit 相邻帧链接允许的最大时间间隔")
    ap.add_argument("--conf-min", type=int, default=2, help="后置路只用置信度 >= 此值的像素")
    ap.add_argument("--fixture", default=None, help="支架参数 JSON（默认见 geometry.DEFAULT_FIXTURE）")
    ap.add_argument("--hub-xy", type=float, nargs=2, default=(0.0, 0.0), help="毂轴在板坐标系里的 xy（mm）")
    ap.add_argument("--half-slab-mm", type=float, default=0.25)
    ap.add_argument("--section-method", choices=["mesh", "slab"], default="mesh")
    ap.add_argument("--no-fuse-box", action="store_true", help="不按支架包围盒预先遮掉深度（会把房间背景也融合进去）")
    ap.add_argument("--icp-rounds", type=int, default=2, help="帧对模型 ICP 位姿精修轮数，0 关闭")
    ap.add_argument("--icp-max-corr-mm", type=float, default=1.5)
    ap.add_argument("--no-fine-tsdf", action="store_true", help="不做桨叶区域的非对称截断细融合，直接用粗融合网格取截面")
    ap.add_argument("--back-mm", type=float, default=0.45, help="细融合表面后方的截断带宽")
    ap.add_argument("--w-back", type=float, default=1.0, help="细融合表面后方样本的权重（低于 1 会把表面向内推，见 fine_tsdf.py）")
    ap.add_argument("--no-tracking", action="store_true", help="没有位姿的帧不用深度配准补入（见 propscan/track.py）")
    ap.add_argument("--no-silhouette", action="store_true", help="不做轮廓法（彩色帧外形），只出深度法结果")
    ap.add_argument("--prop-height-mm", type=float, default=None, help="桌面模式检验用：桨的中间高度按这个值，不求（见 reconstruct_tabletop.py）")
    ap.add_argument("--board-bridge", choices=["none", "arkit"], default=None,
                    help="板模式：没有通过板位姿门槛的帧怎么办，转给 reconstruct_tabletop.py；不写时用它的默认 none（不补，2026-10-25）")
    ap.add_argument("--board-gate", choices=["auto", "legacy", "v1"], default=None,
                    help="板模式：板位姿判定，转给 reconstruct_tabletop.py；不写时用它的默认 auto（meta.json 标了 board_gate_v1 就按 v1，2026-11-20）")
    ap.add_argument("--sil-max-frames", type=int, default=90, help="轮廓法最多用多少帧，超过则等间隔抽取")
    ap.add_argument("--sil-step-mm", type=float, default=0.1, help="轮廓法截面布点间距")
    ap.add_argument("--sil-outliers", type=int, default=1, help="轮廓法允许多少帧的掩码判错（取第 N+1 小的带符号距离）")
    ap.add_argument("--sil-tol-px", type=float, default=0.5, help="轮廓法掩码边界的不确定量（像素）")
    ap.add_argument("--sil-band-mm", type=float, default=2.0, help="GrabCut 精修带的半宽（物方 mm）")
    ap.add_argument("--sil-no-grabcut", action="store_true", help="不按颜色精修，直接用深度网格投影的范围当掩码")
    ap.add_argument("--sil-debug", action="store_true", help="保存每 8 帧一张掩码叠加图到 out/sil_debug/")
    ap.add_argument("--primary", choices=["auto", "depth", "silhouette"], default="auto",
                    help="compare.json 里 c_R_recon / beta_recon 取哪种方法；auto = 轮廓法可用的站位取轮廓法，否则深度法")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_f = open(out / "log.txt", "w")
    t0 = time.time()

    def log(msg):
        line = f"[{time.time() - t0:7.1f}s] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    def progress(step, msg):
        print(f"PROGRESS {step}/{TOTAL} {msg}", flush=True)
        log(f"步骤 {step}/{TOTAL}: {msg}")

    fixture = dict(G.DEFAULT_FIXTURE)
    if args.fixture:
        fixture.update(json.loads(Path(args.fixture).read_text()))

    # 1. 读会话
    progress(1, "读会话")
    sess = Session(args.session_dir)
    log(f"  会话 {sess.meta.get('session_id')}，型号 {sess.meta.get('prop_model')}，路别 {sess.route}，帧数 {len(sess.frames)}")
    if not sess.frames:
        log("没有帧，结束")
        return 2

    # 桌面模式：会话里写明是平放桌面，或者抽查的画面里一个标记都没有而 ARKit 位姿齐全，就交给 reconstruct_tabletop.py。
    # 这样 Mac 端不用区分两种会话，仍然只调用本脚本。
    setup = str(sess.meta.get("setup", ""))
    if setup != "stand" and any(fr.pose_arkit is not None for fr in sess.frames):
        tabletop = setup == "tabletop"
        if not tabletop:
            from propscan.board import BoardPoseEstimator
            est = BoardPoseEstimator(sess.board, min_markers=1)
            probe = sess.frames[::max(1, len(sess.frames) // 12)][:12]
            found = 0
            for fr in probe:
                fx, fy, cx, cy = fr.intrinsics
                _, nm, _ = est.estimate(fr.read_gray(), fx, fy, cx, cy)
                found += 1 if (nm or 0) > 0 else 0
            tabletop = found == 0
            if tabletop:
                log(f"  抽查 {len(probe)} 帧都没有看到标记板，按桌面模式处理")
        if tabletop:
            import reconstruct_tabletop
            targv = [args.session_dir, "--out", args.out]
            # 桌面上有 iPad 显示的标记板（iPhone 端新建会话时勾选，meta.json 的 pose_source 为 board）：
            # 把 meta 里的 board 写成 reconstruct_tabletop.py --board 能读的 JSON，改用标记板位姿。
            # 只在 setup 明确是 tabletop 时这样做；没写 setup 的旧会话和其它情况照旧。
            if setup == "tabletop" and str(sess.meta.get("pose_source", "")) == "board":
                board_path = write_board_from_meta(sess.meta.get("board"), out, log)
                if board_path is None:
                    log_f.close()
                    return 2
                targv += ["--pose-source", "board", "--board", str(board_path)]
            # 2026-10-03：新建会话页的“桨的摆放”写进 meta.json 的 support；记了“不垫高”时一定贴着桌面，不去求高度。
            # 记了“垫高”或没记（旧会话）时照旧由掩码法求高度。
            support = str(sess.meta.get("support", ""))
            if support == "table":
                targv += ["--on-table"]
                log("  meta.json 记着桨不垫高（support = table）：按贴着桌面处理，不求高度")
            elif support:
                log(f"  meta.json 记着桨的摆放：support = {support}，高度照旧由掩码法求")
            if args.ref_pe0:
                targv += ["--ref-pe0", args.ref_pe0]
            if args.ref_uiuc:
                targv += ["--ref-uiuc", args.ref_uiuc]
            if args.prop_model:
                targv += ["--prop-model", *args.prop_model]
            if args.sil_debug:
                targv += ["--debug"]
            if args.sil_no_grabcut:
                targv += ["--no-grabcut"]
            if args.prop_height_mm is not None:
                targv += ["--prop-height-mm", str(args.prop_height_mm)]
            if args.board_bridge:
                targv += ["--board-bridge", args.board_bridge]
            if args.board_gate:
                targv += ["--board-gate", args.board_gate]
            log("  转到桌面模式：reconstruct_tabletop.py " + " ".join(targv))
            log_f.close()
            return reconstruct_tabletop.main(targv)

    # 2. 逐帧位姿
    progress(2, "ArUco 板位姿")
    board_T, pose_info = solve_poses(sess, min_markers=args.min_markers, max_rms_px=args.max_rms_px,
                                     chain_window_sec=args.chain_window_sec, log=log)
    RP.write_json(out / "poses.json", [
        {"index": fr.index, "t_sec": fr.t_sec, **pose_info[k],
         "T_cam_from_board": None if board_T[k] is None else board_T[k].tolist()}
        for k, fr in enumerate(sess.frames)])
    n_pose = sum(1 for T in board_T if T is not None)
    if n_pose == 0:
        log("没有任何帧解出位姿，结束")
        return 3

    # 3. TSDF 融合
    progress(3, f"TSDF 融合（体素 {args.voxel_mm} mm，截断 {args.trunc_mm} mm）")
    box_min = box_max = None
    if not args.no_fuse_box:
        box_min, box_max = G.fuse_box(fixture)
    conf_min = args.conf_min if sess.route == "rear" else 0
    if not args.no_tracking and any(T is None for T in board_T):
        board_T, pose_info, n_rec = recover_missing_poses(sess, board_T, pose_info, box_min, box_max, conf_min, log=log)
        if n_rec:
            n_pose = sum(1 for T in board_T if T is not None)
            RP.write_json(out / "poses.json", [
                {"index": fr.index, "t_sec": fr.t_sec, **pose_info[k],
                 "T_cam_from_board": None if board_T[k] is None else board_T[k].tolist()}
                for k, fr in enumerate(sess.frames)])
    fusion, n_used = fuse_session(sess, board_T, voxel_mm=args.voxel_mm, trunc_mm=args.trunc_mm,
                                  box_min=box_min, box_max=box_max, conf_min=conf_min, log=log)
    mesh = fusion.extract_mesh()
    log(f"  融合 {n_used} 帧，网格顶点 {len(mesh.vertices)}，三角形 {len(mesh.triangles)}")
    icp_stats = []
    for rnd in range(args.icp_rounds):
        log(f"  位姿精修第 {rnd + 1}/{args.icp_rounds} 轮（帧对模型 ICP）")
        board_T, st = refine_poses_icp(sess, board_T, mesh, box_min, box_max, conf_min,
                                       max_corr_mm=args.icp_max_corr_mm, log=log)
        icp_stats.append(st)
        fusion, n_used = fuse_session(sess, board_T, voxel_mm=args.voxel_mm, trunc_mm=args.trunc_mm,
                                      box_min=box_min, box_max=box_max, conf_min=conf_min, log=log)
        mesh = fusion.extract_mesh()
        log(f"  重新融合 {n_used} 帧，网格顶点 {len(mesh.vertices)}，三角形 {len(mesh.triangles)}")
    if icp_stats:
        RP.write_json(out / "icp_stats.json", icp_stats)
        RP.write_json(out / "poses_refined.json", [
            {"index": fr.index, "T_cam_from_board": None if board_T[k] is None else board_T[k].tolist()}
            for k, fr in enumerate(sess.frames)])
    o3d.io.write_triangle_mesh(str(out / "mesh_board_frame.ply"), mesh)

    # 4. 裁掉板与支架
    progress(4, "裁切板与支架")
    prop = G.crop_prop_mesh(mesh, fixture, hub_xy=tuple(args.hub_xy))
    prop, n_keep, n_all = G.largest_component(prop)
    log(f"  裁切后顶点 {len(prop.vertices)}，连通块保留 {n_keep}/{n_all}")
    if len(prop.vertices) < 100:
        log("裁切后几乎没有点，结束")
        return 4

    # 5. 对齐
    progress(5, "对齐到桨坐标系")
    T_pb, R_mm, align_info = G.align_prop(prop, hub_xy=tuple(args.hub_xy))
    prop_p = G.transform_mesh(prop, T_pb)
    log(f"  R = {R_mm:.3f} mm（直径 {2 * R_mm / 25.4:.3f} in），展向 {np.round(align_info['span_dir_board'], 4).tolist()}")
    o3d.io.write_triangle_mesh(str(out / "prop_mesh_coarse.ply"), prop_p)

    # 5b. 桨叶区域细融合（非对称截断，见 fine_tsdf.py 的说明）
    fine_info = None
    if not args.no_fine_tsdf:
        progress(5, "桨叶区域细融合（非对称截断）")
        vb = np.asarray(prop_p.vertices)
        bmin = vb.min(axis=0) - 4.0
        bmax = vb.max(axis=0) + 4.0
        grid, n_fine = FT.fuse_fine(sess, board_T, T_pb, bmin, bmax, conf_min=conf_min,
                                    voxel_mm=args.voxel_mm, front_mm=args.trunc_mm,
                                    back_mm=args.back_mm, w_back=args.w_back, log=log)
        fine = grid.extract_mesh()
        fine_b = G.transform_mesh(fine, np.linalg.inv(T_pb))
        fine_b = G.crop_prop_mesh(fine_b, fixture, hub_xy=tuple(args.hub_xy))
        fine_b, n_keep_f, n_all_f = G.largest_component(fine_b)
        fine_p = G.transform_mesh(fine_b, T_pb)
        vz = np.asarray(fine_p.vertices)[:, 2]
        zmin, zmax = float(vz.min()), float(vz.max())
        shift = 0.5 * (zmin + zmax)
        R_fine = 0.5 * (zmax - zmin)
        fine_p.translate((0.0, 0.0, -shift))
        T_pb[2, 3] -= shift
        fine_info = {"grid_dims": list(grid.dims), "n_voxels": grid.n_voxels, "n_frames": n_fine,
                     "front_mm": args.trunc_mm, "back_mm": args.back_mm, "w_back": args.w_back,
                     "R_coarse_mm": R_mm, "R_fine_mm": R_fine, "centre_shift_mm": shift,
                     "n_vertices": len(fine_p.vertices), "components_kept": n_keep_f, "components_all": n_all_f}
        log(f"  细融合网格顶点 {len(fine_p.vertices)}，R 由 {R_mm:.3f} 改为 {R_fine:.3f} mm，中心沿展向移 {shift:.3f} mm")
        R_mm = R_fine
        prop_p = fine_p
    o3d.io.write_triangle_mesh(str(out / "prop_mesh_prop_frame.ply"), prop_p)
    RP.write_json(out / "alignment.json", {"T_prop_from_board": T_pb.tolist(), "R_mm": R_mm})
    pcd = o3d.geometry.PointCloud(prop_p.vertices)
    o3d.io.write_point_cloud(str(out / "prop_cloud.ply"), pcd)

    # 6. 截面
    progress(6, "截面提取")
    rows = G.extract_sections(prop_p, R_mm, half_slab=args.half_slab_mm, method=args.section_method)
    RP.write_sections_csv(out / "sections.csv", rows)
    for r in rows:
        log(f"  r/R {r['r_R']:.2f}  c/R {('%.4f' % r['c_R']) if r['c_R'] is not None else '  -  '}"
            f"  beta {('%.2f' % r['beta_deg']) if r['beta_deg'] is not None else '  -  '}"
            f"  点 A/B {r['n_points_A']}/{r['n_points_B']}")

    # 6b. 轮廓法：彩色帧外形 + 位姿 → 各站位外包区域 → 弦长与桨叶角
    sil_info = None
    if not args.no_silhouette:
        progress(6, "轮廓法截面（彩色帧外形）")
        dbg = None
        if args.sil_debug:
            dbg = out / "sil_debug"
            dbg.mkdir(exist_ok=True)
        t_sil = time.time()
        views = SIL.prepare_views(sess, board_T, mesh, max_frames=args.sil_max_frames, band_mm=args.sil_band_mm,
                                  use_grabcut=not args.sil_no_grabcut, debug_dir=dbg, log=log)
        if len(views) >= 8:
            sil_rows = SIL.extract_sections(views, T_pb, R_mm, depth_mesh_prop=prop_p, step=args.sil_step_mm,
                                            outliers=args.sil_outliers, tol_px=args.sil_tol_px, log=log)
            by_s = {r["r_R"]: r for r in sil_rows}
            for r in rows:
                extra = by_s.get(r["r_R"], {})
                r.update({k: v for k, v in extra.items() if k not in ("r_R", "r_mm")})
            sil_info = {"n_views": len(views), "outliers": args.sil_outliers, "tol_px": args.sil_tol_px,
                        "step_mm": args.sil_step_mm, "band_mm": args.sil_band_mm, "grabcut": not args.sil_no_grabcut,
                        "n_grabcut_failed": sum(1 for v in views if not v["info"].get("grabcut", False)),
                        "elapsed_sec": time.time() - t_sil}
            for r in rows:
                if r.get("c_R_sil") is not None:
                    log(f"  r/R {r['r_R']:.2f}  轮廓法 c/R {r['c_R_sil']:.4f}  beta {r['beta_deg_sil']:.2f}")
        else:
            log(f"  可用彩色帧只有 {len(views)} 张，不足 8 张，跳过轮廓法")
    RP.apply_primary(rows, args.primary)
    RP.write_sections_csv(out / "sections.csv", rows)

    # 7. 参照
    progress(7, "读参照几何")
    pe0_path, uiuc_path = args.ref_pe0, args.ref_uiuc
    if pe0_path is None or uiuc_path is None:
        gp, gu = RF.guess_reference_files(str(sess.meta.get("prop_model", "")), args.pe0_root, args.uiuc_root)
        pe0_path = pe0_path or (str(gp) if gp else None)
        uiuc_path = uiuc_path or (str(gu) if gu else None)
    pe0 = RF.load_pe0(pe0_path) if pe0_path else None
    uiuc = RF.load_uiuc(uiuc_path) if uiuc_path else None
    log(f"  PE0: {pe0_path}  UIUC: {uiuc_path}")

    # 8. 输出
    progress(8, "写出 JSON / CSV / PNG")
    compare = RP.build_compare(rows, pe0, uiuc)
    compare["meta"] = {"session_id": sess.meta.get("session_id"), "prop_model": sess.meta.get("prop_model"),
                       "route": sess.route, "device": sess.meta.get("device"),
                       "n_frames": len(sess.frames), "n_frames_with_pose": n_pose, "n_frames_fused": n_used,
                       "pose_sources": {k: sum(1 for i in pose_info if i["source"] == k)
                                        for k in sorted({i["source"] for i in pose_info})},
                       "R_mm": R_mm, "diameter_in": 2 * R_mm / 25.4,
                       "voxel_mm": args.voxel_mm, "trunc_mm": args.trunc_mm, "icp_rounds": args.icp_rounds,
                       "section_method": args.section_method, "half_slab_mm": args.half_slab_mm,
                       "ref_pe0": pe0_path, "ref_uiuc": uiuc_path, "align": align_info, "fine_tsdf": fine_info,
                       "silhouette": sil_info, "primary": args.primary,
                       "surface_prep": sess.meta.get("surface_prep", ""),
                       "pipeline_version": __version__, "elapsed_sec": time.time() - t0}
    RP.write_json(out / "compare.json", compare)
    pngs = RP.write_plots(out, compare, title=f"{sess.meta.get('prop_model', '')} / {sess.route}")
    s = compare["summary"]
    for name in ("uiuc", "pe0"):
        v = s.get(f"vs_{name}", {})
        if v.get("n_stations"):
            log(f"  vs {name.upper()}: c/R 中位相对误差 {100 * v['cR_median_abs_relerr']:.2f}%（线 5%），"
                f"beta 中位差 {v['beta_median_abs_diff_deg']:.2f}°（线 1.5°）")
    for method, mm in s.get("methods", {}).items():
        v = mm.get("vs_uiuc", {})
        if v.get("n_stations"):
            log(f"  [{method}] vs UIUC: c/R 中位 {100 * v['cR_median_abs_relerr']:.2f}%，beta 中位 {v['beta_median_abs_diff_deg']:.2f}°")
    log(f"完成，用时 {time.time() - t0:.1f} s，输出在 {out}")
    log_f.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
