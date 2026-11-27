#!/usr/bin/env python3
"""给一个外部重建出的网格（COLMAP / OpenMVS / Apple Object Capture）取截面，和同一会话的深度法、轮廓法结果放在一起比较。

--frame board    网格已经在标记板坐标系里、单位 mm（export_colmap.py 导出的已知位姿重建就是这样）。
--frame unknown  网格的坐标系与尺度未知（Object Capture 用文件夹输入时就是这样）：先按主轴摆正，再用带缩放的 ICP
                 配准到本会话的深度法网格上。尺度因此取自深度法网格，不是独立量出的。

输出：<pipeline_out>/compare_<label>.json、sections_<label>.csv、网格 mesh_<label>_prop_frame.ply。
用法：sections_from_mesh.py <mesh> --pipeline-out <dir> --frame board|unknown --label <名字> [--fixture f.json] [--hub-xy x y]
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from propscan import geometry as G  # noqa: E402
from propscan import refs as RF  # noqa: E402
from propscan import report as RP  # noqa: E402


def register_unknown(mesh, ref_mesh, log=print):
    """主轴摆正（24 种轴对应里取最好的）+ 带缩放的点到点 ICP。返回变换后的网格与记录。"""
    src = mesh.sample_points_uniformly(40000)
    ref = ref_mesh.sample_points_uniformly(40000)
    ps, pr = np.asarray(src.points), np.asarray(ref.points)

    def pca(p):
        c = p.mean(axis=0)
        w, v = np.linalg.eigh(np.cov((p - c).T))
        order = np.argsort(w)[::-1]
        return c, v[:, order], np.sqrt(w[order])

    cs, vs, ss = pca(ps)
    cr, vr, sr = pca(pr)
    scale0 = float(sr[0] / ss[0])
    best = None
    crit = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=60)
    est = o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=True)
    for signs in itertools.product((1, -1), repeat=3):
        Rm = vr @ np.diag(signs) @ vs.T
        if np.linalg.det(Rm) < 0:
            continue
        T0 = np.eye(4)
        T0[:3, :3] = scale0 * Rm
        T0[:3, 3] = cr - scale0 * Rm @ cs
        reg = o3d.pipelines.registration.registration_icp(src, ref, 3.0, T0, est, crit)
        reg = o3d.pipelines.registration.registration_icp(src, ref, 1.0, reg.transformation, est, crit)
        if best is None or reg.fitness > best.fitness or (reg.fitness == best.fitness and reg.inlier_rmse < best.inlier_rmse):
            best = reg
    out = o3d.geometry.TriangleMesh(mesh)
    out.transform(best.transformation)
    scale = float(np.cbrt(np.linalg.det(best.transformation[:3, :3])))
    info = {"fitness": float(best.fitness), "rmse_mm": float(best.inlier_rmse), "scale": scale,
            "note": "尺度取自深度法网格，不是独立量出的"}
    log(f"配准：重合比例 {best.fitness:.3f}，残差 {best.inlier_rmse:.3f} mm，缩放 {scale:.5f}")
    return out, info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mesh")
    ap.add_argument("--pipeline-out", required=True)
    ap.add_argument("--frame", choices=["board", "unknown"], required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--fixture", default=None)
    ap.add_argument("--hub-xy", type=float, nargs=2, default=(0.0, 0.0))
    ap.add_argument("--ref-pe0", default=None)
    ap.add_argument("--ref-uiuc", default=None)
    args = ap.parse_args(argv)

    out = Path(args.pipeline_out)
    al = json.loads((out / "alignment.json").read_text())
    T_pb, R_mm = np.array(al["T_prop_from_board"]), float(al["R_mm"])
    mesh = o3d.io.read_triangle_mesh(args.mesh)
    if len(mesh.triangles) == 0:
        print("读不到三角网格（点云要先建网格；USDZ 要先转成 OBJ 或 PLY）")
        return 2
    info = {"frame": args.frame, "mesh": str(args.mesh)}
    if args.frame == "board":
        fixture = dict(G.DEFAULT_FIXTURE)
        if args.fixture:
            fixture.update(json.loads(Path(args.fixture).read_text()))
        mesh = G.crop_prop_mesh(mesh, fixture, hub_xy=tuple(args.hub_xy))
        mesh, _, _ = G.largest_component(mesh)
        mesh_p = G.transform_mesh(mesh, T_pb)
    else:
        ref = o3d.io.read_triangle_mesh(str(out / "prop_mesh_prop_frame.ply"))
        mesh_p, reg = register_unknown(mesh, ref)
        info["registration"] = reg
    o3d.io.write_triangle_mesh(str(out / f"mesh_{args.label}_prop_frame.ply"), mesh_p)

    rows = G.extract_sections(mesh_p, R_mm)
    RP.apply_primary(rows, "depth")
    base = json.loads((out / "compare.json").read_text()) if (out / "compare.json").exists() else {}
    pe0_path = args.ref_pe0 or base.get("meta", {}).get("ref_pe0")
    uiuc_path = args.ref_uiuc or base.get("meta", {}).get("ref_uiuc")
    pe0 = RF.load_pe0(pe0_path) if pe0_path else None
    uiuc = RF.load_uiuc(uiuc_path) if uiuc_path else None
    comp = RP.build_compare(rows, pe0, uiuc)
    comp["meta"] = {"label": args.label, "R_mm": R_mm, "ref_pe0": pe0_path, "ref_uiuc": uiuc_path, **info}
    RP.write_json(out / f"compare_{args.label}.json", comp)
    RP.write_sections_csv(out / f"sections_{args.label}.csv", rows)
    for name in ("uiuc", "pe0"):
        v = comp["summary"].get(f"vs_{name}", {})
        if v.get("n_stations"):
            print(f"[{args.label}] vs {name.upper()}: c/R 中位 {100 * v['cR_median_abs_relerr']:.2f}%，"
                  f"beta 中位 {v['beta_median_abs_diff_deg']:.2f}°（{v['n_stations']} 站）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
