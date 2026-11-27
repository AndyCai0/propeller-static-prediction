#!/usr/bin/env python3
"""合成数据自测：按 UIUC apce_10x7_geom.txt 的 c/R、β 造一个 NACA 0012 薄叶片桨，放在带 ArUco 板的支架上，
用 Open3D 射线投射渲染一组假深度帧与彩色帧，按 FEATURES §3 写成会话，走完整流水线，
检验提取的 c/R 与 β 与输入之差是否在 2%（相对）与 0.5° 以内（r/R 0.15–0.95；1.00 只记录）。
深度法与轮廓法（彩色帧外形）两种结果并排输出。彩色帧的背景是纯色，比真实房间简单，轮廓法的掩码这里不受考验。

用法：selftest.py [--out DIR] [--frames-per-ring N] [--keep]
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from propscan.board import board_json, grid_board_corners  # noqa: E402
from propscan import geometry as G  # noqa: E402
from propscan import refs as RF  # noqa: E402
import reconstruct  # noqa: E402

REPO = HERE.parents[2]
UIUC_FILE = REPO / "notes/datasets/UIUC_propDB/UIUC-propDB/volume-1/data/apce_10x7_geom.txt"
PE0_FILE = REPO / "notes/datasets/APC_official/PE0-FILES_WEB/10x7E-PERF.PE0"

BOARD = {"type": "aruco_grid", "dict": "DICT_4X4_50", "marker_mm": 20, "gap_mm": 5, "cols": 6, "rows": 4}
FIX = dict(G.DEFAULT_FIXTURE)
R_MM = 5.0 * 25.4                      # 10 英寸桨
HUB_R = 10.0                           # 合成毂半径
HUB_Z0 = FIX["column_height_mm"]       # 毂底面在立柱顶
HUB_H = 20.0
HUB_MID = HUB_Z0 + HUB_H / 2           # 弦线中点所在高度

TOL_CR = 0.02
TOL_BETA = 0.5


# ---------------------------------------------------------------- 几何
def naca0012(n=48):
    """闭合环，从后缘沿上表面到前缘再沿下表面回后缘。x/c, y/c。"""
    beta = np.linspace(0, math.pi, n)
    x = 0.5 * (1 - np.cos(beta))           # 0 … 1，前缘加密
    t = 0.12
    y = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1036 * x ** 4)
    xs = np.concatenate([x[::-1], x[1:-1]])
    ys = np.concatenate([y[::-1], -y[1:-1]])
    return xs, ys


def blade_mesh(table, R, sign, n_sec=48):
    """table: [(r/R, c/R, beta)]，线性插值；0.15 以下取 0.15 的值。sign=+1 沿板 +X，-1 沿板 -X。"""
    xs_c, ys_c = naca0012(n_sec)
    rr = np.concatenate([np.arange(0.075, 0.95, 0.5 / R), np.arange(0.95, 1.0, 0.15 / R), [1.0]])
    verts = []
    for s in rr:
        sq = max(s, table[0][0])
        cR = RF.interp(table, 1, sq)
        b = math.radians(RF.interp(table, 2, sq))
        c = cR * R
        ev = np.array([0.0, 1.0, 0.0]) * sign      # 切向（旋转平面内）
        eu = np.array([0.0, 0.0, 1.0])             # 推力轴（板 Z）
        e_chord = math.cos(b) * ev - math.sin(b) * eu   # 前缘→后缘
        e_norm = math.sin(b) * ev + math.cos(b) * eu
        base = np.array([sign * s * R, 0.0, HUB_MID])
        ring = base + (xs_c[:, None] - 0.5) * c * e_chord + ys_c[:, None] * c * e_norm
        verts.append(ring)
    m = len(xs_c)
    V = np.concatenate(verts, axis=0)
    T = []
    for i in range(len(rr) - 1):
        a = i * m
        bb = (i + 1) * m
        for k in range(m):
            k2 = (k + 1) % m
            T.append([a + k, bb + k, a + k2])
            T.append([a + k2, bb + k, bb + k2])
    # 桨尖封口
    tipc = len(V)
    V = np.concatenate([V, V[-m:].mean(axis=0, keepdims=True)], axis=0)
    a = (len(rr) - 1) * m
    for k in range(m):
        T.append([a + k, a + (k + 1) % m, tipc])
    T = np.array(T)
    if sign < 0:
        T = T[:, ::-1]
    return V, T


def cylinder(r, z0, z1, n=48, cx=0.0, cy=0.0):
    th = np.linspace(0, 2 * math.pi, n, endpoint=False)
    ring0 = np.stack([cx + r * np.cos(th), cy + r * np.sin(th), np.full(n, z0)], axis=1)
    ring1 = ring0.copy()
    ring1[:, 2] = z1
    V = np.concatenate([ring0, ring1, [[cx, cy, z0]], [[cx, cy, z1]]])
    T = []
    for k in range(n):
        k2 = (k + 1) % n
        T += [[k, n + k, k2], [k2, n + k, n + k2], [k, k2, 2 * n], [n + k2, n + k, 2 * n + 1]]
    return V, np.array(T)


def box(x0, x1, y0, y1, z0, z1):
    V = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], dtype=float)
    T = np.array([[0, 2, 1], [0, 3, 2],            # 底
                  [4, 5, 6], [4, 6, 7],            # 顶（索引 2,3）
                  [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                  [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    return V, T


def build_scene(table):
    parts = []       # (V, T, material)  material 0 = 底板顶面（贴板），1 = 其它
    bx, by = FIX["base_mm"]
    V, T = box(-bx / 2, bx / 2, -by / 2, by / 2, -FIX["base_thickness_mm"], 0.0)
    parts.append((V, T[2:4], 0))
    parts.append((V, np.concatenate([T[:2], T[4:]]), 1))
    parts.append((*cylinder(FIX["column_diameter_mm"] / 2, 0.0, FIX["column_height_mm"]), 1))
    parts.append((*cylinder(FIX["pin_diameter_mm"] / 2, FIX["column_height_mm"], FIX["column_height_mm"] + FIX["pin_height_mm"] + HUB_H - 5), 1))
    parts.append((*cylinder(HUB_R, HUB_Z0, HUB_Z0 + HUB_H), 1))
    parts.append((*blade_mesh(table, R_MM, +1), 1))
    parts.append((*blade_mesh(table, R_MM, -1), 1))
    Vs, Ts, Ms = [], [], []
    off = 0
    for V, T, m in parts:
        Vs.append(V)
        Ts.append(np.asarray(T) + off)
        Ms.append(np.full(len(T), m))
        off += len(V)
    return np.concatenate(Vs), np.concatenate(Ts), np.concatenate(Ms)


# ---------------------------------------------------------------- 板贴图
def base_texture(px_per_mm=8):
    bx, by = FIX["base_mm"]
    W, H = int(bx * px_per_mm), int(by * px_per_mm)
    img = np.full((H, W), 235, np.uint8)
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, BOARD["dict"]))
    ids, corners = grid_board_corners(BOARD["cols"], BOARD["rows"], BOARD["marker_mm"], BOARD["gap_mm"])
    side = int(round(BOARD["marker_mm"] * px_per_mm))
    for k, i in enumerate(ids):
        tl = corners[k][0]                      # (x, y) mm，y 向上
        px = int(round((tl[0] + bx / 2) * px_per_mm))
        py = int(round((by / 2 - tl[1]) * px_per_mm))
        mk = cv2.aruco.generateImageMarker(d, int(i), side, borderBits=1)
        img[py:py + side, px:px + side] = mk
    return img, px_per_mm


# ---------------------------------------------------------------- 相机
def look_at(eye, target, up=(0, 0, 1.0)):
    f = np.asarray(target, float) - np.asarray(eye, float)
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    dn = np.cross(f, r)
    Rwc = np.stack([r, dn, f], axis=1)
    W_T_c = np.eye(4)
    W_T_c[:3, :3] = Rwc
    W_T_c[:3, 3] = eye
    return W_T_c


def ring_poses(n, elev_deg, dist, target, phase=0.0):
    out = []
    for k in range(n):
        phi = phase + 2 * math.pi * k / n
        e = math.radians(elev_deg)
        eye = np.asarray(target) + dist * np.array([math.cos(e) * math.cos(phi), math.cos(e) * math.sin(phi), math.sin(e)])
        out.append(look_at(eye, target))
    return out


def render(scene, mats, tex, tex_ppm, K, W, H, W_T_c, normals):
    extr = np.linalg.inv(W_T_c)
    # K 按"像素中心在整数坐标"给出；Open3D 让像素 (x, y) 的光线穿过 (x+0.5, y+0.5)，主点要加 0.5 才一致。
    # 2026-09-21 之前没有加，渲染出的深度与彩色帧相对内参整体偏了半个像素。
    K_o3d = np.array(K, dtype=np.float64)
    K_o3d[0, 2] += 0.5
    K_o3d[1, 2] += 0.5
    rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
        o3d.core.Tensor(K_o3d, dtype=o3d.core.Dtype.Float64), o3d.core.Tensor(extr, dtype=o3d.core.Dtype.Float64), W, H)
    ans = scene.cast_rays(rays)
    t = ans["t_hit"].numpy()
    prim = ans["primitive_ids"].numpy()
    r = rays.numpy()
    hit = np.isfinite(t)
    P = r[..., :3] + r[..., 3:] * t[..., None]
    Pc = (P - W_T_c[:3, 3]) @ W_T_c[:3, :3]      # 世界→相机：R^T (p - t)
    depth = np.where(hit, Pc[..., 2], 0.0)
    # 彩色：底板顶面按贴图取样，其余按法向明暗
    gray = np.zeros((H, W), np.uint8)
    pid = np.where(hit, prim, 0)
    m = np.where(hit, mats[pid], -1)
    bx, by = FIX["base_mm"]
    u = np.clip(((P[..., 0] + bx / 2) * tex_ppm).astype(int), 0, tex.shape[1] - 1)
    v = np.clip(((by / 2 - P[..., 1]) * tex_ppm).astype(int), 0, tex.shape[0] - 1)
    tex_val = tex[v, u]
    view = -r[..., 3:] / np.linalg.norm(r[..., 3:], axis=-1, keepdims=True)
    nrm = normals[pid]
    lam = np.abs((nrm * view).sum(-1))
    shade = (70 + 130 * lam).astype(np.uint8)
    gray[m == 0] = tex_val[m == 0]
    gray[m == 1] = shade[m == 1]
    gray[m == -1] = 30
    return depth.astype(np.float32), gray


# ---------------------------------------------------------------- 主流程
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "selftest_out"))
    ap.add_argument("--frames-per-ring", type=int, default=18)
    ap.add_argument("--keep", action="store_true", help="保留生成的会话与输出")
    ap.add_argument("--seed", type=int, default=2711)
    ap.add_argument("--pipeline-args", default="", help="额外传给 reconstruct.py 的参数，例如 \"--trunc-mm 0.6\"")
    args = ap.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    sess_dir = out / "session_synthetic"
    (sess_dir / "frames").mkdir(parents=True)

    table = RF.load_uiuc(UIUC_FILE)["rows"]
    V, T, mats = build_scene(table)
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(T))
    mesh.compute_triangle_normals()
    normals = np.asarray(mesh.triangle_normals)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    tex, ppm = base_texture()
    print(f"场景：顶点 {len(V)}，三角形 {len(T)}；R = {R_MM} mm")

    # 相机：彩色 1280x960（水平视场 60°），深度 640x480 同视场
    Wc, Hc = 1280, 960
    fx = 0.5 * Wc / math.tan(math.radians(30))
    Kc = np.array([[fx, 0, Wc / 2 - 0.5], [0, fx, Hc / 2 - 0.5], [0, 0, 1]])
    Wd, Hd = 640, 480
    Kd = Kc.copy()
    Kd[:2] *= 0.5
    Kd[0, 2] = (Kc[0, 2] + 0.5) * 0.5 - 0.5      # 四角对齐的缩放，与 session.Frame.depth_intrinsics 一致
    Kd[1, 2] = (Kc[1, 2] + 0.5) * 0.5 - 0.5
    target = (0.0, 0.0, HUB_MID)
    n = args.frames_per_ring
    # 四圈：+40°、+15°（上表面）、−12°、−25°（下表面；相机仍在板面之上，板呈掠射角，ArUco 多半失败，走 ARKit 链接）
    poses = (ring_poses(n, 40, 260, target) + ring_poses(n, -12, 260, target, phase=0.1)
             + ring_poses(max(n * 2 // 3, 4), 15, 240, target, phase=0.2)
             + ring_poses(n, -25, 250, target, phase=0.05))
    # ARKit 世界与板坐标系差一个任意刚体变换（测试相邻帧链接补位姿）
    Rg, _ = cv2.Rodrigues(np.array([0.3, -0.5, 1.1]))
    Gw = np.eye(4)
    Gw[:3, :3] = Rg
    Gw[:3, 3] = [0.42, -0.13, 0.77]                 # 米
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    blank = set(range(n + 4, 2 * n, 9))          # 下圈里若干帧故意抹掉彩色图 → 走 ARKit 链接

    meta = {"session_id": "synthetic_apce_10x7", "prop_model": "APC 10x7E", "route": "rear",
            "device": "synthetic", "os_version": "n/a", "created_utc": "2026-09-13T00:00:00Z",
            "depth_format": "float32_le_meters", "board": BOARD,
            "notes": "selftest.py generated; NACA0012 blades from UIUC apce_10x7_geom.txt"}
    (sess_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    for i, W_T_c in enumerate(poses):
        depth, _ = render(scene, mats, tex, ppm, Kd, Wd, Hd, W_T_c, normals)
        Ks = Kc.copy()
        Ks[:2] *= 2.0
        Ks[0, 2] = Wc - 0.5
        Ks[1, 2] = Hc - 0.5
        _, gray_ss = render(scene, mats, tex, ppm, Ks, 2 * Wc, 2 * Hc, W_T_c, normals)
        gray = cv2.resize(gray_ss, (Wc, Hc), interpolation=cv2.INTER_AREA)
        noise = rng.normal(0, 0.15, depth.shape).astype(np.float32)
        depth = np.where(depth > 0, depth + noise, 0.0).astype(np.float32)
        if i in blank:
            gray[:] = 128
        stem = sess_dir / "frames" / f"{i:06d}"
        cv2.imwrite(str(stem) + ".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (depth / 1000.0).astype("<f4").tofile(str(stem) + ".depth")
        np.full(depth.shape, 2, np.uint8).tofile(str(stem) + ".conf")
        W_T_c_m = W_T_c.copy()
        W_T_c_m[:3, 3] /= 1000.0
        arkit = Gw @ W_T_c_m @ flip
        hdr = {"index": i, "t_sec": 0.1 * i, "intrinsics": [Kc[0, 0], Kc[1, 1], Kc[0, 2], Kc[1, 2]],
               "rgb_size": [Wc, Hc], "depth_size": [Wd, Hd],
               "pose_arkit": arkit.flatten(order="F").tolist(), "has_conf": True}
        (str(stem) + ".json") and Path(str(stem) + ".json").write_text(json.dumps(hdr))
        if (i + 1) % 20 == 0 or i + 1 == len(poses):
            print(f"渲染 {i + 1}/{len(poses)}  ({time.time() - t0:.0f} s)")

    fixture_path = out / "fixture.json"
    fixture_path.write_text(json.dumps(FIX, indent=2))
    rc = reconstruct.main([str(sess_dir), "--ref-pe0", str(PE0_FILE), "--ref-uiuc", str(UIUC_FILE),
                           "--out", str(out / "out"), "--fixture", str(fixture_path)] + args.pipeline_args.split())
    if rc != 0:
        print(f"流水线返回码 {rc}")
        return rc

    comp = json.loads((out / "out" / "compare.json").read_text())
    print()
    print("自测结果（输入 = UIUC apce_10x7_geom.txt；容差 c/R 2% 相对、β 0.5°；r/R 1.00 只记录）")
    print("判定按主结果（compare.json 的 c_R_recon / beta_recon，来源见最后一列）；深度法与轮廓法两列并排供比较")
    print(f"{'r/R':>5} {'c/R in':>8} {'深度%':>7} {'轮廓%':>7} {'主%':>7} | {'β in':>7} {'深度Δ':>6} {'轮廓Δ':>6} {'主Δ':>6}  判定  来源")
    ok_all = True
    band = {"depth": ([], []), "silhouette": ([], []), "primary": ([], [])}

    def rel(c, c_in):
        return None if c is None else (c - c_in) / c_in

    def fmt(v, scale=1.0, w=7):
        return f"{'-':>{w}}" if v is None else f"{scale * v:{w}.2f}"

    for row in comp["stations"]:
        s = row["r_R"]
        c_in, b_in = RF.interp(table, 1, s), RF.interp(table, 2, s)
        vals = {"depth": (row.get("c_R_depth"), row.get("beta_depth")),
                "silhouette": (row.get("c_R_sil"), row.get("beta_sil")),
                "primary": (row["c_R_recon"], row["beta_recon"])}
        errs = {k: (rel(c, c_in), None if b is None else b - b_in) for k, (c, b) in vals.items()}
        if 0.35 - 1e-9 <= s <= 0.85 + 1e-9:
            for k, (ec, eb) in errs.items():
                if ec is not None and eb is not None:
                    band[k][0].append(abs(ec))
                    band[k][1].append(abs(eb))
        ec, eb = errs["primary"]
        if ec is None or eb is None:
            tag = "FAIL（无截面）"
            passed = False
        else:
            passed = abs(ec) <= TOL_CR and abs(eb) <= TOL_BETA
            tag = "PASS" if passed else "FAIL"
        if s > 0.95 + 1e-9:
            tag = "记录"
        elif not passed:
            ok_all = False
        print(f"{s:5.2f} {c_in:8.4f} {fmt(errs['depth'][0], 100)} {fmt(errs['silhouette'][0], 100)} {fmt(ec, 100)} | "
              f"{b_in:7.2f} {fmt(errs['depth'][1], w=6)} {fmt(errs['silhouette'][1], w=6)} {fmt(eb, w=6)}  {tag}  {row.get('source', '')}")
    print("r/R 0.35–0.85 的中位数与最大值（PLAN.md §6 的验收线：c/R 中位 ≤ 5%，β 中位 ≤ 1.5°）：")
    for k, name in (("depth", "深度法"), ("silhouette", "轮廓法"), ("primary", "主结果")):
        ce, be = band[k]
        if ce:
            print(f"  {name}：c/R 中位 {100 * float(np.median(ce)):.2f}% 最大 {100 * max(ce):.2f}%；"
                  f"β 中位 {float(np.median(be)):.2f}° 最大 {max(be):.2f}°（{len(ce)} 站）")
    m = comp["meta"]
    print(f"位姿来源 {m['pose_sources']}，融合 {m['n_frames_fused']}/{m['n_frames']} 帧，R = {m['R_mm']:.3f} mm（真值 {R_MM}），用时 {time.time() - t0:.0f} s")
    print("SELFTEST", "PASS" if ok_all else "FAIL")
    if not args.keep and ok_all:
        shutil.rmtree(sess_dir, ignore_errors=True)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
