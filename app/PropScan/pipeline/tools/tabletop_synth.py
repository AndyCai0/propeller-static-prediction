#!/usr/bin/env python3
"""桌面板模式的合成会话（2026-10-25）：已知几何的桨放在 iPad 标记板上的瓶子上，渲染 4K 彩色帧与低分辨率深度帧，写成会话，
供 reconstruct_tabletop.py 重建后与输入几何逐站比较，用来查方法本身对桨叶角、弦长的系统偏差（不受参照几何不确定的干扰）。

桨：按 UIUC 几何文件的 r/R、c/R、β 造两片叶，叠放线在弦中点，翼型按 --airfoil：
  sym12   NACA 0012，整支桨不变（selftest.py 的做法）
  camb12  NACA 4412，整支桨不变
  apc     NACA 44tt，厚度比按 APC PE0 文件的 THICKNESS RATIO 列随半径变（根厚尖薄）
--face up 决定哪一面朝上：camber 弯的一面朝上；flat 平的一面朝上（把整支桨绕弦中点平面镜像，相当于翻过来放）。
真值：各站位的 c/R、β 就是输入表；chord 定义为翼型前缘点到后缘点的直线，与 NACA 4 位数翼型的弦线相同。

场景（板坐标系：原点板中心，x 右、y 上、z 朝屏幕外）：iPad 屏幕 z = 0，桌面 z = −6 mm；板区域 230 × 174 mm（含 6 mm 白边）
按 fixture/ipad13/board_ipad.json 的标记编号与位置画；屏幕其余部分深灰、边框黑；瓶子是竖直圆柱；桨心在瓶顶。
相机：4K 3840 × 2160、焦距 2647 px（与 iPhone 17 Pro Max 的会话相同），绕桨心按几圈仰角等间隔布置。
ARKit 位姿 = 板位姿加一个任意刚体变换；raw_info.json 给曝光 2 ms，运动模糊按相邻帧估计约 2 px。

用法：tabletop_synth.py --out <会话目录> [--airfoil apc] [--face flat] [--uiuc apcsp_11x9_geom.txt] [--pe0 11x9-PERF.PE0]
                        [--per-ring 36] [--elevations 20,32,44,56,70] [--dist-mm 400] [--seed 2711] [--preview N]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from propscan import refs as RF  # noqa: E402

REPO = HERE.parents[2]
UIUC_DEFAULT = REPO / "notes/datasets/UIUC_propDB/UIUC-propDB/volume-1/data/apcsp_11x9_geom.txt"
PE0_DEFAULT = REPO / "notes/datasets/APC_official/PE0-FILES_WEB/11x9-PERF.PE0"
BOARD_JSON = HERE.parent / "fixture/ipad13/board_ipad.json"

# 场景尺寸（mm）
IPAD_OUTER = (282.0, 216.0)      # 13 英寸 iPad Pro 外形
SCREEN = (265.0, 199.0)          # 显示区域
BOARD_WITH_MARGIN = (230.0, 174.0)
IPAD_THICK = 6.0
TABLE_HALF = 700.0
SUPPORT_R = 25.0                 # 碘伏瓶
SUPPORT_H = 100.0
HUB_R = 14.0
HUB_H = 12.0
HUB_MID = SUPPORT_H + HUB_H / 2
R_MM = 11.0 * 25.4 / 2

MAT_SCREEN, MAT_TABLE, MAT_SUPPORT, MAT_PROP, MAT_BEZEL = 0, 1, 2, 3, 4
BASE_BGR = {MAT_TABLE: (85.0, 125.0, 165.0), MAT_SUPPORT: (45.0, 70.0, 130.0), MAT_PROP: (58.0, 58.0, 58.0), MAT_BEZEL: (14.0, 14.0, 14.0)}


# ---------------------------------------------------------------- 翼型与桨
def naca4(m, p, t, n=48):
    """NACA 4 位数翼型闭合环：从后缘沿上表面到前缘再沿下表面回后缘。m 最大弯度（弦比），p 其位置，t 厚度比。前缘 (0,0)、后缘 (1,0)。"""
    th = np.linspace(0, math.pi, n)
    x = 0.5 * (1 - np.cos(th))
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1015 * x ** 4)
    if m > 0:
        yc = np.where(x < p, m / p ** 2 * (2 * p * x - x ** 2), m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x ** 2))
        dyc = np.where(x < p, 2 * m / p ** 2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
    else:
        yc = np.zeros_like(x)
        dyc = np.zeros_like(x)
    ang = np.arctan(dyc)
    xu, yu = x - yt * np.sin(ang), yc + yt * np.cos(ang)
    xl, yl = x + yt * np.sin(ang), yc - yt * np.cos(ang)
    xs = np.concatenate([xu[::-1], xl[1:-1]])
    ys = np.concatenate([yu[::-1], yl[1:-1]])
    return xs, ys


def thickness_from_pe0(path):
    """PE0 的 STATION (in) 与 THICKNESS RATIO 列 → [(r/R, t/c)]。"""
    rows = []
    lines = Path(path).read_text(errors="ignore").splitlines()
    k0 = next(i for i, ln in enumerate(lines) if "THICKNESS" in ln and "STATION" in ln)
    for ln in lines[k0 + 2:]:
        parts = ln.split()
        if len(parts) < 9:
            if rows:
                break
            continue
        try:
            st, tr = float(parts[0]), float(parts[7])
        except ValueError:
            if rows:
                break
            continue
        rows.append((st * 25.4 / R_MM, tr))
    return rows


def blade_mesh(table, sign, airfoil, thick_rows=None, n_sec=48):
    xs0, ys0 = None, None
    rr = np.concatenate([np.arange(0.08, 0.95, 0.5 / R_MM), np.arange(0.95, 1.0, 0.15 / R_MM), [1.0]])
    verts = []
    for s in rr:
        sq = max(s, table[0][0])
        cR = RF.interp(table, 1, sq)
        b = math.radians(RF.interp(table, 2, sq))
        c = cR * R_MM
        if airfoil == "sym12":
            xs_c, ys_c = naca4(0.0, 0.4, 0.12, n_sec)
        elif airfoil == "camb12":
            xs_c, ys_c = naca4(0.04, 0.4, 0.12, n_sec)
        else:
            t = RF.interp(thick_rows, 1, min(max(s, thick_rows[0][0]), thick_rows[-1][0]))
            xs_c, ys_c = naca4(0.04, 0.4, float(t), n_sec)
        ev = np.array([0.0, 1.0, 0.0]) * sign
        eu = np.array([0.0, 0.0, 1.0])
        e_chord = math.cos(b) * ev - math.sin(b) * eu
        e_norm = math.sin(b) * ev + math.cos(b) * eu
        base = np.array([sign * s * R_MM, 0.0, HUB_MID])
        verts.append(base + (xs_c[:, None] - 0.5) * c * e_chord + ys_c[:, None] * c * e_norm)
    m = len(verts[0])
    V = np.concatenate(verts, axis=0)
    T = []
    for i in range(len(rr) - 1):
        a, bb = i * m, (i + 1) * m
        for k in range(m):
            k2 = (k + 1) % m
            T.append([a + k, bb + k, a + k2])
            T.append([a + k2, bb + k, bb + k2])
    tipc = len(V)
    V = np.concatenate([V, V[-m:].mean(axis=0, keepdims=True)], axis=0)
    a = (len(rr) - 1) * m
    for k in range(m):
        T.append([a + k, a + (k + 1) % m, tipc])
    T = np.array(T)
    if sign < 0:
        T = T[:, ::-1]
    return V, T


def cylinder(r, z0, z1, n=64, cx=0.0, cy=0.0):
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
    T = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
                  [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    return V, T


def build_scene(table, airfoil, face, thick_rows):
    parts = []
    parts.append((*box(-TABLE_HALF, TABLE_HALF, -TABLE_HALF, TABLE_HALF, -IPAD_THICK - 20.0, -IPAD_THICK), MAT_TABLE))
    bx, by = IPAD_OUTER
    V, T = box(-bx / 2, bx / 2, -by / 2, by / 2, -IPAD_THICK, 0.0)
    parts.append((V, T[2:4], MAT_SCREEN))            # 顶面：屏幕贴图（屏幕以外的顶面在贴图里画成边框色）
    parts.append((V, np.concatenate([T[:2], T[4:]]), MAT_BEZEL))
    parts.append((*cylinder(SUPPORT_R, 0.0, SUPPORT_H), MAT_SUPPORT))
    parts.append((*cylinder(HUB_R, SUPPORT_H, SUPPORT_H + HUB_H), MAT_PROP))
    for sign in (+1, -1):
        Vb, Tb = blade_mesh(table, sign, airfoil, thick_rows)
        if face == "flat":
            Vb = Vb.copy()
            Vb[:, 2] = 2 * HUB_MID - Vb[:, 2]
            Tb = Tb[:, ::-1]
        parts.append((Vb, Tb, MAT_PROP))
    Vs, Ts, Ms = [], [], []
    off = 0
    for V, T, m in parts:
        Vs.append(V)
        Ts.append(np.asarray(T) + off)
        Ms.append(np.full(len(T), m))
        off += len(V)
    return np.concatenate(Vs), np.concatenate(Ts), np.concatenate(Ms)


# ---------------------------------------------------------------- 屏幕贴图（0.1 mm/px，覆盖整个 iPad 顶面）
def screen_texture(board, ppm=10):
    bx, by = IPAD_OUTER
    W, H = int(round(bx * ppm)), int(round(by * ppm))
    img = np.full((H, W), 14, np.uint8)                              # 边框
    sx, sy = SCREEN
    x0, y0 = int(round((bx - sx) / 2 * ppm)), int(round((by - sy) / 2 * ppm))
    img[y0:y0 + int(sy * ppm), x0:x0 + int(sx * ppm)] = 22           # 屏幕底色（深灰）
    mx, my = BOARD_WITH_MARGIN
    x1, y1 = int(round((bx - mx) / 2 * ppm)), int(round((by - my) / 2 * ppm))
    img[y1:y1 + int(my * ppm), x1:x1 + int(mx * ppm)] = 255          # 板面白底
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, board["dict"]))
    side = int(round(board["marker_mm"] * ppm))
    for mk in board["markers"]:
        tl = mk["corners_mm"][0]
        px = int(round((tl[0] + bx / 2) * ppm))
        py = int(round((by / 2 - tl[1]) * ppm))
        img[py:py + side, px:px + side] = cv2.aruco.generateImageMarker(d, int(mk["id"]), side, borderBits=1)
    return img, ppm


# ---------------------------------------------------------------- 相机与渲染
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


def render(scene, mats, tex, tex_ppm, K, W, H, W_T_c, normals, colour=True):
    extr = np.linalg.inv(W_T_c)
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
    P = r[..., :3] + r[..., 3:] * np.where(hit, t, 0.0)[..., None]
    Pc = (P - W_T_c[:3, 3]) @ W_T_c[:3, :3]
    depth = np.where(hit, Pc[..., 2], 0.0).astype(np.float32)
    if not colour:
        return depth, None
    pid = np.where(hit, prim, 0)
    m = np.where(hit, mats[pid], -1)
    view = -r[..., 3:] / np.linalg.norm(r[..., 3:], axis=-1, keepdims=True)
    lam = np.abs((normals[pid] * view).sum(-1))
    shade = (0.45 + 0.55 * lam)[..., None]
    img = np.full((H, W, 3), 30.0, np.float32)
    for mat, bgr in BASE_BGR.items():
        sel = m == mat
        img[sel] = (np.array(bgr, np.float32) * shade)[sel]
    bx, by = IPAD_OUTER
    u = np.clip(((P[..., 0] + bx / 2) * tex_ppm).astype(int), 0, tex.shape[1] - 1)
    v = np.clip(((by / 2 - P[..., 1]) * tex_ppm).astype(int), 0, tex.shape[0] - 1)
    tv = tex[v, u].astype(np.float32)
    sel = m == MAT_SCREEN
    scr = (0.92 + 0.08 * lam)[..., None] * tv[..., None]           # 屏幕自发光，几乎不随视角变
    img[sel] = np.repeat(scr, 3, axis=-1)[sel]
    return depth, np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- 主流程
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="会话目录（新建）")
    ap.add_argument("--airfoil", choices=["sym12", "camb12", "apc"], default="apc")
    ap.add_argument("--face", choices=["camber", "flat"], default="flat")
    ap.add_argument("--uiuc", default=str(UIUC_DEFAULT))
    ap.add_argument("--pe0", default=str(PE0_DEFAULT))
    ap.add_argument("--board", default=str(BOARD_JSON))
    ap.add_argument("--prop-model", default="APC 11x9")
    ap.add_argument("--per-ring", type=int, default=36)
    ap.add_argument("--elevations", default="20,32,44,56,70")
    ap.add_argument("--top-frames", type=int, default=8, help="另加 85° 俯视帧数")
    ap.add_argument("--dist-mm", type=float, default=400.0)
    ap.add_argument("--dt", type=float, default=0.45, help="相邻帧时间间隔 s")
    ap.add_argument("--seed", type=int, default=2711)
    ap.add_argument("--preview", type=int, default=0, help="只渲染前 N 帧（看效果用）")
    args = ap.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    board = json.loads(Path(args.board).read_text())
    table = RF.load_uiuc(args.uiuc)["rows"]
    thick = thickness_from_pe0(args.pe0) if args.airfoil == "apc" else None
    V, T, mats = build_scene(table, args.airfoil, args.face, thick)
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(T))
    mesh.compute_triangle_normals()
    normals = np.asarray(mesh.triangle_normals)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    tex, ppm = screen_texture(board)
    print(f"场景：顶点 {len(V)}，三角形 {len(T)}；翼型 {args.airfoil}，{args.face} 朝上；R = {R_MM:.1f} mm，桨心高 {HUB_MID:.1f} mm")

    Wc, Hc = 3840, 2160
    fx = 2646.68
    Kc = np.array([[fx, 0, Wc / 2 - 0.5], [0, fx, Hc / 2 - 0.5], [0, 0, 1]])
    Wd, Hd = 256, 144
    sx = Wd / Wc
    Kd = np.array([[fx * sx, 0, (Kc[0, 2] + 0.5) * sx - 0.5], [0, fx * sx, (Kc[1, 2] + 0.5) * sx - 0.5], [0, 0, 1]])
    target = (0.0, 0.0, HUB_MID)
    poses = []
    for j, el in enumerate(float(x) for x in args.elevations.split(",")):
        poses += ring_poses(args.per_ring, el, args.dist_mm, target, phase=0.07 * j)
    if args.top_frames:
        poses += ring_poses(args.top_frames, 85.0, args.dist_mm, target, phase=0.3)
    if args.preview:
        poses = poses[:: max(1, len(poses) // args.preview)][: args.preview]

    Rg, _ = cv2.Rodrigues(np.array([0.3, -0.5, 1.1]))
    Gw = np.eye(4)
    Gw[:3, :3] = Rg
    Gw[:3, 3] = [0.42, -0.13, 0.77]
    flip = np.diag([1.0, -1.0, -1.0, 1.0])

    sess = Path(args.out)
    (sess / "frames").mkdir(parents=True, exist_ok=True)
    meta = {"board": {"cols": board["cols"], "dict": board["dict"], "gap_mm": board["gap_mm"], "margin_mm": 6, "marker_mm": board["marker_mm"],
                      "name": "ipad13_8x6_22mm", "rows": board["rows"], "type": board["type"]},
            "created_utc": "2026-10-25T00:00:00Z", "depth_format": "float32_le_meters", "device": "synthetic", "notes":
            f"tabletop_synth.py：{Path(args.uiuc).name} 的 c/R、β，翼型 {args.airfoil}，{args.face} 朝上；瓶子半径 {SUPPORT_R} 高 {SUPPORT_H}；桨心高 {HUB_MID}",
            "os_version": "n/a", "pose_source": "board", "prop_model": args.prop_model, "route": "rear",
            "session_id": sess.name, "setup": "tabletop", "surface_prep": "none"}
    (sess / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    truth = {"uiuc": args.uiuc, "airfoil": args.airfoil, "face": args.face, "R_mm": R_MM, "hub_mid_mm": HUB_MID, "support_r_mm": SUPPORT_R,
             "support_h_mm": SUPPORT_H, "stations": [{"r_R": r, "c_R": c, "beta_deg": b} for r, c, b in table],
             "thickness_rows": thick, "cameras": {"n": len(poses), "elevations": args.elevations, "per_ring": args.per_ring, "dist_mm": args.dist_mm}}
    (sess / "truth.json").write_text(json.dumps(truth, ensure_ascii=False, indent=1))
    raw_info = {}
    for i, W_T_c in enumerate(poses):
        depth, _ = render(scene, mats, tex, ppm, Kd, Wd, Hd, W_T_c, normals, colour=False)
        _, bgr = render(scene, mats, tex, ppm, Kc, Wc, Hc, W_T_c, normals)
        bgr = cv2.GaussianBlur(bgr, (0, 0), 0.6)
        noise = rng.normal(0, 2.0, bgr.shape).astype(np.float32)
        bgr = np.clip(bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        dn = rng.normal(0, 2.0, depth.shape).astype(np.float32)
        depth = np.where(depth > 0, depth + dn, 0.0).astype(np.float32)
        stem = sess / "frames" / f"{i:06d}"
        cv2.imwrite(str(stem) + ".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (depth / 1000.0).astype("<f4").tofile(str(stem) + ".depth")
        np.full(depth.shape, 2, np.uint8).tofile(str(stem) + ".conf")
        W_T_c_m = W_T_c.copy()
        W_T_c_m[:3, 3] /= 1000.0
        arkit = Gw @ W_T_c_m @ flip
        hdr = {"depth_size": [Wd, Hd], "has_conf": True, "index": i, "intrinsics": [Kc[0, 0], Kc[1, 1], Kc[0, 2], Kc[1, 2]],
               "pose_arkit": arkit.flatten(order="F").tolist(), "rgb_size": [Wc, Hc], "t_sec": args.dt * i}
        Path(str(stem) + ".json").write_text(json.dumps(hdr))
        raw_info[i] = {"tracking": "追踪正常", "exposure_s": 0.002, "iso": 100, "lens_pos": 0.5}
        if (i + 1) % 20 == 0 or i + 1 == len(poses):
            print(f"渲染 {i + 1}/{len(poses)}  ({time.time() - t0:.0f} s)", flush=True)
    (sess / "raw_info.json").write_text(json.dumps(raw_info))
    print(f"会话写在 {sess}，{len(poses)} 帧，用时 {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
