#!/usr/bin/env python3
"""核对 App 里 iPad 标记板的画法（2026-09-23）。

1. App 包里的 board_ipad.json 与 fixture/ipad13/board_ipad.json 是同一个文件：project.yml 直接引用 fixture 里的文件，
   已构建的 PropScan.app 里那份与之逐字节相同。
2. 用 swiftc 把 App 的 BoardDrawing.swift、SessionMeta.swift、BoardCanvas.swift 与 render_board_check.swift 编在一起，
   按 App 的画法渲染三张 PNG（见 render_board_check.swift 开头）。
3. 每张图用 OpenCV ArUco 检测：48 个标记全部认出、编号不重复；按检测到的中心位置分行分列，编号 = 行 × 8 + 列（第 0 行在上）；
   四个角与按 JSON 算出的像素位置的差。
4. 白缝：相邻两个黑格的共边两侧各 1 像素内应当全黑，记录最大灰度。一次填充的两张图要求不超过 3；
   逐个分开填充的对照图应当查出缝，用来说明这项检查有效。
5. 板外颜色：每张图四个角（离边 2 像素）的灰度应等于 JSON 的 display.background_rgb 换成灰度的值（BT.601 亮度，
   文件里没有这个键时是中灰 128），允许差 3。期望值由 render_board_check 按同一份 JSON 算出，本脚本另按 JSON 核算一遍。

用法：pipeline/.venv/bin/python pipeline/tools/check_app_board.py --out <目录> [--board fixture/ipad13/board_ipad.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

APP = Path(__file__).resolve().parents[2]          # app/PropScan
SEAM_MAX = 3                                       # 一次填充时共边处允许的最大灰度（0 为纯黑）
BACKGROUND_TOL = 3                                 # 板外颜色允许的灰度差
CORNER_MAX_PX = 0.5                                # 角点位置允许的最大偏差（像素）


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_resource(board_path: Path):
    yml = (APP / "project.yml").read_text(encoding="utf-8")
    rel = board_path.resolve().relative_to(APP).as_posix()
    referenced = f"path: {rel}" in yml
    built = []
    for app in sorted((APP / "build" / "Build" / "Products").glob("*/PropScan.app")):
        p = app / "board_ipad.json"
        built.append({"bundle": str(p), "exists": p.exists(),
                      "identical": p.exists() and p.read_bytes() == board_path.read_bytes()})
    return {"project_yml_references": rel if referenced else None, "fixture_sha256": sha256(board_path),
            "built_bundles": built,
            "ok": referenced and all(b["identical"] for b in built)}


def build_and_render(board_path: Path, out: Path):
    exe = out / "render_board_check"
    env = dict(os.environ)
    env.setdefault("DEVELOPER_DIR", "/Applications/Xcode.app/Contents/Developer")
    srcs = [APP / "Core/Sources/BoardDrawing.swift", APP / "Core/Sources/SessionMeta.swift",
            APP / "iOS/Sources/Views/BoardCanvas.swift", APP / "pipeline/tools/render_board_check.swift"]
    subprocess.run(["xcrun", "swiftc", "-O", "-parse-as-library", "-module-name", "RenderBoardCheck",
                    *map(str, srcs), "-o", str(exe)], check=True, env=env)
    subprocess.run([str(exe), str(board_path), str(out)], check=True, env=env, stdout=subprocess.DEVNULL)
    return json.loads((out / "render_params.json").read_text())


def expected_corners_px(board, mm_per_px, origin):
    """每个标记四角的 OpenCV 像素坐标（像素中心在整数坐标，所以边界位置减 0.5）。"""
    m = board["display"]["margin_mm"]
    out = {}
    for mk in board["markers"]:
        pts = []
        for X, Y, *_ in mk["corners_mm"]:
            x = origin[0] + (m + board["width_mm"] / 2 + X) / mm_per_px - 0.5
            y = origin[1] + (m + board["height_mm"] / 2 - Y) / mm_per_px - 0.5
            pts.append((x, y))
        out[mk["id"]] = np.array(pts)
    return out


def background_grey(board):
    """JSON 里板外颜色换成的灰度（与 App 相同：缺失或写错时中灰 128）。"""
    rgb = board.get("display", {}).get("background_rgb")
    if not (isinstance(rgb, list) and len(rgb) == 3 and all(isinstance(v, int) and 0 <= v <= 255 for v in rgb)):
        rgb = [128, 128, 128]
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def corner_greys(gray):
    H, W = gray.shape
    return [int(gray[y, x]) for y, x in ((2, 2), (2, W - 3), (H - 3, 2), (H - 3, W - 3))]


def detect(gray, dict_name):
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name)), params)
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2).astype(float) for c, i in zip(corners, ids.flatten())}


def grid_ids_from_positions(found, cols, rows):
    """只按检测到的中心位置分行分列（y 小的在上），返回 {id: (行, 列)}。"""
    centres = {i: c.mean(axis=0) for i, c in found.items()}
    by_y = sorted(centres, key=lambda i: centres[i][1])
    out = {}
    for r in range(rows):
        row_ids = sorted(by_y[r * cols:(r + 1) * cols], key=lambda i: centres[i][0])
        for c, i in enumerate(row_ids):
            out[i] = (r, c)
    return out


def seam_max(gray, board, mm_per_px, origin):
    """相邻黑格共边两侧各 1 像素内的最大灰度；返回 (竖直相邻的最大值, 水平相邻的最大值, 检查的共边数)。"""
    m = board["display"]["margin_mm"]
    H, W = gray.shape
    v_max = h_max = 0
    n = 0
    for mk in board["markers"]:
        bits = np.array(mk["bits"])
        k = bits.shape[0]
        cell = board["marker_mm"] / k
        x0 = m + board["width_mm"] / 2 + mk["corners_mm"][0][0]
        y0 = m + board["height_mm"] / 2 - mk["corners_mm"][0][1]
        for r in range(k):
            for c in range(k):
                if bits[r, c] != 0:
                    continue
                if r + 1 < k and bits[r + 1, c] == 0:      # 下面也是黑格：水平的共边
                    yb = origin[1] + (y0 + (r + 1) * cell) / mm_per_px
                    xa = origin[0] + (x0 + (c + 0.2) * cell) / mm_per_px
                    xb = origin[0] + (x0 + (c + 0.8) * cell) / mm_per_px
                    patch = gray[int(np.floor(yb - 1)):int(np.floor(yb + 1)) + 1, int(np.ceil(xa)):int(np.floor(xb)) + 1]
                    v_max = max(v_max, int(patch.max()))
                    n += 1
                if c + 1 < k and bits[r, c + 1] == 0:      # 右边也是黑格：竖直的共边
                    xb_ = origin[0] + (x0 + (c + 1) * cell) / mm_per_px
                    ya = origin[1] + (y0 + (r + 0.2) * cell) / mm_per_px
                    yb_ = origin[1] + (y0 + (r + 0.8) * cell) / mm_per_px
                    patch = gray[int(np.ceil(ya)):int(np.floor(yb_)) + 1, int(np.floor(xb_ - 1)):int(np.floor(xb_ + 1)) + 1]
                    h_max = max(h_max, int(patch.max()))
                    n += 1
    return v_max, h_max, n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--board", default=str(APP / "fixture/ipad13/board_ipad.json"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    board_path = Path(args.board).resolve()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    board = json.loads(board_path.read_text())
    cols, rows = board["cols"], board["rows"]
    n_expected = cols * rows

    result = {"board": str(board_path), "resource": check_resource(board_path)}
    params = build_and_render(board_path, out)
    result["swift"] = {k: params[k] for k in ("problems", "meta_board_matches_json", "n_black_rects",
                                              "background_rgb_used", "background_grey_expected")}
    bg_expected = background_grey(board)
    result["background_grey_expected"] = round(bg_expected, 1)
    ok = (result["resource"]["ok"] and not params["problems"] and params["meta_board_matches_json"]
          and abs(params["background_grey_expected"] - bg_expected) <= 1)

    result["images"] = []
    for im in params["images"]:
        path = out / im["file"]
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        found = detect(gray, board["dict"])
        exp = expected_corners_px(board, im["mm_per_px"], im["origin_px"])
        ids = sorted(found)
        corner_err = {i: float(np.abs(found[i] - exp[i]).max()) for i in ids if i in exp}
        grid = grid_ids_from_positions(found, cols, rows) if len(found) == n_expected else {}
        grid_bad = [i for i, (r, c) in grid.items() if i != r * cols + c]
        v_max, h_max, n_pairs = seam_max(gray, board, im["mm_per_px"], im["origin_px"])
        seams = max(v_max, h_max) > SEAM_MAX
        corners = corner_greys(gray)
        bg_ok = all(abs(v - bg_expected) <= BACKGROUND_TOL for v in corners)
        rec = {"file": str(path), "renderer": im["renderer"], "size_px": [gray.shape[1], gray.shape[0]],
               "mm_per_px": im["mm_per_px"], "n_detected": len(found),
               "ids_ok": ids == list(range(n_expected)),
               "id_equals_row_x_cols_plus_col": bool(grid) and not grid_bad,
               "max_corner_error_px": max(corner_err.values()) if corner_err else None,
               "seam_max_grey_horizontal_edges": v_max, "seam_max_grey_vertical_edges": h_max,
               "seam_edges_checked": n_pairs, "seams_found": seams, "expect_seams": im["expect_seams"],
               "background_grey_at_corners": corners, "background_ok": bg_ok}
        if im["expect_seams"]:
            rec["ok"] = rec["ids_ok"] and seams and bg_ok          # 对照图：要查出缝，说明检查有效
        else:
            rec["ok"] = (rec["ids_ok"] and rec["id_equals_row_x_cols_plus_col"] and not seams and bg_ok
                         and rec["max_corner_error_px"] is not None and rec["max_corner_error_px"] <= CORNER_MAX_PX)
        ok = ok and rec["ok"]
        result["images"].append(rec)
    result["ok"] = ok
    (out / "check_app_board.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
