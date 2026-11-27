#!/usr/bin/env python3
"""离线板位姿验收：实际 HTML 矢量图栅格化、56 个有噪声的 4K 视角、补帧和拒绝规则。

只有板、没有桨，不把此试验当作弦长和桨叶角的端到端验收。
用法：python tools/test_tabletop_board.py --display <board_display.html> --board <board_ipad.json> --out <dir>
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from propscan.board import BoardPoseEstimator
from propscan.session import Session
from propscan import tabletop_board as TB


def rasterize_display(html_path, ppm=10):
    """独立读取 HTML 里真正绘制的 SVG path，避免只验证另画的一张板图。"""
    html = Path(html_path).read_text()
    svg = ET.fromstring(re.search(r'<svg\b.*?</svg>', html, re.S).group())
    _, _, w, h = map(float, svg.attrib['viewBox'].split())
    image = np.full((round(h * ppm), round(w * ppm)), 255, np.uint8)
    paths = svg.findall('{http://www.w3.org/2000/svg}path')
    pattern = r'M([\d.]+),([\d.]+)h([\d.]+)v([\d.]+)h-([\d.]+)z'
    for p in paths:
        cells = re.findall(pattern, p.attrib['d'])
        if not cells:
            raise ValueError('不认识显示页的 SVG path，不能跳过验证')
        for x, y, dx, dy, back in cells:
            x, y, dx, dy, back = map(float, (x, y, dx, dy, back))
            assert dx == back
            image[round(y * ppm):round((y + dy) * ppm), round(x * ppm):round((x + dx) * ppm)] = 0
    return image, w, h


def look_at(eye):
    f = -np.asarray(eye, float)
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    W = np.eye(4)
    W[:3, :3] = np.stack([r, np.cross(f, r), f], axis=1)
    W[:3, 3] = eye
    return W


def error_stats(rows):
    return {field: {"median": float(np.median([r[field] for r in rows])),
                    "max": float(np.max([r[field] for r in rows]))}
            for field in ("camera_translation_error_mm", "rotation_error_deg")}


def protocol_checks(out):
    """已知刚体变换，独立核对左右乘、米/毫米、最近时间、RMS 拒绝和无板失败。"""
    G = np.eye(4)
    G[:3, :3] = cv2.Rodrigues(np.array([0.2, -0.4, 0.3]))[0]
    G[:3, 3] = [0.4, -0.2, 0.7]
    truth = [look_at(np.array([0.25, 0.01 * i, 0.3])) for i in range(6)]
    times = [0, 1, 4, 8, 9, 20]
    answers = []
    for i, W in enumerate(truth):
        T = np.linalg.inv(W)
        T[:3, 3] *= 1000
        answers.append((None, 0, None) if i in (0, 5) else (T, 12, 8.0 if i == 2 else 0.2))
    def make_session():
        return SimpleNamespace(frames=[SimpleNamespace(index=i, t_sec=t, pose_arkit=G @ W,
                               intrinsics=(100, 100, 50, 50), read_gray=lambda: np.zeros((2, 2), np.uint8))
                               for i, (t, W) in enumerate(zip(times, truth))])
    sess = make_session()
    with patch.object(TB, 'BoardPoseEstimator') as est:
        est.return_value.estimate.side_effect = answers
        est.return_value.detect.return_value = ([], [])      # 估计标记向内偏差时没有可用的帧：不补偿
        result = TB.solve_board_poses(sess, list(range(6)), {}, out / 'protocol', log=lambda *a: None)
    sources = [r['source'] for r in result['frames']]
    anchors = [r['anchor_frame_index'] for r in result['frames']]
    assert sources == ['arkit_bridged', 'board', 'arkit_bridged', 'board', 'board', 'arkit_bridged']
    assert anchors == [1, 1, 1, 3, 4, 4]  # 按时间，不是按帧下标
    assert result['frames'][2]['rejection_reason'] == 'reprojection_rms_exceeded'
    max_abs = max(float(np.abs(fr.pose_arkit - W).max()) for fr, W in zip(sess.frames, truth))
    assert max_abs < 1e-12
    TB.mark_selected(result, [1, 4], out / 'protocol')
    assert sum(r['selected_for_reconstruction'] for r in result['frames']) == 2
    empty = make_session()
    before = [f.pose_arkit.copy() for f in empty.frames]
    with patch.object(TB, 'BoardPoseEstimator') as est:
        est.return_value.estimate.return_value = (None, 0, None)
        est.return_value.detect.return_value = ([], [])
        try:
            TB.solve_board_poses(empty, list(range(6)), {}, out / 'no_board', log=lambda *a: None)
        except ValueError:
            pass
        else:
            raise AssertionError('全程无板时必须失败')
    assert all(np.array_equal(a, f.pose_arkit) for a, f in zip(before, empty.frames))
    return {'passed': True, 'max_matrix_abs_error': max_abs, 'sources': sources, 'anchors': anchors,
            'checks': ['nearest_time', 'leading_and_trailing_bridge', 'rms_rejection',
                       'coordinate_axes_and_units', 'selection_flags', 'no_board_failure_without_mutation']}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--display', required=True)
    ap.add_argument('--board', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(Path(args.board).read_text())
    texture, wmm, hmm = rasterize_display(args.display)
    cv2.imwrite(str(out / 'display_raster.png'), texture)
    detector = BoardPoseEstimator(cfg)
    corners, ids = detector.detect(texture)
    assert sorted(ids) == list(range(len(cfg['markers']))), ids
    corner_errors = []
    for c, mid in zip(corners, ids):
        obj = np.array(cfg['markers'][mid]['corners_mm'])
        expected = np.column_stack([(obj[:, 0] + wmm / 2) * 10 - 0.5,
                                    (hmm / 2 - obj[:, 1]) * 10 - 0.5])
        corner_errors.extend(np.linalg.norm(c - expected, axis=1))
    assert max(corner_errors) < 1.0  # 含左上/右上/右下/左下朝向核对
    Wc, Hc = 3840, 2160
    K = np.array([[2689.0, 0, Wc / 2 - 0.5], [0, 2689.0, Hc / 2 - 0.5], [0, 0, 1]])
    obj = np.array([[-wmm/2, hmm/2, 0], [wmm/2, hmm/2, 0],
                    [wmm/2, -hmm/2, 0], [-wmm/2, -hmm/2, 0]], float)
    ht, wt = texture.shape
    src = np.array([[-0.5, -0.5], [wt-0.5, -0.5], [wt-0.5, ht-0.5], [-0.5, ht-0.5]], np.float32)
    rng = np.random.default_rng(2711)
    sess_dir = out / 'session_synthetic'
    frames = sess_dir / 'frames'
    frames.mkdir(parents=True, exist_ok=True)
    (sess_dir / 'meta.json').write_text(json.dumps({'session_id': 'synthetic_board_only', 'route': 'rear',
                                                  'board': cfg, 'depth_format': 'float32_le_meters'}))
    G = np.eye(4)
    G[:3, :3] = cv2.Rodrigues(np.array([0.3, -0.5, 1.1]))[0]
    G[:3, 3] = [0.42, -0.13, 0.77]
    flip = np.diag([1., -1, -1, 1])
    truth, raw_info = [], {}
    for i, (el, az) in enumerate((el, az) for el in (15, 25, 35, 45, 55, 65, 80) for az in np.arange(8) * 45):
        dist = (300, 400, 500)[i % 3]
        e, a = np.radians([el, az])
        W = look_at(dist * np.array([np.cos(e)*np.cos(a), np.cos(e)*np.sin(a), np.sin(e)]))
        T = np.linalg.inv(W)
        uv = cv2.projectPoints(obj, cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], K, None)[0].reshape(-1, 2)
        tex = texture.copy()
        occlusion = 'none'
        if i % 3 == 1:
            cv2.circle(tex, (wt//2, ht//2), 200, 128, -1)
            occlusion = '40mm_diameter_disc'
        elif i % 3 == 2:
            tex[ht//4:3*ht//4, :] = 128
            occlusion = 'middle_half_height'
        image = cv2.warpPerspective(tex, cv2.getPerspectiveTransform(src, uv.astype(np.float32)), (Wc, Hc),
                                    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=128)
        image = cv2.GaussianBlur(image, (0, 0), 0.65)
        image = np.clip(image.astype(np.float32) + rng.normal(0, 2.0, image.shape).astype(np.float32), 0, 255).astype(np.uint8)
        stem = frames / f'{i:06d}'
        cv2.imwrite(str(stem) + '.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        Wm = W.copy()
        Wm[:3, 3] /= 1000
        header = {'index': i, 't_sec': i * 0.1, 'intrinsics': [K[0,0], K[1,1], K[0,2], K[1,2]],
                  'rgb_size': [Wc, Hc], 'depth_size': [256, 144], 'has_conf': False,
                  'pose_arkit': (G @ Wm @ flip).flatten(order='F').tolist()}
        Path(str(stem) + '.json').write_text(json.dumps(header))
        # 无限桌面深度只用于板平面核对；彩色图仍然没有桨。
        yy, xx = np.mgrid[:144, :256]
        scale = 256 / Wc
        rays = np.stack([(xx - ((K[0,2]+0.5)*scale-0.5))/(K[0,0]*scale),
                         (yy - ((K[1,2]+0.5)*scale-0.5))/(K[1,1]*scale), np.ones_like(xx)], -1)
        directions = rays @ W[:3,:3].T
        with np.errstate(divide='ignore', invalid='ignore'):
            depth = -W[2,3] / directions[...,2]
        depth = np.where((depth > 0) & (depth < 2000), depth / 1000, 0)
        depth.astype('<f4').tofile(str(stem) + '.depth')
        raw_info[i] = {'tracking': '追踪正常', 'exposure_s': 0.00001}
        truth.append({'frame_index': i, 'T_board_from_cam_m': Wm.tolist(), 'distance_mm': dist,
                      'elevation_deg': el, 'azimuth_deg': int(az), 'occlusion': occlusion})
        if (i+1) % 8 == 0:
            print(f'合成 4K 帧 {i+1}/56', flush=True)
    (sess_dir / 'raw_info.json').write_text(json.dumps(raw_info))
    (out / 'truth.json').write_text(json.dumps(truth, indent=2))
    session = Session(sess_dir)
    result = TB.solve_board_poses(session, list(range(len(truth))), cfg, out / 'poses')
    errors = []
    for ref, row in zip(truth, result['frames']):
        gt = np.array(ref['T_board_from_cam_m'])
        pred = np.array(row['T_board_from_cam_m'])
        errors.append(dict(ref, source=row['source'], n_markers=row['n_markers'], rms_px=row['reprojection_rms_px'],
                           camera_translation_error_mm=float(np.linalg.norm(pred[:3,3]-gt[:3,3])*1000),
                           rotation_error_deg=TB.rotation_deg(pred[:3,:3] @ gt[:3,:3].T)))
    (out / 'pose_errors.json').write_text(json.dumps(errors, indent=2))
    direct = [r for r in errors if r['source'] == 'board']
    stats = {'n_frames': len(truth), 'n_board': len(direct), 'n_bridged': result['n_arkit_bridged'],
             'rgb_size': [Wc, Hc], 'distance_mm': [300, 500], 'elevation_deg': [15, 80],
             'noise_sigma_gray': 2.0, 'blur_sigma_px': 0.65, 'jpeg_quality': 95,
             'display_ids': sorted(ids), 'display_corner_max_error_px': float(max(corner_errors)),
             'all': error_stats(errors), 'direct': error_stats(direct),
             'by_occlusion': {key: error_stats([r for r in direct if r['occlusion'] == key])
                              for key in ('none', '40mm_diameter_disc', 'middle_half_height')},
             'protocol': protocol_checks(out),
             # 合成图的标记没有向内偏差，估出的量应接近 0（真机数据约 0.2 mm）
             'marker_edge_inset_mm': result.get('marker_edge_inset_mm'),
             'geometry_comparison': {'status': 'not_run', 'reason': '允许的只有板的合成验证；没有桨，不能验证 0.5% / 0.2°'},
             'pose_test_pass': len(direct) >= 40 and max(r['camera_translation_error_mm'] for r in direct) < 1.0
                              and max(r['rotation_error_deg'] for r in direct) < 0.2}
    (out / 'metrics.json').write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0 if stats['pose_test_pass'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
