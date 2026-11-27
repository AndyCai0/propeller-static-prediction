#!/usr/bin/env python3
"""前置路（TrueDepth）深度试验的离线检查（2026-10-08）。

用途：Andy 10-08 问前置 Face ID 深度图能不能把截面量得更细。决定先不改功能，只用现有 App 的前置路采两个会话，
用这个脚本看三件事，再决定要不要把引导和流水线接到前置路：
  1. 会话里有没有位姿（pose_arkit）和深度，深度的尺寸、帧率、有效像素比例、量程；
  2. 平面会话：对着平放的哑光纸拍，每帧在中央区域拟合平面，报残差 RMS、95 分位、随离中心距离的系统弯曲，
     以及手机静止那段逐像素随时间的噪声；这几项直接告诉我们它在 25 cm 的噪声和偏差（外形法现在的厚度离散约 0.5 mm，
     凹深要 0.1 mm，深度图要明显低于 0.2 mm 才值得接）；
  3. 桨会话：抽几帧把彩色帧、深度伪彩、沿画面中线的深度剖线拼成图，看桨叶边缘的深度是不是混进背景。
会话目录只读，输出全部写到 --out。后置路（LiDAR）会话也能运行，用来核对脚本本身。

用法（在 app/PropScan/pipeline 下）：
  .venv/bin/python tools/front_depth_check.py <会话目录> --out <输出目录> [--mode auto|plane|prop] [--max-frames 120]
  --mode auto：meta 的 notes 或 prop_model 里含“平面”“plane”“纸”时按平面，否则按桨；两种都会先出第 1 项。
  --roi 0.6：平面拟合用深度图中央这么大比例的区域（宽、高各取 60%）。
  --still 0 10：手机静止的时间段（秒，相对第一帧），用来算逐像素随时间的噪声；不给就用前 5 秒。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from propscan.session import Session  # noqa: E402

cv2.setNumThreads(0)


def depth_points(d, K, roi):
    """深度图中央 roi 比例区域里的有效点 → 相机系三维点（米）与像素坐标。"""
    h, w = d.shape
    fx, fy, cx, cy = K
    y0, y1 = int(h * (1 - roi) / 2), int(h * (1 + roi) / 2)
    x0, x1 = int(w * (1 - roi) / 2), int(w * (1 + roi) / 2)
    ys, xs = np.mgrid[y0:y1, x0:x1]
    z = d[y0:y1, x0:x1]
    ok = np.isfinite(z) & (z > 0.05) & (z < 2.0)
    xs, ys, z = xs[ok], ys[ok], z[ok]
    X = (xs - cx) / fx * z
    Y = (ys - cy) / fy * z
    return np.stack([X, Y, z], axis=1), xs, ys


def fit_plane(P, iters=3, k=3.0):
    """最小二乘平面，剔除 k 倍标准差以外的点再拟合；返回 (法向, 到原点距离, 残差)。"""
    m = np.ones(len(P), bool)
    for _ in range(iters):
        c = P[m].mean(axis=0)
        u, s, vt = np.linalg.svd(P[m] - c, full_matrices=False)
        n = vt[2]
        res = (P - c) @ n
        sd = res[m].std()
        m = np.abs(res) < k * max(sd, 1e-6)
    # 法向符号由 SVD 任意给出，距离取绝对值，否则逐帧在 ±dist 之间跳
    return n, abs(float(c @ n)), res, m


def summarise(sess, log):
    fr = sess.frames
    n_pose = sum(1 for f in fr if f.pose_arkit is not None)
    t = np.array([f.t_sec for f in fr])
    info = {"route": sess.route, "front_mode": sess.meta.get("front_mode"), "n_frames": len(fr),
            "n_with_pose": n_pose, "rgb_size": fr[0].rgb_size if fr else None, "depth_size": fr[0].depth_size if fr else None,
            "intrinsics": fr[0].intrinsics if fr else None, "duration_s": float(t[-1] - t[0]) if len(t) > 1 else 0.0,
            "frames_fps": float((len(t) - 1) / (t[-1] - t[0])) if len(t) > 1 and t[-1] > t[0] else None}
    valid, rng = [], []
    for f in fr[:: max(1, len(fr) // 40)]:
        try:
            d = f.read_depth()
        except Exception as e:  # noqa: BLE001
            info["depth_read_error"] = str(e)
            break
        ok = np.isfinite(d) & (d > 0)
        valid.append(ok.mean())
        if ok.any():
            rng.append((float(np.percentile(d[ok], 5)), float(np.percentile(d[ok], 50)), float(np.percentile(d[ok], 95))))
    info["depth_valid_fraction_median"] = float(np.median(valid)) if valid else None
    info["depth_m_p5_p50_p95_median"] = [float(np.median([r[i] for r in rng])) for i in range(3)] if rng else None
    log(f"路别 {info['route']}，前置方式 {info['front_mode']}，帧 {info['n_frames']}（有位姿 {n_pose}），时长 {info['duration_s']:.1f} s，"
        f"frames/ 帧率 {info['frames_fps'] and round(info['frames_fps'], 1)}；彩色 {info['rgb_size']}，深度 {info['depth_size']}，内参 {info['intrinsics']}")
    log(f"深度有效像素比例中位 {info['depth_valid_fraction_median']}，量程 5/50/95 分位（m）{info['depth_m_p5_p50_p95_median']}")
    if n_pose == 0:
        log("注意：没有一帧带 ARKit 位姿。ARKit 前置方式没给位姿，或用的是 AVFoundation 备用方式。")
    return info


def check_plane(sess, out: Path, roi, still, max_frames, log):
    fr = sess.frames
    step = max(1, len(fr) // max_frames)
    rows = []
    t0 = fr[0].t_sec
    stack, stack_t = [], []
    for f in fr[::step]:
        d = f.read_depth()
        P, xs, ys = depth_points(d, f.depth_intrinsics(), roi)
        if len(P) < 200:
            continue
        n, dist, res, m = fit_plane(P)
        rms = float(np.sqrt(np.mean(res[m] ** 2)))
        p95 = float(np.percentile(np.abs(res[m]), 95))
        # 系统弯曲：残差对离深度图中心距离的二次拟合（镜头或标定造成的碗形）
        h, w = d.shape
        r = np.hypot(xs - w / 2, ys - h / 2) / (0.5 * np.hypot(w, h))
        A = np.stack([r ** 2, np.ones_like(r)], axis=1)
        coef, *_ = np.linalg.lstsq(A[m], res[m], rcond=None)
        # 深度量化：中央 80×80 块里不同深度值的最小间隔（TrueDepth 的深度并非连续值）
        hh, ww = d.shape
        blk = d[hh // 2 - 40:hh // 2 + 40, ww // 2 - 40:ww // 2 + 40]
        uq = np.unique(blk[np.isfinite(blk) & (blk > 0)])
        qstep = float(np.diff(uq).min()) * 1000 if len(uq) > 1 else float("nan")
        rows.append({"index": f.index, "t_rel_s": f.t_sec - t0, "dist_m": dist, "tilt_deg": float(np.degrees(np.arccos(abs(n[2])))),
                     "n_pts": int(m.sum()), "resid_rms_mm": rms * 1000, "resid_p95_mm": p95 * 1000,
                     "bowl_mm_at_corner": float(coef[0]) * 1000, "quant_step_mm": qstep, "n_unique_centre": int(len(uq))})
        if still[0] <= f.t_sec - t0 <= still[1]:
            stack.append(d); stack_t.append(f.t_sec - t0)
    if not rows:
        log("平面：没有一帧有足够的有效深度点"); return None
    with open(out / "plane_frames.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    med = {k: float(np.median([r[k] for r in rows])) for k in ("dist_m", "tilt_deg", "resid_rms_mm", "resid_p95_mm", "bowl_mm_at_corner", "quant_step_mm", "n_unique_centre")}
    summ = {"n_frames_fitted": len(rows), "median": med,
            "dist_sd_over_frames_mm": float(np.std([r["dist_m"] for r in rows])) * 1000}
    log(f"平面：拟合 {len(rows)} 帧；距离中位 {med['dist_m']*1000:.1f} mm（逐帧标准差 {summ['dist_sd_over_frames_mm']:.2f} mm）；"
        f"残差 RMS 中位 {med['resid_rms_mm']:.3f} mm，95 分位中位 {med['resid_p95_mm']:.3f} mm；碗形项（角落相对中心）中位 {med['bowl_mm_at_corner']:+.3f} mm；"
        f"深度量化：中央 80×80 块不同值 {med['n_unique_centre']:.0f} 个、最小间隔中位 {med['quant_step_mm']:.3f} mm")
    if len(stack) >= 5:
        S = np.stack(stack)
        ok = np.isfinite(S) & (S > 0)
        okall = ok.all(axis=0)
        sd = np.where(okall, S.std(axis=0), np.nan)
        h, w = sd.shape
        c = sd[int(h * 0.2):int(h * 0.8), int(w * 0.2):int(w * 0.8)]
        summ["temporal_sd_mm_median_centre"] = float(np.nanmedian(c)) * 1000
        summ["temporal_frames"] = len(stack)
        summ["temporal_window_s"] = [float(min(stack_t)), float(max(stack_t))]
        log(f"静止段 {len(stack)} 帧（{min(stack_t):.1f} 到 {max(stack_t):.1f} s）：中央区域逐像素随时间的标准差中位 {summ['temporal_sd_mm_median_centre']:.3f} mm"
            "（手机没静止的话这一项偏大，不作数）")
        img = np.clip(np.nan_to_num(sd * 1000, nan=0) / 2.0, 0, 1)
        cv2.imwrite(str(out / "plane_temporal_sd.png"), cv2.applyColorMap((img * 255).astype(np.uint8), cv2.COLORMAP_JET))
    # 残差图（中位那一帧）
    mid = rows[len(rows) // 2]
    f = next(x for x in fr if x.index == mid["index"])
    d = f.read_depth(); P, xs, ys = depth_points(d, f.depth_intrinsics(), roi); n, dist, res, m = fit_plane(P)
    img = np.full(d.shape, np.nan, np.float32); img[ys, xs] = res * 1000
    vis = np.clip((np.nan_to_num(img, nan=0) + 2) / 4, 0, 1)
    cv2.imwrite(str(out / "plane_residual_map.png"), cv2.applyColorMap((vis * 255).astype(np.uint8), cv2.COLORMAP_JET))
    json.dump(summ, open(out / "plane_summary.json", "w"), ensure_ascii=False, indent=1)
    return summ


def check_prop(sess, out: Path, max_frames, log):
    fr = sess.frames
    picks = fr[:: max(1, len(fr) // min(max_frames, 8))][:8]
    tiles = []
    for f in picks:
        g = f.read_gray(); d = f.read_depth()
        h, w = d.shape
        gs = cv2.resize(g, (w * 2, h * 2))
        ok = np.isfinite(d) & (d > 0)
        lo, hi = (np.percentile(d[ok], 2), np.percentile(d[ok], 98)) if ok.any() else (0.1, 0.6)
        dv = np.clip((d - lo) / max(hi - lo, 1e-3), 0, 1)
        dv[~ok] = 0
        dc = cv2.applyColorMap((dv * 255).astype(np.uint8), cv2.COLORMAP_JET); dc[~ok] = 0
        dc = cv2.resize(dc, (w * 2, h * 2), interpolation=cv2.INTER_NEAREST)
        # 中线剖线：画面中间一行的深度
        prof = np.zeros((h * 2, w * 2, 3), np.uint8)
        row = d[h // 2]
        for x in range(w):
            if np.isfinite(row[x]) and row[x] > 0:
                y = int((1 - np.clip((row[x] - lo) / max(hi - lo, 1e-3), 0, 1)) * (h * 2 - 1))
                cv2.circle(prof, (x * 2, y), 1, (255, 255, 255), -1)
        cv2.putText(prof, f"row {h//2}: {lo*1000:.0f}-{hi*1000:.0f} mm", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        gsc = cv2.cvtColor(gs, cv2.COLOR_GRAY2BGR); cv2.line(gsc, (0, h), (w * 2, h), (0, 255, 255), 1)
        cv2.putText(gsc, f"#{f.index} t={f.t_sec:.1f}s pose={'Y' if f.pose_arkit is not None else 'N'}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        tiles.append(np.hstack([gsc, dc, prof]))
    if tiles:
        cv2.imwrite(str(out / "prop_montage.jpg"), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])
        log(f"桨：拼图 {out / 'prop_montage.jpg'}（左彩色帧、中深度伪彩、右中线剖线；{len(tiles)} 帧）")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("session"); ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["auto", "plane", "prop"], default="auto")
    ap.add_argument("--roi", type=float, default=0.6); ap.add_argument("--still", type=float, nargs=2, default=[0.0, 5.0])
    ap.add_argument("--max-frames", type=int, default=120)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    lines = []
    def log(s):
        print(s, flush=True); lines.append(s)
    sess = Session(a.session)
    if not sess.frames:
        log("会话里没有 frames/。前置路总是存 JPEG，没有说明采集没有写出帧；后置路要先用 extract_raw.py --mac-rule 生成。"); return 2
    info = summarise(sess, log)
    mode = a.mode
    if mode == "auto":
        txt = (str(sess.meta.get("notes", "")) + str(sess.meta.get("prop_model", ""))).lower()
        mode = "plane" if any(k in txt for k in ("平面", "plane", "纸", "paper")) else "prop"
        log(f"模式按 meta 判为 {mode}")
    res = {"info": info, "mode": mode}
    if mode == "plane":
        res["plane"] = check_plane(sess, out, a.roi, a.still, a.max_frames, log)
    else:
        check_prop(sess, out, a.max_frames, log)
    json.dump(res, open(out / "front_depth_check.json", "w"), ensure_ascii=False, indent=1, default=str)
    (out / "log.txt").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
