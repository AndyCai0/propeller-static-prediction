#!/usr/bin/env python3
"""板判据掩码 GPU 版（propscan/board_mask_gpu.py）与 CPU 版（board_mask.occlusion_mask）的逐像素核对与计时，用真实会话。

走流水线里的三种调用路径，每次调用 CPU、GPU 各算一次再比较（流水线继续用 CPU 的结果）：
  pick   ：tabletop.prop_picks（四分之一分辨率，pattern="only"）
  height ：tabletop._board_masks（全分辨率，pattern="only"，求桨高的范围）
  view   ：tabletop.colour_views(mask_source="vision")（全分辨率，pattern="gate"，外形以外用 Vision 掩码）
几何（桨坐标系、桨高、支撑物、选中的帧）取自一次 incremental_reconstruct.py 的输出（与 incremental_bench.py 相同），
位姿按本帧检出的标记解。比较：掩码不同的像素数与占范围的比例、这些像素离 CPU 掩码边界的距离、连通块数、"不知道"区域、记录字段。

用法：check_board_mask_gpu.py <session_dir> --run <增量输出目录> --out <json> [--n 10] [--offset 0]
OpenCV 单线程（与增量原型的计时口径相同）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
cv2.setNumThreads(0)
from propscan.session import Session  # noqa: E402
from propscan import tabletop as TT  # noqa: E402
from propscan import board_mask as BM  # noqa: E402
from propscan import board_mask_gpu as BG  # noqa: E402
from propscan.board import BoardPoseEstimator  # noqa: E402


def quiet(*a, **k):
    pass


def boundary_dist(m):
    """各像素到掩码边界（3×3 膨胀减腐蚀）的欧氏距离。"""
    k = np.ones((3, 3), np.uint8)
    grad = cv2.dilate(m, k) - cv2.erode(m, k)
    if grad.max() == 0:
        return np.full(m.shape, np.inf, np.float32)
    return cv2.distanceTransform((grad == 0).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


class Checker:
    """TT.BOARD_MASKER 的替身：同一次调用 CPU、GPU 各算一次，记下差别，返回 CPU 的结果。"""

    def __init__(self, scene, inset_mm):
        self.scene, self.inset_mm = scene, inset_mm
        self.cpu = BM.BoardMasker(scene, inset_mm)
        self.cpu.mask_fn = BM.occlusion_mask
        self.gpu = BG.BoardMaskerGPU(scene, inset_mm)
        self.gpu.mask_fn = BG.occlusion_mask_gpu                 # 不退回 CPU：GPU 不可用就报错
        self.usage, self.rows = None, []

    def __call__(self, ctx, roi_s):
        t = time.perf_counter()
        mc, ic = self.cpu(ctx, roi_s)
        t_cpu = 1000 * (time.perf_counter() - t)
        t = time.perf_counter()
        mg, ig = self.gpu(ctx, roi_s)
        t_gpu = 1000 * (time.perf_counter() - t)
        tm = dict(BG.LAST_TIMING)
        shape = roi_s.shape
        z = np.zeros(shape, np.uint8)
        a = z if mc is None else mc
        b = z if mg is None else mg
        uc, ug = ic.get("_unknown", z), ig.get("_unknown", z)
        x = a != b
        nd = int(x.sum())
        n_roi = int((roi_s > 0).sum())
        dd = boundary_dist(a)[x] if nd else np.zeros(0)
        keys = (set(ic) | set(ig)) - {"_unknown", "backend"}
        same_info = {k: bool(np.array_equal(ic.get(k), ig.get(k))) if isinstance(ic.get(k), np.ndarray) else ic.get(k) == ig.get(k) for k in keys}
        self.rows.append({"usage": self.usage, "frame": ctx["frame"].index, "shape": list(shape), "roi_px": n_roi,
                          "cpu_ms": t_cpu, "gpu_ms": t_gpu, "gpu_timing": tm, "both_none": mc is None and mg is None,
                          "m_px": int(a.sum()), "diff_px": nd, "diff_frac_roi": nd / max(n_roi, 1),
                          "diff_within_1px": float(np.mean(dd <= 1.0)) if nd else 1.0, "diff_dist_max": float(dd.max()) if nd else 0.0,
                          "ncomp_cpu": int(cv2.connectedComponents(a, connectivity=8)[0] - 1),
                          "ncomp_gpu": int(cv2.connectedComponents(b, connectivity=8)[0] - 1),
                          "unknown_px": int(uc.sum()), "unknown_diff_px": int((uc != ug).sum()),
                          "info_diff": sorted(k for k, v in same_info.items() if not v)})
        r = self.rows[-1]
        print(f"  {self.usage:6s} 帧 {r['frame']:5d} 范围 {n_roi / 1e6:5.2f} MPx  CPU {t_cpu:7.0f} ms  GPU {t_gpu:6.1f} ms  "
              f"不同像素 {nd}  连通块 {r['ncomp_cpu']}/{r['ncomp_gpu']}  不知道区域不同 {r['unknown_diff_px']}  记录不同 {r['info_diff']}", flush=True)
        return mc, ic


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("session_dir")
    ap.add_argument("--run", required=True, help="incremental_reconstruct.py 的输出目录（取几何与选中的帧）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=10, help="取几帧（从选中的帧里均匀取）")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--usage", default="pick,height,view")
    a = ap.parse_args(argv)
    run = Path(a.run)
    tl = [json.loads(l) for l in open(run / "timeline.jsonl")]
    last = [r for r in tl if r.get("summary") and not r.get("strict")][-1]
    comp = json.loads((run / "final" / "compare.json").read_text())
    board = json.loads((run / "board_from_meta.json").read_text())
    sess = Session(a.session_dir)
    T_tw2 = np.array(last["T_tw2"])
    inset = last["inset_mm"]
    R_est = last["locate"]["R_est_mm"]
    R_nom = comp["meta"]["diameter_nominal_in"] * 25.4 / 2
    sup = comp["meta"]["support"]
    support = None if sup is None else {"radius_mm": sup["radius_mm"], "z_top_mm": sup["z_top_mm"], "z_bottom_mm": sup["z_bottom_mm"], "forced": False}
    sel = [r["index"] for r in json.loads((run / "final" / "tabletop_masks.json").read_text())]
    by_index = {fr.index: k for k, fr in enumerate(sess.frames)}
    ks_all = [by_index[i] for i in sel]
    step = max(1, len(ks_all) // a.n)
    order = ks_all[a.offset::step] + [k for k in ks_all if k not in ks_all[a.offset::step]]
    est = BoardPoseEstimator(board, min_markers=4)
    est.set_inset(inset)
    scene = BM.BoardScene(board)
    chk = Checker(scene, inset)
    TT.BOARD_MASKER = chk
    ks = []
    for k in order:
        if len(ks) >= a.n:
            break
        fr = sess.frames[k]
        c, ids = est.detect(fr.read_gray())
        if len(ids) < 4:
            continue
        Tcb, _ = est.solve(c, ids, *fr.intrinsics)
        if Tcb is None:
            continue
        W = np.linalg.inv(Tcb)
        W[:3, 3] /= 1000.0
        fr.pose_arkit = W
        fr.board_detection = (c, list(ids))
        ks.append(k)
    print("帧", [sess.frames[k].index for k in ks], flush=True)
    usages = a.usage.split(",")
    load0 = os.getloadavg()
    n, p0 = np.array([0.0, 0.0, 1.0]), np.zeros(3)
    if "pick" in usages:
        chk.usage = "pick"
        TT.SPLIT_METHOD = "board"
        for k in ks:
            TT.prop_picks(sess, [k], n, p0, np.array(last["locate"]["centre_world"]))
        TT.SPLIT_METHOD = "auto"
    if "height" in usages:
        chk.usage = "height"
        h0 = last["height"]["h_cons"]
        loc_c = np.array(last["locate"]["centre_world"])
        T_probe = TT.table_frame(n, loc_c, x_hint=T_tw2[0, :3])
        poly = TT.capsule_polygon(R_nom + 45.0, 0.18 * R_nom + 55.0)
        hl = loc_c @ n
        Tpw = np.linalg.inv(T_probe)
        ring_h = np.concatenate([np.concatenate([poly, np.full((len(poly), 1), z)], axis=1) for z in (h0 - hl - 70.0, h0 - hl + 70.0)]) @ Tpw[:3, :3].T + Tpw[:3, 3]
        hub_h = np.array([[0.0, 0.0, h0 - hl]]) @ Tpw[:3, :3].T + Tpw[:3, 3]
        for k in ks:
            TT._board_masks(sess, [k], ring_h, hub_h, margin=40, log=quiet)
    if "view" in usages:
        chk.usage = "view"
        z_mid = 15.0 if support is not None else 6.0
        vpoly = TT.capsule_polygon(R_nom + 20.0, 0.16 * R_nom + 20.0)
        roi_poly = TT.capsule_polygon(R_est + 45.0, 0.18 * R_est + 55.0)
        TT.colour_views(sess, ks, T_tw2, roi_poly, grabcut=False, mask_source="vision", support=dict(support) if support else None,
                        vision_crop=(vpoly, z_mid - 20.0, z_mid + 20.0, 20), roi_height_mm=45.0 if support is not None else 30.0, log=quiet)
    rows = chk.rows
    summ = {}
    for u in usages:
        rs = [r for r in rows if r["usage"] == u]
        if not rs:
            continue
        summ[u] = {"n": len(rs), "diff_px_total": sum(r["diff_px"] for r in rs), "diff_frac_roi_max": max(r["diff_frac_roi"] for r in rs),
                   "ncomp_mismatch": sum(r["ncomp_cpu"] != r["ncomp_gpu"] for r in rs),
                   "unknown_diff_px_total": sum(r["unknown_diff_px"] for r in rs), "info_diff_calls": sum(bool(r["info_diff"]) for r in rs),
                   "cpu_ms_median": float(np.median([r["cpu_ms"] for r in rs])), "gpu_ms_median": float(np.median([r["gpu_ms"] for r in rs[1:] or rs]))}
    res = {"session": a.session_dir, "run": a.run, "frames": [sess.frames[k].index for k in ks], "loadavg": [load0, os.getloadavg()],
           "gpu_device": BG._SERVER.device if BG._SERVER else None, "summary": summ, "rows": rows}
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    for u, s in summ.items():
        print(f"{u:6s} 次数 {s['n']:3d}  不同像素合计 {s['diff_px_total']}  连通块数不同 {s['ncomp_mismatch']}  不知道区域不同 {s['unknown_diff_px_total']}  "
              f"记录不同 {s['info_diff_calls']}  CPU 中位 {s['cpu_ms_median']:.0f} ms  GPU 中位 {s['gpu_ms_median']:.1f} ms")
    ok = all(s["diff_px_total"] == 0 and s["unknown_diff_px_total"] == 0 and s["info_diff_calls"] == 0 for s in summ.values())
    print("全部逐像素相同" if ok else "有不同（见上）")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
