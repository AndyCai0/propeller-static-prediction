#!/usr/bin/env python3
"""导出逐帧部分的回放记录（2026-09-25，第二阶段第二批，只供 Swift 回放对照）。

用逐帧增量原型（tools/incremental_reconstruct.py）喂完全部帧，只做最后一次输出，记下移植清单第 1、3 到 8 项在 Python 里的结果：
- 每帧：帧头（Python 读出的位姿、内参、时间，float64 位模式）、追踪状态与曝光、深度中位数、灰度图的 SHA-256、
  检出的标记编号与角点、不补偿向内偏差时的 PnP 残差；
- 向内偏差：取帧顺序、每帧的估计、中位数；按它重解的每帧位姿（T_cam_from_board，mm）与 RMS；
- 板位姿门槛、通过的帧、以最近可见帧补位姿之后每帧的位姿（相机到板世界，米）；
- 运动模糊（距离与每帧像素）、关注点、按模糊排序的前若干帧与其视角、找桨用的帧；
- 每次 select_frames 的输入与结果（求桨高的一次与最终选帧的一次）、最终的 coverage_report。
最终选帧用的桌面坐标系 T_tw2 取决于找桨与桨高（第 13 到 15 项，这一批不移植），所以一并记下，Swift 端直接用它。

记下 coverage_report 的结果之后就停（后面的 Vision、逐帧掩码与重解这一批用不到）。只加记录，不改原型的任何计算。
会话目录只读；输出写到 --out。

用法（参数与原型相同，原样传给它）：
  export_perframe.py <session_dir> --out <dir> --prop-model APC 11x5 Sport [--max-frames 120]
输出：<dir>/perframe/perframe.json，原型自己的 log.txt。
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                  # tools/：incremental_reconstruct
sys.path.insert(0, str(HERE.parent))           # pipeline/：propscan
import incremental_reconstruct as IR  # noqa: E402
import cv2  # noqa: E402
from propscan import session as SS  # noqa: E402

cv2.setNumThreads(0)


class StopExport(Exception):
    pass


def hx(x):
    """float64 的 16 位十六进制位模式（大端）；None 原样。"""
    if x is None:
        return None
    return struct.pack(">d", float(x)).hex()


def hxa(a):
    return None if a is None else [hx(v) for v in np.asarray(a, dtype=np.float64).ravel()]


REC = {"select_frames": [], "view_angles_first": None, "locate_prop_idx": None}
STATE = {"inc": None, "gray_sha": {}, "t_ingest": []}

# ---- 灰度图的 SHA-256（Frame.read_gray 原样返回）
_orig_read_gray = SS.Frame.read_gray


def read_gray(self):
    img = _orig_read_gray(self)
    STATE["gray_sha"][self.index] = hashlib.sha256(np.ascontiguousarray(img).tobytes()).hexdigest()
    return img


SS.Frame.read_gray = read_gray

# ---- 每帧到达：记下 Incremental 实例
_orig_ingest = IR.Incremental.ingest


def ingest(self, k):
    STATE["inc"] = self
    t = time.perf_counter()
    r = _orig_ingest(self, k)
    STATE["t_ingest"].append(time.perf_counter() - t)
    return r


IR.Incremental.ingest = ingest

# ---- 板位姿：调用前后的状态
_orig_update = IR.Incremental.update_poses


def update_poses(self, ok):
    rms0 = dict(self.rms0)                      # 帧到达时按缩进 0 解的 RMS（update_poses 不改它）
    solved, info = _orig_update(self, ok)
    REC["update_poses"] = {
        "ok": list(ok), "rms0": {str(k): hx(v) for k, v in rms0.items()},
        "inset_val": {str(k): hx(v) for k, v in self.inset_val.items()},
        "inset_mm": hx(info["inset_mm"]), "inset_raw_mm": hx(info["inset_raw_mm"]), "n_inset_frames": info["n_inset_frames"],
        "max_rms_px": hx(info["max_rms_px"]), "n_board": info["n_board"],
        "pnp": {str(k): {"T": hxa(T), "rms": hx(r)} for k, (T, r) in self.pnp.items()},
        "solved": sorted(int(k) for k in (solved or {})),
        "first_anchor": info.get("first_anchor"), "board_from_arkit": hxa(info.get("board_from_arkit")),
        "n_arkit_bridged": info.get("n_arkit_bridged"),
        "pose_after": {str(k): hxa(self.live.frames[k].pose_arkit) for k in ok},
    }
    return solved, info


IR.Incremental.update_poses = update_poses

TT = IR.TT
_orig = {n: getattr(TT, n) for n in ("estimate_blur_px", "attention_point", "view_angles", "locate_prop", "select_frames",
                                     "coverage_report")}


def estimate_blur_px(session, raw_info, distance_mm):
    b = _orig["estimate_blur_px"](session, raw_info, distance_mm)
    REC["blur"] = {"distance_mm": hx(distance_mm), "blur": [("inf" if math.isinf(v) else hx(v)) for v in b]}
    return b


def attention_point(session, idx, n, p0):
    c = _orig["attention_point"](session, idx, n, p0)
    REC["attention"] = {"idx": list(idx), "n": hxa(n), "p0": hxa(p0), "centre": hxa(c)}
    return c


def view_angles(session, ks, T_tw):
    a = _orig["view_angles"](session, ks, T_tw)
    if REC["view_angles_first"] is None:
        REC["view_angles_first"] = {"ks": [int(k) for k in ks], "T_tw": hxa(T_tw), "ang": hxa(a)}
    return a


def locate_prop(session, idx, *a, **k):
    if REC["locate_prop_idx"] is None:
        REC["locate_prop_idx"] = [int(x) for x in idx]
    return _orig["locate_prop"](session, idx, *a, **k)


def select_frames(session, ok, blur_px, T_tw, max_frames=120, max_blur_px=8.0, relax_blur_px=16.0, min_frames=60,
                  az_bin=10.0, el_bin=8.0, log=print):
    ang = _orig["view_angles"](session, ok, T_tw)       # 与函数里第一步相同的输入，供 Swift 端单独核对选帧规则
    chosen, info = _orig["select_frames"](session, ok, blur_px, T_tw, max_frames=max_frames, max_blur_px=max_blur_px,
                                          relax_blur_px=relax_blur_px, min_frames=min_frames, az_bin=az_bin, el_bin=el_bin, log=log)
    REC["select_frames"].append({"ok": [int(k) for k in ok], "T_tw": hxa(T_tw), "max_frames": max_frames, "max_blur_px": hx(max_blur_px),
                                 "relax_blur_px": hx(relax_blur_px), "min_frames": min_frames, "az_bin": hx(az_bin), "el_bin": hx(el_bin),
                                 "ang": hxa(ang), "chosen": [int(k) for k in chosen],
                                 "info": json.loads(json.dumps(info, default=IR.jdefault)),
                                 "info_hex": {k: (hx(v) if isinstance(v, float) else None) for k, v in info.items()}})
    return chosen, info


def coverage_report(session, ok, blur_px, T_tw, R_mm, max_blur_px=5.0, min_spacing_mm=5.0, raised=False):
    rep = _orig["coverage_report"](session, ok, blur_px, T_tw, R_mm, max_blur_px=max_blur_px, min_spacing_mm=min_spacing_mm,
                                   raised=raised)
    REC["coverage_report"] = {"ok": [int(k) for k in ok], "T_tw": hxa(T_tw), "R_mm": hx(R_mm), "max_blur_px": hx(max_blur_px),
                              "min_spacing_mm": hx(min_spacing_mm), "raised": bool(raised),
                              "result": json.loads(json.dumps(rep, default=IR.jdefault))}
    raise StopExport()


for _n, _f in (("estimate_blur_px", estimate_blur_px), ("attention_point", attention_point), ("view_angles", view_angles),
               ("locate_prop", locate_prop), ("select_frames", select_frames), ("coverage_report", coverage_report)):
    setattr(TT, _n, _f)


def dump(out: Path, argv, t0):
    inc = STATE["inc"]
    frames = []
    for k, fa in enumerate(inc.arkit.frames):      # arkit：原始 ARKit 位姿（浅拷贝，板位姿不改它）
        fr = inc.live.frames[k]
        ri = inc.raw_info.get(fr.index) or {}
        det = inc.det.get(k)
        row = {"k": k, "index": fr.index, "t_sec": hx(fr.t_sec), "K": hxa(fr.intrinsics), "rgb_size": list(fr.rgb_size),
               "depth_size": list(fr.depth_size), "pose_arkit": hxa(fa.pose_arkit), "tracking": ri.get("tracking"),
               "exposure_s": hx(ri.get("exposure_s")) if ri.get("exposure_s") is not None else None,
               "depth_median_mm": hx(inc.depth_med.get(k)), "detected": det is not None}
        if det is not None:
            corners, ids = det
            row.update(ids=[int(i) for i in ids], corners=hxa(np.array(corners).reshape(-1)) if ids else [],
                       gray_sha256=STATE["gray_sha"].get(fr.index))
        frames.append(row)
    a = inc.args
    rec = dict(REC)
    rec.update(session=str(Path(a.session_dir).resolve()), argv=argv, n_frames=len(frames), frames=frames,
               board=inc.board, min_markers=inc.estimator.min_markers,
               args={"max_frames": a.max_frames, "max_blur_px": a.max_blur_px, "min_elevation": a.min_elevation,
                     "view_bin_deg": a.view_bin_deg, "R_nom": inc.R_nom},
               opencv={"version": cv2.__version__, "threads": cv2.getNumThreads(), "threads_note": IR.CV_THREADS_NOTE},
               timers=IR.TM.summary(), elapsed_s=time.time() - t0,
               ingest_s={"total": float(np.sum(STATE["t_ingest"])), "n": len(STATE["t_ingest"])})
    d = out / "perframe"
    d.mkdir(parents=True, exist_ok=True)
    (d / "perframe.json").write_text(json.dumps(rec, ensure_ascii=False, default=IR.jdefault))
    print(f"写出 {d / 'perframe.json'}：{len(frames)} 帧，select_frames {len(REC['select_frames'])} 次，用时 {time.time() - t0:.1f} s")


if __name__ == "__main__":
    t0 = time.time()
    argv = sys.argv[1:]
    out = Path(argv[argv.index("--out") + 1])
    run = argv + ["--every-sec", "100000", "--no-strict"]   # 只在最后输出一次
    try:
        IR.main(run)
        raise SystemExit("没有走到 coverage_report（输出在选帧之前就停了），见 log.txt")
    except StopExport:
        pass
    dump(out, argv, t0)
