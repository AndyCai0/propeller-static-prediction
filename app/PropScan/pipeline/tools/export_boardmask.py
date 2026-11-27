#!/usr/bin/env python3
"""导出板判据掩码的回放记录（2026-09-25，第二阶段第三批 B，只供 Swift 回放对照）。

用逐帧增量原型（tools/incremental_reconstruct.py）喂完全部帧，只做最后一次输出，记下这次输出里板判据掩码
（board_mask_gpu.occlusion_mask_gpu，环境变量 PROPSCAN_BOARD_MASK_GPU=1 时原型走的那条路）的每一次调用：
- 三种用法：pick（tabletop.prop_picks，四分之一分辨率，pattern="only"）、height（tabletop._board_masks，全分辨率，
  pattern="only"，求桨高）、view（tabletop.colour_views 的 Vision 分支，全分辨率，pattern="gate"，外形以外用 Vision 掩码）；
- 每次调用的输入：帧、原图路径、T_cam_from_board、内参、缩放、rect、向内偏差、检出的角点与编号（float64 位模式）、
  roi、table_roi、outside_mask；
- 输出：掩码、"不知道"区域、记录（info）；另记区域图（label image）与几块中间结果的 SHA-256（模糊后的图、分区、暗区分档、
  颜色差 D），供逐步查找不同出在哪一步；
- 用时：这次调用的总用时与 board_mask_gpu.LAST_TIMING 的分项。
为了拿到区域图与 D，调用时 return_debug=True（GPU 端多两次拷贝，掩码与"不知道"不受影响），返回给原型的仍是 (m, unk, info)。

逐帧掩码交给 colour_views 之后、重解之前就停（Incremental.solve_5_to_8 被替换成抛出 StopExport）。只加记录，不改原型的任何计算。
会话目录只读；输出写到 --out。

用法（参数与原型相同，原样传给它）：
  PROPSCAN_BOARD_MASK_GPU=1 export_boardmask.py <session_dir> --out <dir> --prop-model APC 11x5 Sport [--max-frames 120]
输出：<dir>/boardmask/calls.json 与 <dir>/boardmask/calls/<序号>.bin（每次调用一个文件），原型自己的 log.txt、board_from_meta.json。

.bin 的格式（小端）：若干块，每块 8 字节名字（ASCII，右补空格）、8 字节原始长度、8 字节压缩后长度、压缩数据（zlib 的原始 deflate，
wbits=-15，Apple Compression 的 COMPRESSION_ZLIB 可直接解）。块：roi、troi、ext、m、unk 是 np.packbits（行优先、高位在前）；
lab 是区域图 uint8。没有的输入（troi、ext 为 None）不写这一块。
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import time
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                  # tools/：incremental_reconstruct
sys.path.insert(0, str(HERE.parent))           # pipeline/：propscan
import incremental_reconstruct as IR  # noqa: E402
import cv2  # noqa: E402
from propscan import board_mask as BM  # noqa: E402
from propscan import board_mask_gpu as BG  # noqa: E402

cv2.setNumThreads(0)


class StopExport(Exception):
    pass


def hx(x):
    if x is None:
        return None
    return struct.pack(">d", float(x)).hex()


def hxa(a):
    return None if a is None else [hx(v) for v in np.asarray(a, dtype=np.float64).ravel()]


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


STATE = {"frame": None, "k_of_index": {}, "calls": [], "out": None, "seq": 0}


def write_blocks(path, blocks):
    with open(path, "wb") as f:
        for name, raw in blocks:
            raw = np.ascontiguousarray(raw).tobytes()
            c = zlib.compressobj(1, zlib.DEFLATED, -15)
            data = c.compress(raw) + c.flush()
            f.write(name.ljust(8).encode("ascii") + struct.pack("<QQ", len(raw), len(data)) + data)


# ---- BoardMasker.__call__：记下当前帧
_orig_call = BM.BoardMasker.__call__


def masker_call(self, ctx, roi_s):
    STATE["frame"] = ctx["frame"]
    try:
        return _orig_call(self, ctx, roi_s)
    finally:
        STATE["frame"] = None


BM.BoardMasker.__call__ = masker_call


# ---- 板判据掩码本身：原样调用 GPU 版（不退回 CPU），记下输入输出
def recorder(img, scene, T_cb, K, scale=1.0, detect=None, inset_mm=0.0, reach_px=(3.0, 6.0, 10.0), thr=None, thr_dark=35.0,
             roi=None, rect=None, table_roi=None, outside_mask=None, return_debug=False, pattern="gate"):
    assert reach_px == (3.0, 6.0, 10.0) and thr is None and thr_dark == 35.0 and not return_debug, "导出只覆盖原型用到的参数"
    t = time.perf_counter()
    m, unk, info, (lab, D) = BG.occlusion_mask_gpu(img, scene, T_cb, K, scale=scale, detect=detect, inset_mm=inset_mm, roi=roi,
                                                   rect=rect, table_roi=table_roi, outside_mask=outside_mask, return_debug=True,
                                                   pattern=pattern)
    wall = 1000 * (time.perf_counter() - t)
    info["backend"] = "metal"
    srv = BG._SERVER
    h, w = lab.shape
    f_blur = srv.view("f", np.uint8, (h, w, 3))
    zone = srv.view("zone", np.uint8, (h, w))
    bidx = srv.view("dbright", np.uint8, (h, w))          # return_debug 时 GPU 端把暗区分档拷到这里
    fr = STATE["frame"]
    if scale == 0.25 and pattern == "only":
        usage = "pick"
    elif scale == 1.0 and pattern == "only":
        usage = "height"
    elif pattern == "gate":
        usage = "view"
    else:
        usage = "other"
    seq = STATE["seq"]
    STATE["seq"] += 1
    blocks = [("roi", np.packbits(roi > 0)), ("m", np.packbits(m > 0)), ("unk", np.packbits(unk > 0)), ("lab", lab)]
    if table_roi is not None:
        blocks.append(("troi", np.packbits(table_roi > 0)))
    if outside_mask is not None:
        blocks.append(("ext", np.packbits(outside_mask > 0)))
    write_blocks(STATE["out"] / "calls" / f"{seq:05d}.bin", blocks)
    det = None
    if detect is not None:
        det = {"ids": [int(i) for i in detect[1]], "corners": hxa(np.array(detect[0]).reshape(-1))}
    row = {"seq": seq, "usage": usage, "k": STATE["k_of_index"].get(fr.index) if fr is not None else None,
           "index": fr.index if fr is not None else None, "jpg": str(fr.stem.with_suffix(".jpg")) if fr is not None else None,
           "img_shape": list(img.shape), "T_cb": hxa(T_cb), "K": hxa(K), "scale": hx(scale), "rect": [int(v) for v in rect],
           "inset_mm": hx(inset_mm), "detect": det, "pattern": pattern, "shape": [h, w],
           "has_troi": table_roi is not None, "has_ext": outside_mask is not None,
           "m_sum": int(m.sum()), "unk_sum": int(unk.sum()), "roi_sum": int((roi > 0).sum()),
           "sha": {"lab": sha(lab), "f": sha(f_blur), "zone": sha(zone), "bidx": sha(bidx), "D": sha(D), "m": sha(m), "unk": sha(unk)},
           "info": json.loads(json.dumps(info, default=IR.jdefault)), "wall_ms": wall,
           "timing": {k: v for k, v in BG.LAST_TIMING.items() if not isinstance(v, dict)}}
    STATE["calls"].append(row)
    return m, unk, info


BG.occlusion_mask_gpu_or_cpu = recorder     # BoardMasker.__init__ 在 PROPSCAN_BOARD_MASK_GPU=1 时从模块里取这个名字

# ---- 记下 Incremental 实例（帧号 → 下标）；逐帧掩码之后、重解之前停
_orig_ingest = IR.Incremental.ingest


def ingest(self, k):
    STATE["inc"] = self
    r = _orig_ingest(self, k)
    STATE["k_of_index"][self.live.frames[k].index] = k
    return r


IR.Incremental.ingest = ingest


def solve_5_to_8(self, *a, **k):
    raise StopExport()


IR.Incremental.solve_5_to_8 = solve_5_to_8


def dump(out: Path, argv, t0):
    inc = STATE["inc"]
    d = out / "boardmask"
    rec = {"session": str(Path(inc.args.session_dir).resolve()), "argv": argv, "board_path": str(inc.board_path), "board": inc.board,
           "scene": inc.scene.info(), "pose_inset_mm": hx(inc.pose_inset), "n_calls": len(STATE["calls"]),
           "calls": STATE["calls"], "opencv": {"version": cv2.__version__, "threads": cv2.getNumThreads()},
           "numpy": np.__version__, "gpu_device": BG._SERVER.device if BG._SERVER else None,
           "env": {k: os.environ.get(k) for k in ("PROPSCAN_BOARD_MASK_GPU", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")},
           "timers": IR.TM.summary(), "elapsed_s": time.time() - t0}
    (d / "calls.json").write_text(json.dumps(rec, ensure_ascii=False, default=IR.jdefault))
    by = {}
    for c in STATE["calls"]:
        by[c["usage"]] = by.get(c["usage"], 0) + 1
    print(f"写出 {d / 'calls.json'}：{len(STATE['calls'])} 次调用 {by}，用时 {time.time() - t0:.1f} s")


if __name__ == "__main__":
    if os.environ.get("PROPSCAN_BOARD_MASK_GPU") != "1":
        raise SystemExit("要设 PROPSCAN_BOARD_MASK_GPU=1（原型用 GPU 版板判据掩码时的路径）")
    t0 = time.time()
    argv = sys.argv[1:]
    out = Path(argv[argv.index("--out") + 1])
    STATE["out"] = out / "boardmask"
    (STATE["out"] / "calls").mkdir(parents=True, exist_ok=True)
    run = argv + ["--every-sec", "100000", "--no-strict"]   # 只在最后输出一次
    try:
        IR.main(run)
        raise SystemExit("没有走到重解（输出在逐帧掩码之前就停了），见 log.txt")
    except StopExport:
        pass
    dump(out, argv, t0)
