#!/usr/bin/env python3
"""逐帧掩码（清单第 9、11、12 项）的回放数据导出（2026-09-25，第二阶段第三批 A；只供试验）。

用逐帧增量原型（tools/incremental_reconstruct.py）只输出一次（与 export_views.py --replay 相同：--every-sec 100000 --no-strict），
另外记下 Vision 分割与 colour_views 每帧的输入与输出，供 Swift 版（Core/Sources/Mask）逐项核对：

- Vision（_vision_masks，分桨用的裁剪带 band 与量支撑物用的高带子 tall）：每次调用的裁剪带与毂的世界坐标、每帧的裁剪框；
  交给 Vision 小程序的同一张 JPEG 裁剪图（与 visionmask.segment 同一个 cv2.imwrite 调用、质量 97，字节相同）与小程序给的软掩码。
- colour_views：每次调用的几何（T_tw、np.linalg.inv(T_tw)、范围多边形、核心盘半径、支撑物、Vision 裁剪带、范围高度）；
  每帧的 T_cam_from_world、K、画面尺寸；交给板判据的范围（roi_s）与 Vision 掩码（outside_mask），板判据给出的掩码与"不知道"区域；
  最后的缓存条目（rect、按位压缩的掩码与"不知道"区域、had_sup、info）。
- 另用 export_replay（export_views.py --replay 的实现）写出重解的回放数据 export/replay/replay.json 等（Swift Resolver 读它）。

--swift-vision-jpeg：与 --swift-vision 一起用，Swift 版 Vision 的裁剪图先在内存里编成 JPEG 再交 Vision（VisionSegmenter viaJPEG）。
--swift-vision <可执行文件>（Core/Tests/run_mask_replay.sh 编出的 MaskVisionServer）：给出时，每次 Vision 调用之后
把同一批帧交给 Swift 版 Vision（整帧像素缓冲加裁剪框，实时接收时的做法），并在 colour_views 里用 Swift 版 Vision 的掩码
再调一次板判据（记下结果，不交回原型）。这样 Swift 版 Vision 对最终位图的影响可以在回放里单独量出来。
原型自己的计算与输出不受影响：板判据的第二次调用只记录，返回值仍是第一次的。
前 --det-check N 帧（默认 5）另用原来的输入再调一次板判据，核对两次结果相同（板判据是否确定）。

用法：
  export_masks.py <session_dir> --out <dir> --prop-model APC 11x5 Sport --max-frames 120 --crop anchored [--swift-vision BIN]
输出：<dir>/export/masks/masks.json、masks.bin、vision/*.jpg 与 *.u8（软掩码原始字节，行宽等于裁剪宽）；<dir>/export/replay/。
只加记录，不改原型与 propscan/ 里的任何计算。会话目录只读。
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                  # tools/：incremental_reconstruct
sys.path.insert(0, str(HERE / "gpu"))          # tools/gpu/：export_replay
sys.path.insert(0, str(HERE.parent))           # pipeline/：propscan
import incremental_reconstruct as IR  # noqa: E402
import export_replay as XR  # noqa: E402
from propscan import tabletop as TT  # noqa: E402
from propscan import visionmask as VM  # noqa: E402

cv2.setNumThreads(0)
hx, hxa, jsonable = XR.hx, XR.hxa, XR.jsonable

S = {"dir": None, "blob": None, "kind": None, "inc": None, "vis_calls": [], "segments": {}, "cv_calls": [], "frames": [],
     "swift": None, "sw_vis": {}, "sw_resp": [], "det_left": 5, "det": [], "entries": {}, "t0": time.time()}


def _d():
    if S["dir"] is None:
        inc = S["inc"]
        S["dir"] = inc.out / "export" / "masks"
        (S["dir"] / "vision").mkdir(parents=True, exist_ok=True)
        S["blob"] = XR.Blob(S["dir"] / "masks.bin")
    return S["dir"]


def _bits(a):
    """0/1 图按位压缩后存进 masks.bin；返回 [偏移, 长度, 高, 宽]。"""
    a = np.asarray(a)
    o = S["blob"].add(np.packbits(a > 0))
    return [o[0], o[1], int(a.shape[0]), int(a.shape[1])]


# ---------------------------------------------------------------- Vision
_orig_cached_vision = IR.Incremental.cached_vision_masks


def cached_vision_masks(self, session, idx, ring_w, hub_w, margin=60, chunk=24, log=print, kind="band"):
    S["inc"] = self
    S["kind"] = kind
    try:
        return _orig_cached_vision(self, session, idx, ring_w, hub_w, margin=margin, chunk=chunk, log=log, kind=kind)
    finally:
        S["kind"] = None


IR.Incremental.cached_vision_masks = cached_vision_masks

_orig_segment = VM.segment


def segment(crops, log=print):
    d = _d() / "vision"
    kind = S["kind"] or "other"
    for name, (img, hub) in crops.items():
        # 与 visionmask.segment 写给小程序的同一个调用（质量 97），字节相同
        cv2.imwrite(str(d / f"{kind}_{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 97])
    soft, bad = _orig_segment(crops, log=log)
    for name, (img, hub) in crops.items():
        rec = {"kind": kind, "name": name, "w": int(img.shape[1]), "h": int(img.shape[0]), "hub_hex": [hx(hub[0]), hx(hub[1])],
               "hub": [float(hub[0]), float(hub[1])], "jpg": f"vision/{kind}_{name}.jpg"}
        if soft is not None and name in soft:
            a = np.ascontiguousarray(soft[name], np.uint8)
            a.tofile(d / f"{kind}_{name}.py.u8")
            rec.update(ok=True, soft=f"vision/{kind}_{name}.py.u8")
        else:
            rec.update(ok=False, reason=(bad or {}).get(name, "tool_unavailable" if soft is None else "unknown"))
        S["segments"][(kind, name)] = rec
    return soft, bad


VM.segment = segment
_orig_vision_masks = IR._ORIG["_vision_masks"]


def _swift_vision(session, idx, ring_w, hub_w, margin, kind):
    """同一批帧交给 Swift 版 Vision（整帧像素缓冲加裁剪框）。结果记在 S["sw_vis"][(k, kind)]。"""
    p = S["swift"]
    d = _d() / "vision"
    for k in idx:
        fr = session.frames[k]
        w, h = fr.rgb_size
        req = {"id": f"{kind}_{k:06d}", "jpg": str(fr.stem.with_suffix(".jpg")), "ring_hex": hxa(ring_w), "hub_hex": hxa(hub_w),
               "T_hex": hxa(TT.cam_from_world(fr)), "K_hex": hxa(fr.intrinsics), "size": [int(w), int(h)], "margin": int(margin),
               "out": str(d / f"{kind}_{k:06d}.sw.u8"), "via_jpeg": bool(S.get("via_jpeg"))}
        p.stdin.write(json.dumps(req) + "\n")
        p.stdin.flush()
        line = p.stdout.readline()
        if not line:
            raise RuntimeError("Swift Vision 服务端没有回应")
        r = json.loads(line)
        r["k"], r["kind"] = int(k), kind
        S["sw_resp"].append(r)
        if r.get("ok"):
            x0, y0, x1, y1 = r["crop"]
            a = np.fromfile(req["out"], np.uint8).reshape(y1 - y0, x1 - x0)
            S["sw_vis"][(int(k), kind)] = (x0, y0, np.packbits(a > 127), a.shape)


def vision_masks(session, idx, ring_w, hub_w, margin=60, chunk=24, log=print):
    _d()
    kind = S["kind"] or "other"
    out, failed = _orig_vision_masks(session, idx, ring_w, hub_w, margin=margin, chunk=chunk, log=log)
    call = {"kind": kind, "idx": [int(k) for k in idx], "ring_hex": hxa(ring_w), "hub_hex": hxa(hub_w), "margin": int(margin),
            "frames": []}
    for k in idx:
        fr = session.frames[k]
        rec = {"k": int(k), "index": int(fr.index), "name": f"{k:06d}", "jpg_frame": str(fr.stem.with_suffix(".jpg")),
               "T_hex": hxa(TT.cam_from_world(fr)), "K_hex": hxa(fr.intrinsics), "size": [int(x) for x in fr.rgb_size]}
        if out is not None and k in out:
            x0, y0, bits, shape = out[k]
            rec.update(ok=True, x0=int(x0), y0=int(y0), shape=[int(shape[0]), int(shape[1])],
                       bits=list(S["blob"].add(np.asarray(bits, np.uint8))))
        else:
            rec.update(ok=False, reason=(failed or {}).get(k, "not_processed"))
        call["frames"].append(rec)
    S["vis_calls"].append(call)
    if S["swift"] is not None and out is not None:
        _swift_vision(session, idx, ring_w, hub_w, margin, kind)
    return out, failed


IR._ORIG["_vision_masks"] = vision_masks

# ---------------------------------------------------------------- colour_views
_orig_colour_views = TT.colour_views


def colour_views(session, idx, T_tw, roi_poly_table, core_radius_mm=10.0, grabcut=True, band_mm=1.5, debug_dir=None,
                 mask_source="colour", support=None, vision_crop=None, roi_height_mm=30.0, log=print):
    _d()
    vpoly, zlo, zhi, vmargin = vision_crop
    call = {"n": len(S["cv_calls"]), "idx": [int(k) for k in idx], "T_tw_hex": hxa(T_tw), "T_wt_hex": hxa(np.linalg.inv(T_tw)),
            "roi_poly_hex": hxa(roi_poly_table), "n_poly": int(len(roi_poly_table)), "core_radius_mm_hex": hx(core_radius_mm),
            "grabcut": bool(grabcut), "mask_source": mask_source, "roi_height_mm_hex": hx(roi_height_mm),
            "support": jsonable(support), "support_hex": None if support is None else {k: (hx(v) if isinstance(v, float) else v)
                                                                                     for k, v in support.items()},
            "vision_poly_hex": hxa(vpoly), "vision_zlo_hex": hx(zlo), "vision_zhi_hex": hx(zhi), "vision_margin": int(vmargin)}
    S["cv_calls"].append(call)
    S["cv_call"] = call["n"]
    views, infos = _orig_colour_views(session, idx, T_tw, roi_poly_table, core_radius_mm=core_radius_mm, grabcut=grabcut,
                                      band_mm=band_mm, debug_dir=debug_dir, mask_source=mask_source, support=support,
                                      vision_crop=vision_crop, roi_height_mm=roi_height_mm, log=log)
    call["support_after_hex"] = None if support is None else {k: (hx(v) if isinstance(v, float) else v) for k, v in support.items()}
    call["infos"] = jsonable(infos)
    S["cv_call"] = None
    return views, infos


TT.colour_views = colour_views
_orig_masker_call = IR.TimedMasker.__call__


def _mres(r):
    m, rec = r
    rec = dict(rec)
    unk = rec.pop("_unknown", None)
    return {"m": None if m is None else _bits(m), "unk": None if unk is None else _bits(unk), "rec": jsonable(rec)}


def masker_call(self, ctx, roi_s):
    r = _orig_masker_call(self, ctx, roi_s)
    if "outside_mask" not in ctx or S.get("cv_call") is None:
        return r                               # 找桨、求桨高的板判据（B、C 的部分），不记
    inc = S["inc"]
    fr = ctx["frame"]
    k = next(i for i, f in enumerate(inc.live.frames) if f is fr)
    x0, y0 = ctx.get("offset", (0, 0))
    w, h = fr.rgb_size
    vm = ctx.get("outside_mask")
    rec = {"call": S["cv_call"], "k": int(k), "index": int(fr.index), "T_hex": hxa(TT.cam_from_world(fr)), "K_hex": hxa(fr.intrinsics),
           "size": [int(w), int(h)], "offset": [int(x0), int(y0)], "roi_s": _bits(roi_s),
           "vm": None if vm is None else _bits(vm), "first": _mres(r)}
    # 板判据确定与否：前几帧用同一输入再调一次
    if S["det_left"] > 0:
        S["det_left"] -= 1
        r2 = self.inner(ctx, roi_s)
        m1, m2 = r[0], r2[0]
        u1, u2 = r[1].get("_unknown"), r2[1].get("_unknown")
        same = ((m1 is None) == (m2 is None)) and (m1 is None or np.array_equal(m1, m2)) \
            and ((u1 is None) == (u2 is None)) and (u1 is None or np.array_equal(u1, u2))
        S["det"].append({"k": int(k), "same": bool(same)})
    # Swift 版 Vision 的掩码代替 outside_mask，再调一次板判据（只记录）
    sw = S["sw_vis"].get((int(k), "band"))
    if S["swift"] is not None:
        if sw is not None:
            bh, bw = roi_s.shape
            vm2 = TT._unpack_vision(sw, w, h)[y0:y0 + bh, x0:x0 + bw] & roi_s.astype(np.uint8)
            rec["vm_swift"] = _bits(vm2)
            rec["swift"] = _mres(self.inner(dict(ctx, outside_mask=vm2), roi_s))
        else:
            rec["swift"] = _mres(self.inner(dict(ctx, outside_mask=None), roi_s))
            rec["vm_swift"] = None
    S["frames"].append(rec)
    return r


IR.TimedMasker.__call__ = masker_call

# ---------------------------------------------------------------- 输出之后：缓存条目与写文件
_orig_output = IR.Incremental.output


def output(self, t_cap, final=False, tag=None):
    S["inc"] = self
    res = _orig_output(self, t_cap, final=final, tag=tag)
    if S["dir"] is None:
        return res
    ents = {}
    for rec in S["frames"]:
        k = rec["k"]
        e = self.view_cache.get(k)
        if e is None:
            ents[str(k)] = {"missing": True}
        elif "rect" in e:
            ents[str(k)] = {"rect": [int(x) for x in e["rect"]], "mask": list(S["blob"].add(np.asarray(e["mask"], np.uint8))),
                            "unk": list(S["blob"].add(np.asarray(e["unk"], np.uint8))), "had_sup": bool(e["had_sup"]),
                            "info": jsonable(e["info"])}
        else:
            ents[str(k)] = {"skipped": e.get("skipped"), "info": jsonable(e.get("info"))}
    S["blob"].close()
    last = self.timeline[-1] if self.timeline else {}
    out = {"version": 1, "session": str(self.args.session_dir), "elapsed_s": time.time() - S["t0"],
           "vision_calls": S["vis_calls"], "segments": list(S["segments"].values()), "swift_vision": S["sw_resp"],
           "colour_views_calls": S["cv_calls"], "frames": S["frames"], "entries": ents, "board_mask_determinism": S["det"],
           "summary": jsonable(last.get("summary")), "stage": last.get("stage"),
           "support_radius_mm": jsonable(last.get("support_radius_mm"))}
    (S["dir"] / "masks.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    self.log(f"  逐帧掩码回放数据：Vision 调用 {len(S['vis_calls'])} 次、colour_views 帧 {len(S['frames'])}，写到 {S['dir']}")
    S["dir"] = None
    return res


IR.Incremental.output = output

if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--swift-vision" in argv:
        i = argv.index("--swift-vision")
        S["swift"] = subprocess.Popen([argv[i + 1]], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        del argv[i:i + 2]
    if "--swift-vision-jpeg" in argv:
        argv.remove("--swift-vision-jpeg")
        S["via_jpeg"] = True
    if "--det-check" in argv:
        i = argv.index("--det-check")
        S["det_left"] = int(argv[i + 1])
        del argv[i:i + 2]
    XR.install(IR, {"sdf_keep": 0, "orig_solve": IR.Incremental.solve_5_to_8})
    argv += ["--every-sec", "100000", "--no-strict"]
    rc = IR.main(argv)
    if S["swift"] is not None:
        S["swift"].stdin.close()
        S["swift"].wait(timeout=30)
    sys.exit(rc)
