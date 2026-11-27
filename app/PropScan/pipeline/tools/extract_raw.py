#!/usr/bin/env python3
"""把会话里的原始记录 raw/（不抽稀的视频、全部深度、每帧信息）重新抽成 frames/ 格式的会话，供流水线使用。

为什么需要：iPhone 端写 frames/ 时已经按 10 或 15 fps 抽稀并压成 JPEG，抽哪些帧在采集时就定了。原始记录保留了
每一帧，调试时可以换抽帧间隔、换起止时间、换分辨率重新生成会话，再让 reconstruct.py 运行，而不必重新采集。

只输出"同一时刻既有视频帧又有深度"的帧（流水线每帧都要深度）。raw/ 的格式见 iOS/Sources/Recording/RawRecorder.swift。

2026-10-03 起手机端默认不再存 JPEG（frames/），没有连上 Mac 的会话只有 raw/。这种会话用 --mac-rule 生成 frames/：
挑帧规则、帧号、文件名与 t_sec 与 Mac 实时接收时自己生成的 frames/ 相同（Mac/Sources/LiveCapture.swift：按收到的顺序，
距上一张已写出的帧不少于 0.0999 秒、这一帧写进了视频、带有完整的深度，就写出；t_sec 用 video_frames.jsonl 的 pts）。
彩色帧由 OpenCV 解码 HEVC 后存 JPEG，与 Mac 用 Core Image 存的 JPEG 不是逐字节相同。颜色：手机画面缓冲标的传递函数是
ITU_R_709_2 时，Core Image 存 JPEG 前按 1.961 次幂解码、再按 sRGB 编码，中间亮度比直接解码亮约 10 级；--colour auto
（--mac-rule 时的默认）按 raw/events.jsonl 的 pixel_buffer_colour 事件（2026-10-03 起手机记）做同样的换算，没有这条事件时按 ITU_R_709_2 处理
（9-21 以来真机发来的都是这个标注）。--colour none 不换算（不用 --mac-rule 时的默认，与改动之前相同，已有的结果不受影响）。

用法：
  extract_raw.py <session_dir> <out_session_dir> [--every N | --fps F] [--start S] [--end S]
                 [--max-frames M] [--scale 0.5] [--jpeg-quality 95]
  extract_raw.py <session_dir> <out_session_dir> --mac-rule      按 Mac 实时接收的规则生成，输出到新会话文件夹
  extract_raw.py <session_dir> --in-place --mac-rule            直接在会话文件夹里生成 frames/ 与 raw_info.json（已有 frames/ 时拒绝）
  --every N     每 N 个视频帧取一帧（默认按 --fps 10 换算）
  --start/--end 只取这段时间（秒，相对第一帧）
  --scale       彩色帧缩小的比例（4K 帧很大时用；内参同步换算）
  --mac-rule    挑帧与帧头按 Mac 实时接收的规则（见上）；与 --every、--fps 不同时用
  --in-place    写进原会话文件夹，不另建新会话
  --colour      auto、709（按 ITU_R_709_2 换算）、none（不换算）；--mac-rule 时默认 auto，否则默认 none
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np


def read_jsonl(path):
    out = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def inflate(buf, codec):
    return zlib.decompress(buf, -15) if codec == "zlib" else buf       # Apple 的 .zlib 是不带头的 DEFLATE


def transfer_lut(transfer):
    """画面缓冲的传递函数标注 → 8 位查表，使 OpenCV 解出的值与 Core Image 存的 JPEG 一致；不需要换算时返回 None。
    ITU_R_709_2：Core Image 按 1.961 次幂解码（Apple 对这个标注的约定），再按 sRGB 编码。
    在 9-23 16:45 会话上与 Mac 存的 JPEG 比较，这条曲线逐级平均差 0.4 级；按 BT.709 标准反函数是 3.9 级，不换算是 6.9 级。"""
    if transfer != "ITU_R_709_2":
        return None
    v = np.arange(256) / 255.0
    lin = np.power(v, 1.961)
    enc = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1 / 2.4) - 0.055)
    return np.clip(np.rint(enc * 255), 0, 255).astype(np.uint8)


def session_transfer(raw):
    """raw/events.jsonl 里手机记下的画面缓冲传递函数；没有时返回 None。"""
    p = raw / "events.jsonl"
    if not p.exists():
        return None
    for e in read_jsonl(p):
        if e.get("event") == "pixel_buffer_colour":
            return e.get("transfer")
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session_dir")
    ap.add_argument("out_dir", nargs="?")
    ap.add_argument("--every", type=int, default=None)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--jpeg-quality", type=int, default=95)
    ap.add_argument("--mac-rule", action="store_true")
    ap.add_argument("--in-place", action="store_true")
    ap.add_argument("--colour", choices=["auto", "709", "none"], default=None)
    args = ap.parse_args(argv)
    if args.colour is None:
        args.colour = "auto" if args.mac_rule else "none"
    if args.in_place == (args.out_dir is not None):
        ap.error("要么给出 out_session_dir，要么用 --in-place，二选一")
    if args.mac_rule and args.every:
        ap.error("--mac-rule 与 --every 不能同时用")

    src = Path(args.session_dir)
    raw = src / "raw"
    all_lines = read_jsonl(raw / "video_frames.jsonl")
    frames = [f for f in all_lines if f.get("i") is not None]
    frames.sort(key=lambda f: f["i"])
    depth_by_video = {d["video_i"]: d for d in read_jsonl(raw / "depth_index.jsonl") if d.get("video_i") is not None}
    if not frames:
        print("video_frames.jsonl 里没有写进视频的帧")
        return 2
    t0 = frames[0]["t"]
    dur = frames[-1]["t"] - t0
    real_fps = (len(frames) - 1) / dur if dur > 0 else 0.0
    every = args.every or max(1, int(round(real_fps / args.fps))) if real_fps > 0 else (args.every or 1)
    print(f"视频 {len(frames)} 帧，时长 {dur:.1f} s，实际帧率 {real_fps:.1f} fps；深度 {len(depth_by_video)} 份；每 {every} 帧取一帧")

    cap = cv2.VideoCapture(str(raw / "video.mov"))
    if not cap.isOpened():
        print("打不开 raw/video.mov")
        return 3
    n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n_video and n_video != len(frames):
        print(f"提示：视频文件报告 {n_video} 帧，video_frames.jsonl 记了 {len(frames)} 帧；按解码顺序逐帧对应，多出的一方忽略")

    if args.in_place:
        out = src
        if (out / "frames").exists() and any((out / "frames").iterdir()):
            print(f"{out / 'frames'} 已经有内容，不覆盖；要重新生成请先移走它，或改为输出到新会话文件夹")
            return 5
        (out / "frames").mkdir(exist_ok=True)
    else:
        out = Path(args.out_dir)
        if out.resolve() == src.resolve():
            print("输出文件夹与原会话相同；要写进原会话请用 --in-place")
            return 5
        if out.exists():
            shutil.rmtree(out)
        (out / "frames").mkdir(parents=True)
        meta = json.loads((src / "meta.json").read_text())
        meta["session_id"] = out.name
        rule = "mac-rule" if args.mac_rule else f"every {every}"
        meta["notes"] = (meta.get("notes", "") + f" | extract_raw: {rule}, scale {args.scale}, from {src.name}").strip(" |")
        (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    if args.mac_rule:
        print("挑帧按 Mac 实时接收的规则：距上一张写出的帧不少于 0.0999 秒、写进了视频、深度完整")
    lut = None
    if args.colour != "none":
        tf = session_transfer(raw) if args.colour == "auto" else "ITU_R_709_2"
        if tf is None:
            tf = "ITU_R_709_2"
            print("raw/events.jsonl 里没有 pixel_buffer_colour（2026-10-03 之前的会话），按真机一贯的 ITU_R_709_2 换算颜色")
        lut = transfer_lut(tf)
        print(f"画面缓冲的传递函数：{tf}；" + ("按 Core Image 的做法换算颜色" if lut is not None else "不需要换算"))

    depth_f = open(raw / "depth.bin", "rb")
    written = 0
    frame_info = {}        # 新帧号 → 追踪状态、曝光等；桌面模式挑帧时要用（tabletop.load_raw_info 会读它）
    since = every          # 让第一帧符合条件时立即取
    last_t = -1.0          # --mac-rule：上一张写出的帧的时间戳（与 LiveCapture.swift 的 lastFramesT 相同）
    for n, fr in enumerate(frames):
        ok, img = cap.read()
        if not ok:
            print(f"视频在第 {n} 帧结束")
            break
        t_rel = fr["t"] - t0
        since += 1
        if t_rel < args.start or (args.end is not None and t_rel > args.end):
            continue
        d = depth_by_video.get(fr["i"])
        if args.mac_rule:
            if d is None or d.get("raw_len", d["w"] * d["h"] * 4) != d["w"] * d["h"] * 4 or fr["t"] - last_t < 0.0999:
                continue
        elif d is None or since < every:
            continue
        since = 0
        depth_f.seek(d["off"])
        depth = inflate(depth_f.read(d["len"]), d.get("codec", "zlib"))
        if len(depth) != d["w"] * d["h"] * 4:
            print(f"第 {fr['i']} 帧的深度长度不符，跳过")
            continue
        conf = None
        if "conf_off" in d:
            depth_f.seek(d["conf_off"])
            conf = inflate(depth_f.read(d["conf_len"]), d.get("conf_codec", "zlib"))
        K = [float(x) for x in fr["K"]]
        h, w = img.shape[:2]
        if args.scale != 1.0:
            w2, h2 = int(round(w * args.scale)), int(round(h * args.scale))
            img = cv2.resize(img, (w2, h2), interpolation=cv2.INTER_AREA)
            sx, sy = w2 / w, h2 / h
            # 内参按"像素中心在整数坐标"理解，四角对齐地缩放
            K = [K[0] * sx, K[1] * sy, (K[2] + 0.5) * sx - 0.5, (K[3] + 0.5) * sy - 0.5]
            w, h = w2, h2
        if lut is not None:
            img = cv2.LUT(img, lut)
        stem = out / "frames" / f"{written:06d}"
        cv2.imwrite(str(stem) + ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality])
        Path(str(stem) + ".depth").write_bytes(depth)
        if conf is not None:
            Path(str(stem) + ".conf").write_bytes(conf)
        # --mac-rule：t_sec 与 Mac 相同，取这一行的 pts（传感器时间戳减第一帧的时间戳，第一帧含没写进视频的帧）
        t_sec = fr.get("pts", fr["t"] - all_lines[0]["t"]) if args.mac_rule else t_rel
        last_t = fr["t"]
        hdr = {"index": written, "t_sec": t_sec, "intrinsics": K, "rgb_size": [w, h],
               "depth_size": [d["w"], d["h"]], "pose_arkit": fr.get("pose"), "has_conf": conf is not None,
               "raw_video_i": fr["i"]}
        Path(str(stem) + ".json").write_text(json.dumps(hdr))
        frame_info[str(written)] = {"tracking": fr.get("tracking"), "exposure_s": fr.get("exposure_s"),
                                    "iso": fr.get("iso"), "lens_pos": fr.get("lens_pos")}
        written += 1
        if args.max_frames and written >= args.max_frames:
            break
    cap.release()
    depth_f.close()
    (out / "raw_info.json").write_text(json.dumps(frame_info))
    print(f"写出 {written} 帧到 {out}")
    return 0 if written else 4


if __name__ == "__main__":
    sys.exit(main())
