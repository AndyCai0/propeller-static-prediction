#!/usr/bin/env python3
"""把一个会话文件夹按 FEATURES §3 的流帧格式发给 Mac 端（测试 M1/M2 用，不需要 iPhone）。

用法：send_session.py <session_dir> [--host 127.0.0.1] [--port 47015] [--fps 10] [--max-frames N] [--session-id ID]

Mac 端按收到的 session_id 建文件夹写帧；会话文件夹已经存在时会写回同一个文件夹（2026-09-24 上午重放
20260923_210107 时就把前 1500 帧和 meta.json 写回了原文件夹，内容相同、只是改了修改时间）。所以默认把
session_id 改成 <原 id>_replay_<时分秒>，重放写到新文件夹；要沿用原 id 必须显式传 --session-id。
"""
from __future__ import annotations

import argparse
import json
import socket
import struct
import sys
import time
from pathlib import Path


def packet(header: dict, jpg: bytes, depth: bytes, conf: bytes) -> bytes:
    h = dict(header)
    h["jpg_len"], h["depth_len"], h["conf_len"] = len(jpg), len(depth), len(conf)
    hb = json.dumps(h).encode("utf-8")
    return b"PSCN" + struct.pack("<I", len(hb)) + hb + jpg + depth + conf


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("session_dir")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=47015)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--session-id", default=None,
                    help="发给 Mac 端的 session_id；默认 <原 id>_replay_<时分秒>，避免写回原会话文件夹")
    args = ap.parse_args(argv)
    d = Path(args.session_dir)
    meta = json.loads((d / "meta.json").read_text())
    orig_id = meta.get("session_id") or d.name
    meta["session_id"] = args.session_id or f"{orig_id}_replay_{time.strftime('%H%M%S')}"
    print(f"session_id 发为 {meta['session_id']}（原 {orig_id}）")
    frames = sorted((d / "frames").glob("*.json"))
    if args.max_frames:
        frames = frames[:args.max_frames]
    s = socket.create_connection((args.host, args.port), timeout=10)
    s.sendall(packet({"type": "session_start", **meta}, b"", b"", b""))
    t0 = time.time()
    for i, jp in enumerate(frames):
        h = json.loads(jp.read_text())
        h["type"] = "frame"
        stem = jp.with_suffix("")
        jpg = stem.with_suffix(".jpg").read_bytes()
        depth = stem.with_suffix(".depth").read_bytes()
        cp = stem.with_suffix(".conf")
        conf = cp.read_bytes() if cp.exists() else b""
        s.sendall(packet(h, jpg, depth, conf))
        due = t0 + (i + 1) / args.fps
        if due > time.time():
            time.sleep(due - time.time())
    s.sendall(packet({"type": "session_end"}, b"", b"", b""))
    s.close()
    print(f"已发送 {len(frames)} 帧，用时 {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
