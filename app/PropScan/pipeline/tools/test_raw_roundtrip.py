#!/usr/bin/env python3
"""核对 extract_raw.py 与 raw/ 格式：拿一个现成的会话（例如 selftest.py --keep 留下的）造一份 raw/，
再抽回来，检查帧数、深度字节、内参、位姿一致，彩色帧经过视频编码后的差别在容许范围内。

只检验 Mac 端对格式的读取。iPhone 端 RawRecorder 写出的文件没有经过真机验证；其中 zlib 压缩的兼容性
已另行确认（macOS 上 NSData.compressed(using: .zlib) 的输出可由 Python zlib.decompress(buf, -15) 还原）。

用法：test_raw_roundtrip.py <session_dir> <work_dir>
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent


def deflate(buf):
    c = zlib.compressobj(5, zlib.DEFLATED, -15)
    return c.compress(buf) + c.flush()


def main():
    src, work = Path(sys.argv[1]), Path(sys.argv[2])
    if work.exists():
        shutil.rmtree(work)
    sess = work / "session_with_raw"
    (sess / "raw").mkdir(parents=True)
    shutil.copyfile(src / "meta.json", sess / "meta.json")
    hdrs = [json.loads(p.read_text()) for p in sorted((src / "frames").glob("*.json"))]
    first = cv2.imread(str(src / "frames" / f"{hdrs[0]['index']:06d}.jpg"))
    h, w = first.shape[:2]
    vw = cv2.VideoWriter(str(sess / "raw" / "video.mov"), cv2.VideoWriter_fourcc(*"avc1"), 10.0, (w, h))
    if not vw.isOpened():
        print("本机 OpenCV 不能写 avc1 视频，跳过")
        return 0
    off = 0
    with open(sess / "raw" / "video_frames.jsonl", "w") as ff, open(sess / "raw" / "depth_index.jsonl", "w") as fd, \
            open(sess / "raw" / "depth.bin", "wb") as fb:
        for i, hd in enumerate(hdrs):
            stem = src / "frames" / f"{hd['index']:06d}"
            vw.write(cv2.imread(str(stem) + ".jpg"))
            ff.write(json.dumps({"i": i, "t": 1000.0 + hd["t_sec"], "pts": hd["t_sec"], "dropped": False,
                                 "w": w, "h": h, "K": hd["intrinsics"], "pose": hd["pose_arkit"]}) + "\n")
            depth = Path(str(stem) + ".depth").read_bytes()
            comp = deflate(depth)
            rec = {"i": i, "t": 1000.0 + hd["t_sec"], "w": hd["depth_size"][0], "h": hd["depth_size"][1], "video_i": i,
                   "off": off, "len": len(comp), "raw_len": len(depth), "codec": "zlib"}
            fb.write(comp)
            off += len(comp)
            cp = Path(str(stem) + ".conf")
            if cp.exists():
                conf = cp.read_bytes()
                cc = deflate(conf)
                rec.update({"conf_off": off, "conf_len": len(cc), "conf_raw_len": len(conf), "conf_codec": "zlib"})
                fb.write(cc)
                off += len(cc)
            fd.write(json.dumps(rec) + "\n")
    vw.release()

    out = work / "extracted"
    rc = subprocess.call([sys.executable, str(HERE / "extract_raw.py"), str(sess), str(out), "--every", "1"])
    if rc != 0:
        print("extract_raw.py 返回", rc)
        return 1
    got = [json.loads(p.read_text()) for p in sorted((out / "frames").glob("*.json"))]
    checks = []
    checks.append(("帧数一致", len(got) == len(hdrs)))
    n = min(len(got), len(hdrs))
    same_depth = all((out / "frames" / f"{k:06d}.depth").read_bytes() == (src / "frames" / f"{hdrs[k]['index']:06d}.depth").read_bytes()
                     for k in range(n))
    checks.append(("深度逐字节一致", same_depth))
    same_conf = all((not (src / "frames" / f"{hdrs[k]['index']:06d}.conf").exists())
                    or (out / "frames" / f"{k:06d}.conf").read_bytes() == (src / "frames" / f"{hdrs[k]['index']:06d}.conf").read_bytes()
                    for k in range(n))
    checks.append(("置信度逐字节一致", same_conf))
    checks.append(("内参一致", all(np.allclose(got[k]["intrinsics"], hdrs[k]["intrinsics"]) for k in range(n))))
    checks.append(("位姿一致", all(np.allclose(got[k]["pose_arkit"], hdrs[k]["pose_arkit"]) for k in range(n)
                                 if hdrs[k]["pose_arkit"] is not None)))
    checks.append(("时间一致", all(abs(got[k]["t_sec"] - (hdrs[k]["t_sec"] - hdrs[0]["t_sec"])) < 1e-6 for k in range(n))))
    psnr = []
    for k in range(0, n, max(1, n // 8)):
        a = cv2.imread(str(src / "frames" / f"{hdrs[k]['index']:06d}.jpg"))
        b = cv2.imread(str(out / "frames" / f"{k:06d}.jpg"))
        psnr.append(cv2.PSNR(a, b))
    checks.append((f"彩色帧逐帧对应（PSNR 最小 {min(psnr):.1f} dB，应 > 28）", min(psnr) > 28))
    ok = True
    for name, passed in checks:
        print("PASS " if passed else "FAIL ", name)
        ok &= bool(passed)
    print("RAW ROUNDTRIP", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
