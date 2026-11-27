"""用 macOS 自带的前景物体分割（Vision）分出桨。只在 macOS 上可用；不可用时调用方退回按颜色分割。

做法：tools/vision_mask.swift 是一个小的命令行程序，第一次用时用 swiftc 编译到 pipeline/.build/ 下，
之后源文件没变就直接用。这里把每帧的裁剪图写进临时目录，运行它，再把掩码读回来。

为什么要它：按颜色分割靠"桨是中性色、桌面有颜色"，在 2026-09-21 的五次真机采集里先后因为
桌面反光、桨叶反射桌面的颜色、灯下偏蓝的阴影而出错，每次都要再加一条规则。Vision 的分割不依赖这些颜色假设。
"""
from __future__ import annotations

import json
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

_SRC = Path(__file__).resolve().parent.parent / "tools" / "vision_mask.swift"
_BIN = Path(__file__).resolve().parent.parent / ".build" / "vision_mask"


def build_tool(log=print):
    """返回可执行文件的路径；不能用时返回 None，并用 log 说明原因。"""
    if platform.system() != "Darwin":
        return None
    if _BIN.exists() and _BIN.stat().st_mtime >= _SRC.stat().st_mtime:
        return _BIN
    if shutil.which("xcrun") is None:
        log("  没有 xcrun，不能编译 Vision 分割工具")
        return None
    _BIN.parent.mkdir(exist_ok=True)
    r = subprocess.run(["xcrun", "swiftc", "-O", str(_SRC), "-o", str(_BIN)], capture_output=True, text=True)
    if r.returncode != 0 or not _BIN.exists():
        log("  Vision 分割工具编译失败：" + (r.stderr.strip().splitlines() or ["没有输出"])[-1])
        return None
    return _BIN


def segment(crops, log=print):
    """crops：{名字: (BGR 裁剪图, (毂的 x, 毂的 y))}。返回 ({名字: uint8 软掩码（0 到 255，与裁剪图同尺寸）}, {名字: 没分出来的原因})。"""
    tool = build_tool(log)
    if tool is None:
        return None, {}
    masks, failed = {}, {}
    with tempfile.TemporaryDirectory(prefix="propscan_vision_") as tmp:
        din, dout = Path(tmp) / "in", Path(tmp) / "out"
        din.mkdir()
        dout.mkdir()
        meta = {}
        for name, (img, hub) in crops.items():
            cv2.imwrite(str(din / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 97])
            meta[name] = {"w": int(img.shape[1]), "h": int(img.shape[0]), "hub": [float(hub[0]), float(hub[1])]}
        (din / "crops.json").write_text(json.dumps(meta))
        r = subprocess.run([str(tool), str(din), str(dout)], capture_output=True, text=True)
        if r.returncode != 0:
            log("  Vision 分割工具运行失败：" + (r.stderr.strip().splitlines() or ["没有输出"])[-1])
            return None, {}
        for line in r.stdout.splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not rec.get("ok"):
                failed[rec["name"]] = rec.get("reason", "unknown")
                continue
            m = cv2.imread(str(dout / f"{rec['name']}.png"), cv2.IMREAD_GRAYSCALE)
            if m is None:
                failed[rec["name"]] = "mask_unreadable"
                continue
            h, w = crops[rec["name"]][0].shape[:2]
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
            masks[rec["name"]] = m
    return masks, failed

