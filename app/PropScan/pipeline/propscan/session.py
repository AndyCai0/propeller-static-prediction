"""读会话文件夹（格式见 FEATURES.md §3）。"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None


@dataclass
class Frame:
    index: int
    t_sec: float
    intrinsics: tuple            # (fx, fy, cx, cy)，按彩色帧给出
    rgb_size: tuple              # (w, h)
    depth_size: tuple            # (w, h)
    pose_arkit: Optional[np.ndarray]  # 4x4，相机到 ARKit 世界；None 表示没有
    has_conf: bool
    json_path: Path

    @property
    def stem(self) -> Path:
        return self.json_path.with_suffix("")

    def depth_intrinsics(self):
        """把彩色帧内参按同视场缩放到深度图尺寸。

        内参按"像素中心在整数坐标"理解，两张图的四角对齐，所以主点要先移到以图像角为原点的坐标再缩放：
        cx_d = (cx + 0.5) * sx - 0.5。直接写 cx * sx 会差 0.5 * (1 - sx) 个深度像素。
        ARKit 与 AVFoundation 给出的主点用哪种约定尚未在真机上核对，见 README §3.7。
        """
        fx, fy, cx, cy = self.intrinsics
        sx = self.depth_size[0] / self.rgb_size[0]
        sy = self.depth_size[1] / self.rgb_size[1]
        return fx * sx, fy * sy, (cx + 0.5) * sx - 0.5, (cy + 0.5) * sy - 0.5

    def read_gray(self):
        img = cv2.imread(str(self.stem.with_suffix(".jpg")), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(self.stem.with_suffix(".jpg"))
        return img

    def read_depth(self):
        w, h = self.depth_size
        buf = np.fromfile(str(self.stem.with_suffix(".depth")), dtype="<f4")
        if buf.size != w * h:
            raise ValueError(f"{self.stem}.depth 长度 {buf.size} 与 {w}x{h} 不符")
        return buf.reshape(h, w)

    def read_conf(self):
        p = self.stem.with_suffix(".conf")
        if not self.has_conf or not p.exists():
            return None
        w, h = self.depth_size
        buf = np.fromfile(str(p), dtype=np.uint8)
        if buf.size != w * h:
            raise ValueError(f"{p} 长度 {buf.size} 与 {w}x{h} 不符")
        return buf.reshape(h, w)


def arkit_pose_to_cv(vals) -> Optional[np.ndarray]:
    """16 个数（列主序）→ 4x4 相机到世界；并把 ARKit 相机轴（+Y 上，+Z 朝后）改成 OpenCV 轴（+Y 下，+Z 朝前）。"""
    if vals is None:
        return None
    m = np.array(vals, dtype=np.float64)
    if m.size != 16:
        return None
    M = m.reshape(4, 4, order="F")
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    return M @ flip


class Session:
    def __init__(self, session_dir):
        self.dir = Path(session_dir)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.frames = []
        for jp in sorted((self.dir / "frames").glob("*.json")):
            h = json.loads(jp.read_text())
            if h.get("type") in ("session_start", "session_end"):
                continue
            self.frames.append(Frame(
                index=int(h["index"]), t_sec=float(h.get("t_sec", 0.0)),
                intrinsics=tuple(float(x) for x in h["intrinsics"]),
                rgb_size=tuple(int(x) for x in h["rgb_size"]),
                depth_size=tuple(int(x) for x in h["depth_size"]),
                pose_arkit=arkit_pose_to_cv(h.get("pose_arkit")),
                has_conf=bool(h.get("has_conf", False)), json_path=jp))
        if self.meta.get("depth_format", "float32_le_meters") != "float32_le_meters":
            raise ValueError(f"不支持的 depth_format: {self.meta.get('depth_format')}")

    @property
    def route(self) -> str:
        return self.meta.get("route", "rear")

    @property
    def board(self) -> dict:
        return self.meta["board"]
