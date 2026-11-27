#!/usr/bin/env python3
"""闪光灯试验采集的离线检查（2026-09-28 写，2026-10-03 改成不依赖固定周期；光度立体的第一步试验，不做法向求解）。

采集端开了闪光灯试验后（meta.json 有 torch_strobe），有两种方式（torch_strobe.mode）：
  pose      按位姿触发（2026-10-03 起默认）：手机到了还缺开、关帧对的明暗格子、拿稳时开 burst_frames 帧后关，平时不亮；
  periodic  固定周期（诊断；2026-09-28 版的会话没有 mode，按这一种读）：先开、关各 marker_frames 帧作标记，之后每 period_frames 帧切换。
每帧在 raw/video_frames.jsonl 里记：
  torch_k       开始后的帧号（开始前为 null）
  torch_target  这一帧按计划应处于的状态
  torch_cmd     处理这一帧时最近一次已下达的开关命令
  torch_cmd_seq 那次命令的序号
  按位姿触发另有 torch_burst_id、torch_cell_id（相机所在的明暗格）、torch_reason
每次命令在 raw/events.jsonl 里记一条 torch_cmd（frame_k、on、t_request、t_start、t_done、ok 等）；按位姿触发另有 torch_burst
（触发）与 torch_burst_end（手机端估计有没有记到一对）。本工具回答五个问题：

1. 实际开关与命令是否一致、差几帧：每帧取两块区域的平均线性亮度（先按 sRGB 公式去掉伽马；过曝像素不计）：桨（桨框投影以内）
   与周围（桨框放大 1.6 倍以内、桨框以外，即桨下的板面或桌面），取开、关分得更开的一块。
   基线：亮度随视角慢慢变，只用关灯帧估一条稳健的趋势（每一帧前后各 15 帧之内关灯帧对数亮度的中位数），再减掉。第一轮的关灯帧
   按命令取：按位姿触发时取前 8 帧到后 2 帧之内命令都为关的帧（延迟在 −2 到 8 帧之内都必然是关）；固定周期时没有这样的帧，
   第一轮用两个周期的滑动平均；第二轮用第一轮分出的关灯帧重估基线，再分一次。开、关的阈值用大津法，按位姿触发时只在各段的窗口里求
   （窗口外几乎全是关灯帧，阈值会被拉偏）。
   分段：每条开灯命令与其后的关灯命令为一段（按命令事件；没有事件时按每帧的 torch_cmd）。对 −2 到 8 帧的各个延迟 D，
   按“第 j 帧的实际状态 = 第 j − D 帧的 torch_cmd”在这一段的窗口（开灯命令前 2 帧到关灯命令后 9 帧）里数一致的帧，
   取最一致的 D 作这一段的延迟。按位姿触发的各段前后都是关灯帧，延迟唯一；固定周期时相邻几段的方波使 D 与 D ± 2×周期一样好，
   这时取最接近整体延迟的一个（整体延迟按全部帧比较定，起始标记段使它唯一）。
   卷帘快门下切换可能发生在一帧中间：区域按行三等分，上、下两段不一致的帧，与亮度落在开、关之间的帧、两端的帧一起
   记为“不能用的帧”（frames.csv 的 partial 列），不参加延迟比对和后面的相减。
2. 闪光灯信号是否明显高于噪声：每段里的开灯帧（去掉第一张开灯帧，它可能半亮）与前后最近的完整关灯帧配对（最多隔 --max-pair-gap 帧），
   用两帧的标记板位姿（检不到板时用 ARKit 位姿）按桨所在高度的水平面求单应，把关帧对齐到开帧，线性亮度相减得到只含闪光灯贡献的图。
   在桨的掩码里报差值的平均与标准差、差值与环境亮度（关帧）之比。噪声取同一状态、间隔与开、关帧对相同的两帧
   （按位姿触发时取各段窗口里的关灯帧；找不到 5 对时退回间隔最短的同状态帧）同样相减后的稳健标准差。判断标准见 judge()。
3. 开灯帧与关灯帧的标记板识别率、板面与桨上的过曝像素比例。
4. 每个明暗格的统计：各格的段数、有有效帧对的段数、有效帧对数与差值；按位姿触发时与手机端 torch_burst_end 的估计逐段比较。
   格子按开灯帧的 torch_cell_id；没有这一项（固定周期）时按这一帧的 ARKit 位姿与 coverage.json 的桨的位置算，做法与手机相同
   （TorchCellsSpec：低 12–35°、中 35–58°、高 58–90° 三环，各环方位格数 ring_sectors，编号按环累加：环 r 的第一格 = 前面各环格数之和，
   再加扇区。2026-10-05 起默认 12、12、8 共 32 格；之前的 meta.json 写的是 sectors: 8，即每环 8 格、编号 = 环 × 8 + 扇区，照样读）。
   --ring-sectors 12,12,8 按给定的格子重新分格：这时不用手机记的 torch_cell_id 与 torch_burst 的 cell_id（那是手机当时的格子编号），
   一律按位姿算，用来看旧会话在新格子下各格的情况。按位姿触发的会话另列手机记的每次开灯的亮度上升比例（torch_burst_end 的 flash_ratio、
   flash_ok，2026-10-05 起才有）。
5. 叠图：开帧、对齐后的关帧、差值图、掩码。

桨的掩码：先用 coverage.json 的桨位置（手机定的桨心、轴向、半径）按 ARKit 位姿投出桨框（粗范围），
再在框内用板判据掩码（propscan/board_mask.occlusion_mask，与流水线相同的“与应有的屏幕画面不同”判据）；
板判据失败时退回粗范围并在记录里注明。

用法：
  torch_check.py <会话目录> --out <输出目录> [--scale S] [--max-pairs N] [--max-pair-gap 4] [--board-background-gray 0]
                 [--plane-height-mm H] [--start 秒] [--end 秒] [--ring-sectors 12,12,8]
  --scale              处理用的缩放（默认让宽度不超过 1920，4K 取 0.5）
  --max-pairs          最多算多少对开、关帧（默认固定周期 40、按位姿触发全部）
  --plane-height-mm    对齐用的水平面在板面之上的高度（默认 coverage.json 的 board.prop_above_board_m）
会话目录只读。输出：torch_check.json（全部数值）、summary.txt（中文摘要）、frames.csv（逐帧亮度与分类）、segments.csv（逐段延迟与帧对）、
brightness.png（亮度与命令随帧号变化）、pairs/（叠图）。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from propscan.phone_coverage import load_phone_coverage  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from propscan.board import BoardPoseEstimator  # noqa: E402
from propscan.session import arkit_pose_to_cv  # noqa: E402

cv2.setNumThreads(0)

# sRGB 解码表：8 位 → 线性 0..1
_c = np.arange(256) / 255.0
SRGB_TO_LIN = np.where(_c <= 0.04045, _c / 12.92, ((_c + 0.055) / 1.055) ** 2.4).astype(np.float32)
SAT_LEVEL = 250          # 任一通道达到这个值算过曝


def read_jsonl(path):
    out = []
    p = Path(path)
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def lin_luma(bgr):
    """8 位 BGR → 线性亮度（0..1，Rec.709 系数）。"""
    lin = SRGB_TO_LIN[bgr]
    return 0.0722 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.2126 * lin[..., 2]


def otsu_1d(x):
    """一维大津阈值。返回阈值。"""
    xs = np.sort(np.asarray(x, float))
    best, thr = -1.0, float(np.median(xs))
    n = len(xs)
    if n < 4:
        return thr
    cs = np.cumsum(xs)
    tot = cs[-1]
    for i in range(1, n):
        w0, w1 = i / n, 1 - i / n
        m0 = cs[i - 1] / i
        m1 = (tot - cs[i - 1]) / (n - i)
        v = w0 * w1 * (m0 - m1) ** 2
        if v > best:
            best, thr = v, 0.5 * (xs[i - 1] + xs[i])
    return thr


def cycle_trend(x, period):
    """慢变化：以每一帧为中心、正好两个开关周期（4 × 周期帧数）的滑动平均，两端各取半权。
    整周期里开、关各半，方波被平均掉，剩下视角、距离带来的慢变化。不用中位数：
    中位数会取到某一帧本身（常是半亮帧），那一帧减完正好是 0，分不出开关。"""
    x = np.asarray(x, float)
    h = 2 * period
    w = np.ones(2 * h + 1)
    w[0] = w[-1] = 0.5
    out = np.empty_like(x)
    for i in range(len(x)):
        a, b = i - h, i + h + 1
        lo, hi = max(0, a), min(len(x), b)
        ww = w[lo - a: len(w) - (b - hi)]
        out[i] = float(np.dot(ww, x[lo:hi]) / ww.sum())
    return out


# ---------------------------------------------------------------- 几何

def world_to_cam(pose16):
    Twc = arkit_pose_to_cv(pose16)
    return None if Twc is None else np.linalg.inv(Twc)


def project(Pw, Tcw, K):
    Pc = (Tcw[:3, :3] @ Pw.T + Tcw[:3, 3:4]).T
    z = Pc[:, 2]
    if np.any(z < 0.03):
        return None
    return np.stack([K[0] * Pc[:, 0] / z + K[2], K[1] * Pc[:, 1] / z + K[3]], axis=1)


def prop_box_world(loc, grow=1.0):
    """coverage.json 的 location → 桨框 8 个角（ARKit 世界坐标，米）。轴向 ±1.1R，横向 ±0.25R，上下 ±3 cm。"""
    c = np.array(loc["centre_world_m"], float)
    a = np.array(loc["axis_world"], float)
    a[1] = 0.0
    a /= np.linalg.norm(a) + 1e-12
    up = np.array([0.0, 1.0, 0.0])
    p = np.cross(up, a)
    R = float(loc.get("radius_est_m") or 0.14)
    L, W, Hh = 1.1 * R * grow, 0.25 * R * grow, 0.03 * grow
    pts = [c + sa * L * a + sp * W * p + su * Hh * up for sa in (-1, 1) for sp in (-1, 1) for su in (-1, 1)]
    return np.array(pts)


SUPPORT_RADIUS_MM = 15.0     # 支撑物区域的半径（2026-10-03 加）：笔帽 5 到 6 mm、碘伏瓶盖 12.5 mm，取宽一些
SUPPORT_TOP_BELOW_MM = 6.0   # 支撑物区域的上端：桨心以下这么多（桨毂的下沿）
SAT_DILATE_PX = 3            # 过曝像素向外放大这么多像素（处理用的分辨率）：高光边上的像素已接近满值，开、关差值不可信


def support_world(loc, plane_mm, radius_mm=SUPPORT_RADIUS_MM, n=24):
    """桨下面的支撑物当作竖直圆柱：轴过 coverage.json 的桨心，从板面到桨心以下 SUPPORT_TOP_BELOW_MM。返回上下两个圆上的点（ARKit 世界系，米）；
    桨贴着板面（plane_mm 小于 20 mm）时返回 None。镀铬笔帽这类支撑物在闪光灯下有很强的镜面高光（2026-10-03 Andy 定用它架桨），
    开、关相减时这一块的差值不是桨的。"""
    if plane_mm is None or plane_mm < 20.0:
        return None
    c = np.array(loc["centre_world_m"], float)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = radius_mm / 1000.0
    pts = []
    for y in (c[1] - plane_mm / 1000.0, c[1] - SUPPORT_TOP_BELOW_MM / 1000.0):
        pts += [[c[0] + r * np.cos(t), y, c[2] + r * np.sin(t)] for t in th]
    return np.array(pts)


def hull_mask(uv, shape, scale_about_centroid=1.0):
    h, w = shape
    if uv is None:
        return None
    if scale_about_centroid != 1.0:
        c = uv.mean(axis=0)
        uv = c + (uv - c) * scale_about_centroid
    hull = cv2.convexHull(np.round(uv).astype(np.int32))
    m = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(m, hull, 1)
    return m


def plane_homography(Tc1, Tc2, K1, K2, n_w, p_w):
    """平面 n_w·X = n_w·p_w（世界坐标）在相机 1 → 相机 2 的单应（像素）。Tc = 世界到相机 4x4。"""
    R1, t1 = Tc1[:3, :3], Tc1[:3, 3]
    R2, t2 = Tc2[:3, :3], Tc2[:3, 3]
    R = R2 @ R1.T
    t = t2 - R @ t1
    n1 = R1 @ n_w
    d1 = float(n1 @ (R1 @ p_w + t1))
    if abs(d1) < 1e-9:
        return None
    Km1 = np.array([[K1[0], 0, K1[2]], [0, K1[1], K1[3]], [0, 0, 1.0]])
    Km2 = np.array([[K2[0], 0, K2[2]], [0, K2[1], K2[3]], [0, 0, 1.0]])
    H = Km2 @ (R + np.outer(t, n1) / d1) @ np.linalg.inv(Km1)
    return H / H[2, 2]


# ---------------------------------------------------------------- 主体

class Session:
    def __init__(self, d: Path):
        self.dir = d
        self.meta = json.loads((d / "meta.json").read_text())
        raw = d / "raw"
        fr = [f for f in read_jsonl(raw / "video_frames.jsonl") if f.get("i") is not None]
        fr.sort(key=lambda f: f["i"])
        self.frames = fr
        self.events = read_jsonl(raw / "events.jsonl")
        self.coverage = load_phone_coverage(d, log=print)      # coverage.json，或手机文件夹里的，或 coverage_mac.json（2026-10-10）
        self.video = raw / "video.mov"
        if not self.video.exists():
            alt = sorted(raw.glob("video.*"))
            self.video = alt[0] if alt else self.video


def decode(sess, wanted, fn, log):
    """按解码顺序逐帧读视频；wanted(n) 为真时调用 fn(n, img)。"""
    cap = cv2.VideoCapture(str(sess.video))
    if not cap.isOpened():
        raise SystemExit(f"打不开 {sess.video}")
    n = 0
    last = max(wanted) if wanted else -1
    t0 = time.time()
    while n <= last:
        if n in wanted:
            ok, img = cap.read()
            if not ok:
                break
            fn(n, img)
        else:
            if not cap.grab():
                break
        n += 1
    cap.release()
    log(f"  解码到第 {n} 帧，用时 {time.time() - t0:.1f} s")


def judge(snr_px, snr5, ratio, dprime, mismatch_frac, noise_pairs):
    """判断标准（暂定，写进 summary 与 README）：
    噪声 = 同状态两帧对齐相减后，桨掩码里差值的稳健标准差（1.4826 × 中位绝对偏差，去掉边缘对不齐的少数像素的影响）；
    逐像素信噪比 = 开、关两帧差值在桨上的平均 / 噪声；5×5 信噪比 = 同一平均 / 先做 5×5 邻域平均再算的噪声。
      逐像素 ≥ 5：明显高于噪声，单个像素就能用（光在镜头旁时，亮度误差 1/5 大致对应 10° 的法向误差）；
      逐像素 < 5 但 5×5 ≥ 5：单个像素不够，5×5 邻域平均（约 1 mm 见方）后明显高于噪声；
      5×5 在 2 到 5：高于噪声，但要多帧平均；
      5×5 < 2：不够。
    另要求：闪光灯与环境亮度之比 ≥ 0.1（否则环境光的微小变化就会盖过它）；
    开、关两类亮度的分离度 d' ≥ 4、按最佳延迟不一致的帧不超过 5%（否则开关本身不可靠，写进附注）；
    不一致超过 20% 或 d' < 2 时不下结论（这时分出的“开帧”多半不是真的开帧）。"""
    notes = []
    if snr_px is None:
        return "无法判断", ["没有可用的开、关帧对或同状态帧对"]
    if noise_pairs == 0:
        notes.append("没有同状态的帧对，噪声无法估计")
    if dprime is not None and dprime < 4:
        notes.append(f"开、关两类亮度分离度 d' = {dprime:.1f}，低于 4，分类不够可靠")
    if mismatch_frac is not None and mismatch_frac > 0.05:
        notes.append(f"按最佳延迟仍有 {100 * mismatch_frac:.1f}% 的帧与命令不一致")
    if ratio is not None and ratio < 0.1:
        notes.append(f"闪光灯与环境亮度之比 {ratio:.3f}，低于 0.1")
    if (mismatch_frac is not None and mismatch_frac > 0.2) or (dprime is not None and dprime < 2):
        return "无法判断：开、关分类不可靠，差值不能当作闪光灯信号", notes
    s5 = snr5 if snr5 is not None else snr_px
    if snr_px >= 5:
        verdict = "明显高于噪声（单个像素即可）"
    elif s5 >= 5:
        verdict = "单个像素不够，5×5 邻域平均后明显高于噪声"
    elif s5 >= 2:
        verdict = "高于噪声，但要邻域加多帧平均"
    else:
        verdict = "不够"
    return verdict, notes


# ---------------------------------------------------------------- 2026-10-03：基线、分段、明暗格

LAG_RANGE = range(-2, 9)          # 延迟搜索范围（帧）
TREND_HALF = 15                   # 关灯帧趋势的半窗（帧）
SEG_CONTEXT = 10                  # 按位姿触发：每段拟合基线时在窗口前后各多取的帧数
SEG_MIN_T = 5.0                   # 按位姿触发：开灯帧比基线高出的 t 值不到这个数的段算“没有看到变亮”

# meta.json 没有 cells 时（固定周期的会话）用的格子，与 Swift 的 TorchCellsSpec() 默认相同（2026-10-05 起 12、12、8；之前是每环 8）
DEFAULT_CELLS = {"elevation_deg": [[12, 35], [35, 58], [58, 90]], "ring_names": ["低圈", "中圈", "高圈"], "ring_sectors": [12, 12, 8]}


def robust_trend(x, mask, half=TREND_HALF):
    """只用 mask 为真的帧估的慢变化：每一帧前后各 half 帧之内这些帧的中位数；不到 3 帧时窗口加倍（最多 4 次），仍没有就取最近的值。"""
    x = np.asarray(x, float)
    idx = np.nonzero(mask)[0]
    out = np.empty_like(x)
    if len(idx) == 0:
        out[:] = np.median(x)
        return out
    for i in range(len(x)):
        h = half
        for _ in range(5):
            lo, hi = np.searchsorted(idx, i - h), np.searchsorted(idx, i + h, side="right")
            if hi - lo >= 3:
                break
            h *= 2
        if hi - lo == 0:
            j = idx[min(np.searchsorted(idx, i), len(idx) - 1)]
            out[i] = x[j]
        else:
            out[i] = float(np.median(x[idx[lo:hi]]))
    return out


def view_angles(cam_pos, loc):
    """与 PropLocation.viewAngles 相同：方位从展向起算（操作者面对桨时右手方向为正），仰角按桨心。返回（方位°，仰角°，距离 m）。"""
    c = np.array(loc["centre_world_m"], float)
    a = np.array(loc["axis_world"], float)
    a[1] = 0.0
    a /= np.linalg.norm(a) + 1e-12
    side = np.cross([0.0, 1.0, 0.0], a)
    p = np.asarray(cam_pos, float) - c
    x, y, z = float(p @ a), float(p @ side), float(p[1])
    return math.degrees(math.atan2(y, x)), math.degrees(math.atan2(z, math.hypot(x, y))), float(np.linalg.norm(p))


def ring_sectors(cells):
    """各环的方位格数，与 TorchCellsSpec 解码相同：有 ring_sectors（2026-10-05 起）用它；只有 sectors（一个整数，之前的写法）时各环都是它；
    都没有时取默认 12、12、8。个数补齐到环数（缺的按最后一个补，没有时按 8），每环至少 1 格。"""
    rings = len(cells.get("elevation_deg") or DEFAULT_CELLS["elevation_deg"])
    if cells.get("ring_sectors") is not None:
        out = [max(1, int(x)) for x in cells["ring_sectors"]][:rings]
    elif cells.get("sectors") is not None:
        out = [max(1, int(cells["sectors"]))] * rings
    else:
        out = list(DEFAULT_CELLS["ring_sectors"])[:rings]
    while len(out) < rings:
        out.append(out[-1] if out else 8)
    return out


def cell_count(cells):
    return sum(ring_sectors(cells))


def cell_of(az, el, cells):
    """与 TorchCellsSpec.cell 相同：环 r 的第一格编号（前面各环格数之和）+ 扇区；不在任何一环里返回 None。"""
    rings = cells["elevation_deg"]
    ns = ring_sectors(cells)
    r = None
    for i, (lo, hi) in enumerate(rings):
        if el >= lo and (el < hi or (i == len(rings) - 1 and el <= hi)):
            r = i
            break
    if r is None:
        return None
    n = ns[r]
    a = az % 360.0
    return sum(ns[:r]) + min(n - 1, int(a / (360.0 / n)))


def cell_ring_sector(c, cells):
    ns = ring_sectors(cells)
    start = 0
    for r, n in enumerate(ns):
        if c < start + n:
            return r, c - start
        start += n
    return len(ns) - 1, c - (start - ns[-1])


def cell_name(c, cells):
    """与 TorchCellsSpec.name 相同：“中圈 方位 90°–120°”。"""
    r, s = cell_ring_sector(c, cells)
    names = cells.get("ring_names") or []
    w = 360.0 / ring_sectors(cells)[r]
    return f"{names[r] if r < len(names) else r} 方位 {round(s * w)}°–{round((s + 1) * w)}°"


def build_segments(sess, kk_all):
    """每条开灯命令与其后的关灯命令为一段。返回 [{a, b, seq, burst_id, ok}]，a、b 为下达开、关命令时的 torch_k。
    优先用 events.jsonl 的 torch_cmd 事件；没有事件时按每帧 torch_cmd 的变化（第 k 帧记录为开、第 k−1 帧为关 → 开灯命令在第 k−1 帧下达）。"""
    evs = sorted([e for e in sess.events if e.get("event") == "torch_cmd" and e.get("frame_k") is not None],
                 key=lambda e: (e.get("seq") or 0))
    segs = []
    if evs:
        for i, e in enumerate(evs):
            if not e.get("on"):
                continue
            off = next((x for x in evs[i + 1:] if not x.get("on")), None)
            segs.append({"a": int(e["frame_k"]), "b": int(off["frame_k"]) if off else None, "seq": e.get("seq"),
                         "burst_id": e.get("burst_id"), "ok": bool(e.get("ok", True)),
                         "t_request": e.get("t_request")})
        return segs, "events"
    fr = sess.frames
    prev = None
    cur = None
    for f in fr:
        k = f.get("torch_k")
        if k is None:
            continue
        c = bool(f.get("torch_cmd"))
        if prev is not None and c != prev:
            if c:
                cur = {"a": k - 1, "b": None, "seq": f.get("torch_cmd_seq"), "burst_id": f.get("torch_burst_id"), "ok": True,
                       "t_request": f.get("torch_cmd_t")}
                segs.append(cur)
            elif cur is not None:
                cur["b"] = k - 1
        prev = c
    return segs, "frames"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=None)
    ap.add_argument("--max-pairs", type=int, default=None, help="最多算多少对开、关帧（默认固定周期 40，按位姿触发全部）")
    ap.add_argument("--max-pair-gap", type=int, default=4, help="开灯帧与配对的关灯帧最多隔几帧")
    ap.add_argument("--max-det-frames", type=int, default=120, help="开、关两类各取多少帧统计标记板识别率")
    ap.add_argument("--board-background-gray", type=float, default=0.0)
    ap.add_argument("--plane-height-mm", type=float, default=None)
    ap.add_argument("--start", type=float, default=None)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--no-board-mask", action="store_true", help="只用桨框粗范围，不做板判据掩码")
    ap.add_argument("--support-radius-mm", type=float, default=SUPPORT_RADIUS_MM,
                    help="相减时不算的支撑物区域的半径（竖直圆柱，轴过桨心，从板面到桨心以下 6 mm）；桨贴着板面时不用")
    ap.add_argument("--ring-sectors", default=None,
                    help="按给定的各环方位格数重新分格（例如 12,12,8），格子一律按位姿算，不用手机记的格子编号")
    ap.add_argument("--no-support-exclusion", action="store_true",
                    help="相减时不去掉支撑物区域、过曝像素不向外放大（2026-10-03 前的做法，只作对照）")
    args = ap.parse_args(argv)

    sess = Session(Path(args.session_dir))
    out = Path(args.out)
    (out / "pairs").mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "w")

    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s)
        logf.write(s + "\n")
        logf.flush()

    res = {"session": str(sess.dir.resolve()), "torch_strobe_meta": sess.meta.get("torch_strobe")}
    spec = sess.meta.get("torch_strobe") or {}
    mode = spec.get("mode") or "periodic"
    pose_mode = mode == "pose"
    period = int(spec.get("period_frames") or 2)
    marker = int(spec.get("marker_frames") or 0) if not pose_mode else 0
    cells_def = dict(spec.get("cells") or DEFAULT_CELLS)
    regrid = args.ring_sectors is not None
    if regrid:
        cells_def.pop("sectors", None)
        cells_def["ring_sectors"] = [int(x) for x in str(args.ring_sectors).split(",") if x.strip()]
    cells_def["ring_sectors"] = ring_sectors(cells_def)
    ncell = cell_count(cells_def)
    max_pairs = args.max_pairs if args.max_pairs is not None else (None if pose_mode else 40)
    log(f"会话 {sess.dir.name}；meta.torch_strobe = {spec or '无'}")
    log(f"方式：{'按位姿触发' if pose_mode else '固定周期'}")
    res["mode"] = mode
    frames = sess.frames
    t0 = frames[0]["t"] if frames else 0.0
    strobe = [n for n, f in enumerate(frames) if f.get("torch_k") is not None
              and (args.start is None or f["t"] - t0 >= args.start) and (args.end is None or f["t"] - t0 <= args.end)]
    log(f"视频 {len(frames)} 帧；开始后 {len(strobe)} 帧" + ("" if pose_mode else f"；每 {period} 帧切换"))
    if len(strobe) < (16 if pose_mode else 8 * period):
        log("开始后的帧太少，无法检查")
        return 2
    kk_all = np.array([frames[n]["torch_k"] for n in strobe])
    segs, seg_source = build_segments(sess, kk_all)
    k_lo, k_hi = int(kk_all.min()), int(kk_all.max())
    segs = [s for s in segs if k_lo <= s["a"] <= k_hi]
    log(f"开灯命令（分段）{len(segs)} 条，来自 {'events.jsonl 的 torch_cmd' if seg_source == 'events' else '每帧的 torch_cmd'}")
    if not segs:
        log("没有开灯命令：这次采集闪光灯一次都没有开（按位姿触发时说明手机没有到达还缺的格子并拿稳），无法检查")
        res["summary"] = {"verdict": "无法判断", "notes": ["没有开灯命令"]}
        (out / "torch_check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
        (out / "summary.txt").write_text(f"会话 {sess.dir.name}：没有开灯命令，无法检查\n")
        return 2
    w0, h0 = int(frames[0]["w"]), int(frames[0]["h"])
    scale = args.scale or min(1.0, 1920.0 / max(w0, h0))
    W, H = int(round(w0 * scale)), int(round(h0 * scale))
    log(f"原始 {w0}×{h0}，处理用 {W}×{H}（缩放 {scale:g}）")

    loc = (sess.coverage.get("location") or {}) if sess.coverage.get("located", True) else {}
    have_loc = bool(loc.get("centre_world_m"))
    board_info = sess.coverage.get("board") or {}
    # 板模式重新锚定（2026-10-04 起手机端写 board.anchor.history：ARKit 时刻与板相对参照的平移，米）：
    # location 是参照世界系里的桨，第 n 帧的桨 = location 平移到这一帧时刻的平移。没有这一项（旧会话）时一直用 location。
    hist = sorted((board_info.get("anchor") or {}).get("history") or [], key=lambda h: h[0])
    hist_t = np.array([h[0] for h in hist], float)

    def loc_for(f):
        if not have_loc or not hist:
            return loc
        i = int(np.searchsorted(hist_t, float(f.get("t", 0.0)), side="right")) - 1
        if i < 0:
            return loc
        sh = np.array(hist[i][1:4], float)
        return dict(loc, centre_world_m=(np.array(loc["centre_world_m"], float) + sh).tolist())
    plane_mm = args.plane_height_mm
    if plane_mm is None:
        plane_mm = 1000.0 * float(board_info.get("prop_above_board_m") or 0.0)
    log(f"桨位置：{'coverage.json' if have_loc else '没有（亮度区域用画面中央一半）'}"
        + (f"，按 board.anchor.history 的 {len(hist)} 次重新锚定逐帧平移" if hist else "") + f"；对齐平面在板面之上 {plane_mm:.1f} mm")

    def K_of(f, s):
        K = [float(x) for x in f["K"]]
        return [K[0] * s, K[1] * s, (K[2] + 0.5) * s - 0.5, (K[3] + 0.5) * s - 0.5]

    def prop_uv(f, s, grow=1.0):
        if not have_loc:
            return None
        Tcw = world_to_cam(f.get("pose"))
        if Tcw is None:
            return None
        return project(prop_box_world(loc_for(f), grow), Tcw, K_of(f, s))

    # ------------------------------------------------ 第一遍：逐帧区域亮度（1/8 缩放）
    s1 = scale / 4.0
    W1, H1 = int(round(w0 * s1)), int(round(h0 * s1))
    per = {}
    strobe_set = set(strobe)

    def region_stats(Y, m):
        """区域平均与上、中、下三段（按区域所在的行三等分）的平均。"""
        ys, xs = np.nonzero(m)
        y0, y1 = ys.min(), ys.max() + 1
        bands = []
        for b_ in range(3):
            a0 = y0 + (y1 - y0) * b_ // 3
            a1 = y0 + (y1 - y0) * (b_ + 1) // 3
            mb = m[a0:a1] > 0
            bands.append(float(Y[a0:a1][mb].mean()) if mb.any() else float("nan"))
        return float(Y[m > 0].mean()), bands

    def pass1(n, img):
        small = cv2.resize(img, (W1, H1), interpolation=cv2.INTER_AREA)
        f = frames[n]
        Y = lin_luma(small)
        sat = (small.max(axis=2) >= SAT_LEVEL)
        uv = prop_uv(f, s1)
        rec = {"sat_frame": float(sat.mean())}
        m1 = hull_mask(uv, (H1, W1), 1.0) if uv is not None else None
        if m1 is None or m1.sum() < 30:
            m = np.zeros((H1, W1), np.uint8)
            m[H1 // 4:3 * H1 // 4, W1 // 4:3 * W1 // 4] = 1
            rec["sat_region"] = float(sat[m > 0].mean())
            regions = {"centre": m}
        else:
            m2 = hull_mask(uv, (H1, W1), 1.6)
            rec["sat_region"] = float(sat[(m1 | m2) > 0].mean())
            regions = {"prop": m1, "surround": (m2 > 0) & ~(m1 > 0)}
        for name, m in regions.items():
            # 按位姿触发：过曝的像素也计入（开、关都是满值）。逐帧去掉过曝像素时，板面接近过曝，哪些像素算过曝逐帧在变，
            # 区域平均因此跳动（合成数据上一段里跳了 18%），开灯帧变亮的像素反而被去掉，比闪光灯的变化还大；每段只有十几帧，
            # 去不掉这种跳动。固定周期沿用 2026-09-28 验证过的做法：逐帧去掉过曝像素（两个周期的滑动平均能跟上这种跳动）。
            mm = m.astype(bool) if pose_mode else (m.astype(bool) & ~sat)
            if mm.sum() < 20:
                mm = m.astype(bool)
            if mm.sum() < 5:
                continue
            rec[name] = region_stats(Y, mm.astype(np.uint8))
        per[n] = rec

    log("第一遍：逐帧亮度")
    decode(sess, strobe_set, pass1, log)
    strobe = [n for n in strobe if n in per]
    nS = len(strobe)
    kk = np.array([frames[n]["torch_k"] for n in strobe])
    pos = {int(k): i for i, k in enumerate(kk)}
    cmd = np.array([bool(frames[n].get("torch_cmd")) for n in strobe])
    tgt = np.array([bool(frames[n].get("torch_target")) for n in strobe])
    tt = np.array([frames[n]["t"] for n in strobe])

    # ------------------------------------------------ 分段窗口
    # 每段的窗口：开灯命令前 2 帧到关灯命令后（最大延迟 + 1）帧；没有关灯命令（结束时还开着）的段到最后一帧
    lag_lo, lag_hi = min(LAG_RANGE), max(LAG_RANGE)
    for s in segs:
        b = s["b"] if s["b"] is not None else int(kk[-1])
        s["w0"], s["w1"] = s["a"] + 1 + lag_lo, b + lag_hi + 1
    in_window = np.zeros(nS, bool)
    for s in segs:
        in_window |= (kk >= s["w0"]) & (kk <= s["w1"])
    domain = in_window if pose_mode else np.ones(nS, bool)

    # ------------------------------------------------ 分类
    # 桨与周围两块区域各分一次类，取开、关分得更开的那一块。基线只用关灯帧（见文件头说明）。
    surely_off = np.zeros(nS, bool)
    for i, k in enumerate(kk):
        js = [pos.get(int(k) - L) for L in LAG_RANGE]
        surely_off[i] = all(j is not None and not cmd[j] for j in js)
    kk0 = kk
    regular = kk0 >= 2 * marker
    edge = np.zeros(nS, bool)
    if pose_mode:
        edge[:2] = True
        edge[-2:] = True
    else:
        ridx = np.nonzero(regular)[0]
        if len(ridx):
            edge[ridx[:2 * period]] = True
        edge[-2 * period:] = True

    def pooled_dp(z_, act_, mask):
        fin = np.isfinite(z_)
        on_, off_ = z_[act_ & mask & fin], z_[~act_ & mask & fin]
        return (float((on_.mean() - off_.mean()) / math.sqrt(0.5 * (on_.var() + off_.var()) + 1e-12))
                if len(on_) > 1 and len(off_) > 1 else None)

    if pose_mode:
        # 按位姿触发：每段单独处理。拟合范围 = 这一段的窗口加前后各 SEG_CONTEXT 帧（不含别的段的窗口）。
        # 对每个候选延迟 D：按“第 j 帧 = 第 j − D 帧的 torch_cmd”分出预计为开的帧，去掉预计的两张切换帧（第一张开、第一张关），
        # 在预计为关的帧上拟合一条直线作基线（去掉偏离 3 倍稳健标准差的点再拟合一次），算开灯帧比基线高出多少的 t 值；
        # 取 t 最大的 D。这样基线只用关灯帧，视角、曝光的慢变化在每段里各自去掉；闪光灯的强弱随视角变，每段的阈值也各自定。
        # t 不到 SEG_MIN_T 的段算“没有看到变亮”。整段的值换算成刻度：本段开、关平均的正中为 0，开为 +0.5，关为 −0.5。
        for s in segs:
            s["b_end"] = s["b"] if s["b"] is not None else int(kk[-1])
        others = [np.zeros(nS, bool) for _ in segs]
        wins = [(kk >= s["w0"]) & (kk <= s["w1"]) for s in segs]
        for si in range(len(segs)):
            for sj in range(len(segs)):
                if sj != si:
                    others[si] |= wins[sj]
        for si, s in enumerate(segs):
            fit = (kk >= s["w0"] - SEG_CONTEXT) & (kk <= s["w1"] + SEG_CONTEXT) & ~others[si]
            s["fit_idx"] = np.nonzero(fit)[0]

        def seg_fit(lb_, s, D):
            F = s["fit_idx"]
            if np.isnan(lb_[F]).any():
                return None          # 这一段的拟合范围里有帧没有这块区域（桨框出了画面）
            k_ = kk[F]
            pred = np.array([(pos.get(int(x) - D) is not None and bool(cmd[pos[int(x) - D]])) for x in k_])
            # 两张切换帧（第一张开、第一张关）也按预计的状态计入：它们可能半亮，但若把它们去掉，D 与 D − 1 就分不开
            # （两种假设下剩下的帧都一致）；计入后，错的 D 会把一张完整的关灯帧算进开、或一张完整的开灯帧算进关，t 值变小
            P, O = pred, ~pred
            if P.sum() < 1 or O.sum() < 6:
                return None
            x = k_[O].astype(float)
            xm = x.mean()
            A = np.vstack([x - xm, np.ones_like(x)]).T
            y = lb_[F][O]
            coef = np.linalg.lstsq(A, y, rcond=None)[0]
            res_ = y - A @ coef
            mad = 1.4826 * np.median(np.abs(res_ - np.median(res_))) + 1e-9
            keep = np.abs(res_) <= 3 * mad
            if keep.sum() >= 4:
                coef = np.linalg.lstsq(A[keep], y[keep], rcond=None)[0]
            rr = lb_[F] - (coef[0] * (k_ - xm) + coef[1])
            rO = rr[O]
            sO = 1.4826 * np.median(np.abs(rO - np.median(rO))) + 1e-6
            t_ = float((rr[P].mean() - rO.mean()) / (sO * math.sqrt(1 / P.sum() + 1 / O.sum())))
            # 换算刻度用中位数：开灯帧里可能有一张半亮帧
            return {"t": t_, "r": rr, "P": P, "O": O, "mu_on": float(np.median(rr[P])), "mu_off": float(np.median(rO))}

        def pose_scale(lb_, delays):
            """按各段的延迟换算成刻度（开 +0.5、关 −0.5）；窗口以外按关灯帧的稳健趋势与各段开、关差的中位数换算。"""
            z_ = np.full(nS, np.nan)
            deltas = []
            fits = []
            for s, D in zip(segs, delays):
                f_ = seg_fit(lb_, s, D) if D is not None else None
                fits.append(f_)
                if f_ is not None and f_["mu_on"] > f_["mu_off"]:
                    deltas.append(f_["mu_on"] - f_["mu_off"])
            dmed = float(np.median(deltas)) if deltas else 1.0
            for s, f_ in zip(segs, fits):
                if f_ is None:
                    continue
                dl = f_["mu_on"] - f_["mu_off"]
                if dl <= 0.25 * dmed:              # 没有变亮：按其他段的开、关差换算，这一段的帧会分成关
                    dl = dmed
                    mid = f_["mu_off"] + 0.5 * dl
                else:
                    mid = 0.5 * (f_["mu_on"] + f_["mu_off"])
                z_[s["fit_idx"]] = (f_["r"] - mid) / dl
            rest = np.isnan(z_)
            if rest.any():
                tr_ = robust_trend(lb_, surely_off)
                z_[rest] = (lb_[rest] - tr_[rest]) / dmed - 0.5
            return z_, fits

        cands, seg_choice = {}, {}
        # 2026-10-04：整段采集（6 分钟）里桨框常出画面，那些帧没有“桨”“周围”两块区域，原来要求每一帧都有，真机会话一块都用不了。
        # 按位姿触发只看各段的拟合范围：拟合范围里每帧都有这块区域的段才用它；范围以外缺的帧按最近的有值的帧填（只用于报告窗口外的帧）。
        need = np.zeros(nS, bool)
        for s in segs:
            need[s["fit_idx"]] = True
        for name in ("prop", "surround", "centre"):
            have = np.array([name in per[n] for n in strobe])
            if not have[need].any():
                continue
            lb_ = np.full(nS, np.nan)
            lb_[have] = np.log(np.maximum(np.array([per[n][name][0] for n in strobe if name in per[n]], float), 1e-6))
            fill = ~have & ~need
            if fill.any():
                hi_ = np.nonzero(have)[0]
                j_ = np.clip(np.searchsorted(hi_, np.nonzero(fill)[0]), 0, len(hi_) - 1)
                lb_[fill] = lb_[hi_[j_]]
            delays, tscores, second = [], [], []
            for s in segs:
                fs = [(D, seg_fit(lb_, s, D)) for D in LAG_RANGE]
                fs = [(D, f_["t"]) for D, f_ in fs if f_ is not None]
                if not fs:
                    delays.append(None); tscores.append(None); second.append(None)
                    continue
                fs.sort(key=lambda x: -x[1])
                delays.append(fs[0][0] if fs[0][1] >= SEG_MIN_T else None)
                tscores.append(fs[0][1])
                second.append(fs[1][1] if len(fs) > 1 else None)
            z_, _ = pose_scale(lb_, delays)
            act_ = z_ > 0
            cands[name] = (z_, 0.0, act_, pooled_dp(z_, act_, domain))
            seg_choice[name] = (delays, tscores, second)
        if not cands:
            log("没有能用来分类的区域")
            return 2
        # 取各段 t 值中位数大的区域
        region_name = max(cands, key=lambda k: float(np.median([t_ for t_ in seg_choice[k][1] if t_ is not None] or [0])))
        r, thr, actual, dprime = cands[region_name]
        mf_delays, mf_t, mf_t2 = seg_choice[region_name]
        for s, D, t_, t2 in zip(segs, mf_delays, mf_t, mf_t2):
            s["mf_delay"], s["t_score"], s["t_second"] = D, t_, t2
        delta = 1.0
        middling = np.abs(r) < 0.25
        sure = ~middling
        best_split, band_dp, band_region = None, [], None
        for name in cands:
            dl_, _, _ = seg_choice[name]
            zs, dps_ = [], []
            for j in range(3):
                lbj = np.array([math.log(max(per[n][name][1][j], 1e-6)) if name in per[n] and np.isfinite(per[n][name][1][j])
                                else np.nan for n in strobe], float)
                zj, _ = pose_scale(lbj, mf_delays)
                zs.append(zj)
                dps_.append(pooled_dp(zj, actual, sure & domain))
            score = min(dps_[0] or 0, dps_[2] or 0)
            if score < 3:
                continue
            # 每段里上、下两段之差的噪声按这一段预计为关的帧估（稳健标准差）；差超过 0.75 且超过 4 倍噪声才算上下不一致。
            # 只用 0.75 一条时，闪光灯弱的段里噪声就能超过它（合成数据上 15 帧误判，真有的 6 帧）
            dz = zs[0] - zs[2]
            flag = np.zeros(nS, bool)
            for s, D in zip(segs, mf_delays):
                F = s["fit_idx"]
                if D is None or len(F) == 0:
                    continue
                pred = np.array([(pos.get(int(x) - D) is not None and bool(cmd[pos[int(x) - D]])) for x in kk[F]])
                d_off = dz[F][~pred]
                d_off = d_off[np.isfinite(d_off)]
                if len(d_off) < 6:
                    continue
                noise = 1.4826 * float(np.median(np.abs(d_off - np.median(d_off))))
                flag[F] = np.abs(dz[F] - np.median(d_off)) > max(0.75, 4 * noise)
            if best_split is None or score > best_split[0]:
                best_split = (score, flag & domain)
                band_dp, band_region = dps_, name
    else:
        def first_round(lb_):
            trend = np.empty_like(lb_)
            if regular.sum() > 4 * period:
                trend[regular] = cycle_trend(lb_[regular], period)
                first = int(np.argmax(regular))
                trend[~regular] = trend[first]
            else:
                trend = cycle_trend(lb_, max(period, marker))
            return lb_ - trend

        def classify(vals):
            """固定周期（诊断）：沿用 2026-09-28 的做法。返回（去掉慢变化后的对数亮度，阈值，是否为开，分离度 d'）。
            慢变化用两个周期的滑动平均（标记段取规则段第一帧的值），大津阈值分开、关。
            2026-10-03 试过改成只用关灯帧的稳健趋势：在重新生成的 A 组合成数据上，上、下两段的分离度降到 3 以下，
            查不了上下不一致的帧，半亮帧只找出 30/35，分类错 2 帧，所以固定周期不改；只用关灯帧的基线用在按位姿触发上。"""
            lb_ = np.log(np.maximum(np.asarray(vals, float), 1e-6))
            r_ = first_round(lb_)
            thr_ = otsu_1d(r_)
            act_ = r_ > thr_
            return r_, thr_, act_, pooled_dp(r_, act_, domain)

        cands = {}
        for name in ("prop", "surround", "centre"):
            if all(name in per[n] for n in strobe):
                cands[name] = classify([per[n][name][0] for n in strobe])
        if not cands:
            log("没有能用来分类的区域")
            return 2
        region_name = max(cands, key=lambda k: cands[k][3] or 0)
        r, thr, actual, dprime = cands[region_name]
        on_, off_ = r[actual], r[~actual]
        delta = abs(on_.mean() - off_.mean()) if len(on_) and len(off_) else 0.0
        middling = np.abs(r - thr) < 0.25 * delta
        sure = ~middling
        best_split, band_dp, band_region = None, [], None
        a_on, a_off = actual & sure, ~actual & sure
        for name in cands:
            zs, dps_ = [], []
            for j in range(3):
                if a_on.sum() < 3 or a_off.sum() < 3:
                    zs.append(None)
                    dps_.append(None)
                    continue
                rb, _, _, _ = classify([per[n][name][1][j] for n in strobe])
                mu_on, mu_off = rb[a_on].mean(), rb[a_off].mean()
                dps_.append(float((mu_on - mu_off) / math.sqrt(0.5 * (rb[a_on].var() + rb[a_off].var()) + 1e-12)))
                zs.append((rb - 0.5 * (mu_on + mu_off)) / max(abs(mu_on - mu_off), 1e-9))
            # 上、下两段决定能不能查（切换落在中间时，中段本来就是混的）
            score = min(dps_[0] or 0, dps_[2] or 0)
            if zs[0] is None or zs[2] is None or score < 3:
                continue
            if best_split is None or score > best_split[0]:
                # 每段换算成“0 = 开、关正中，+0.5 = 开，−0.5 = 关”；上、下两段差超过 0.75（开、关之差的 3/4）算上下不一致
                best_split = (score, np.abs(zs[0] - zs[2]) > 0.75)
                band_dp, band_region = dps_, name
    b = np.array([per[n][region_name][0] if region_name in per[n] else np.nan for n in strobe])
    on, off = r[actual & domain], r[~actual & domain]
    # 不能当作完整开或完整关的帧（不参加延迟比对和相减），三种：
    #   两端：固定周期时规则段开头、整段结尾不到两个周期（第一轮的滑动平均估不准）；按位姿触发时首尾各 2 帧；
    #   中间亮度：离开、关正中不到开、关差的 1/4（闪光灯正在变亮变暗，或切换落在这一帧中间）；
    #   上下不一致：卷帘快门逐行曝光，切换落在一帧中间时上面的行已变、下面的还没变。每块区域按行三等分，上、下两段各自
    #     换算成开关刻度（本段开、关平均的正中为 0，开为 +0.5，关为 −0.5），两段相差超过 0.75 算上下不一致。
    #     用上、下两段分离度（d'）都不低于 3 的区域，两块区域都行时取较小的那段 d' 更高的一块。
    split = best_split[1] if best_split is not None else np.zeros(nS, bool)
    if best_split is None:
        log("没有上、下两段分离度都不低于 3 的区域，查不了上下不一致的帧")
    partial = edge | middling | split
    dps = {k: (None if v[3] is None else round(v[3], 2)) for k, v in cands.items()}
    log(f"分类用 {region_name} 区域（各区域分离度 {dps}）：开 {int(actual.sum())} 帧、关 {int((~actual).sum())} 帧"
        + (f"（段窗口里 {int(domain.sum())} 帧，其中开 {int((actual & domain).sum())}）" if pose_mode else "")
        + f"；分离度 d' = {dprime if dprime is None else round(dprime, 2)}；不能用的帧 {int(partial.sum())}（两端 {int(edge.sum())}、"
        f"中间亮度 {int(middling.sum())}、上下不一致 {int(split.sum())}，按 {band_region} 区域三段，分离度 "
        f"{[None if x is None else round(x, 1) for x in band_dp]}）")
    outside_on = int((actual & ~domain).sum())
    if pose_mode and outside_on:
        log(f"注意：段窗口以外有 {outside_on} 帧分成了开（命令为关时画面变亮：可能是环境光变化、反光，或闪光灯没有按命令关）")
    res["classification"] = {"frames": nS, "region": region_name, "dprime_by_region": dps, "band_dprime": band_dp,
                             "domain_frames": int(domain.sum()), "on": int(actual.sum()), "off": int((~actual).sum()),
                             "on_outside_windows": outside_on, "baseline": "per_segment_line_on_off_frames" if pose_mode else "off_frames_robust_median",
                             "threshold_log": float(thr), "dprime": dprime, "partial_frames": int(partial.sum()),
                             "excluded": {"edge": int(edge.sum()), "middling": int(middling.sum()), "split_rows": int(split.sum()),
                                          "split_region": band_region},
                             "on_minus_off_log_mean": float(on.mean() - off.mean()) if len(on) and len(off) else None,
                             "flash_to_ambient_region": float(math.exp(on.mean() - off.mean()) - 1) if len(on) and len(off) else None}

    # ------------------------------------------------ 与命令比对：整体
    def agreement(seq, L, mask):
        hit = tot = 0
        for i, k in enumerate(kk):
            if not mask[i] or partial[i]:
                continue
            j = pos.get(int(k) - L)
            if j is None:
                continue
            tot += 1
            hit += int(actual[i] == seq[j])
        return hit, tot

    lag = {}
    for name, seq in (("torch_cmd", cmd), ("torch_target", tgt)):
        rows = []
        for L in LAG_RANGE:
            h_, t_ = agreement(seq, L, domain)
            rows.append({"lag_frames": L, "agree": h_, "compared": t_, "frac": h_ / t_ if t_ else None})
        top = max((x["frac"] or 0) for x in rows)
        # 固定周期的方波延迟只能定到 2×周期以内：一样好（差不到 0.5%）时取不小于 0 的最小延迟
        ties = [x for x in rows if (x["frac"] or 0) >= top - 0.005]
        causal = [x for x in ties if x["lag_frames"] >= 0]
        best = min(causal or ties, key=lambda x: abs(x["lag_frames"]))
        lag[name] = {"best_lag_frames": best["lag_frames"], "agree_frac": best["frac"],
                     "mismatch_frames": best["compared"] - best["agree"], "compared": best["compared"], "all": rows}
    global_lag = lag["torch_cmd"]["best_lag_frames"]

    # ------------------------------------------------ 与命令比对：逐段
    seg_rows = []
    for si, s in enumerate(segs):
        win = np.nonzero((kk >= s["w0"]) & (kk <= s["w1"]))[0]
        s["idx"] = win
        scores = []
        for L in LAG_RANGE:
            hit = tot = 0
            for i in win:
                if partial[i]:
                    continue
                j = pos.get(int(kk[i]) - L)
                if j is None:
                    continue
                tot += 1
                hit += int(actual[i] == cmd[j])
            scores.append((L, hit, tot))
        best_hit = max(h_ for _, h_, _ in scores)
        tied = [L for L, h_, t_ in scores if h_ == best_hit and t_ > 0]
        seen_on = bool((actual[win] & ~partial[win]).any())
        if pose_mode:
            # 按位姿触发：延迟取分类时逐段拟合的结果（t 值最大的 D）；“唯一”指按帧比较时只有这一个 D 最一致
            D = s.get("mf_delay")
            unique = D is not None and tied == [D]
        elif not seen_on or not tied:
            D, unique = None, False
        else:
            D = min(tied, key=lambda L: abs(L - global_lag))
            unique = len(tied) == 1
        hit_D = next((h_ for L, h_, t_ in scores if L == D), 0) if D is not None else 0
        tot_best = next((t_ for L, h_, t_ in scores if L == D), 0) if D is not None else 0
        s.update({"delay": D, "unique": unique, "agree": hit_D, "compared": tot_best, "seen_on": seen_on})
        # 下达到画面变化的毫秒数：第一张开灯帧（第 a+1+D 帧）的时间减 t_request
        if D is not None and s.get("t_request") is not None and pos.get(s["a"] + 1 + D) is not None:
            s["latency_ms"] = 1000.0 * (tt[pos[s["a"] + 1 + D]] - float(s["t_request"]))
    seg_delays = [s["delay"] for s in segs if s["delay"] is not None]
    unique_n = sum(1 for s in segs if s["delay"] is not None and s["unique"])
    overall_lag = int(np.median(seg_delays)) if (pose_mode and seg_delays) else global_lag
    lag["torch_cmd"]["global_best_lag_frames"] = global_lag
    lag["torch_cmd"]["best_lag_frames"] = overall_lag
    lag["per_segment"] = {"segments": len(segs), "with_delay": len(seg_delays), "unique": unique_n,
                          "median": float(np.median(seg_delays)) if seg_delays else None,
                          "min": int(min(seg_delays)) if seg_delays else None, "max": int(max(seg_delays)) if seg_delays else None,
                          "histogram": {str(d): seg_delays.count(d) for d in sorted(set(seg_delays))}}
    # 不一致的帧：按位姿触发时在各段窗口里按各段自己的延迟数；固定周期按整体延迟
    if pose_mode:
        hit = tot = 0
        for s in segs:
            if s["delay"] is None:
                continue
            for i in s["idx"]:
                j = pos.get(int(kk[i]) - s["delay"])
                if partial[i] or j is None:
                    continue
                tot += 1
                hit += int(actual[i] == cmd[j])
        no_resp = sum(1 for s in segs if s["delay"] is None)
        mismatch_frac = (1 - hit / tot) if tot else None
        lag["torch_cmd"]["mismatch_frames"] = tot - hit
        lag["torch_cmd"]["compared"] = tot
        lag["torch_cmd"]["agree_frac"] = hit / tot if tot else None
        lag["per_segment"]["no_response"] = no_resp
    else:
        mismatch_frac = 1 - (lag["torch_cmd"]["agree_frac"] or 0)
    for name in ("torch_cmd", "torch_target"):
        x = lag[name]
        log(f"与 {name} 比：最一致的延迟 {x['best_lag_frames']} 帧，{x['compared'] - x['mismatch_frames']}/{x['compared']} 帧一致，"
            f"不一致 {x['mismatch_frames']} 帧" + ("（按位姿触发：按各段自己的延迟）" if name == "torch_cmd" and pose_mode else ""))
    ps_ = lag["per_segment"]
    log(f"逐段延迟：{ps_['with_delay']}/{ps_['segments']} 段定出，其中唯一的 {ps_['unique']} 段；分布 {ps_['histogram']}"
        + (f"；整体比较给出 {global_lag} 帧" if pose_mode else ""))
    res["lag"] = lag

    cmds = [e for e in sess.events if e.get("event") == "torch_cmd"]
    cmd_stats = {"commands": len(cmds), "ok": sum(1 for e in cmds if e.get("ok")), "segments": len(segs),
                 "segment_source": seg_source, "marker_frames": marker}
    if cmds:
        dur = [1000 * (e["t_done"] - e["t_start"]) for e in cmds if e.get("t_done") is not None and e.get("t_start") is not None]
        wait = [1000 * (e["t_start"] - e["t_request"]) for e in cmds if e.get("t_start") is not None and e.get("t_request") is not None]
        if dur:
            cmd_stats["call_ms_median"] = float(np.median(dur))
            cmd_stats["call_ms_max"] = float(np.max(dur))
        if wait:
            cmd_stats["queue_wait_ms_median"] = float(np.median(wait))
            cmd_stats["queue_wait_ms_max"] = float(np.max(wait))
    lat_f = [s["delay"] + 1 for s in segs if s["delay"] is not None]
    lat_ms = [s["latency_ms"] for s in segs if s.get("latency_ms") is not None]
    if lat_f:
        # 从下达（处理第 a 帧时）到第一张开灯帧（第 a+1+D 帧）隔几帧
        cmd_stats["latency_frames_median"] = float(np.median(lat_f))
        cmd_stats["latency_frames_minmax"] = [int(min(lat_f)), int(max(lat_f))]
    if lat_ms:
        cmd_stats["latency_ms_median"] = float(np.median(lat_ms))
        cmd_stats["latency_ms_minmax"] = [float(min(lat_ms)), float(max(lat_ms))]
        log(f"从下达开灯命令到第一张开灯帧：中位 {np.median(lat_f):.0f} 帧、{np.median(lat_ms):.0f} ms（{min(lat_ms):.0f} 到 {max(lat_ms):.0f} ms）")
    res["commands"] = cmd_stats

    # ------------------------------------------------ 选帧对：每段的开灯帧与前后最近的完整关灯帧
    # 切换后的第一帧不用（按这一段的延迟推）：卷帘快门下切换多半落在这一帧的读出过程中，上下不一致的检查漏掉的也在这里。
    # 固定周期每 1 帧切换时每一帧都是切换后的第一帧，只能不排除（所以不建议每 1 帧切换）。
    first_after = np.zeros(nS, bool)
    if pose_mode or period > 1:
        for s in segs:
            D = s["delay"] if s["delay"] is not None else overall_lag
            for k_ in (s["a"] + 1 + D, (s["b"] + 1 + D) if s["b"] is not None else None):
                if k_ is not None and pos.get(k_) is not None:
                    first_after[pos[k_]] = True
    clean = ~partial & ~first_after
    sig_all = []
    for si, s in enumerate(segs):
        s["pairs"] = 0
        if s["delay"] is None:
            continue
        D = s["delay"]
        b_end = s["b"] if s["b"] is not None else int(kk[-1])
        ons = [pos[k_] for k_ in range(s["a"] + 1 + D, b_end + D + 1) if pos.get(k_) is not None and clean[pos[k_]] and actual[pos[k_]]]
        offs_before = [pos[k_] for k_ in range(s["a"] + D, s["a"] + D - args.max_pair_gap - 1, -1)
                       if pos.get(k_) is not None and clean[pos[k_]] and not actual[pos[k_]]]
        offs_after = [pos[k_] for k_ in range(b_end + 1 + D, b_end + D + args.max_pair_gap + 2)
                      if pos.get(k_) is not None and clean[pos[k_]] and not actual[pos[k_]]]
        s["on_frames"] = len(ons)
        for i_on in ons:
            cand = [(abs(int(kk[j]) - int(kk[i_on])), 0 if j < i_on else 1, j) for j in offs_before[:1] + offs_after[:1]]
            cand = [c for c in cand if c[0] <= args.max_pair_gap]
            if not cand:
                continue
            gap_, _, j = min(cand)
            sig_all.append((strobe[i_on], strobe[j], si, gap_))
            s["pairs"] += 1
    sig_gaps = [p[3] for p in sig_all]
    g0 = int(round(float(np.median(sig_gaps)))) if sig_gaps else 2
    # 噪声：同一状态、都可用、间隔为 g0 的两帧（按位姿触发时只取各段窗口里与附近的帧）；不到 5 对时退回间隔最短的同状态帧
    near = np.zeros(nS, bool)
    for s in segs:
        near |= (kk >= s["w0"] - 10) & (kk <= s["w1"] + 10)
    noise_pairs, ngap = [], None

    def same_state(g, restrict):
        return [(strobe[i], strobe[i + g], bool(actual[i])) for i in range(nS - g)
                if clean[i] and clean[i + g] and actual[i] == actual[i + g] and kk[i + g] == kk[i] + g
                and (not restrict or (near[i] and near[i + g]))]
    cand = same_state(g0, pose_mode)
    if len(cand) >= 5:
        noise_pairs, ngap = cand, g0
    else:
        for g in range(1, 2 * period + 1 if not pose_mode else 9):
            cand = same_state(g, False)
            if len(cand) >= 5:
                noise_pairs, ngap = cand, g
                break
    res["pairs_selection"] = {"first_after_switch_excluded": int(first_after.sum()), "signal_pairs_found": len(sig_all),
                              "signal_pair_gap_median": g0, "segments_with_pair": sum(1 for s in segs if s["pairs"] > 0),
                              "noise_pairs_found": len(noise_pairs), "noise_gap_frames": ngap, "max_pair_gap": args.max_pair_gap}

    def spread(lst, m):
        if m is None or len(lst) <= m:
            return lst
        idx = np.linspace(0, len(lst) - 1, m).round().astype(int)
        return [lst[j] for j in idx]
    sig_pairs = spread(sig_all, max_pairs)
    noise_pairs = spread(noise_pairs, max_pairs if max_pairs is not None else 80)
    on_frames = [strobe[i] for i in range(nS) if clean[i] and actual[i] and domain[i]]
    off_frames = [strobe[i] for i in range(nS) if clean[i] and not actual[i] and (near[i] if pose_mode else True)]
    det_on = spread(on_frames, args.max_det_frames)
    det_off = spread(off_frames, args.max_det_frames)
    need = set(det_on) | set(det_off)
    for p in sig_pairs:
        need |= {p[0], p[1]}
    for p in noise_pairs:
        need |= {p[0], p[1]}
    log(f"开、关帧对 {len(sig_all)} 对（{res['pairs_selection']['segments_with_pair']}/{len(segs)} 段有），算其中 {len(sig_pairs)} 对；"
        f"同状态帧对 {len(noise_pairs)} 对（噪声用，隔 {ngap} 帧）；识别率统计 开 {len(det_on)} 帧、关 {len(det_off)} 帧")

    # 逐帧表与逐段表
    seg_of = np.full(nS, -1)
    for si, s in enumerate(segs):
        for i in s["idx"]:
            if seg_of[i] < 0:
                seg_of[i] = si
    with open(out / "frames.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["video_i", "torch_k", "t_rel_s", "torch_target", "torch_cmd", "region_lin", "detrended_log",
                     "actual_on", "partial", "first_after", "segment", "burst_id", "cell_id", "sat_region", "region_source"])
        for i, n in enumerate(strobe):
            f = frames[n]
            wr.writerow([f["i"], f["torch_k"], round(f["t"] - t0, 4), int(tgt[i]), int(cmd[i]), round(float(b[i]), 6),
                         round(float(r[i]), 5), int(actual[i]), int(partial[i]), int(first_after[i]), int(seg_of[i]),
                         "" if f.get("torch_burst_id") is None else f["torch_burst_id"],
                         "" if f.get("torch_cell_id") is None else f["torch_cell_id"],
                         round(per[n]["sat_region"], 5), region_name])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        sl = slice(0, nS) if pose_mode else slice(0, min(nS, 240))
        fig, ax = plt.subplots(2, 1, figsize=(14 if pose_mode else 12, 6), sharex=True)
        ax[0].plot(kk[sl], b[sl], ".-", lw=0.4, ms=1.5 if pose_mode else 3)
        ax[0].set_ylabel("region linear luma")
        ax[1].plot(kk[sl], r[sl], ".-", lw=0.4, ms=1.5 if pose_mode else 3, label="detrended log (off-frame baseline)")
        ax[1].step(kk[sl], np.where(cmd[sl], r.max(), r.min()), where="post", lw=0.8, alpha=0.6, label="torch_cmd")
        ax[1].axhline(thr, color="k", lw=0.5)
        pk = partial[sl]
        ax[1].plot(kk[sl][pk], r[sl][pk], "rx", ms=3, label="partial")
        ax[1].legend(loc="upper right", fontsize=8)
        ax[1].set_xlabel("torch_k")
        fig.tight_layout()
        fig.savefig(out / "brightness.png", dpi=110)
        plt.close(fig)
    except Exception as e:  # noqa: BLE001
        log(f"画亮度图失败：{e}")

    # ------------------------------------------------ 第二遍：板位姿、掩码、相减
    board = dict(sess.meta.get("board") or {})
    est = BoardPoseEstimator(board, min_markers=4)
    scene = None
    if not args.no_board_mask and have_loc:
        try:
            from propscan import board_mask as BM
            scene = BM.BoardScene(board, background_gray=args.board_background_gray)
        except Exception as e:  # noqa: BLE001
            log(f"板判据建不起来，只用粗范围：{e}")
    imgs = {}
    det = {}
    keep_set = {p[0] for p in sig_pairs} | {p[1] for p in sig_pairs} | {p[0] for p in noise_pairs} | {p[1] for p in noise_pairs}

    def pass2(n, img):
        small = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA) if scale != 1.0 else img
        f = frames[n]
        K = K_of(f, scale)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        T, nm, rms = est.estimate(gray, *K)
        corners = est.last_detail.get("corners", [])
        ids = est.last_detail.get("ids", [])
        det[n] = {"T": T, "n": nm, "rms": rms, "corners": corners, "ids": ids}
        if n in keep_set:
            imgs[n] = small

    log("第二遍：板位姿与相减")
    decode(sess, need, pass2, log)

    # 识别率与板面过曝
    def det_stats(lst):
        ok = [n for n in lst if n in det and det[n]["T"] is not None]
        nm = [det[n]["n"] for n in lst if n in det]
        return {"frames": len(lst), "board_pose_ok": len(ok), "rate": len(ok) / len(lst) if lst else None,
                "markers_median": float(np.median(nm)) if nm else None,
                "rms_px_median": float(np.median([det[n]["rms"] for n in ok])) if ok else None,
                "sat_region_median": float(np.median([per[n]["sat_region"] for n in lst])) if lst else None,
                "sat_frame_median": float(np.median([per[n]["sat_frame"] for n in lst])) if lst else None}
    res["board_detection"] = {"on": det_stats(det_on), "off": det_stats(det_off)}
    for k_, v in res["board_detection"].items():
        log(f"标记板（{'开灯' if k_ == 'on' else '关灯'}帧）：解出位姿 {v['board_pose_ok']}/{v['frames']}，标记数中位 {v['markers_median']}，"
            f"区域过曝比例中位 {v['sat_region_median']}")

    def board_sat(n, img):
        """板面（含白边）里过曝的比例。需要板位姿。"""
        d_ = det.get(n)
        if d_ is None or d_["T"] is None:
            return None
        cols, rows = int(board["cols"]), int(board["rows"])
        mm, gap = float(board["marker_mm"]), float(board["gap_mm"])
        mg = float(board.get("margin_mm") or 6.0)
        hw = (cols * mm + (cols - 1) * gap) / 2 + mg
        hh = (rows * mm + (rows - 1) * gap) / 2 + mg
        P = np.array([[-hw, -hh, 0], [hw, -hh, 0], [hw, hh, 0], [-hw, hh, 0]], float)
        uv = project(P, d_["T"], K_of(frames[n], scale))
        if uv is None:
            return None
        m = hull_mask(uv, img.shape[:2])
        if m.sum() < 100:
            return None
        return float((img.max(axis=2)[m > 0] >= SAT_LEVEL).mean())

    board_up = np.array([0.0, 0.0, 1.0])
    p_board = np.array([0.0, 0.0, plane_mm])

    def align(nA, nB):
        """把 nB 对齐到 nA。返回 (H, 方法)。"""
        dA, dB = det.get(nA), det.get(nB)
        KA, KB = K_of(frames[nA], scale), K_of(frames[nB], scale)
        if dA and dB and dA["T"] is not None and dB["T"] is not None:
            Hm = plane_homography(dB["T"], dA["T"], KB, KA, board_up, p_board)
            if Hm is not None:
                return Hm, "board"
        TA, TB = world_to_cam(frames[nA].get("pose")), world_to_cam(frames[nB].get("pose"))
        if TA is not None and TB is not None:
            c = np.array(loc_for(frames[nA])["centre_world_m"]) if have_loc else np.zeros(3)
            Hm = plane_homography(TB, TA, KB, KA, np.array([0.0, 1.0, 0.0]), c)
            if Hm is not None:
                return Hm, "arkit"
        return np.eye(3), "none"

    sup_w = None if args.no_support_exclusion or not have_loc else support_world(loc, plane_mm, args.support_radius_mm)
    log("相减时去掉的支撑物区域：" + ("不去掉（--no-support-exclusion）" if args.no_support_exclusion else
                                     ("没有（桨贴着板面或没有桨的位置）" if sup_w is None else
                                      f"竖直圆柱，半径 {args.support_radius_mm:g} mm，从板面到桨心以下 {SUPPORT_TOP_BELOW_MM:g} mm"))
        + ("" if args.no_support_exclusion else f"；过曝像素向外放大 {SAT_DILATE_PX} 像素"))
    res["support_exclusion"] = {"enabled": not args.no_support_exclusion, "radius_mm": args.support_radius_mm,
                                "top_below_centre_mm": SUPPORT_TOP_BELOW_MM, "sat_dilate_px": SAT_DILATE_PX,
                                "cylinder": sup_w is not None}

    def support_mask(n):
        """支撑物圆柱在第 n 帧（处理用的分辨率）里占的区域，向外放大约 2 mm；没有时为 None。"""
        if sup_w is None:
            return None
        f = frames[n]
        Tcw = world_to_cam(f.get("pose"))
        if Tcw is None:
            return None
        lf = loc_for(f)
        uv = project(support_world(lf, plane_mm, args.support_radius_mm), Tcw, K_of(f, scale))
        if uv is None:
            return None
        sm = hull_mask(uv, (H, W))
        dist = float(np.linalg.norm(Tcw[:3, :3] @ np.array(lf["centre_world_m"], float) + Tcw[:3, 3]))
        k_ = int(np.clip(round(0.002 * K_of(f, scale)[0] / max(dist, 0.05)), 1, 15))
        return cv2.dilate(sm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k_ + 1, 2 * k_ + 1))) > 0

    def prop_mask(n, img):
        """桨的掩码：桨框粗范围 + 板判据；返回 (掩码, 方法)。"""
        uv = prop_uv(frames[n], scale)
        roi = hull_mask(uv, img.shape[:2]) if uv is not None else None
        if roi is None or roi.sum() < 100:
            m = np.zeros(img.shape[:2], np.uint8)
            m[H // 3:2 * H // 3, W // 3:2 * W // 3] = 1
            return m, "centre_box"
        d_ = det.get(n)
        if scene is not None and d_ is not None and d_["T"] is not None:
            ys, xs = np.nonzero(roi)
            x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            try:
                from propscan import board_mask as BM
                detect = (d_["corners"], d_["ids"]) if len(d_["ids"]) else None
                m, unk, info = BM.occlusion_mask(img, scene, d_["T"], K_of(frames[n], scale), scale=1.0, detect=detect,
                                                 roi=roi[y0:y1, x0:x1], rect=(x0, y0, x1, y1), pattern="gate")
                full = np.zeros(img.shape[:2], np.uint8)
                full[y0:y1, x0:x1] = m
                if full.sum() > 0.03 * roi.sum():
                    # 只要与框内最大的连通块（桨与支撑物）
                    nlab, lab, st, _ = cv2.connectedComponentsWithStats(full)
                    if nlab > 1:
                        big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
                        full = (lab == big).astype(np.uint8)
                    return full, "board_occlusion"
            except Exception as e:  # noqa: BLE001
                log(f"  帧 {frames[n]['i']} 板判据失败：{e}")
        er = cv2.erode(roi, np.ones((5, 5), np.uint8))
        return er, "prop_box"

    def diff_stats(nA, nB, want_images=False):
        A, B = imgs[nA], imgs[nB]
        Hm, how = align(nA, nB)
        Bw = cv2.warpPerspective(B, Hm, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        valid = cv2.warpPerspective(np.ones((B.shape[0], B.shape[1]), np.uint8), Hm, (W, H), flags=cv2.INTER_NEAREST) > 0
        valid = cv2.erode(valid.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        YA, YB = lin_luma(A), lin_luma(Bw)
        D = YA - YB
        m, mhow = prop_mask(nA, A)
        sat = (A.max(axis=2) >= SAT_LEVEL) | (Bw.max(axis=2) >= SAT_LEVEL)
        # 掩码向内缩 3 像素：边上的像素混着背景，对齐差一点就有很大的差值
        m = cv2.erode(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        # 2026-10-03：过曝像素向外放大 SAT_DILATE_PX；支撑物区域（镀铬笔帽的镜面高光）不算
        excl = sat
        sup_px = 0
        sm = support_mask(nA)
        if not args.no_support_exclusion:
            k_ = 2 * SAT_DILATE_PX + 1
            excl = cv2.dilate(sat.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_, k_))) > 0
            if sm is not None:
                sup_px = int(((m > 0) & valid & sm).sum())
                excl = excl | sm
        M = (m > 0) & valid & ~excl
        out_ = {"a": int(frames[nA]["i"]), "b": int(frames[nB]["i"]), "align": how, "mask": mhow,
                "mask_px": int(M.sum()), "sat_in_mask": float(sat[(m > 0) & valid].mean()) if ((m > 0) & valid).any() else None,
                "support_px_excluded": sup_px}
        if M.sum() < 50:
            out_["skipped"] = "mask_too_small"
            return out_, None
        d = D[M]
        med = float(np.median(d))
        # 5×5 邻域平均后的差值（只在掩码里平均）
        Mf = M.astype(np.float32)
        num = cv2.boxFilter(np.where(M, D, 0).astype(np.float32), -1, (5, 5), normalize=False)
        den = cv2.boxFilter(Mf, -1, (5, 5), normalize=False)
        M5 = M & (den >= 20)
        d5 = (num[M5] / den[M5]) if M5.any() else d
        out_.update({"diff_mean": float(d.mean()), "diff_std": float(d.std()), "diff_median": med,
                     "diff_robust_std": float(1.4826 * np.median(np.abs(d - med))),
                     "diff5_robust_std": float(1.4826 * np.median(np.abs(d5 - np.median(d5)))),
                     "ambient_mean": float(YB[M].mean()), "on_mean": float(YA[M].mean())})
        out_["ratio"] = out_["diff_mean"] / max(out_["ambient_mean"], 1e-6)
        # 两帧的曝光参数：锁定后应相同；exposure_offset（ARKit 给的曝光补偿）变了，说明相机自己的亮度处理变了，与闪光灯分不开
        for key in ("exposure_s", "iso", "exposure_offset"):
            va, vb = frames[nA].get(key), frames[nB].get(key)
            if va is not None and vb is not None:
                out_["d_" + key] = float(va) - float(vb)
        # 桨以外（框的外面、有效区域里）的差值：闪光灯照到的板面、桌面，给参考
        uvb = prop_uv(frames[nA], scale, grow=1.6)
        if uvb is not None:
            ring = (hull_mask(uvb, (H, W)) > 0) & ~(m > 0) & valid & ~excl
            if ring.sum() > 50:
                out_["surround_diff_mean"] = float(D[ring].mean())
        # 镜面高光在哪里（2026-10-04 加）：桨框放大 1.6 倍以内，开灯帧过曝而关灯帧没有、或线性亮度差超过 0.3 的像素算高光；
        # 报告它们落在支撑物圆柱（向外放大约 2 mm）以内的比例，和落在桨的掩码里（支撑物以外）的个数
        if uvb is not None:
            roi = (hull_mask(uvb, (H, W)) > 0) & valid
            hl = roi & (((A.max(axis=2) >= SAT_LEVEL) & ~(Bw.max(axis=2) >= SAT_LEVEL)) | (D > 0.3))
            out_["highlight_px"] = int(hl.sum())
            if hl.any():
                out_["highlight_in_support_frac"] = float((hl & sm).sum() / hl.sum()) if sm is not None else None
                out_["highlight_in_prop_mask_px"] = int((hl & (m > 0) & ~(sm if sm is not None else False)).sum())
        imgs_out = (A, Bw, D, M) if want_images else None
        return out_, imgs_out

    # 明暗格：开灯帧的 torch_cell_id；没有时按位姿算
    def frame_cell(n):
        f = frames[n]
        if f.get("torch_cell_id") is not None and not regrid:
            return int(f["torch_cell_id"]), "phone"
        if not have_loc:
            return None, "none"
        Twc = arkit_pose_to_cv(f.get("pose"))
        if Twc is None:
            return None, "none"
        az, el, _ = view_angles(Twc[:3, 3], loc_for(f))
        return cell_of(az, el, cells_def), "pose"

    # 段的格子：按位姿触发取 torch_burst 事件的 cell_id（手机按触发那一帧定的格）；否则取这一段第一张完整开灯帧的格子。
    # 帧对按所在的段计入格子；开灯帧自己所在的格另记为 cell_on_frame（手机在开灯中移动时两者可能不同）。
    burst_ev = {e.get("burst_id"): e for e in sess.events if e.get("event") == "torch_burst"}
    end_ev = {e.get("burst_id"): e for e in sess.events if e.get("event") == "torch_burst_end"}
    for si, s in enumerate(segs):
        ev = burst_ev.get(s.get("burst_id")) if s.get("burst_id") is not None else None
        if ev is not None and ev.get("cell_id") is not None and not regrid:
            s["cell"], s["cell_source"] = int(ev["cell_id"]), "torch_burst"
        else:
            k_ = s["a"] + 1 + (s["delay"] if s["delay"] is not None else overall_lag)
            j = pos.get(k_ + 1) or pos.get(k_)
            s["cell"], s["cell_source"] = frame_cell(strobe[j]) if j is not None else (None, "none")

    sig_rows, noise_rows = [], []
    shown = 0
    for (nA, nB, si, gap_) in sig_pairs:
        if nA not in imgs or nB not in imgs:
            continue
        row, pics = diff_stats(nA, nB, want_images=shown < 4)
        row["board_sat_on"] = board_sat(nA, imgs[nA])
        row["board_sat_off"] = board_sat(nB, imgs[nB])
        row["segment"] = si
        row["gap_frames"] = gap_
        row["burst_id"] = segs[si].get("burst_id")
        row["cell"] = segs[si].get("cell")
        row["cell_on_frame"], row["cell_source"] = frame_cell(nA)
        sig_rows.append(row)
        if pics is not None and "diff_mean" in row:
            write_panel(out / "pairs" / f"pair_{row['a']:06d}_{row['b']:06d}.jpg", pics, frames, nA, nB, row)
            shown += 1
    for (nA, nB, st_on) in noise_pairs:
        if nA not in imgs or nB not in imgs:
            continue
        row, _ = diff_stats(nA, nB)
        row["state_on"] = st_on
        noise_rows.append(row)
    res["signal_pairs"] = sig_rows
    hl_rows = [r_ for r_ in sig_rows if r_.get("highlight_px")]
    if hl_rows:
        tot = sum(r_["highlight_px"] for r_ in hl_rows)
        ins = sum(r_["highlight_px"] * (r_.get("highlight_in_support_frac") or 0.0) for r_ in hl_rows)
        inprop = sum(r_.get("highlight_in_prop_mask_px", 0) for r_ in hl_rows)
        res["highlights"] = {"pairs_with_highlight": len(hl_rows), "pairs": len(sig_rows), "highlight_px": tot,
                             "in_support_frac": ins / tot if tot else None, "in_prop_mask_outside_support_px": inprop,
                             "in_support_frac_per_pair_median": float(np.median([r_.get("highlight_in_support_frac") or 0.0 for r_ in hl_rows]))}
        log(f"高光（桨框放大 1.6 倍以内，开灯帧新过曝或线性亮度差超过 0.3）：{len(hl_rows)}/{len(sig_rows)} 对有，共 {tot} 像素，"
            f"落在支撑物圆柱以内 {100 * ins / tot:.0f}%（逐对中位 {100 * res['highlights']['in_support_frac_per_pair_median']:.0f}%）；"
            f"落在桨的掩码里（支撑物以外）{inprop} 像素")
    else:
        log("高光：帧对里没有")
    res["noise_pairs"] = noise_rows

    good = [x for x in sig_rows if "diff_mean" in x]
    ngood = [x for x in noise_rows if "diff_std" in x]

    # ------------------------------------------------ 逐段、逐格
    for si, s in enumerate(segs):
        s["measured_pairs"] = sum(1 for x in good if x["segment"] == si)
        e_end = end_ev.get(s.get("burst_id")) if s.get("burst_id") is not None else None
        s["phone_valid"] = None if e_end is None else bool(e_end.get("valid"))
        # 手机端的亮度检查（2026-10-05 起）：桨框平均灰度的上升比例与是否通过；之前的会话没有，为 None
        s["phone_flash_ratio"] = None if e_end is None else e_end.get("flash_ratio")
        s["phone_flash_ok"] = None if e_end is None else e_end.get("flash_ok")
        s["phone_why_invalid"] = None if e_end is None else e_end.get("why_invalid")
    cell_tab = []
    for c in range(ncell):
        ss = [s for s in segs if s.get("cell") == c]
        gp = [x for x in good if x.get("cell") == c]
        if not ss and not gp:
            continue
        cell_tab.append({"cell": c, "name": cell_name(c, cells_def), "segments": len(ss),
                         "segments_with_pair": sum(1 for s in ss if s["pairs"] > 0),
                         "pairs": sum(s["pairs"] for s in ss), "measured_pairs": len(gp),
                         "diff_mean_median": float(np.median([x["diff_mean"] for x in gp])) if gp else None,
                         "ratio_median": float(np.median([x["ratio"] for x in gp])) if gp else None})
    cells_with_pair = sum(1 for c in cell_tab if c["segments_with_pair"] > 0)
    phone_cmp = [(s["phone_valid"], s["pairs"] > 0) for s in segs if s.get("phone_valid") is not None]
    res["cells"] = {"definition": cells_def, "cell_count": ncell, "cells_with_valid_pair": cells_with_pair, "table": cell_tab,
                    "phone_vs_tool": {"compared": len(phone_cmp), "agree": sum(1 for a_, b_ in phone_cmp if a_ == b_),
                                      "phone_valid_tool_none": sum(1 for a_, b_ in phone_cmp if a_ and not b_),
                                      "phone_invalid_tool_pair": sum(1 for a_, b_ in phone_cmp if not a_ and b_)}}
    with open(out / "segments.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["segment", "on_cmd_k", "off_cmd_k", "burst_id", "cell", "cell_source", "delay_frames", "unique", "agree", "compared",
                     "t_score", "t_second", "latency_ms", "on_frames_clean", "pairs", "measured_pairs", "phone_valid",
                     "phone_flash_ratio", "phone_flash_ok", "phone_why_invalid"])
        for si, s in enumerate(segs):
            wr.writerow([si, s["a"], s["b"], s.get("burst_id"), s.get("cell"), s.get("cell_source"), s["delay"], int(s["unique"]),
                         s["agree"], s["compared"], None if s.get("t_score") is None else round(s["t_score"], 1),
                         None if s.get("t_second") is None else round(s["t_second"], 1),
                         None if s.get("latency_ms") is None else round(s["latency_ms"], 1),
                         s.get("on_frames", 0), s["pairs"], s["measured_pairs"], s["phone_valid"],
                         None if s.get("phone_flash_ratio") is None else round(float(s["phone_flash_ratio"]), 4),
                         s.get("phone_flash_ok"), s.get("phone_why_invalid")])
    res["segments"] = [{k_: v for k_, v in s.items() if k_ not in ("idx", "fit_idx")} for s in segs]

    summ = {}
    if good:
        summ["pairs_used"] = len(good)
        summ["diff_mean_median"] = float(np.median([x["diff_mean"] for x in good]))
        summ["diff_std_median"] = float(np.median([x["diff_std"] for x in good]))
        summ["diff_robust_std_median"] = float(np.median([x["diff_robust_std"] for x in good]))
        summ["ambient_median"] = float(np.median([x["ambient_mean"] for x in good]))
        summ["ratio_median"] = float(np.median([x["ratio"] for x in good]))
        summ["align_methods"] = {k: sum(1 for x in good if x["align"] == k) for k in ("board", "arkit", "none")}
        summ["mask_methods"] = {k: sum(1 for x in good if x["mask"] == k) for k in ("board_occlusion", "prop_box", "centre_box")}
        bs_on = [x["board_sat_on"] for x in good if x.get("board_sat_on") is not None]
        bs_off = [x["board_sat_off"] for x in good if x.get("board_sat_off") is not None]
        summ["board_sat_on_median"] = float(np.median(bs_on)) if bs_on else None
        summ["board_sat_off_median"] = float(np.median(bs_off)) if bs_off else None
        summ["pairs_exposure_changed"] = sum(1 for x in good if abs(x.get("d_exposure_s", 0)) > 1e-6 or abs(x.get("d_iso", 0)) > 0.5)
        summ["pairs_exposure_offset_changed"] = sum(1 for x in good if abs(x.get("d_exposure_offset", 0)) > 0.005)
        sim = [x["sat_in_mask"] for x in good if x.get("sat_in_mask") is not None]
        summ["prop_sat_median"] = float(np.median(sim)) if sim else None
    if ngood:
        summ["noise_pairs_used"] = len(ngood)
        summ["noise_std_median"] = float(np.median([x["diff_robust_std"] for x in ngood]))
        summ["noise_plain_std_median"] = float(np.median([x["diff_std"] for x in ngood]))
        summ["noise5_std_median"] = float(np.median([x["diff5_robust_std"] for x in ngood]))
        summ["noise_mean_median"] = float(np.median([x["diff_mean"] for x in ngood]))
    snr = snr5 = None
    if good and ngood and summ["noise_std_median"] > 0:
        snr = abs(summ["diff_mean_median"]) / summ["noise_std_median"]
        snr5 = abs(summ["diff_mean_median"]) / max(summ["noise5_std_median"], 1e-9)
        summ["snr_per_pixel"] = snr
        summ["snr_5x5"] = snr5
        extra = summ["diff_robust_std_median"] ** 2 - summ["noise_std_median"] ** 2
        summ["shading_std_above_noise"] = math.sqrt(extra) if extra > 0 else 0.0
    verdict, notes = judge(snr, snr5, summ.get("ratio_median"), dprime, mismatch_frac, len(ngood))
    if best_split is None:
        notes.append("查不了上下不一致的帧（上、下两段的开、关分不开：可能几乎每次切换都有一帧上下不一致，也可能闪光灯在上、下两段太弱）；若是前者，差值会被这些帧拉低，延迟也可能差 1 帧")
    if ngap is not None and ngap > g0:
        notes.append(f"噪声用的同状态帧隔 {ngap} 帧，比开、关帧对的间隔（中位 {g0} 帧）长，噪声会估大一些")
    if pose_mode and lag["per_segment"].get("no_response"):
        notes.append(f"{lag['per_segment']['no_response']} 段开灯命令之后画面没有变亮（命令失败、闪光灯被系统限制，或开灯帧都被排除）")
    if pose_mode and seg_delays and len(set(seg_delays)) > 1:
        notes.append(f"各段的延迟不全相同：{lag['per_segment']['histogram']}")
    if pose_mode and outside_on:
        notes.append(f"段窗口以外有 {outside_on} 帧分成了开")
    summ["verdict"] = verdict
    summ["notes"] = notes
    summ["criteria"] = judge.__doc__
    res["summary"] = summ
    (out / "torch_check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))

    lines = [f"会话 {sess.dir.name}，{'按位姿触发' if pose_mode else f'固定周期每 {period} 帧切换'}，开始后 {nS} 帧，开灯命令 {len(segs)} 条",
             f"分类：开 {int(actual.sum())}、关 {int((~actual).sum())}，分离度 d' = {dprime:.2f}" if dprime is not None else "分类：无法算分离度",
             f"不能当作完整开或关的帧：{int(partial.sum())}（两端 {int(edge.sum())}、中间亮度 {int(middling.sum())}、上下不一致 {int(split.sum())}）",
             f"与 torch_cmd 最一致的延迟：{lag['torch_cmd']['best_lag_frames']} 帧，不一致 {lag['torch_cmd']['mismatch_frames']}/{lag['torch_cmd']['compared']} 帧",
             f"逐段延迟：{ps_['with_delay']}/{ps_['segments']} 段定出（唯一 {ps_['unique']} 段），分布 {ps_['histogram']}"]
    if not pose_mode:
        lines.append(f"与 torch_target 最一致的延迟：{lag['torch_target']['best_lag_frames']} 帧，不一致 {lag['torch_target']['mismatch_frames']}/{lag['torch_target']['compared']} 帧")
    if "latency_ms_median" in cmd_stats:
        lines.append(f"从下达开灯命令到第一张开灯帧：中位 {cmd_stats['latency_frames_median']:.0f} 帧、{cmd_stats['latency_ms_median']:.0f} ms")
    for k_, v in res["board_detection"].items():
        lines.append(f"标记板识别（{'开灯' if k_ == 'on' else '关灯'}帧）：{v['board_pose_ok']}/{v['frames']}，标记数中位 {v['markers_median']}")
    if good:
        lines.append(f"开、关帧对 {len(good)} 对：桨上差值平均 {summ['diff_mean_median']:.4f}、标准差 {summ['diff_std_median']:.4f}（线性亮度 0..1），"
                     f"环境亮度 {summ['ambient_median']:.4f}，闪光灯/环境 = {summ['ratio_median']:.3f}")
        lines.append(f"对齐方法 {summ['align_methods']}；掩码方法 {summ['mask_methods']}")
        lines.append(f"两帧曝光时间或 ISO 不同的帧对 {summ['pairs_exposure_changed']} 对，曝光补偿（exposure_offset）差超过 0.005 的 {summ['pairs_exposure_offset_changed']} 对")
        lines.append(f"过曝比例：板面 开 {summ['board_sat_on_median']}、关 {summ['board_sat_off_median']}；桨上（开） {summ['prop_sat_median']}")
    if ngood:
        lines.append(f"同状态帧对 {len(ngood)} 对（隔 {ngap} 帧）：逐像素噪声（稳健标准差）{summ['noise_std_median']:.4f}，普通标准差 {summ['noise_plain_std_median']:.4f}，"
                     f"5×5 平均后 {summ['noise5_std_median']:.4f}；差值平均 {summ['noise_mean_median']:.5f}")
    if snr is not None:
        lines.append(f"信噪比：逐像素 {snr:.1f}，5×5 平均后 {snr5:.1f}；桨上差值的空间稳健标准差扣除噪声后 {summ['shading_std_above_noise']:.4f}")
    lines.append(f"明暗格（各环 {'、'.join(str(x) for x in cells_def['ring_sectors'])} 格，共 {ncell} 格"
                 + ("；按 --ring-sectors 重新分格，格子按位姿算" if regrid else "") + f"）：有有效帧对的 {cells_with_pair} 格")
    for c in cell_tab:
        lines.append(f"  {c['cell']:2d} {c['name']}：{c['segments']} 段，有帧对的 {c['segments_with_pair']} 段，帧对 {c['pairs']}（算了 {c['measured_pairs']}）"
                     + (f"，差值中位 {c['diff_mean_median']:.4f}" if c["diff_mean_median"] is not None else ""))
    pv = res["cells"]["phone_vs_tool"]
    if pv["compared"]:
        lines.append(f"手机端的估计与本工具逐段比较：{pv['agree']}/{pv['compared']} 段一致；手机估计记到、本工具没有帧对的 {pv['phone_valid_tool_none']} 段，"
                     f"手机估计没记到、本工具有帧对的 {pv['phone_invalid_tool_pair']} 段")
    fl = [s for s in segs if s.get("phone_flash_ratio") is not None]
    if fl:
        rej = [s for s in fl if s.get("phone_flash_ok") is False]
        lines.append(f"手机端的亮度检查（桨框平均灰度上升比例）：{len(fl)} 段有记录，中位 {np.median([float(s['phone_flash_ratio']) for s in fl]):.3f}，"
                     f"没通过 {len(rej)} 段" + (f"（{'、'.join(str(s.get('burst_id')) for s in rej)} 号开灯）" if rej else ""))
    lines.append(f"判断：{verdict}" + ("；" + "；".join(notes) if notes else ""))
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    log("\n".join(lines))
    return 0


def write_panel(path, pics, frames, nA, nB, row):
    A, Bw, D, M = pics
    ys, xs = np.nonzero(M)
    pad = 40
    y0, y1 = max(0, ys.min() - pad), min(A.shape[0], ys.max() + pad)
    x0, x1 = max(0, xs.min() - pad), min(A.shape[1], xs.max() + pad)
    crop = lambda im: im[y0:y1, x0:x1]  # noqa: E731
    vmax = max(1e-4, float(np.percentile(np.abs(D[M]), 99)))
    Dn = np.clip(D / vmax, -1, 1)
    Dc = cv2.applyColorMap(((Dn + 1) * 127.5).astype(np.uint8), cv2.COLORMAP_TWILIGHT_SHIFTED)
    ov = A.copy()
    edge = cv2.morphologyEx(M.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    ov[edge] = (0, 255, 0)
    tiles = [crop(A), crop(Bw), crop(Dc), crop(ov)]
    names = [f"on  i={row['a']}", f"off i={row['b']} aligned ({row['align']})",
             f"diff (lin, +-{vmax:.3f})  mean {row['diff_mean']:.4f}", f"mask ({row['mask']})"]
    th = 360
    out = []
    for t_, nm in zip(tiles, names):
        s = th / t_.shape[0]
        t2 = cv2.resize(t_, (max(1, int(t_.shape[1] * s)), th))
        cv2.putText(t2, nm, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        out.append(t2)
    top = np.hstack(out[:2])
    bot = np.hstack(out[2:])
    wmax = max(top.shape[1], bot.shape[1])
    top = cv2.copyMakeBorder(top, 0, 0, 0, wmax - top.shape[1], cv2.BORDER_CONSTANT)
    bot = cv2.copyMakeBorder(bot, 0, 0, 0, wmax - bot.shape[1], cv2.BORDER_CONSTANT)
    cv2.imwrite(str(path), np.vstack([top, bot]), [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == "__main__":
    sys.exit(main())
