#!/usr/bin/env python3
"""光度立体第一版：用闪光灯开、关帧对求压力面的法向与截面轮廓（2026-10-05）。

做法概要（详见 notes/workflow_lab/2026-10-05_photometric_concave/REPORT.md）：
  extract  按 torch_check.py 的分类（frames.csv）与逐段结果（torch_check.json），每段取完整开灯帧与前后各 3 张最近的完整关灯帧，
           从 raw/video.mov 解出这些帧；4K 原图上解 ArUco 板位姿（标记向内偏差补偿与流水线相同；RMS 超过 8 px 的帧用同段好帧加
           ARKit 相对运动补）；按 Apple 对 ITU_R_709_2 标注的约定（1.961 次幂）把 8 位值换成线性亮度，再缩到 1920×1080 存下。
           会话目录只读。
  led      用 iPad 玻璃上闪光灯的镜面反光求闪光灯相对镜头的位置（相机系，mm）：玻璃是已知平面，反光点是闪光灯关于玻璃的镜像的投影。
  calib    （诊断，结论是不能用）想用 iPad 周围的桌面当已知法向的参照定闪光灯位置与离轴衰减；桌面不是朗伯面，拟合残差 16%、
           定出的闪光灯位置不合理，solve 不用它的结果。
  solve    在 alignment.json 的桨坐标系里，每片叶 r/R 0.30–0.90 每 0.05 一站、沿弦向 x/c 0.08–0.92 每 0.04 一点。
           弦线取流水线的弦长、桨叶角、弦中点高度，弦中点的横向位置在差值图里沿弦线找两边缘定。
           每个点（展向 ±1 mm 内 5 点平均）投到各段的开、关帧里取线性亮度之差（逐帧按自己的板位姿投影，不做整幅对齐），
           判断背面、太斜与被另一叶、桨毂、笔帽挡住；去掉卷帘快门造成的半亮行段。
           模型 ΔI = ρ·s_段·cos^k(离轴角)·(300/d)²·(cosθ + q·sin²θ)，θ < 10° 的行（镜面高光）不用，逐点解 ρn（至少 3 段），
           k、q、各段亮度比例 s_段 与法向交替求。法向沿弦向积分成压力面轮廓；整体倾斜定不准，去掉线性项（前缘、后缘都在弦线上）
           后报凹深、凹面积、偏离直线；按新面形重取样、重解一次。另算几种对照（不要各段比例、闪光灯位置取 0 或偏 8 mm、跟着拟合、
           换反伽马公式）。
           --chord-shift-mm（敏感性检验）：定好弦线后把各站弦线沿弦面法向整体挪这么多 mm（正为朝外，即朝相机、
           压力面一侧），再走同样的求解；验收线是挪 ±2 mm 时凹深变化不超过 0.1 mm。不带这个参数时结果与原来逐数相同。
           另写 coverage.csv：每站每叶贴着弦线看的帧有多少（视线与弦面夹角 ±3° 以内、视线在弦面内的投影与展向夹角 ≥60°），
           分别在流水线全部有板位姿的帧、流水线选用的帧、全部闪光灯开灯帧、这一站解算实际用到的段的开灯帧里统计。
           不用参考卡定整体倾斜（任务 F，2026-10-08，两项默认都关，不带时结果与原来逐数相同）：
           --hub-weight W：桨毂顶面外环（桨系 x 19.7 mm、r 10.6–11.8 mm 三圈 72 点，几何由 22 段开灯帧上的边沿定，见 HUB_* 常量）
             当已知法向的参照，法向为桨系 X 按 compare.json 的整桨倾斜估计转过。毂面点与叶面点同样取样、剔除，
             在拟合全局参数（k、q、各段比例）时按权重 W 加进去，每个毂面点的 ρ 消去，所以它只约束各段之间的相对亮度。
           --sym：两叶对称约束。每次逐点解完把全部叶面法向绕展向整体转 δ，使同站两叶整体倾斜之差的中位为 0，再拟合全局参数
             （等于对两叶倾斜之差加无穷大权重的惩罚，只定一个自由度：世界系里绕展向的整体转动，它在两叶截面里正负相反）。
             两叶倾斜之和不约束，留作检验。
           带这两项时 result.json 每组另写 constraints（两叶倾斜中位、毂面各段残差）。
           --global-iters N：全局参数与逐点法向交替求的次数（默认 10，与原来相同）。合成数据上 10 次时 k 与两叶倾斜还在变，
             去掉的倾斜偏 +1.4°/−2.6° 有一大半是没收敛（40 次时 +0.5°/−1.0°）；--sym 要配 40 次才收敛。
           --hub-max-theta-deg：毂面行只用法向与光线夹角不超过这个角的（诊断用）。
           --fix-gains（2026-10-13）：主变体各段亮度比例 s_段 全固定为 1，不拟合（前提是闪光灯每次开灯强度相同）；
             结果键为 main_gains_fixed，result.json 顶层记 fix_gains。默认关，不带时结果与原来逐数相同。
           10-04 真实数据上的结论（报告 F）：--sym --global-iters 40 时两叶去掉的倾斜中位 −0.5°/−0.3°，相对残差基本不变；
             --hub-weight 收敛后两叶倾斜反过来变成 −5°/+6° 左右，毂面各段残差到 ±10%–45%，不能当参照用。
  synth    用真机同样的帧位姿、段划分与取样流程，把“从图像取值”换成“沿视线与已知面相交、按已知法向算亮度”，
           真值轮廓为凹面（中间凹 0.5 mm）或平底，加噪声与每段每点的乘性误差，再用 solve 的同一套求解解回来，报误差。
           2026-10-23 加（都默认关，不带时输出与原来逐字节相同）：--truth-json（真值取 scene 写的 scene.json，另报逐站整体倾斜误差
           truth_eval）、--concave-depth-mm（凹深，默认 0.5）、--case convex（Clark Y 凸面）、--calib-known / --calib-gains（同 solve）。
  已知法向标定（2026-10-23，Andy 10-13 定的办法：桨自己的凸面当已知法向）：
  calib-known  输入凸面（吸力面）朝上那次采集的 extract 输出与流水线输出（含 --contours-out 写的 sections_contours.json）。
           轮廓在弦线朝外一侧的点当凸面，拟合成光滑面形（默认 √s 到 s⁴ 的多项式，前后缘为 0），按它的法向取样（与 solve 同一套
           取样、可见与遮挡、卷帘快门剔除），逐点 ρ 消去，拟合 k、q、各段比例（自由）与可选镜面项（A·exp(−½(θ/w)²)）；
           再把自由各段比例的对数对仰角回归，得“比例随仰角”的规律（log s = a·(仰角−45°)/10°，可加二次项），回归残差的标准差即
           闪光灯每次强度的随机波动。镜面项能否分辨：A 的 2 倍近似标准差不含 0、且按段号奇偶分两半的留出检验两半都变好，才算能分辨，
           --spec auto 时只有能分辨才写进模型。结果写 <out>/calib_known<名字>/calib.json（model 一项是 solve 要用的）与 segments.csv。
           --known-err-deg 给合成检验模拟轮廓不准；--synth-truth 时亮度按 scene.json 的真值造、不读图像。
  solve --calib-known <calib.json>：k、q、镜面项取标定值，各段比例按本会话各段仰角由规律算出，闪光灯位置仍用本会话的玻璃反光，
           只解法向与逐点反射率；取样、两遍、积分、凹深与原来相同。结果键 main_calib_known，不带 --quick 时另算 main_gains_free 对照。
           --calib-gains prior：各段比例自由但以规律为先验中心（先验标准差默认取 calib.json 的 jitter_sd），可与 --sym 合用。
  scene    没有真机数据时写一份合成会话（只有位姿与真值，没有图像），格式与 extract、流水线输出相同：28 段（仰角约 10°、32°、55°、75°
           四圈），凸面朝上时另写 sections_contours.json。供 synth --truth-json 与 calib-known --synth-truth 用。

用法（在 app/PropScan/pipeline 下，.venv/bin/python；重活前加 nice）：
  torch_normals.py extract <会话目录> --torch-out <torch_check 输出目录> --out <目录>
  torch_normals.py led --out <目录>
  torch_normals.py solve --out <目录> --recon <流水线输出目录> [--pe0 PE0 文件] [--quick] [--chord-shift-mm 2] [--tag 名字]
                         [--hub-weight 1] [--sym] [--global-iters 40] [--hub-max-theta-deg 60] [--fix-gains]
  torch_normals.py synth --out <目录> --recon <流水线输出目录> --case concave|flat [--gains] [--fit-gains] [--o-err-y 8]
                         [--brdf model|minnaert] [--err-mode random|smooth] [--tag 名字] [--pe0 PE0 文件] [--chord-shift-mm 2]
                         [--hub-weight 1] [--sym] [--hub-err-deg 1] [--global-iters 40] [--hub-max-theta-deg 60]
  synth 的 --hub-weight 另按同一亮度模型造桨毂顶面的亮度；--hub-err-deg 让合成毂面的真实法向比求解时假定的多绕展向转这么多度。
  torch_normals.py calib-known --out <凸面那次的目录> --recon <它的流水线输出> [--contours 文件] [--spec auto|on|off] [--law-order 1]
                         [--spec-deg 10] [--known-fit poly|interp] [--tag 名字] [--synth-truth scene.json] [--known-err-deg 0.5]
  torch_normals.py solve ... --calib-known <calib.json> [--calib-gains law|prior] [--calib-gain-sd 0.03]
  torch_normals.py scene --out <目录> --face concave|convex [--seed 0] [--brdf model|minnaert] [--spec-A 0.3] [--law ...]
  synth 要先有 solve 的输出（<目录>/solve/result.json 与 chords.json；scene 也写了这两个文件）。synth 的 --chord-shift-mm：合成亮度按原弦线的真实面算，
  求解时弦线挪这么多 mm，看弦线高度错了会解出多少假凹深。
  --out 下要有 data/（extract 的输出）与 led.json；只读引用别处的数据时可以用符号链接。solve 的 --tag 把输出写到 <目录>/solve<名字>/。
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from propscan.board import BoardPoseEstimator  # noqa: E402
from propscan.session import arkit_pose_to_cv  # noqa: E402

cv2.setNumThreads(0)           # 0：OpenCV 不另开线程（设 2、3 实际不限制，见项目记录 9-24）

SAT_LEVEL = 250
HALF = 0.5                     # 存帧用的缩放：3840×2160 → 1920×1080
APPLE_709_GAMMA = 1.961        # Apple 对 ITU_R_709_2 标注的解码约定（见 tools/extract_raw.py 的 transfer_lut）


def make_lut(kind):
    c = np.arange(256) / 255.0
    if kind == "apple709":
        y = c ** APPLE_709_GAMMA
    elif kind == "bt709":
        y = np.where(c < 0.081, c / 4.5, ((c + 0.099) / 1.099) ** (1 / 0.45))
    elif kind == "srgb":
        y = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    else:
        raise ValueError(kind)
    return y.astype(np.float32)


def lin_luma(bgr, lut):
    lin = lut[bgr]
    return 0.0722 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.2126 * lin[..., 2]


def read_jsonl(p):
    out = []
    for line in Path(p).read_text().splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


# ---------------------------------------------------------------- extract

def select_frames(torch_out: Path, n_off_side=3):
    """每段：完整开灯帧（frames.csv 的 actual_on=1、partial=0、first_after=0），前后各取最近的 n_off_side 张完整关灯帧。"""
    rows = list(csv.DictReader(open(torch_out / "frames.csv")))
    tc = json.loads((torch_out / "torch_check.json").read_text())
    by_i = {int(r["video_i"]): r for r in rows}
    segs = []
    for si, s in enumerate(tc["segments"]):
        seg_rows = [r for r in rows if r["segment"] != "" and int(r["segment"]) == si]
        on = [int(r["video_i"]) for r in seg_rows if r["actual_on"] == "1" and r["partial"] == "0" and r["first_after"] == "0"]
        if not on:
            continue
        lo, hi = min(on), max(on)

        def clean_off(i):
            r = by_i.get(i)
            return r is not None and r["actual_on"] == "0" and r["partial"] == "0"
        before = [i for i in range(lo - 1, lo - 15, -1) if clean_off(i)][:n_off_side]
        after = [i for i in range(hi + 1, hi + 15) if clean_off(i)][:n_off_side]
        segs.append({"segment": si, "burst_id": s.get("burst_id"), "cell": s.get("cell"), "delay": s.get("delay"),
                     "on": on, "off_before": sorted(before), "off_after": after})
    return segs


def cmd_extract(args):
    sess = Path(args.session)
    out = Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    meta = json.loads((sess / "meta.json").read_text())
    vf = {f["i"]: f for f in read_jsonl(sess / "raw" / "video_frames.jsonl") if f.get("i") is not None}
    segs = select_frames(Path(args.torch_out))
    want = sorted({i for s in segs for i in s["on"] + s["off_before"] + s["off_after"]})
    print(f"{len(segs)} 段，要解 {len(want)} 帧（{want[0]} 到 {want[-1]}）", flush=True)
    est = BoardPoseEstimator(meta["board"], min_markers=6, inset_mm=args.inset_mm)
    lut = make_lut("apple709")
    cap = cv2.VideoCapture(str(sess / "raw" / "video.mov"))
    wanted = set(want)
    n, t0 = 0, time.time()
    rec = {}
    while n <= want[-1]:
        if n in wanted:
            ok, img = cap.read()
            if not ok:
                break
            f = vf[n]
            K = [float(x) for x in f["K"]]
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            T, nm, rms = est.estimate(gray, *K)
            Y = lin_luma(img, lut)
            Yh = cv2.resize(Y, None, fx=HALF, fy=HALF, interpolation=cv2.INTER_AREA)
            sat = (img.max(axis=2) >= SAT_LEVEL).astype(np.uint8)
            sath = sat.reshape(sat.shape[0] // 2, 2, sat.shape[1] // 2, 2).max(axis=(1, 3))
            bgrh = cv2.resize(img, None, fx=HALF, fy=HALF, interpolation=cv2.INTER_AREA)
            np.savez_compressed(out / "frames" / f"f{n:06d}.npz", Y=Yh.astype(np.float16), sat=sath)
            cv2.imwrite(str(out / "frames" / f"f{n:06d}.png"), bgrh)
            rec[n] = {"i": n, "K_full": K, "T_cam_from_board_mm": None if T is None else T.tolist(), "n_markers": int(nm),
                      "rms_px": rms, "pose_arkit": f.get("pose"), "t": f.get("t"), "exposure_s": f.get("exposure_s"),
                      "iso": f.get("iso"), "lens_pos": f.get("lens_pos")}
            if len(rec) % 20 == 0:
                print(f"  {len(rec)}/{len(want)} 帧，到第 {n} 帧，{time.time() - t0:.0f} s", flush=True)
        else:
            if not cap.grab():
                break
        n += 1
    cap.release()
    (out / "frames.json").write_text(json.dumps({"session": str(sess), "segments": segs, "frames": rec,
                                                 "linearise": f"x^{APPLE_709_GAMMA}", "scale": HALF,
                                                 "inset_mm": args.inset_mm}, indent=1))
    bad = [i for i, r in rec.items() if r["T_cam_from_board_mm"] is None]
    print(f"完成：{len(rec)} 帧，板位姿解不出 {len(bad)} 帧 {bad[:20]}，用时 {time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------- 读取解出的帧

MAX_BOARD_RMS_PX = 8.0         # 4K 原图上板位姿重投影 RMS 超过这个值算解错（这份数据里解错的到 100 px 以上）


def K_half(K):
    return np.array([K[0] * HALF, K[1] * HALF, (K[2] + 0.5) * HALF - 0.5, (K[3] + 0.5) * HALF - 0.5])


class Data:
    """extract 的输出：每帧的板位姿（相机←板，mm）、半分辨率内参、线性亮度与过曝标记。
    板位姿解错（RMS 超过 MAX_BOARD_RMS_PX 或标记少于 6 个）的帧，用同一段里最近的好帧加 ARKit 的相对运动补上（pose_source = arkit_bridged）。"""

    def __init__(self, out: Path, lut_kind="apple709"):
        self.out = Path(out)
        fj = json.loads((self.out / "data" / "frames.json").read_text())
        self.segs = fj["segments"]
        self.fr = {int(k): v for k, v in fj["frames"].items()}
        self.lut_kind = lut_kind
        self._lut = None if lut_kind == "apple709" else make_lut(lut_kind)
        self._cache = {}
        self.T, self.src = {}, {}
        for s in self.segs:
            ids = s["on"] + s["off_before"] + s["off_after"]
            good = [i for i in ids if self._good(i)]
            for i in ids:
                if self._good(i):
                    self.T[i] = np.array(self.fr[i]["T_cam_from_board_mm"])
                    self.src[i] = "board"
                elif good:
                    j = min(good, key=lambda g: abs(g - i))
                    Tj = np.array(self.fr[j]["T_cam_from_board_mm"])
                    Awi, Awj = arkit_pose_to_cv(self.fr[i]["pose_arkit"]), arkit_pose_to_cv(self.fr[j]["pose_arkit"])
                    rel = np.linalg.inv(Awi) @ Awj              # 相机 i ← 相机 j（米）
                    rel[:3, 3] *= 1000.0
                    self.T[i] = rel @ Tj
                    self.src[i] = f"arkit_bridged_from_{j}"

    def _good(self, i):
        f = self.fr[i]
        return f["T_cam_from_board_mm"] is not None and f["n_markers"] >= 6 and (f["rms_px"] or 1e9) <= MAX_BOARD_RMS_PX

    def K(self, i):
        return K_half(self.fr[i]["K_full"])

    def C(self, i):
        T = self.T[i]
        return -T[:3, :3].T @ T[:3, 3]

    def img(self, i):
        if i not in self._cache:
            z = np.load(self.out / "data" / "frames" / f"f{i:06d}.npz")
            if self._lut is None:
                Y = z["Y"].astype(np.float32)
            else:
                Y = lin_luma(cv2.imread(str(self.out / "data" / "frames" / f"f{i:06d}.png")), self._lut)
            sat = cv2.dilate(z["sat"], np.ones((3, 3), np.uint8))
            self._cache[i] = (Y, sat)
        return self._cache[i]


def project(Pw, T, K):
    """板系点（N,3，mm）→ 像素（N,2）与深度（N）。"""
    Pc = Pw @ T[:3, :3].T + T[:3, 3]
    z = Pc[:, 2]
    zz = np.where(z > 1.0, z, 1.0)
    return np.stack([K[0] * Pc[:, 0] / zz + K[2], K[1] * Pc[:, 1] / zz + K[3]], axis=1), z


def bilinear(img, uv):
    """双线性取值；越界为 nan。"""
    h, w = img.shape[:2]
    u, v = uv[:, 0], uv[:, 1]
    ok = (u >= 1) & (u <= w - 2) & (v >= 1) & (v <= h - 2)
    out = np.full(len(uv), np.nan, np.float32)
    if ok.any():
        mu = u[ok].astype(np.float32).reshape(-1, 1)
        mv = v[ok].astype(np.float32).reshape(-1, 1)
        out[ok] = cv2.remap(img.astype(np.float32), mu, mv, cv2.INTER_LINEAR).ravel()
    return out


def plane_H(Ta, Tb, Ka, Kb, z_mm):
    """板面以上 z_mm 的水平面在 b → a 的单应（像素）。"""
    n = np.array([0.0, 0.0, 1.0])
    p = np.array([0.0, 0.0, z_mm])
    R1, t1 = Tb[:3, :3], Tb[:3, 3]
    R2, t2 = Ta[:3, :3], Ta[:3, 3]
    R = R2 @ R1.T
    t = t2 - R @ t1
    n1 = R1 @ n
    d1 = float(n1 @ (R1 @ p + t1))
    K1 = np.array([[Kb[0], 0, Kb[2]], [0, Kb[1], Kb[3]], [0, 0, 1.0]])
    K2 = np.array([[Ka[0], 0, Ka[2]], [0, Ka[1], Ka[3]], [0, 0, 1.0]])
    H = K2 @ (R + np.outer(t, n1) / d1) @ np.linalg.inv(K1)
    return H / H[2, 2]


def seg_diff_image(data, s, z_mm, a=None):
    """一段的差值图（开灯帧 a 减去对齐到 a 的各关灯帧平均），对齐用 z_mm 高的水平面。返回 (D, a, 过曝)。"""
    a = s["on"][len(s["on"]) // 2] if a is None else a
    Ya, sa = data.img(a)
    acc = np.zeros_like(Ya)
    sat = sa.copy()
    offs = s["off_before"] + s["off_after"]
    for b in offs:
        Yb, sb = data.img(b)
        H = plane_H(data.T[a], data.T[b], data.K(a), data.K(b), z_mm)
        acc += cv2.warpPerspective(Yb, H, (Ya.shape[1], Ya.shape[0]))
        sat |= cv2.warpPerspective(sb, H, (Ya.shape[1], Ya.shape[0]), flags=cv2.INTER_NEAREST)
    return Ya - acc / len(offs), a, sat


# ---------------------------------------------------------------- led：闪光灯相对镜头的位置

SCREEN_HALF_MM = (138.0, 103.0)     # iPad 13 英寸屏幕显示区的一半（板系，板居中显示）；只在这里面找玻璃反光
GLASS_Z_MM = 0.5                    # 玻璃上表面在板面（显示的像素面）以上的高度；ArUco 看到的是玻璃下的像素，经折射略抬高


def led_light_pos(T, o_cam):
    """闪光灯在板系的位置：相机中心加相机系里的偏移 o_cam（mm）。"""
    R, t = T[:3, :3], T[:3, 3]
    return R.T @ (np.asarray(o_cam, float) - t)


def find_glass_highlights(data, search_px=150, offset_guess=(-25.0, 80.0)):
    """每段找 iPad 玻璃上闪光灯的反光：差值图（按玻璃面对齐）里超过 0.25、在屏幕范围内、离“闪光灯在镜头处”时的预测点
    （镜头关于玻璃的镜像的投影，按初值偏移 offset_guess 像素）search_px 以内的最大一块，取差值加权的中心。"""
    out = []
    for s in data.segs:
        D, a, _ = seg_diff_image(data, s, 0.0)
        T, K = data.T[a], data.K(a)
        scr = np.array([[x, y, 0.0] for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) * np.array([*SCREEN_HALF_MM, 0])
        us, _ = project(scr, T, K)
        sm = np.zeros(D.shape, np.uint8)
        cv2.fillConvexPoly(sm, np.round(us).astype(np.int32), 1)
        C = data.C(a)
        up, z = project(np.array([[C[0], C[1], 2 * GLASS_Z_MM - C[2]]]), T, K)
        if z[0] <= 0:
            continue
        yy, xx = np.mgrid[0:D.shape[0], 0:D.shape[1]]
        near = (xx - up[0, 0] - offset_guess[0]) ** 2 + (yy - up[0, 1] - offset_guess[1]) ** 2 < search_px ** 2
        hl = ((D > 0.25) & (sm > 0) & near).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(hl)
        if n <= 1:
            continue
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        if st[k, cv2.CC_STAT_AREA] < 50:
            continue
        m = lab == k
        w = D[m]
        ys, xs = np.nonzero(m)
        out.append({"segment": s["segment"], "frame": a, "uv": [float((xs * w).sum() / w.sum()), float((ys * w).sum() / w.sum())],
                    "area_px": int(st[k, cv2.CC_STAT_AREA]), "peak": float(D[m].max()), "pred_at_lens": up[0].tolist()})
    return out


def fit_led(data, hls, glass_z=GLASS_Z_MM):
    from scipy.optimize import least_squares

    def resid(o):
        r = []
        for h in hls:
            T, K = data.T[h["frame"]], data.K(h["frame"])
            L = led_light_pos(T, o)
            Lm = np.array([[L[0], L[1], 2 * glass_z - L[2]]])
            uv, _ = project(Lm, T, K)
            r += list(uv[0] - np.array(h["uv"]))
        return np.array(r)
    sol = least_squares(resid, np.zeros(3), x_scale=10.0)
    J = sol.jac
    res = sol.fun
    dof = max(1, len(res) - 3)
    s2 = float(res @ res) / dof
    try:
        cov = np.linalg.inv(J.T @ J) * s2
        sd = np.sqrt(np.diag(cov)).tolist()
    except np.linalg.LinAlgError:
        sd = [None] * 3
    return {"o_cam_mm": sol.x.tolist(), "sd_mm": sd, "resid_px": res.tolist(), "rms_px": float(np.sqrt(np.mean(res ** 2))),
            "glass_z_mm": glass_z, "n": len(hls)}


def cmd_led(args):
    data = Data(Path(args.out))
    hls = find_glass_highlights(data)
    fits = {str(z): fit_led(data, hls, z) for z in (0.0, GLASS_Z_MM, 1.0)}
    res = {"highlights": hls, "fit": fits[str(GLASS_Z_MM)], "fit_by_glass_z": fits}
    (Path(args.out) / "led.json").write_text(json.dumps(res, indent=1))
    for h in hls:
        print(f"段 {h['segment']} 帧 {h['frame']}：反光中心 ({h['uv'][0]:.1f}, {h['uv'][1]:.1f})，{h['area_px']} 像素；"
              f"闪光灯在镜头处时应在 ({h['pred_at_lens'][0]:.0f}, {h['pred_at_lens'][1]:.0f})")
    for z, f in fits.items():
        print(f"玻璃面高 {z} mm：闪光灯相对镜头（相机系，x 右 y 下 z 前，mm）= {np.round(f['o_cam_mm'], 2).tolist()}，"
              f"标准差 {np.round(f['sd_mm'], 2).tolist()}，残差 RMS {f['rms_px']:.2f} 像素（半分辨率），{f['n']} 处反光")


# ---------------------------------------------------------------- 取样与灯光模型

def blurred(data, i, sigma):
    key = ("blur", i, sigma)
    if key not in data._cache:
        Y, sat = data.img(i)
        data._cache[key] = (cv2.GaussianBlur(Y, (0, 0), sigma) if sigma > 0 else Y, sat)
    return data._cache[key]


def seg_samples(data, s, Pw, sigma=0.0, sample_fn=None):
    """一段里各开灯帧在点 Pw（板系，N×3）处的闪光灯差值：开灯帧取样减去各关灯帧在同一点取样的平均（每帧按自己的板位姿投影）。
    返回 [{frame, dI(N), ok(N), T}]；ok 为假：出画面、在相机后面、开或关帧过曝。sample_fn(frame, Pw, T, K) 给出时代替从图像取样（合成数据用）。"""
    def samp(i):
        T, K = data.T[i], data.K(i)
        if sample_fn is not None:
            return sample_fn(i, Pw, T, K)
        Y, sat = blurred(data, i, sigma)
        uv, z = project(Pw, T, K)
        v = bilinear(Y, uv)
        st = bilinear(sat.astype(np.float32), uv)
        bad = ~np.isfinite(v) | (z <= 1.0) | ~(np.nan_to_num(st, nan=1.0) < 0.01)
        return np.where(bad, np.nan, v)
    offs = [samp(b) for b in s["off_before"] + s["off_after"]]
    off = np.nanmean(np.array(offs), axis=0) if offs else None
    noff = np.sum(np.isfinite(np.array(offs)), axis=0)
    out = []
    for a in s["on"]:
        on = samp(a)
        dI = on - off
        ok = np.isfinite(dI) & (noff >= max(1, len(offs) // 2))
        out.append({"frame": a, "dI": np.where(ok, dI, np.nan), "ok": ok, "T": data.T[a]})
    return out


def light_terms(Pw, T, o_cam, K=None):
    """点 Pw（N×3，板系 mm）对一帧闪光灯的几何：单位光线方向 l（点→灯）、距离 d（mm）、
    离轴角余弦 cos_off（点相对闪光灯、在相机系里与光轴的夹角）与看的方向 v（点→镜头）。"""
    L = led_light_pos(T, o_cam)
    vec = L[None, :] - Pw
    d = np.linalg.norm(vec, axis=1)
    l = vec / d[:, None]
    R, t = T[:3, :3], T[:3, 3]
    Pc_led = (Pw - L[None, :]) @ R.T
    cos_off = Pc_led[:, 2] / np.linalg.norm(Pc_led, axis=1)
    C = -R.T @ t
    vv = C[None, :] - Pw
    vv /= np.linalg.norm(vv, axis=1)[:, None]
    return l, d, cos_off, vv


# ---------------------------------------------------------------- calib：桌面定闪光灯位置与离轴衰减

TABLE_Z_MM = -5.5          # 桌面在板面以下：iPad 13 英寸厚 5.1 mm，显示的像素面在玻璃下约 0.5 mm
IPAD_HALF_MM = (150.0, 115.0)   # iPad 外形一半加余量（板系）；桌面点只取这以外


def table_points(step=8.0):
    xs = np.arange(-330, 331, step)
    ys = np.arange(-250, 251, step)
    X, Y = np.meshgrid(xs, ys)
    m = (np.abs(X) > IPAD_HALF_MM[0]) | (np.abs(Y) > IPAD_HALF_MM[1])
    return np.stack([X[m], Y[m], np.full(m.sum(), TABLE_Z_MM)], axis=1)


def table_rows(data, Pw, sigma=3.0, min_dI=0.01):
    """每个开灯帧、每个桌面点一行：(点号, 段号, 帧, dI)。"""
    rows = []
    for si, s in enumerate(data.segs):
        for r in seg_samples(data, s, Pw, sigma=sigma):
            idx = np.nonzero(r["ok"] & (r["dI"] > min_dI))[0]
            for j in idx:
                rows.append((j, si, r["frame"], float(r["dI"][j])))
    return rows


def fit_table(data, Pw, rows, o_cam, k_fixed=None, per_seg_gain=True, iters=8):
    """给定闪光灯位置 o_cam，按 log dI = log ρ_j + log s_v + k log cos_off + log(n·l) − 2 log d 拟合（n 竖直向上），
    稳健地（去掉偏离 3 倍稳健标准差的行）交替求 ρ_j、s_v、k。返回 (稳健残差标准差, k, s_v, 用到的行数, 点数)。"""
    j = np.array([r[0] for r in rows])
    v = np.array([r[1] for r in rows])
    fr = np.array([r[2] for r in rows])
    y = np.log(np.array([r[3] for r in rows]))
    g_cos = np.empty(len(rows))
    g_geo = np.empty(len(rows))
    for f in np.unique(fr):
        m = fr == f
        l, d, co, _ = light_terms(Pw[j[m]], data.T[f], o_cam)
        nl = np.clip(l[:, 2], 1e-3, None)
        g_cos[m] = np.log(np.clip(co, 1e-3, None))
        g_geo[m] = np.log(nl) - 2 * np.log(d)
    yy = y - g_geo
    keep = np.isfinite(yy)
    k = 0.0 if k_fixed is None else k_fixed
    nv = len(data.segs)
    sv = np.zeros(nv)
    rho = np.zeros(j.max() + 1)
    for it in range(iters):
        for _ in range(3):
            r_ = yy - sv[v] - k * g_cos
            num = np.bincount(j[keep], r_[keep], minlength=len(rho))
            cnt = np.bincount(j[keep], minlength=len(rho))
            rho = np.where(cnt > 0, num / np.maximum(cnt, 1), 0.0)
            if per_seg_gain:
                r_ = yy - rho[j] - k * g_cos
                num = np.bincount(v[keep], r_[keep], minlength=nv)
                cnt = np.bincount(v[keep], minlength=nv)
                sv = np.where(cnt > 0, num / np.maximum(cnt, 1), 0.0)
                sv -= np.median(sv[cnt > 0])
            if k_fixed is None:
                r_ = yy - rho[j] - sv[v]
                gc = g_cos[keep] - np.mean(g_cos[keep])
                k = float(np.sum(gc * (r_[keep] - r_[keep].mean())) / max(np.sum(gc * gc), 1e-12))
        res = yy - rho[j] - sv[v] - k * g_cos
        # 每个点至少要 3 个不同的段
        segs_per_pt = np.zeros(len(rho))
        for jj in np.unique(j[keep]):
            segs_per_pt[jj] = len(np.unique(v[keep & (j == jj)]))
        sd = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
        keep = np.isfinite(res) & (np.abs(res) < 3 * sd) & (segs_per_pt[j] >= 3)
    return float(sd), k, sv, int(keep.sum()), int(len(np.unique(j[keep])))


def cmd_calib(args):
    from scipy.optimize import minimize
    out = Path(args.out)
    data = Data(out)
    Pw = table_points()
    rows = table_rows(data, Pw)
    print(f"桌面点 {len(Pw)} 个，有效行 {len(rows)}", flush=True)
    led = json.loads((out / "led.json").read_text())
    o_glass = np.array(led["fit"]["o_cam_mm"])
    res = {"table_z_mm": TABLE_Z_MM, "n_points": len(Pw), "n_rows": len(rows), "o_glass_mm": o_glass.tolist()}
    tries = {}
    for name, o in (("lens", np.zeros(3)), ("glass", o_glass)):
        sd, k, sv, nk, npnt = fit_table(data, Pw, rows, o)
        tries[name] = {"o_cam_mm": o.tolist(), "resid_sd": sd, "k": k, "gain_sd": float(np.std(sv)), "rows": nk, "points": npnt}
        print(f"闪光灯位置取 {name} {np.round(o, 1).tolist()}：残差稳健标准差 {sd:.4f}（对数），k = {k:.2f}，"
              f"各段增益标准差 {np.std(sv):.3f}，用到 {nk} 行 {npnt} 点", flush=True)

    def f2(p):
        return fit_table(data, Pw, rows, np.array([p[0], p[1], 0.0]), iters=4)[0]
    sol = minimize(f2, o_glass[:2], method="Nelder-Mead", options={"xatol": 0.5, "fatol": 1e-5, "maxiter": 120})
    o_t = np.array([sol.x[0], sol.x[1], 0.0])
    sd, k, sv, nk, npnt = fit_table(data, Pw, rows, o_t)
    tries["table_fit"] = {"o_cam_mm": o_t.tolist(), "resid_sd": sd, "k": k, "gain_sd": float(np.std(sv)),
                          "gains": sv.tolist(), "rows": nk, "points": npnt}
    print(f"桌面拟合闪光灯位置（o_z 取 0）：{np.round(o_t, 1).tolist()}：残差 {sd:.4f}，k = {k:.2f}，各段增益标准差 {np.std(sv):.3f}"
          f"（{np.round(np.exp(sv), 3).tolist()}）", flush=True)
    for name, per in (("no_gain", False),):
        sd2, k2, _, nk2, _ = fit_table(data, Pw, rows, o_t, per_seg_gain=False)
        tries["table_fit_no_gain"] = {"resid_sd": sd2, "k": k2, "rows": nk2}
        print(f"同上但各段增益固定为 1：残差 {sd2:.4f}，k = {k2:.2f}", flush=True)
    res["tries"] = tries
    (out / "calib.json").write_text(json.dumps(res, indent=1))


# ---------------------------------------------------------------- 桨坐标系与弦线

STATIONS = [round(0.30 + 0.05 * i, 2) for i in range(13)]


class Prop:
    """流水线输出（alignment.json、sections.csv、compare.json 的 prop_tilt）给出的桨系与各站弦线。
    截面坐标 (x, ys)：x 沿推力轴（桨系 x，板面以上 59 mm 处为 0），ys 横向，B 叶横向取反（与 silhouette.extract_sections 相同），
    两叶在截面坐标里朝向相同。前缘在低处（反面朝上）；流水线记的弦线斜向 −1：从前缘到后缘 x 增加、ys 减小。"""

    def __init__(self, recon: Path):
        recon = Path(recon)
        al = json.loads((recon / "alignment.json").read_text())
        self.T_pw = np.array(al["T_prop_from_world"])
        self.T_wp = np.linalg.inv(self.T_pw)
        self.R = float(al["R_mm"])
        comp = json.loads((recon / "compare.json").read_text())
        est = comp["meta"]["prop_tilt"]["estimate"]
        self.slope_sign = int(est.get("chord_slope_sign", -1))
        # 整桨倾斜估计（只给 --hub-weight 定桨毂顶面法向用；桨系本身不改）
        self.tilt_about_chord_deg = float(est.get("about_chord_deg") or 0.0)
        self.tilt_about_span_deg = float(est.get("about_span_deg") or 0.0)
        mids = {round(s["r_R"], 2): s for s in est["stations"]}
        rows = {round(float(r["r_R"]), 2): r for r in csv.DictReader(open(recon / "sections.csv"))}
        self.st = {}
        for rr in STATIONS:
            r = rows[rr]
            for bl in ("A", "B"):
                c = float(r[f"c_R_{bl}_sil"]) * self.R
                beta = float(r[f"beta_deg_{bl}_sil"])
                self.st[(rr, bl)] = {"r_R": rr, "blade": bl, "r_mm": min(rr * self.R, self.R - 0.25), "c": c, "beta": beta,
                                     "x_mid": float(mids[rr][f"chord_mid_x_{bl}_mm"]), "y_mid": 0.0}

    @staticmethod
    def sign(bl):
        return 1.0 if bl == "A" else -1.0

    def chord_dir(self, key):
        """截面坐标里从前缘到后缘的单位向量。"""
        b = math.radians(self.st[key]["beta"])
        return np.array([math.sin(b), self.slope_sign * math.cos(b)])

    def out_normal(self, key):
        """截面坐标里垂直弦线、朝外（朝相机，即压力面一侧、x 增加的一侧）的单位向量。"""
        u = self.chord_dir(key)
        n = np.array([-u[1], u[0]])
        return n if n[0] > 0 else -n

    def le_te(self, key):
        st = self.st[key]
        m = np.array([st["x_mid"], st["y_mid"]])
        u = self.chord_dir(key)
        return m - 0.5 * st["c"] * u, m + 0.5 * st["c"] * u

    def sec_to_world(self, key, xy):
        """截面坐标（N×2）→ 板系（N×3，mm）。"""
        xy = np.atleast_2d(xy)
        sg = self.sign(key[1])
        r = self.st[key]["r_mm"]
        P = np.stack([xy[:, 0], sg * xy[:, 1], np.full(len(xy), sg * r)], axis=1)
        return P @ self.T_wp[:3, :3].T + self.T_wp[:3, 3]

    def vec_prop_to_sec(self, key, n_prop):
        """桨系向量（N×3）→ 截面坐标分量 (x, ys, 展向)。"""
        sg = self.sign(key[1])
        n_prop = np.atleast_2d(n_prop)
        return np.stack([n_prop[:, 0], sg * n_prop[:, 1], sg * n_prop[:, 2]], axis=1)

    def world_vec_to_prop(self, v):
        return np.atleast_2d(v) @ self.T_pw[:3, :3].T


def find_chord_offsets(data, prop, min_ref=0.015, iters=3, log=print):
    """各站弦线的横向位置 y_mid：流水线给了弦长、桨叶角与弦中点高度，没有存横向位置。在各段的差值图里沿弦线取样，
    从中段向两边找差值降到中段一半的位置（叶片外是 iPad 黑屏，差值接近 0），两点的中点即弦中点；迭代 iters 次，各段取中位数。
    只用两端外侧差值低于中段 30% 的段（背景是屏幕而不是桌面）。另报两点间距（对照流水线的弦长）。"""
    D_imgs = {}
    for s in data.segs:
        D, a, _ = seg_diff_image(data, s, 70.0)
        D_imgs[s["segment"]] = (D, a)
    res = {}
    for key, st in prop.st.items():
        u = prop.chord_dir(key)
        c = st["c"]
        ts = np.arange(-0.9 * c, 0.9 * c + 1e-9, 0.1)
        y0 = 0.0
        per_view = []
        for it in range(iters):
            mids, lens = [], []
            per_view = []
            for sid, (D, a) in D_imgs.items():
                base = np.array([st["x_mid"], y0])
                Pw = prop.sec_to_world(key, base[None, :] + ts[:, None] * u[None, :])
                uv, z = project(Pw, data.T[a], data.K(a))
                v = bilinear(D, uv)
                if np.isnan(v).any() or (z <= 0).any():
                    continue
                core = np.abs(ts) < 0.25 * c
                ref = float(np.median(v[core]))
                if ref < min_ref:
                    continue
                half = 0.5 * ref
                ic = len(ts) // 2
                hi = next((k for k in range(ic, len(ts)) if v[k] < half), None)
                lo = next((k for k in range(ic, -1, -1) if v[k] < half), None)
                if hi is None or lo is None:
                    continue
                t_hi = ts[hi - 1] + (ts[hi] - ts[hi - 1]) * (v[hi - 1] - half) / max(v[hi - 1] - v[hi], 1e-9)
                t_lo = ts[lo + 1] - (ts[lo + 1] - ts[lo]) * (v[lo + 1] - half) / max(v[lo + 1] - v[lo], 1e-9)
                outside = np.concatenate([v[ts > t_hi + 1.0], v[ts < t_lo - 1.0]])
                if len(outside) < 5 or np.median(np.abs(outside)) > 0.3 * ref:
                    continue
                tm = 0.5 * (t_hi + t_lo)
                mids.append(tm)
                lens.append(t_hi - t_lo)
                per_view.append({"segment": sid, "t_mid": float(tm), "len": float(t_hi - t_lo), "ref": ref})
            if not mids:
                break
            y0 = y0 + float(np.median(mids)) * u[1]
        st["y_mid"] = y0
        res[f"{key[0]:.2f}{key[1]}"] = {"y_mid": y0, "n_views": len(per_view),
                                       "len_median": float(np.median([p["len"] for p in per_view])) if per_view else None,
                                       "c_recon": c, "t_mid_spread": float(np.std([p["t_mid"] for p in per_view])) if per_view else None,
                                       "views": per_view}
    return res


def shift_chords(prop, shift_mm):
    """敏感性检验：各站弦线沿弦面法向（截面坐标里的 out_normal，朝外即朝相机、压力面一侧为正）整体挪 shift_mm。
    弦长、桨叶角不变，只改弦中点 (x_mid, y_mid)。返回各站挪动前后的弦中点。"""
    rec = {}
    for key, st in prop.st.items():
        n = prop.out_normal(key)
        before = (st["x_mid"], st["y_mid"])
        st["x_mid"] = st["x_mid"] + shift_mm * float(n[0])
        st["y_mid"] = st["y_mid"] + shift_mm * float(n[1])
        rec[f"{key[0]:.2f}{key[1]}"] = {"x_mid_before": before[0], "y_mid_before": before[1],
                                       "x_mid": st["x_mid"], "y_mid": st["y_mid"], "out_normal": n.tolist()}
    return rec


GRAZE_ELEV_DEG = 3.0         # 贴着弦线看：视线与弦面的夹角不超过这个角
GRAZE_MIN_AZ_DEG = 60.0      # 并且视线在弦面内的投影与展向的夹角不小于这个角（顺着展向看的不算）


def chord_view_angles(prop, key, C):
    """一站的弦中点看各相机中心 C（N×3，板系 mm）：视线与弦面的夹角（度，朝外为正）、视线在弦面内的投影与展向的夹角（度，0–90）、
    是否在后缘一侧（视线在弦面内的投影朝后缘）。"""
    P, Q = prop.le_te(key)
    Pw, Qw = prop.sec_to_world(key, np.array([P, Q]))
    M = 0.5 * (Pw + Qw)
    u = (Qw - Pw) / np.linalg.norm(Qw - Pw)
    sg = Prop.sign(key[1])
    Rwp = prop.T_wp[:3, :3]
    e = Rwp @ np.array([0.0, 0.0, sg])
    no = prop.out_normal(key)
    n = Rwp @ np.array([no[0], sg * no[1], 0.0])
    v = np.atleast_2d(C) - M[None, :]
    v /= np.linalg.norm(v, axis=1)[:, None]
    elev = np.degrees(np.arcsin(np.clip(v @ n, -1, 1)))
    vp = v - np.outer(v @ n, n)
    vpn = np.linalg.norm(vp, axis=1)
    az = np.degrees(np.arccos(np.clip(np.abs(vp @ e) / np.maximum(vpn, 1e-12), 0, 1)))
    te = (vp @ u) > 0
    return elev, az, te


def chord_view_coverage(data, prop, recon, last, elev_tol=GRAZE_ELEV_DEG, min_az=GRAZE_MIN_AZ_DEG):
    """每站每叶贴着弦线看的帧数（视线与弦面夹角 ±elev_tol 以内、弦面内投影与展向夹角 ≥ min_az），分四组帧统计：
    all_board  流水线 board_poses.json 里板位姿来源为 board 的帧（整段采集）；
    selected   流水线选用（selected_for_reconstruction）的帧（板位姿来源不限）；
    torch_on   本程序全部段的开灯帧；
    used_on    这一站解算实际用到的段（主结果最后一遍各点 segs_list 的并集）的开灯帧。
    每组给总帧数、贴线帧数、其中在后缘一侧的帧数；另给 used_on 里视线与弦面夹角绝对值的最小值。
    注意：解算只用视线与面法向夹角不超过 75° 的行，贴线帧（视线与弦面差 3° 以内，即与法向差 87° 以上）按设计用不上，
    所以 used_on 的贴线帧数应为 0；贴线帧给外形法量厚度用。"""
    bp_path = Path(recon) / "board_poses.json"
    groups = {}
    if bp_path.exists():
        bp = json.loads(bp_path.read_text())
        allC, selC = [], []
        for f in bp["frames"]:
            T = f.get("T_cam_from_board_mm")
            if T is None:
                continue
            T = np.array(T)
            Cc = -T[:3, :3].T @ T[:3, 3]
            if f.get("source") == "board" and f.get("rejection_reason") is None:
                allC.append(Cc)
            if f.get("selected_for_reconstruction"):
                selC.append(Cc)
        groups["all_board"] = np.array(allC).reshape(-1, 3)
        groups["selected"] = np.array(selC).reshape(-1, 3)
    on_ids = [(vi, a) for vi, s in enumerate(data.segs) for a in s["on"]]
    groups["torch_on"] = np.array([data.C(a) for _, a in on_ids]).reshape(-1, 3)
    on_seg = np.array([vi for vi, _ in on_ids], int)
    used = {}
    for i, p in enumerate(last["pts"]):
        r = last["res"][i]
        if r is not None:
            used.setdefault(p[0], set()).update(r["segs_list"])
    rows = []
    for key in sorted(prop.st):
        rec = {"r_R": key[0], "blade": key[1]}
        for name, C in groups.items():
            if len(C) == 0:
                rec.update({f"{name}_n": 0, f"{name}_graze": 0, f"{name}_graze_te": 0})
                continue
            elev, az, te = chord_view_angles(prop, key, C)
            g = (np.abs(elev) <= elev_tol) & (az >= min_az)
            rec.update({f"{name}_n": int(len(C)), f"{name}_graze": int(g.sum()), f"{name}_graze_te": int((g & te).sum())})
        segs = sorted(used.get(key, set()))
        m = np.isin(on_seg, segs)
        rec["used_segments"] = len(segs)
        rec["used_on_n"] = int(m.sum())
        if m.any():
            elev, az, te = chord_view_angles(prop, key, groups["torch_on"][m])
            g = (np.abs(elev) <= elev_tol) & (az >= min_az)
            rec.update({"used_on_graze": int(g.sum()), "used_on_graze_te": int((g & te).sum()),
                        "used_on_min_abs_elev_deg": float(np.min(np.abs(elev)))})
        else:
            rec.update({"used_on_graze": 0, "used_on_graze_te": 0, "used_on_min_abs_elev_deg": None})
        rows.append(rec)
    return rows


def write_rows_csv(path, rows):
    cols = list(rows[0].keys()) if rows else []
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([("" if r.get(c) is None else (f"{r[c]:.4f}" if isinstance(r[c], float) else r[c])) for c in cols])


# ---------------------------------------------------------------- 弦面（插值）、遮挡

class ChordSurface:
    """把各站弦线按 r 线性插值成一张面：X(r, s) = 前缘(r) + s·c(r)·u(r) + h(r, s)·n_out(r)（截面坐标），s 从前缘 0 到后缘 1。
    h 是压力面离弦线的高度（朝外为正），由 heights[(r_R, 叶)] 给出（沿 s 的数组），没有时为 0。"""

    def __init__(self, prop: Prop, blade, s_grid):
        self.prop, self.blade = prop, blade
        self.rr = np.array(STATIONS)
        keys = [(r, blade) for r in STATIONS]
        self.par = {name: np.array([prop.st[k][name] for k in keys]) for name in ("c", "beta", "x_mid", "y_mid", "r_mm")}
        self.s_grid = np.asarray(s_grid)
        self.h = np.zeros((len(self.rr), len(self.s_grid)))

    def set_heights(self, heights):
        for i, r in enumerate(self.rr):
            if (r, self.blade) in heights:
                self.h[i] = heights[(r, self.blade)]

    def params(self, r_mm):
        R = self.prop.R
        rr = np.clip(np.asarray(r_mm) / R, self.rr[0] - 0.15, self.rr[-1] + 0.05)
        out = {k: np.interp(rr, self.rr, v) for k, v in self.par.items() if k != "r_mm"}
        # 0.30 以内、0.90 以外按两端两站线性外推
        for k in ("c", "beta", "x_mid", "y_mid"):
            v = self.par[k]
            lo = rr < self.rr[0]
            hi = rr > self.rr[-1]
            out[k] = np.where(lo, v[0] + (rr - self.rr[0]) * (v[1] - v[0]) / (self.rr[1] - self.rr[0]), out[k])
            out[k] = np.where(hi, v[-1] + (rr - self.rr[-1]) * (v[-1] - v[-2]) / (self.rr[-1] - self.rr[-2]), out[k])
        return out

    def height(self, r_mm, s):
        rr = np.asarray(r_mm) / self.prop.R
        sg = np.concatenate([[0.0], self.s_grid, [1.0]])
        hs = np.array([np.interp(s, sg, np.concatenate([[0.0], self.h[i], [0.0]])) for i in range(len(self.rr))])
        # hs: (n_station, N)
        idx = np.clip(np.searchsorted(self.rr, rr) - 1, 0, len(self.rr) - 2)
        w = np.clip((rr - self.rr[idx]) / (self.rr[idx + 1] - self.rr[idx]), 0, 1)
        n = np.arange(len(np.atleast_1d(rr)))
        return (1 - w) * hs[idx, n] + w * hs[idx + 1, n]

    def point_prop(self, r_mm, s, with_h=True):
        """桨系坐标（N×3）。"""
        r_mm = np.atleast_1d(np.asarray(r_mm, float))
        s = np.atleast_1d(np.asarray(s, float))
        p = self.params(r_mm)
        b = np.radians(p["beta"])
        sl = self.prop.slope_sign
        u = np.stack([np.sin(b), sl * np.cos(b)], axis=1)
        nout = np.stack([-u[:, 1], u[:, 0]], axis=1)
        nout *= np.sign(nout[:, :1])
        mid = np.stack([p["x_mid"], p["y_mid"]], axis=1)
        sec = mid + ((s - 0.5) * p["c"])[:, None] * u
        if with_h:
            sec = sec + self.height(r_mm, s)[:, None] * nout
        sg = Prop.sign(self.blade)
        return np.stack([sec[:, 0], sg * sec[:, 1], sg * r_mm], axis=1)

    def point_world(self, r_mm, s, with_h=True):
        P = self.point_prop(r_mm, s, with_h)
        return P @ self.prop.T_wp[:3, :3].T + self.prop.T_wp[:3, 3]

    def normal_world(self, r_mm, s, eps_r=0.5, eps_s=0.01):
        """面的法向（板系，朝外即朝相机一侧），按有限差分。"""
        r_mm = np.atleast_1d(np.asarray(r_mm, float))
        s = np.atleast_1d(np.asarray(s, float))
        dr = self.point_world(r_mm + eps_r, s) - self.point_world(r_mm - eps_r, s)
        ds = self.point_world(r_mm, s + eps_s) - self.point_world(r_mm, s - eps_s)
        n = np.cross(dr, ds)
        n /= np.linalg.norm(n, axis=1)[:, None]
        # 朝外：桨系 x 分量为正
        nx = (n @ self.prop.T_pw[:3, :3].T)[:, 0]
        return n * np.sign(nx)[:, None]

    def triangles_world(self, r_lo=0.12, r_hi=0.99, nr=70, ns=12, offset_mm=0.0):
        rs = np.linspace(r_lo, r_hi, nr) * self.prop.R
        ss = np.linspace(0, 1, ns)
        Rg, Sg = np.meshgrid(rs, ss, indexing="ij")
        P = self.point_world(Rg.ravel(), Sg.ravel(), with_h=False).reshape(nr, ns, 3)
        if offset_mm:
            N = self.normal_world(Rg.ravel(), np.clip(Sg.ravel(), 0.02, 0.98)).reshape(nr, ns, 3)
            P = P - offset_mm * N
        tris = []
        for i in range(nr - 1):
            for j in range(ns - 1):
                a, b, c, d = P[i, j], P[i + 1, j], P[i + 1, j + 1], P[i, j + 1]
                tris.append((a, b, c))
                tris.append((a, c, d))
        return np.array(tris)


def ray_hits_triangles(O, Dir, tris, t_min, t_max):
    """多条射线（O、Dir：N×3）与三角形（M×3×3）是否相交（t_min < t < t_max）。Möller–Trumbore，分块。"""
    hit = np.zeros(len(O), bool)
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    e1, e2 = v1 - v0, v2 - v0
    for a in range(0, len(O), 256):
        o = O[a:a + 256][:, None, :]
        dd = Dir[a:a + 256][:, None, :]
        p = np.cross(dd, e2[None])
        det = np.sum(e1[None] * p, axis=2)
        ok = np.abs(det) > 1e-9
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tv = o - v0[None]
        u = np.sum(tv * p, axis=2) * inv
        q = np.cross(tv, e1[None])
        v = np.sum(dd * q, axis=2) * inv
        t = np.sum(e2[None] * q, axis=2) * inv
        h = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > t_min[a:a + 256, None]) & (t < t_max[a:a + 256, None])
        hit[a:a + 256] = h.any(axis=1)
    return hit


def ray_hits_cylinder(O, Dir, centre, axis, radius, a_lo, a_hi, t_min, t_max):
    """射线与有限圆柱（轴过 centre、方向 axis，轴向坐标 a_lo..a_hi）是否相交。"""
    axis = axis / np.linalg.norm(axis)
    oc = O - centre
    d_perp = Dir - (Dir @ axis)[:, None] * axis
    o_perp = oc - (oc @ axis)[:, None] * axis
    A = np.sum(d_perp ** 2, axis=1)
    B = 2 * np.sum(d_perp * o_perp, axis=1)
    Cc = np.sum(o_perp ** 2, axis=1) - radius ** 2
    disc = B * B - 4 * A * Cc
    hit = np.zeros(len(O), bool)
    ok = (disc > 0) & (A > 1e-12)
    sq = np.sqrt(np.where(ok, disc, 0))
    for sgn in (-1, 1):
        t = (-B + sgn * sq) / np.where(ok, 2 * A, 1)
        ax = (oc @ axis) + t * (Dir @ axis)
        hit |= ok & (t > t_min) & (t < t_max) & (ax >= a_lo) & (ax <= a_hi)
    return hit


# ---------------------------------------------------------------- 卷帘快门：开灯帧里亮度不全的行段

N_BANDS = 12


def filter_partial_rows(data, P0, rows, tol=0.05, min_pts=5):
    """卷帘快门：开、关切换落在一帧读出的中途时，这一帧只有一部分行全亮。用桨面上的取样自己判断：
    同一段同一面点，各开灯帧的差值除以这一段各开灯帧的平均；按这一点在开灯帧里所在的行分 N_BANDS 段，
    中位比值低于 1 − tol 的（帧，行段）不用。返回 (保留的行, 记录)。"""
    rp = np.array([r[0] for r in rows])
    rv = np.array([r[1] for r in rows])
    rf = np.array([r[2] for r in rows])
    dI = np.array([r[3] for r in rows])
    keyv = rp * 1000 + rv
    mean = {}
    for k in np.unique(keyv):
        m = keyv == k
        mean[k] = float(np.mean(dI[m]))
    ratio = np.array([dI[i] / mean[keyv[i]] if mean[keyv[i]] > 0.01 else np.nan for i in range(len(rows))])
    band = np.zeros(len(rows), int)
    for f in np.unique(rf):
        m = rf == f
        uv, _ = project(P0[rp[m]], data.T[f], data.K(f))
        band[m] = np.clip((uv[:, 1] / 1080.0 * N_BANDS).astype(int), 0, N_BANDS - 1)
    bad = set()
    rec = {}
    for f in np.unique(rf):
        nseg_frames = len(next(s["on"] for s in data.segs if f in s["on"]))
        if nseg_frames < 2:
            continue
        rec[int(f)] = {}
        for b in range(N_BANDS):
            m = (rf == f) & (band == b) & np.isfinite(ratio)
            if m.sum() < min_pts:
                continue
            q = float(np.median(ratio[m]))
            rec[int(f)][b] = q
            if q < 1 - tol:
                bad.add((int(f), b))
    keep = [r for r, f, b in zip(rows, rf, band) if (int(f), int(b)) not in bad]
    return keep, {"bad_frame_bands": sorted(bad), "ratios": rec, "rows_before": len(rows), "rows_after": len(keep)}


# ---------------------------------------------------------------- 逐点求法向

S_GRID = np.round(np.arange(0.08, 0.921, 0.04), 3)
SPAN_OFFSETS_MM = (-1.0, -0.5, 0.0, 0.5, 1.0)
MIN_COS_VIEW = 0.26          # 看的方向与法向夹角不超过 75°
SPEC_DEG_DEFAULT = 10.0      # 镜面高光：法向与光线夹角小于这个角的行不用（残差随夹角的变化见报告）
NOISE_DI = 0.0015            # 一张开灯帧、一个面点的差值噪声（线性亮度），定权用
MODEL_REL = 0.03             # 模型误差按预测值的 3% 计，定权用


class Sampler:
    """对给定面形取样：每个面点（站、叶、s）在每段每张开灯帧里的差值（展向 ±1 mm 内 5 个点平均），以及可见与遮挡判断。"""

    def __init__(self, data, prop, sample_fn=None, log=print):
        self.data, self.prop, self.sample_fn, self.log = data, prop, sample_fn, log

    def run(self, surfaces):
        data, prop = self.data, self.prop
        pts = []      # (key, si, s)
        P0, Nrm = [], []
        sub = []
        for bl in ("A", "B"):
            surf = surfaces[bl]
            for rr in STATIONS:
                r_mm = prop.st[(rr, bl)]["r_mm"]
                for si, s in enumerate(S_GRID):
                    pts.append(((rr, bl), si, float(s)))
                    P0.append(surf.point_world([r_mm], [s])[0])
                    Nrm.append(surf.normal_world([r_mm], [s])[0])
                    sub.append(surf.point_world(np.array([r_mm + o for o in SPAN_OFFSETS_MM]), np.full(len(SPAN_OFFSETS_MM), s)))
        P0, Nrm, sub = np.array(P0), np.array(Nrm), np.array(sub)        # sub: (N, 5, 3)
        N = len(pts)
        # 遮挡物：两叶的弦面、弦面往里 4 mm 的面（叶片吸力面一侧的粗略范围），桨毂、支撑物圆柱
        tris = {bl: np.concatenate([surfaces[bl].triangles_world(), surfaces[bl].triangles_world(offset_mm=4.0)]) for bl in ("A", "B")}
        ax = prop.T_wp[:3, 0]
        centre = prop.T_wp[:3, 3]
        rows = []
        vis_info = np.zeros((N, len(data.segs)), np.int8)   # 0 看不到，1 可见，2 被遮挡，3 背面或太斜
        for vi, s in enumerate(data.segs):
            a_mid = s["on"][len(s["on"]) // 2]
            C = data.C(a_mid)
            Dir = C[None, :] - P0
            dist = np.linalg.norm(Dir, axis=1)
            Dir /= dist[:, None]
            cosv = np.sum(Dir * Nrm, axis=1)
            front = cosv >= MIN_COS_VIEW
            O = P0 + 0.0 * Dir
            occ = np.zeros(N, bool)
            for bl in ("A", "B"):
                own = np.array([p[0][1] == bl for p in pts])
                # 自己这片叶：离开面点 4 mm 以后才算遮挡（避免碰到自己所在的那一小块）
                t_min = np.where(own, 4.0, 0.5)
                occ |= ray_hits_triangles(O, Dir, tris[bl], t_min, dist - 1.0)
            occ |= ray_hits_cylinder(O, Dir, centre, ax, 10.0, -3.0, 28.0, np.full(N, 0.5), dist - 1.0)        # 桨毂
            occ |= ray_hits_cylinder(O, Dir, centre, ax, 11.7, -60.0, 15.0, np.full(N, 0.5), dist - 1.0)       # 笔帽（半径含余量）
            vis = front & ~occ
            vis_info[:, vi] = np.where(~front, 3, np.where(occ, 2, 1))
            if not vis.any():
                continue
            flat = sub.reshape(-1, 3)
            for r in seg_samples(data, s, flat, sample_fn=self.sample_fn):
                dI = r["dI"].reshape(N, len(SPAN_OFFSETS_MM))
                nvalid = np.sum(np.isfinite(dI), axis=1)
                with np.errstate(all="ignore"):
                    m = np.nanmean(dI, axis=1)
                for p in np.nonzero(vis & (nvalid >= 3))[0]:
                    rows.append((p, vi, r["frame"], float(m[p])))
        return pts, P0, Nrm, rows, vis_info


# 桨毂顶面（--hub-weight）：10-04 这支 APC 11x9 的毂顶外环。在 22 段开灯帧上按亮度梯度找圆（v2_F/hub_edges*.py，报告 F）：
# 外沿 r 12.9 mm、外环内沿 r 9.5 mm，高度都在桨系 x 19.6–19.7 mm（低仰角 11 段定高度），圆心偏 (y, z) ≈ (0.4, 0.5) mm
# （流水线毂孔交会为 (0.39, 0.63)）。外环内沿附近有 3–4 个小圆点（顶针痕），环里面是凹槽、再里面是凸起的孔口，都不用。
# 取样只取 r 10.6、11.2、11.8 mm 三圈（离两边沿各 ≥1 mm），每圈 24 点，每点沿圆周 ±1 mm 内 5 点平均。
HUB_TOP_X_MM = 19.7
HUB_CENTRE_YZ_MM = (0.4, 0.5)
HUB_RING_R_MM = (10.6, 11.2, 11.8)
HUB_N_ANG = 24
HUB_ARC_OFFSETS_MM = (-1.0, -0.5, 0.0, 0.5, 1.0)
GLOBAL_ITERS = 10            # --global-iters：全局参数与逐点法向交替求的次数（原来固定 10；任务 F 查明 10 次时 k 与两叶倾斜之和还在变）
HUB_MAX_THETA_DEG = None     # --hub-max-theta-deg：毂面行只用法向与光线夹角不超过这个角的（None 不限）。夹角 θ 大时，毂面法向
                             # 差 1° 造成的亮度误差约 tanθ·1.75%（60° 时 3%，80° 时 10%），所以斜照的毂面行对法向误差很敏感


def hub_axis_prop(prop, extra_about_span_deg=0.0):
    """桨毂顶面的法向（桨系）：桨系 X（板面法向）按 compare.json 的整桨倾斜估计转过（tilt.rotation 的约定：
    先绕展向 Z 转 about_span，再绕 Y 转 about_chord）。extra_about_span_deg 给合成数据加已知误差用。"""
    g = math.radians(prop.tilt_about_chord_deg)
    a = math.radians(prop.tilt_about_span_deg + extra_about_span_deg)
    Rz = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
    Ry = np.array([[math.cos(g), 0.0, math.sin(g)], [0.0, 1.0, 0.0], [-math.sin(g), 0.0, math.cos(g)]])
    return Ry @ Rz


def hub_points(prop):
    """毂顶外环的取样点。返回 (P0 板系 N×3, sub 板系 N×5×3, n_world 毂面法向（板系，朝上）, 每点的 (r, 角度))。"""
    Rp = hub_axis_prop(prop)
    c = np.array([HUB_TOP_X_MM, HUB_CENTRE_YZ_MM[0], HUB_CENTRE_YZ_MM[1]])
    P0, sub, meta = [], [], []
    for r in HUB_RING_R_MM:
        for j in range(HUB_N_ANG):
            t = 2 * math.pi * j / HUB_N_ANG
            ts = t + np.array(HUB_ARC_OFFSETS_MM) / r
            loc = np.stack([np.zeros(len(ts)), r * np.cos(ts), r * np.sin(ts)], axis=1)
            Pp = c[None, :] + loc @ Rp.T
            Pw = Pp @ prop.T_wp[:3, :3].T + prop.T_wp[:3, 3]
            sub.append(Pw)
            P0.append(Pw[len(ts) // 2])
            meta.append((r, math.degrees(t)))
    n_world = prop.T_wp[:3, :3] @ (Rp @ np.array([1.0, 0.0, 0.0]))
    return np.array(P0), np.array(sub), n_world / np.linalg.norm(n_world), meta


def sample_hub(data, prop, surfaces, sample_fn=None):
    """毂顶外环在各段各开灯帧里的差值行，与叶面点同样的取样与剔除（看的方向与法向夹角 ≤75°、视线不穿过两叶、
    卷帘快门半亮行段）。返回 dict（P0、n、R、可见记录、半亮行记录）。"""
    P0, sub, n_w, meta = hub_points(prop)
    N = len(P0)
    tris = np.concatenate([np.concatenate([surfaces[bl].triangles_world(), surfaces[bl].triangles_world(offset_mm=4.0)])
                           for bl in ("A", "B")])
    rows = []
    vis_seg = []
    for vi, s in enumerate(data.segs):
        a_mid = s["on"][len(s["on"]) // 2]
        C = data.C(a_mid)
        Dir = C[None, :] - P0
        dist = np.linalg.norm(Dir, axis=1)
        Dir /= dist[:, None]
        front = Dir @ n_w >= MIN_COS_VIEW
        occ = ray_hits_triangles(P0, Dir, tris, np.full(N, 0.5), dist - 1.0)
        vis = front & ~occ
        vis_seg.append({"segment": vi, "visible": int(vis.sum()), "backface": int((~front).sum()), "occluded": int((front & occ).sum())})
        if not vis.any():
            continue
        flat = sub.reshape(-1, 3)
        for r in seg_samples(data, s, flat, sample_fn=sample_fn):
            dI = r["dI"].reshape(N, len(HUB_ARC_OFFSETS_MM))
            nvalid = np.sum(np.isfinite(dI), axis=1)
            with np.errstate(all="ignore"):
                m = np.nanmean(dI, axis=1)
            for p in np.nonzero(vis & (nvalid >= 3))[0]:
                rows.append((p, vi, r["frame"], float(m[p])))
    rows, part = filter_partial_rows(data, P0, rows)
    return {"P0": P0, "n": n_w, "R": Rows(rows), "meta": meta, "visibility": vis_seg,
            "partial": {k: v for k, v in part.items() if k != "ratios"}}


class Rows:
    """取样结果整理成数组：rp 面点号、rv 段号、rf 帧号、dI 差值。"""

    def __init__(self, rows):
        self.rp = np.array([r[0] for r in rows], int)
        self.rv = np.array([r[1] for r in rows], int)
        self.rf = np.array([r[2] for r in rows], int)
        self.dI = np.array([r[3] for r in rows], float)


def reflect(th, q, spec=None):
    """闪光灯与镜头几乎同位时的反射随入射角 θ 的变化：cosθ + q·sin²θ（Oren–Nayar 粗糙面模型在入射、观察同方向时的形式；
    q = 0 即朗伯）。按 q 把斜看时比朗伯亮的部分算进去（这份数据里斜看的帧明显比朗伯亮，见报告）。
    spec = (A, w_deg)（2026-10-23，已知法向标定用）：另加镜面项 A·exp(−½(θ/w)²)，与 synth 造数据用的形式相同；None 时与原来逐数相同。"""
    if spec is None:
        return np.cos(th) + q * np.sin(th) ** 2
    return np.cos(th) + q * np.sin(th) ** 2 + spec[0] * np.exp(-0.5 * (np.degrees(th) / spec[1]) ** 2)


def row_geometry(data, P0, R, o_cam, k, gains=None):
    """每行的光线方向、离轴与距离因子 g = cos_off^k·(300/d)²·段增益。"""
    L = np.zeros((len(R.rp), 3))
    g = np.zeros(len(R.rp))
    for f in np.unique(R.rf):
        m = R.rf == f
        l, d, co, _ = light_terms(P0[R.rp[m]], data.T[f], o_cam)
        L[m] = l
        g[m] = np.clip(co, 1e-3, None) ** k * (300.0 / d) ** 2
    if gains is not None:
        g = g * gains[R.rv]
    return L, g


def solve_points(data, pts, P0, R, gp, spec_deg=SPEC_DEG_DEFAULT, min_segs=3, b_prev=None):
    """逐点解 b = ρn：最小化 Σ[(ΔI − ρ·g·f(θ))/σ]²（soft-L1 稳健损失），θ 为 n 与光线夹角，f 见 reflect()，
    σ = NOISE_DI + MODEL_REL·预测值。θ 小于 spec_deg 的行（镜面高光）不用；之后相对残差超过 4 倍稳健尺度的行也不用，再解。
    gp：全局参数 dict（o、k、q、gains）。返回每点的 dict（n 板系、ρ、用到的行与段、相对残差 RMS、法向标准差）。"""
    from scipy.optimize import least_squares
    N = len(pts)
    L, g = row_geometry(data, P0, R, gp["o"], gp["k"], gp.get("gains"))
    q = gp["q"]
    spec = gp.get("spec")
    order = np.argsort(R.rp, kind="stable")
    bounds = np.searchsorted(R.rp[order], np.arange(N + 1))
    out = [None] * N
    for p in range(N):
        idx = order[bounds[p]:bounds[p + 1]]
        if len(idx) == 0 or len(np.unique(R.rv[idx])) < min_segs:
            continue
        A, yy, gg = L[idx], R.dI[idx], g[idx]
        if b_prev is not None and b_prev[p] is not None:
            b0 = np.array(b_prev[p], float)
        else:
            b0, *_ = np.linalg.lstsq(A * gg[:, None], yy, rcond=None)
            if np.linalg.norm(b0) <= 0:
                continue
        keep = np.ones(len(idx), bool)
        sol = None
        for it in range(3):
            n0 = b0 / np.linalg.norm(b0)
            th0 = np.degrees(np.arccos(np.clip(A @ n0, -1, 1)))
            keep &= th0 >= spec_deg
            if len(np.unique(R.rv[idx][keep])) < min_segs:
                sol = None
                break
            Ak, yk, gk = A[keep], yy[keep], gg[keep]

            def resid(b):
                rho = np.linalg.norm(b)
                th = np.arccos(np.clip(Ak @ (b / rho), -1, 1))
                pred = rho * gk * reflect(th, q, spec)
                return (yk - pred) / (NOISE_DI + MODEL_REL * np.abs(pred))
            sol = least_squares(resid, b0, loss="soft_l1", f_scale=2.0)
            b0 = sol.x
            rho = np.linalg.norm(b0)
            th = np.arccos(np.clip(A @ (b0 / rho), -1, 1))
            pred = rho * gg * reflect(th, q, spec)
            rel = (yy - pred) / np.maximum(pred, 1e-4)
            sc = max(1.4826 * np.median(np.abs(rel[keep])), 0.02)
            new = keep & (np.abs(rel) < 4 * sc)
            if np.array_equal(new, keep):
                break
            keep = new
        if sol is None:
            continue
        b = sol.x
        rho = float(np.linalg.norm(b))
        n = b / rho
        th = np.arccos(np.clip(A @ n, -1, 1))
        pred = rho * gg * reflect(th, q, spec)
        rel = (yy - pred) / np.maximum(pred, 1e-4)
        J = sol.jac
        try:
            s2 = float(np.sum(sol.fun ** 2) / max(1, len(sol.fun) - 3))
            cov = np.linalg.inv(J.T @ J) * s2
            P_t = np.eye(3) - np.outer(n, n)
            sd_n = float(np.degrees(np.sqrt(max(np.trace(P_t @ cov @ P_t), 0) / 2) / rho))
            cond = float(np.linalg.cond(J))
        except np.linalg.LinAlgError:
            sd_n, cond = None, None
        out[p] = {"n": n, "rho": rho, "b": b, "rows": int(keep.sum()), "rows_all": int(len(idx)),
                  "segs": int(len(np.unique(R.rv[idx][keep]))), "segs_list": sorted(set(int(v) for v in R.rv[idx][keep])),
                  "resid_rel_rms": float(np.sqrt(np.mean(rel[keep] ** 2))), "sd_n_deg": sd_n, "cond": cond,
                  "idx": idx, "keep": keep, "rel": rel, "theta_deg": np.degrees(th)}
    return out


def rot_axis(axis, deg):
    """绕单位轴 axis 转 deg 度的旋转矩阵（Rodrigues）。"""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    t = math.radians(deg)
    Kx = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(t) * Kx + (1 - math.cos(t)) * Kx @ Kx


def station_tilts(prop, pts, normals):
    """各站各叶积分后的整体倾斜（integrate_station 的 tilt_removed_deg）；normals：每个面点的板系法向（N×3），没解出的为 None。"""
    out = {}
    for key in prop.st:
        idx = [i for i, p in enumerate(pts) if p[0] == key]
        ig = integrate_station(prop, key, [None if normals[i] is None else {"n": normals[i]} for i in idx])
        if ig.get("h_lete") is not None:
            out[key] = ig["tilt_removed_deg"]
    return out


def sym_rotation(prop, pts, normals):
    """两叶对称约束：求一个绕桨系展向轴（板系里 T_wp 的第 3 列）的整体转角 δ（度），把所有叶面法向转 δ 后，
    同站两叶的整体倾斜之差（A − B）的中位为 0。世界系里绕展向的整体转动在两叶的截面坐标里正负相反（B 叶横向取反），
    所以它只改两叶之差、几乎不改两叶之和。δ 用数值求：转 0° 与 1° 各积分一次，取两叶之差对 δ 的斜率中位。
    返回 (δ, 记录)。"""
    axis = prop.T_wp[:3, 2]
    t0 = station_tilts(prop, pts, normals)
    R1 = rot_axis(axis, 1.0)
    t1 = station_tilts(prop, pts, [None if n is None else R1 @ n for n in normals])
    d0, sl = [], []
    for rr in STATIONS:
        a, b = (rr, "A"), (rr, "B")
        if a in t0 and b in t0 and a in t1 and b in t1:
            d0.append(t0[a] - t0[b])
            sl.append((t1[a] - t1[b]) - (t0[a] - t0[b]))
    if not d0:
        return 0.0, {"n": 0}
    s = float(np.median(sl))
    delta = -float(np.median(d0)) / s if abs(s) > 1e-6 else 0.0
    tA = [v for k, v in t0.items() if k[1] == "A"]
    tB = [v for k, v in t0.items() if k[1] == "B"]
    return delta, {"n": len(d0), "diff_median_deg": float(np.median(d0)), "slope": s,
                   "tilt_A_median_deg": float(np.median(tA)) if tA else None, "tilt_B_median_deg": float(np.median(tB)) if tB else None}


def fit_globals(data, pts, P0, R, gp0, fit_gains=False, iters=10, spec_deg=SPEC_DEG_DEFAULT, log=print, fit_o=True,
                prop=None, hub=None, sym=False):
    """交替：逐点解法向 ↔ 在各点法向、ρ 固定时用全部行拟合全局参数（k、q、闪光灯位置 x、y，可选各段增益，增益几何平均固定为 1）。
    hub（--hub-weight）：桨毂顶面的取样（dict：P0、n 已知法向、R 行、weight），这些行按已知法向加进全局参数的拟合；
      每个毂面点的 ρ 在每次求残差时按最小二乘消去，所以毂面只约束各段之间的相对亮度（相当于每次开灯的亮度参照）。
    sym（--sym）：两叶对称约束。每次逐点解完，把全部叶面法向绕展向整体转 δ（sym_rotation，使同站两叶倾斜之差的中位为 0），
      再用转过的法向拟合全局参数；下一次逐点求解从转过的值出发。相当于对“两叶倾斜之差”加无穷大权重的惩罚，只定一个自由度。"""
    from scipy.optimize import least_squares
    gp = {"o": np.array(gp0["o"], float), "k": float(gp0["k"]), "q": float(gp0["q"]),
          "gains": np.ones(len(data.segs)) if fit_gains else None}
    b_prev = None
    hist = []
    for it in range(iters):
        res = solve_points(data, pts, P0, R, gp, spec_deg=spec_deg, b_prev=b_prev)
        b_prev = [r["b"] if r is not None else None for r in res]
        use = np.zeros(len(R.rp), bool)
        rho = np.zeros(len(pts))
        nn = np.zeros((len(pts), 3))
        for p, r in enumerate(res):
            if r is None:
                continue
            use[r["idx"][r["keep"]]] = True
            rho[p] = r["rho"]
            nn[p] = r["n"]
        sym_rec = None
        if sym:
            delta, sym_rec = sym_rotation(prop, pts, [r["n"] if r is not None else None for r in res])
            Rd = rot_axis(prop.T_wp[:3, 2], delta)
            nn = nn @ Rd.T
            b_prev = [None if b is None else Rd @ b for b in b_prev]
            sym_rec["delta_deg"] = delta
        hub_resid = None
        if hub is not None:
            hR = hub["R"]
            hw = math.sqrt(hub["weight"])

            def hub_resid(k, q, o, gains):
                L, g = row_geometry(data, hub["P0"], hR, o, k, gains)
                cth = np.clip(L @ hub["n"], -1, 1)
                m = g * reflect(np.arccos(cth), q)
                ok = (np.degrees(np.arccos(cth)) >= spec_deg) & (np.degrees(np.arccos(cth)) <= (HUB_MAX_THETA_DEG or 180.0))
                num = np.bincount(hR.rp[ok], (hR.dI * m)[ok], minlength=len(hub["P0"]))
                den = np.bincount(hR.rp[ok], (m * m)[ok], minlength=len(hub["P0"]))
                rh = np.where(den > 0, num / np.maximum(den, 1e-12), 0.0)
                pred = rh[hR.rp] * m
                return hw * ((hR.dI - pred) / (NOISE_DI + MODEL_REL * np.abs(pred)))[ok]
        x0 = [gp["k"], gp["q"]] + ([gp["o"][0], gp["o"][1]] if fit_o else []) + (list(np.log(gp["gains"][1:])) if fit_gains else [])

        def unpack(x):
            k, q = x[0], x[1]
            o = np.array([x[2], x[3], 0.0]) if fit_o else gp["o"]
            gains = None
            if fit_gains:
                lg = np.concatenate([[0.0], x[(4 if fit_o else 2):]])
                lg -= lg.mean()
                gains = np.exp(lg)
            return k, q, o, gains

        def resid(x):
            k, q, o, gains = unpack(x)
            L, g = row_geometry(data, P0, R, o, k, gains)
            th = np.arccos(np.clip(np.sum(L * nn[R.rp], axis=1), -1, 1))
            pred = rho[R.rp] * g * reflect(th, q)
            r_ = ((R.dI - pred) / (NOISE_DI + MODEL_REL * np.abs(pred)))[use]
            if hub_resid is not None:
                r_ = np.concatenate([r_, hub_resid(k, q, o, gains)])
            return r_
        sol = least_squares(resid, np.array(x0, float), loss="soft_l1", f_scale=2.0)
        k, q, o, gains = unpack(sol.x)
        gp = {"o": o, "k": float(k), "q": float(q), "gains": gains}
        cost = float(np.median(np.abs(sol.fun)))
        rec = {"k": float(k), "q": float(q), "o": o.tolist(), "median_abs_resid_sigma": cost,
               "gains": None if gains is None else gains.tolist()}
        extra = ""
        if hub_resid is not None:
            nb = int(use.sum())
            hr_ = sol.fun[nb:] / math.sqrt(hub["weight"])
            rec["blade_median_abs_resid_sigma"] = float(np.median(np.abs(sol.fun[:nb])))
            rec["hub_median_abs_resid_sigma"] = float(np.median(np.abs(hr_))) if len(hr_) else None
            rec["hub_rows"] = int(len(hr_))
            extra += f"，叶面行残差中位 {rec['blade_median_abs_resid_sigma']:.2f} σ，毂面 {len(hr_)} 行残差中位 {rec['hub_median_abs_resid_sigma']:.2f} σ"
        if sym_rec is not None:
            rec["sym"] = sym_rec
            extra += (f"，对称约束：转前两叶倾斜中位 A {sym_rec.get('tilt_A_median_deg', float('nan')):+.2f}° / "
                      f"B {sym_rec.get('tilt_B_median_deg', float('nan')):+.2f}°，绕展向转 {sym_rec['delta_deg']:+.2f}°")
        hist.append(rec)
        log(f"    全局参数第 {it + 1} 次：k {k:.2f}，q {q:.3f}，闪光灯 ({o[0]:.1f}, {o[1]:.1f}) mm，残差中位 {cost:.2f} σ" + extra
            + ("" if gains is None else f"，段增益 {np.round(gains, 2).tolist()}"))
    return gp, hist



def integrate_station(prop, key, sol_list, s_grid=S_GRID, min_valid=8):
    """一站：法向（板系）→ 截面里的斜率 dh/dx（h 朝外为正，x 沿弦从前缘到后缘，mm/mm）→ 从后缘（h=0）往前缘积分，得 h_te。
    缺的点按相邻点线性插值；有效点少于 min_valid 不积分。
    整体倾斜定不准（见报告：各段增益与整体转动几乎可以互相抵消，法向整体可偏 5° 以上），所以另给 h_lete：
    把前 3 个点线性外推到前缘（s = 0），减去过前缘、后缘的直线，使前缘、后缘都在弦线上。h_lete 只差一个线性项，
    凹深、凹面积、偏离直线这几个量对线性项不敏感，用它算；也用它更新下一遍的面形。
    sd_h：每个点的高度标准差（各点法向标准差按独立误差沿弦向累加，从后缘起算）。"""
    u = prop.chord_dir(key)
    nout = prop.out_normal(key)
    c = prop.st[key]["c"]
    slopes = np.full(len(s_grid), np.nan)
    sd_sl = np.full(len(s_grid), np.nan)
    for i, r in enumerate(sol_list):
        if r is None:
            continue
        n_prop = prop.world_vec_to_prop(r["n"])[0]
        nsec = prop.vec_prop_to_sec(key, n_prop)[0][:2]
        den = float(nsec @ nout)
        if den <= 0.2:
            continue
        slopes[i] = -float(nsec @ u) / den
        if r.get("sd_n_deg") is not None:
            sd_sl[i] = math.radians(r["sd_n_deg"]) / den ** 2
    ok = np.isfinite(slopes)
    if ok.sum() < min_valid:
        return {"valid": int(ok.sum()), "h": None, "h_lete": None, "slopes": slopes.tolist()}
    sl = np.interp(s_grid, s_grid[ok], slopes[ok])
    ssd = np.interp(s_grid, s_grid[ok & np.isfinite(sd_sl)], sd_sl[ok & np.isfinite(sd_sl)]) if np.isfinite(sd_sl).any() else np.zeros(len(s_grid))
    xs = np.concatenate([s_grid, [1.0]]) * c
    sl_ext = np.concatenate([sl, [sl[-1]]])
    h = np.zeros(len(xs))
    var = np.zeros(len(xs))
    sd_ext = np.concatenate([ssd, [ssd[-1]]])
    for i in range(len(xs) - 2, -1, -1):
        dx = xs[i + 1] - xs[i]
        h[i] = h[i + 1] - 0.5 * (sl_ext[i] + sl_ext[i + 1]) * dx
        var[i] = var[i + 1] + (sd_ext[i] * dx) ** 2
    h_te = h[:-1]
    # 前缘：前 3 个点线性外推到 s = 0
    cf = np.polyfit(xs[:3], h_te[:3], 1)
    h0 = float(np.polyval(cf, 0.0))
    h_lete = h_te - h0 * (1.0 - s_grid)
    return {"valid": int(ok.sum()), "slopes": slopes.tolist(), "slopes_filled": sl.tolist(), "h": h_te.tolist(),
            "h_lete": h_lete.tolist(), "h_le_extrap_mm": h0, "sd_h": np.sqrt(var[:-1]).tolist(),
            "tilt_removed_deg": float(math.degrees(math.atan(h0 / c)))}


def upper_hull_gap(x, h):
    """朝外一侧（h 大的一侧）的凸包减去 h；凹的地方为正。"""
    hull = []
    for p in zip(x, h):
        while len(hull) >= 2 and (hull[-1][0] - hull[-2][0]) * (p[1] - hull[-2][1]) - (hull[-1][1] - hull[-2][1]) * (p[0] - hull[-2][0]) >= 0:
            hull.pop()
        hull.append(p)
    hx, hy = zip(*hull)
    return np.interp(x, hx, hy) - np.asarray(h)


def station_metrics(prop, key, h_lete, s_grid=S_GRID):
    """压力面轮廓（h_lete：前缘、后缘在弦线上）的几个量：
    concave_depth_mm  相对朝外一侧凸包的最大凹深（“凹深”，不受整体倾斜影响）；concave_area_mm2 凹进去的面积；
    max_out_mm / max_in_mm  离弦线最远（朝外为正：鼓出弦线；朝里为负：凹进弦线）；
    flat_rms_mm / flat_max_mm  x/c 0.3–0.92 偏离直线的 RMS 与最大值；flat_angle_rel_deg 那条直线相对弦线的夹角（含整体倾斜的不确定，只作参考）。"""
    c = prop.st[key]["c"]
    x = np.concatenate([[0.0], s_grid, [1.0]]) * c
    hh = np.concatenate([[0.0], np.asarray(h_lete), [0.0]])
    gap = upper_hull_gap(x, hh)
    m = (s_grid >= 0.3)
    A = np.stack([s_grid[m] * c, np.ones(m.sum())], axis=1)
    coef, *_ = np.linalg.lstsq(A, np.asarray(h_lete)[m], rcond=None)
    fitres = np.asarray(h_lete)[m] - A @ coef
    inner = slice(1, -1)
    return {"concave_depth_mm": float(np.max(gap[inner])), "concave_xc": float(s_grid[int(np.argmax(gap[inner]))]),
            "concave_area_mm2": float(np.trapz(gap, x)),
            "max_out_mm": float(np.max(hh[inner])), "max_out_xc": float(s_grid[int(np.argmax(hh[inner]))]),
            "max_in_mm": float(np.min(hh[inner])), "max_in_xc": float(s_grid[int(np.argmin(hh[inner]))]),
            "flat_rms_mm": float(np.sqrt(np.mean(fitres ** 2))), "flat_max_mm": float(np.max(np.abs(fitres))),
            "flat_angle_rel_deg": float(np.degrees(np.arctan(coef[0])))}


def classify(m, sd_h_max, tol_mm=0.10):
    """平、凹、鼓：凹深超过 max(tol, 2 倍高度标准差) 算凹；否则 x/c 0.3 以后偏离直线不超过 tol 算平底；其余算鼓（凸）。"""
    thr = max(tol_mm, 2 * sd_h_max)
    if m["concave_depth_mm"] > thr:
        return "凹"
    if m["flat_max_mm"] <= thr:
        return "平"
    return "鼓"


# ---------------------------------------------------------------- 主流程（真机与合成共用）

def run_solve(data, prop, gp0, sample_fn=None, n_iter=2, fit_global=True, fit_gains=False, log=print, heights0=None,
              spec_deg=SPEC_DEG_DEFAULT, fit_o=True, hub_weight=0.0, sym=False, hub_sample_fn=None, known_gain_fit=None):
    """取样 → （第 1 遍拟合全局参数）→ 逐点解法向 → 沿弦向积分 → 按新面形重取样、重解（共 n_iter 遍）。
    hub_weight > 0：桨毂顶面的行按这个权重加进全局参数的拟合（hub_sample_fn 给出时代替从图像取样）；sym：两叶对称约束。
    全局参数只在第 1 遍拟合，之后固定，所以这两项只通过全局参数影响结果。"""
    surfaces = {bl: ChordSurface(prop, bl, S_GRID) for bl in ("A", "B")}
    if heights0:
        for bl in ("A", "B"):
            surfaces[bl].set_heights(heights0)
    sampler = Sampler(data, prop, sample_fn=sample_fn, log=log)
    history = []
    gp = {"o": np.array(gp0["o"], float), "k": gp0["k"], "q": gp0["q"], "gains": gp0.get("gains")}
    if gp0.get("spec") is not None:       # 已知法向标定给的镜面项（--calib-known）；不带时 gp 与原来相同
        gp["spec"] = tuple(gp0["spec"])
    glob = None
    hub = None
    if hub_weight and hub_weight > 0:
        t0 = time.time()
        hub = sample_hub(data, prop, surfaces, sample_fn=hub_sample_fn)
        hub["weight"] = float(hub_weight)
        n_ax = prop.world_vec_to_prop(hub["n"])[0]
        log(f"  桨毂顶面：{len(hub['P0'])} 点（r {HUB_RING_R_MM} mm，桨系 x {HUB_TOP_X_MM} mm），{len(hub['R'].rp)} 行，"
            f"按行段去掉 {hub['partial']['rows_before'] - hub['partial']['rows_after']} 行，权重 {hub_weight}；"
            f"法向（桨系）({n_ax[0]:.5f}, {n_ax[1]:+.5f}, {n_ax[2]:+.5f})，用时 {time.time() - t0:.0f} s")
    for it in range(n_iter):
        t0 = time.time()
        pts, P0, Nrm, rows, vis = sampler.run(surfaces)
        rows, part = filter_partial_rows(data, P0, rows)
        R = Rows(rows)
        log(f"  第 {it + 1} 遍：{len(pts)} 个面点，{len(rows)} 行（点 × 开灯帧），按行段去掉 {part['rows_before'] - part['rows_after']} 行，"
            f"取样用时 {time.time() - t0:.0f} s")
        if known_gain_fit is not None and it == 0:
            # --calib-known --calib-gains prior：k、q、镜面项固定为标定值，只拟合各段比例，并以标定的“比例随仰角”规律为先验中心
            gp, glob = fit_gains_known(data, pts, P0, R, gp, known_gain_fit["law_lg"], known_gain_fit["sigma"],
                                       iters=known_gain_fit.get("iters", GLOBAL_ITERS), spec_deg=spec_deg, log=log,
                                       prop=prop, sym=sym)
        if fit_global and it == 0:
            if hub is None and not sym:
                gp, glob = fit_globals(data, pts, P0, R, gp, fit_gains=fit_gains, spec_deg=spec_deg, log=log, fit_o=fit_o,
                                       iters=GLOBAL_ITERS)
            else:
                gp, glob = fit_globals(data, pts, P0, R, gp, fit_gains=fit_gains, spec_deg=spec_deg, log=log, fit_o=fit_o,
                                       prop=prop, hub=hub, sym=sym, iters=GLOBAL_ITERS)
        res = solve_points(data, pts, P0, R, gp, spec_deg=spec_deg)
        heights, ints = {}, {}
        for key in prop.st:
            idx = [i for i, p in enumerate(pts) if p[0] == key]
            ig = integrate_station(prop, key, [res[i] for i in idx])
            ints[key] = ig
            if ig["h_lete"] is not None:
                heights[key] = np.array(ig["h_lete"])
        history.append({"pts": pts, "P0": P0, "Nrm": Nrm, "R": R, "vis": vis, "res": res, "ints": ints,
                        "heights": heights, "gp": gp, "partial": part})
        n_ok = sum(1 for r in res if r is not None)
        log(f"  第 {it + 1} 遍：解出法向 {n_ok}/{len(pts)} 点，积分出 {len(heights)}/{len(prop.st)} 站")
        for bl in ("A", "B"):
            surfaces[bl].set_heights(heights)
    if hub is not None:
        history[-1]["hub"] = hub
    return history, glob


def hub_report(data, hub, gp, spec_deg=SPEC_DEG_DEFAULT):
    """按最后的全局参数，毂面各段的相对残差（每点 ρ 按最小二乘消去）：看各段亮度比例与毂面是否一致。"""
    hR = hub["R"]
    if len(hR.rp) == 0:
        return {"rows": 0}
    L, g = row_geometry(data, hub["P0"], hR, gp["o"], gp["k"], gp.get("gains"))
    th = np.degrees(np.arccos(np.clip(L @ hub["n"], -1, 1)))
    m = g * reflect(np.radians(th), gp["q"])
    ok = (th >= spec_deg) & (th <= (HUB_MAX_THETA_DEG or 180.0))
    num = np.bincount(hR.rp[ok], (hR.dI * m)[ok], minlength=len(hub["P0"]))
    den = np.bincount(hR.rp[ok], (m * m)[ok], minlength=len(hub["P0"]))
    rh = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)
    rel = hR.dI / np.maximum(rh[hR.rp] * m, 1e-6) - 1
    segs = []
    for vi in range(len(data.segs)):
        mm = hR.rv == vi
        if not mm.any():
            continue
        mo = mm & ok
        segs.append({"segment": vi, "cell": data.segs[vi]["cell"], "rows": int(mm.sum()), "rows_used": int(mo.sum()),
                     "theta_median_deg": float(np.median(th[mm])),
                     "rel_resid_median": float(np.median(rel[mo])) if mo.any() else None,
                     "dI_median": float(np.median(hR.dI[mm]))})
    rr = rh[np.isfinite(rh)]
    return {"rows": int(len(hR.rp)), "rows_used": int(ok.sum()), "rel_resid_abs_median": float(np.median(np.abs(rel[ok]))) if ok.any() else None,
            "rho_median": float(np.median(rr)) if len(rr) else None, "rho_rel_spread": float(np.std(rr) / np.mean(rr)) if len(rr) else None,
            "weight": hub["weight"], "normal_world": hub["n"], "visibility": hub["visibility"], "partial": hub["partial"], "segments": segs}



# ---------------------------------------------------------------- PE0 参照

def load_pe0(path):
    """APC PE0 文件的逐站表（英寸）→ 每个 r/R 站的弦长、最大厚度、截面面积（mm、mm²）与三种桨叶角（度）。"""
    rows, started = [], False
    for line in Path(path).read_text(errors="ignore").splitlines():
        if "STATION" in line and "CHORD" in line:
            started = True
            continue
        if started:
            v = line.split()
            if len(v) == 14:
                try:
                    rows.append([float(x) for x in v])
                except ValueError:
                    pass
    A = np.array(rows)
    Rin = float(A[-1, 0])
    out = {}
    for rr in STATIONS:
        x = rr * Rin
        col = lambda j: float(np.interp(x, A[:, 0], A[:, j]))
        b = lambda p: math.degrees(math.atan(p / (2 * math.pi * x)))
        out[rr] = {"c_mm": col(1) * 25.4, "t_mm": col(9) * 25.4, "tc": col(7), "area_mm2": col(10) * 645.16,
                   "beta_quoted": b(col(2)), "beta_lete": b(col(3)), "beta_prather": b(col(4))}
        o = out[rr]
        o["d_beta_lete_minus_quoted"] = o["beta_lete"] - o["beta_quoted"]
        o["flat_bottom"] = abs(o["beta_prather"] - o["beta_quoted"]) < 0.2
        # 平底时压力面在弦线外鼓出的最大量（前缘抬高）：c·sin(β_LE-TE − β_quoted)
        o["nose_rise_mm"] = o["c_mm"] * math.sin(math.radians(o["d_beta_lete_minus_quoted"]))
    return out


# ---------------------------------------------------------------- 合成数据

S_GRID_FINE = np.round(np.arange(0.02, 0.981, 0.02), 3)


def h_true_profile(case, c, depth=0.5, tc=0.10, s=None):
    """合成用的压力面轮廓（离弦线，朝外为正，mm），s 在 S_GRID_FINE 上。
    concave：凹进弦线，h = −depth·sin(πs)（默认中间凹 0.5 mm，与原来相同；--concave-depth-mm 可改）；
    flat：平底（PE0 的平底形状）：x/c 0.25 以后是一条直线，前缘一段是抛物线，最高 H = c·tan(1.22°)·0.75（约 0.37 mm）；
    convex（2026-10-23）：凸面朝上时的吸力面，Clark Y 上表面离前后缘连线的高度，按厚度比 tc 缩放（见 clark_y_upper）。"""
    s = S_GRID_FINE if s is None else np.asarray(s, float)
    if case == "concave":
        return -depth * np.sin(np.pi * s)
    if case == "convex":
        return c * clark_y_upper(s, tc)
    if case == "flat":
        sn = 0.25
        H = c * math.tan(math.radians(1.22)) * (1 - sn)
        return np.where(s >= sn, H * (1 - s) / (1 - sn), H * (1 - (1 - s / sn) ** 2))
    raise ValueError(case)


class SynthTruth:
    """已知面形的合成取样：取样点沿视线与真实面相交，按真实法向、闪光灯模型（含镜面高光、各段增益）算亮度，
    再加噪声（每张开灯帧、关灯帧各自独立）与每段每点 rel_err 的乘性误差（与真机拟合后的残差同量级）。"""

    def __init__(self, data, prop, case, gp, rho=0.09, spec=(0.3, 5.0), noise=0.001, rel_err=0.05, seed=0,
                 brdf="model", err_mode="random", depth=0.5, tc=0.10, bounds=False):
        """brdf：model 与求解用的反射模型相同；minnaert 用 cos^0.7（求解用的模型族表示不了，检验模型不符时的影响）。
        err_mode：random 每段每点独立的乘性误差；smooth 每段一个随画面位置平滑变化的乘性误差（一次加二次项，幅度 rel_err），
        模拟光束形状、暗角之类与画面位置有关的误差。"""
        self.data, self.prop, self.gp = data, prop, gp
        self.rho, self.spec, self.noise, self.rel_err = rho, spec, noise, rel_err
        self.brdf, self.err_mode = brdf, err_mode
        self.bounds = bounds          # True：投到画面（1920×1080）以外的取样为 nan（合成场景 scene 用；原来的合成不判断）
        self.rng = np.random.default_rng(seed)
        self.surf = {}
        for bl in ("A", "B"):
            sf = ChordSurface(prop, bl, S_GRID_FINE)
            sf.h = np.array([h_true_profile(case, prop.st[(rr, bl)]["c"], depth=depth, tc=tc) for rr in STATIONS])
            self.surf[bl] = sf
        self.on = {a: vi for vi, s in enumerate(data.segs) for a in s["on"]}
        self.seg_of = {i: vi for vi, s in enumerate(data.segs) for i in s["on"] + s["off_before"] + s["off_after"]}
        self._err = {}

    def truth_heights(self):
        return {(rr, bl): np.interp(S_GRID, S_GRID_FINE, self.surf[bl].h[i]) for bl in ("A", "B") for i, rr in enumerate(STATIONS)}

    def locate(self, X):
        P = (X - self.prop.T_wp[:3, 3]) @ self.prop.T_wp[:3, :3]
        bl = np.where(P[:, 2] >= 0, "A", "B")
        r = np.abs(P[:, 2])
        s = np.zeros(len(X))
        for b in ("A", "B"):
            m = bl == b
            if not m.any():
                continue
            sf = self.surf[b]
            p = sf.params(r[m])
            beta = np.radians(p["beta"])
            u = np.stack([np.sin(beta), self.prop.slope_sign * np.cos(beta)], axis=1)
            sec = np.stack([P[m, 0], Prop.sign(b) * P[m, 1]], axis=1)
            le = np.stack([p["x_mid"], p["y_mid"]], axis=1) - 0.5 * p["c"][:, None] * u
            s[m] = np.sum((sec - le) * u, axis=1) / p["c"]
        return bl, r, s

    def surface(self, bl, r, s):
        S = np.zeros((len(r), 3))
        N = np.zeros((len(r), 3))
        for b in ("A", "B"):
            m = bl == b
            if m.any():
                S[m] = self.surf[b].point_world(r[m], s[m])
                N[m] = self.surf[b].normal_world(r[m], s[m])
        return S, N

    def sample(self, i, Pw, T, K):
        vi = self.seg_of[i]
        if i not in self.on:
            return self.rng.normal(0, self.noise, len(Pw))
        C = -T[:3, :3].T @ T[:3, 3]
        dr = Pw - C
        dr /= np.linalg.norm(dr, axis=1)[:, None]
        X = Pw.copy()
        for _ in range(6):
            bl, r, s = self.locate(X)
            S, N = self.surface(bl, r, np.clip(s, 0.0, 1.0))
            delta = np.sum((X - S) * N, axis=1)
            X = X - (delta / np.sum(dr * N, axis=1))[:, None] * dr
        bl, r, s = self.locate(X)
        S, N = self.surface(bl, r, np.clip(s, 0.0, 1.0))
        gp = self.gp
        l, d, co, _ = light_terms(X, T, gp["o"])
        th = np.arccos(np.clip(np.sum(N * l, axis=1), -1, 1))
        g = np.clip(co, 1e-3, None) ** gp["k"] * (300.0 / d) ** 2 * (gp["gains"][vi] if gp.get("gains") is not None else 1.0)
        base = reflect(th, gp["q"]) if self.brdf == "model" else np.clip(np.cos(th), 0, None) ** 0.7
        f = base + self.spec[0] * np.exp(-0.5 * (np.degrees(th) / self.spec[1]) ** 2)
        if self.err_mode == "smooth":
            if vi not in self._err:
                self._err[vi] = self.rng.normal(0, self.rel_err, 3)
            uv, _ = project(X, T, K)
            un, vn = (uv[:, 0] - 960) / 960, (uv[:, 1] - 540) / 960
            a, b_, c_ = self._err[vi]
            err = a * un + b_ * vn + c_ * (un ** 2 + vn ** 2 - 0.3)
            key = None
        else:
            key = (vi, len(Pw), round(float(Pw[:, 0].sum()), 3))
            if key not in self._err:
                self._err[key] = self.rng.normal(0, self.rel_err, len(Pw))
            err = self._err[key]
        val = self.rho * g * np.where(th < math.pi / 2, f, 0.0) * (1 + err)
        out = val + self.rng.normal(0, self.noise, len(Pw))
        out[(s < 0) | (s > 1)] = np.nan
        if self.bounds:
            uv, zc = project(X, T, K)
            out[(uv[:, 0] < 1) | (uv[:, 0] > 1918) | (uv[:, 1] < 1) | (uv[:, 1] > 1078) | (zc <= 1.0)] = np.nan
        return out

    def sample_hub(self, i, Pw, T, K, hub_err_deg=0.0):
        """桨毂顶面的合成取样：取样点就在毂面上（平面），法向为 hub_axis_prop 再绕展向多转 hub_err_deg（求解时不知道这个误差），
        亮度模型、高光、噪声与每段每点乘性误差与叶面相同。"""
        vi = self.seg_of[i]
        if i not in self.on:
            return self.rng.normal(0, self.noise, len(Pw))
        n = self.prop.T_wp[:3, :3] @ (hub_axis_prop(self.prop, hub_err_deg) @ np.array([1.0, 0.0, 0.0]))
        gp = self.gp
        l, d, co, _ = light_terms(Pw, T, gp["o"])
        th = np.arccos(np.clip(l @ n, -1, 1))
        g = np.clip(co, 1e-3, None) ** gp["k"] * (300.0 / d) ** 2 * (gp["gains"][vi] if gp.get("gains") is not None else 1.0)
        base = reflect(th, gp["q"]) if self.brdf == "model" else np.clip(np.cos(th), 0, None) ** 0.7
        f = base + self.spec[0] * np.exp(-0.5 * (np.degrees(th) / self.spec[1]) ** 2)
        if self.err_mode == "smooth":
            if vi not in self._err:
                self._err[vi] = self.rng.normal(0, self.rel_err, 3)
            uv, _ = project(Pw, T, K)
            un, vn = (uv[:, 0] - 960) / 960, (uv[:, 1] - 540) / 960
            a, b_, c_ = self._err[vi]
            err = a * un + b_ * vn + c_ * (un ** 2 + vn ** 2 - 0.3)
        else:
            key = ("hub", vi, len(Pw), round(float(Pw[:, 0].sum()), 3))
            if key not in self._err:
                self._err[key] = self.rng.normal(0, self.rel_err, len(Pw))
            err = self._err[key]
        val = self.rho * g * np.where(th < math.pi / 2, f, 0.0) * (1 + err)
        return val + self.rng.normal(0, self.noise, len(Pw))


# ---------------------------------------------------------------- 已知法向标定（calib-known，2026-10-23）
#
# 做法（Andy 10-13 定）：同一支桨凸面（吸力面）朝上带闪光灯采一次，凸面形状由外包轮廓法给出（流水线 --contours-out 写的
# sections_contours.json），把它当已知法向，标定亮度模型里原来按桨本身估的量：k、q、各段比例随仰角的规律（10-13 补记：
# 比例随仰角每 10° 降约 6%，是模型的系统误差被比例吸收；这里建成仰角的函数，不再逐段自由），可选镜面项（强度 A、宽度 w）。
# 标定结果存 JSON，solve --calib-known 读入后把这些量固定，只解法向与逐点反射率。

# Clark Y（NACA 报告的经典表值，x、y 都是弦长的分数）；只给合成数据造凸面用
CLARK_Y_X = np.array([0, 1.25, 2.5, 5, 7.5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]) / 100.0
CLARK_Y_UP = np.array([3.50, 5.45, 6.50, 7.90, 8.85, 9.60, 10.69, 11.36, 11.70, 11.40, 10.52, 9.15, 7.35, 5.22, 2.80, 1.49, 0.12]) / 100.0
CLARK_Y_LO = np.array([3.50, 1.93, 1.47, 0.93, 0.63, 0.42, 0.15, 0.03, 0, 0, 0, 0, 0, 0, 0, 0, 0]) / 100.0
CLARK_Y_TC = 0.117
LAW_REF_DEG = 45.0           # 比例随仰角的规律：log s = Σ a_i·t^i，t = (仰角 − 45°)/10°；a_1 = ln 0.94 即每 10° 降 6%
LAW_PER_DEG = 10.0


def _clark_y_rel(s, side):
    """Clark Y 上表面（side=up，朝外为正）或下表面（side=lo，朝里为正）离前后缘连线的距离，弦长的分数，厚度比 0.117。
    在 √x 坐标上做三次样条（前缘圆头处也光滑）；后缘取上下表面的中点，使两面在后缘都回到 0。"""
    from scipy.interpolate import CubicSpline
    s = np.clip(np.asarray(s, float), 0.0, 1.0)
    te = 0.5 * (CLARK_Y_UP[-1] + CLARK_Y_LO[-1])
    chord = CLARK_Y_UP[0] + (te - CLARK_Y_UP[0]) * CLARK_Y_X
    ys = (CLARK_Y_UP - chord) if side == "up" else (chord - CLARK_Y_LO)
    ys = ys - ys[-1] * CLARK_Y_X
    return CubicSpline(np.sqrt(CLARK_Y_X), ys)(np.sqrt(s))


def clark_y_upper(s, tc=0.10):
    """凸面朝上时吸力面离前后缘连线的高度（弦长的分数，朝外为正），Clark Y 上表面按厚度比 tc/0.117 缩放。"""
    return _clark_y_rel(s, "up") * (tc / CLARK_Y_TC)


def clark_y_lower(s, tc=0.10):
    return _clark_y_rel(s, "lo") * (tc / CLARK_Y_TC)


def seg_elevations(data, prop):
    """各段的仰角（度）：这段中间那张开灯帧的镜头相对桨毂（桨系 x 15 mm 处）在板面以上的仰角，与 visibility_report 的 elev_deg 相同。"""
    hub = prop.T_wp[:3, :3] @ np.array([15.0, 0, 0]) + prop.T_wp[:3, 3]
    out = []
    for s in data.segs:
        a = s["on"][len(s["on"]) // 2]
        v = data.C(a) - hub
        out.append(math.degrees(math.atan2(v[2], math.hypot(v[0], v[1]))))
    return np.array(out)


def law_log_gains(coef, elev):
    """比例随仰角的规律（对数）：Σ coef[i]·t^(i+1)，t = (仰角 − LAW_REF_DEG)/LAW_PER_DEG。没有常数项（整体亮度与逐点反射率不可分）。"""
    t = (np.asarray(elev, float) - LAW_REF_DEG) / LAW_PER_DEG
    return sum(float(c) * t ** (i + 1) for i, c in enumerate(coef)) + 0.0 * t


def law_gains(coef, elev):
    lg = law_log_gains(coef, elev)
    return np.exp(lg - np.mean(lg))


def known_surfaces_from_contours(prop, path, fit="poly", err_deg=0.0, err_mode="sys", seed=0, log=print):
    """凸面朝上那次采集的已知面形：sections_contours.json（流水线 --contours-out）里每站每叶的外包轮廓（截面坐标：沿推力轴 x、
    横向 y，B 叶横向已取反）与弦线两端点 chord_<叶>。取轮廓在弦线朝外一侧（朝相机）的点当凸面，按到弦线的高度 h(s) 拟合
    h = a0(√s − s⁴) + a1(s − s⁴) + a2(s² − s⁴) + a3(s³ − s⁴)（前后缘为 0，前缘按 √s 变化，形式同 NACA 厚度公式），
    fit=interp 时改为直接线性插值。桨系与弦线（弦长、桨叶角、弦中点）换成轮廓文件的，结果放在 prop 的拷贝里。
    err_deg：模拟轮廓不准，各站桨叶角加 err_deg（sys：两叶各站同号同值；random：各站各叶独立正态，标准差 err_deg），
    面形跟着弦线一起转（位置与法向都变）。返回 (prop_k, surfaces, 记录, 缺轮廓的站叶集合)。"""
    import copy
    d = json.loads(Path(path).read_text())
    pk = copy.deepcopy(prop)
    pk.T_pw = np.array(d["T_prop_from_world"], float)
    pk.T_wp = np.linalg.inv(pk.T_pw)
    pk.R = float(d["R_mm"])
    rows = d["rows"]
    rng = np.random.default_rng(seed)
    rec, heights, missing = {}, {}, set()
    for key in sorted(pk.st):
        rr, bl = key
        st = pk.st[key]
        st["r_mm"] = min(rr * pk.R, pk.R - 0.25)
        cand = [r for r in rows if abs(float(r["r_R"]) - rr) < 1e-3 and r.get(f"chord_{bl}") is not None
                and r.get(f"contour_{bl}") is not None]
        name = f"{rr:.2f}{bl}"
        if not cand:
            missing.add(key)
            rec[name] = {"missing": True}
            continue
        r = cand[0]
        P, Q = np.array(r[f"chord_{bl}"][0], float), np.array(r[f"chord_{bl}"][1], float)
        uv = np.array(r[f"contour_{bl}"], float)
        c = float(np.linalg.norm(Q - P))
        u = (Q - P) / c
        if pk.slope_sign * u[1] < 0:
            P, Q, u = Q, P, -u
        n = np.array([-u[1], u[0]])
        n = n if n[0] > 0 else -n
        rel = uv - P
        ss, hh = rel @ u / c, rel @ n
        m = (hh > 0) & (ss > 0.0) & (ss < 1.0)
        ss, hh = ss[m], hh[m]
        o_ = np.argsort(ss)
        ss, hh = ss[o_], hh[o_]
        if len(ss) < 6:
            missing.add(key)
            rec[name] = {"missing": True, "upper_points": int(len(ss))}
            continue
        if fit == "interp":
            hf = np.interp(S_GRID_FINE, np.concatenate([[0.0], ss, [1.0]]), np.concatenate([[0.0], hh, [0.0]]))
            fit_rms = 0.0
        else:
            def basis(x):
                x = np.asarray(x, float)
                return np.stack([np.sqrt(x) - x ** 4, x - x ** 4, x ** 2 - x ** 4, x ** 3 - x ** 4], axis=1)
            coef, *_ = np.linalg.lstsq(basis(ss), hh, rcond=None)
            fit_rms = float(np.sqrt(np.mean((basis(ss) @ coef - hh) ** 2)))
            hf = basis(S_GRID_FINE) @ coef
        dbeta = 0.0
        if err_deg:
            dbeta = float(err_deg) if err_mode == "sys" else float(rng.normal(0.0, err_deg))
        mid = 0.5 * (P + Q)
        beta = math.degrees(math.atan2(u[0], pk.slope_sign * u[1]))
        st.update({"c": c, "beta": beta + dbeta, "x_mid": float(mid[0]), "y_mid": float(mid[1])})
        heights[key] = hf
        rec[name] = {"c_mm": c, "beta_deg": beta, "beta_err_added_deg": dbeta, "x_mid_mm": float(mid[0]), "y_mid_mm": float(mid[1]),
                     "upper_points": int(len(ss)), "fit_rms_mm": fit_rms, "h_max_mm": float(np.max(hf))}
    surfaces = {}
    for bl in ("A", "B"):
        sf = ChordSurface(pk, bl, S_GRID_FINE)
        for i, rr in enumerate(STATIONS):
            if (rr, bl) in heights:
                sf.h[i] = heights[(rr, bl)]
        surfaces[bl] = sf
    if missing:
        log(f"  缺轮廓的站叶（不参与标定）：{sorted(f'{k[0]:.2f}{k[1]}' for k in missing)}")
    return pk, surfaces, rec, missing


def fit_known(data, P0, Nrm, R, o, seg_el, gains="law", law_order=1, spec="fit", fit_o=False, spec_deg=SPEC_DEG_DEFAULT,
              train=None, min_segs=3, x0=None):
    """法向已知（Nrm，板系）时拟合亮度模型 ΔI = ρ_点·s_段·cos^k(离轴角)·(300/d)²·(cosθ + q·sin²θ [+ A·exp(−½(θ/w)²)])。
    每点的 ρ 在每次求残差时按最小二乘消去。gains：free 各段比例自由（几何平均为 1），law 按仰角规律（law_order 项）；
    spec：off 不要镜面项，fit 拟合 A 与 w；fit_o：闪光灯位置 x、y 也拟合。θ < spec_deg 的行不用（与 solve 相同），
    每点至少 min_segs 段。train：只用这些行（留出检验用）。残差与权重与 fit_globals 相同（σ = NOISE_DI + MODEL_REL·预测值，soft-L1）。
    返回 dict（参数、近似标准差、各段比例、残差统计；下划线开头的键是内部量，写 JSON 前去掉）。"""
    from scipy.optimize import least_squares
    nv = len(data.segs)
    npt = len(P0)
    n_rows = len(R.rp)
    t_el = (np.asarray(seg_el, float) - LAW_REF_DEG) / LAW_PER_DEG

    def geom(o_):
        L = np.zeros((n_rows, 3))
        d = np.zeros(n_rows)
        co = np.zeros(n_rows)
        for f in np.unique(R.rf):
            m = R.rf == f
            l, dd, cc, _ = light_terms(P0[R.rp[m]], data.T[f], o_)
            L[m], d[m], co[m] = l, dd, cc
        th = np.arccos(np.clip(np.sum(L * Nrm[R.rp], axis=1), -1, 1))
        return th, np.log(np.clip(co, 1e-3, None)), 2 * np.log(300.0 / d)
    o = np.asarray(o, float)
    th0, lco0, ld0 = geom(o)
    base = np.isfinite(R.dI) & (np.degrees(th0) >= spec_deg) & (np.degrees(th0) < 88.0)
    if train is not None:
        base &= train
    pairs = np.unique(np.stack([R.rp[base], R.rv[base]], axis=1), axis=0)
    segs_per = np.bincount(pairs[:, 0], minlength=npt) if len(pairs) else np.zeros(npt, int)
    use = base & (segs_per[R.rp] >= min_segs)
    names, x, lo, hi = ["k", "q"], [3.0, 0.1], [0.0, -0.5], [12.0, 2.0]
    if spec == "fit":
        names += ["spec_A", "spec_log_w"]
        x += [0.2, math.log(5.0)]
        lo += [-1.0, math.log(1.5)]
        hi += [5.0, math.log(30.0)]
    if fit_o:
        names += ["o_x", "o_y"]
        x += [float(o[0]), float(o[1])]
        lo += [float(o[0]) - 60, float(o[1]) - 60]
        hi += [float(o[0]) + 60, float(o[1]) + 60]
    if gains == "free":
        names += [f"lg{v}" for v in range(1, nv)]
        x += [0.0] * (nv - 1)
        lo += [-2.0] * (nv - 1)
        hi += [2.0] * (nv - 1)
    elif gains == "law":
        names += [f"law{i + 1}" for i in range(law_order)]
        x += [0.0] * law_order
        lo += [-2.0] * law_order
        hi += [2.0] * law_order
    if x0 is not None:
        x = list(np.clip(x0, lo, hi))
    ix = {n_: i for i, n_ in enumerate(names)}

    def unpack(xv):
        k, q = xv[0], xv[1]
        sp = (xv[ix["spec_A"]], math.exp(xv[ix["spec_log_w"]])) if spec == "fit" else None
        o_ = np.array([xv[ix["o_x"]], xv[ix["o_y"]], 0.0]) if fit_o else o
        if gains == "free":
            lg = np.concatenate([[0.0], xv[ix["lg1"]:ix["lg1"] + nv - 1]])
            lg = lg - lg.mean()
        elif gains == "law":
            lg = law_log_gains(xv[ix["law1"]:ix["law1"] + law_order], seg_el)
            lg = lg - lg.mean()
        else:
            lg = np.zeros(nv)
        return k, q, sp, o_, lg

    def model(xv):
        k, q, sp, o_, lg = unpack(xv)
        if fit_o:
            th, lco, ld = geom(o_)
        else:
            th, lco, ld = th0, lco0, ld0
        return np.exp(k * lco + ld + lg[R.rv]) * reflect(th, q, sp)

    def rho_of(m, mask):
        num = np.bincount(R.rp[mask], (R.dI * m)[mask], minlength=npt)
        den = np.bincount(R.rp[mask], (m * m)[mask], minlength=npt)
        return np.where(den > 0, num / np.maximum(den, 1e-30), np.nan)

    def resid(xv):
        m = model(xv)
        rho = rho_of(m, use)
        pred = rho[R.rp] * m
        return ((R.dI - pred) / (NOISE_DI + MODEL_REL * np.abs(pred)))[use]
    sol = least_squares(resid, np.array(x, float), bounds=(np.array(lo), np.array(hi)), loss="soft_l1", f_scale=2.0, x_scale="jac")
    xv = sol.x
    k, q, sp, o_, lg = unpack(xv)
    m = model(xv)
    rho = rho_of(m, use)
    pred = rho[R.rp] * m
    rel = (R.dI - pred) / np.maximum(pred, 1e-6)
    # 近似标准差：高斯–牛顿协方差；同一段同一点的几张开灯帧误差相关（合成数据里它们共用同一个乘性误差），按每个（点，段）的平均帧数放大
    J = sol.jac
    dof = max(1, len(sol.fun) - len(xv))
    s2 = float(np.sum(sol.fun ** 2) / dof)
    try:
        cov = np.linalg.pinv(J.T @ J) * s2
    except np.linalg.LinAlgError:
        cov = np.full((len(xv), len(xv)), np.nan)
    upairs = np.unique(np.stack([R.rp[use], R.rv[use]], axis=1), axis=0)
    infl = math.sqrt(use.sum() / max(1, len(upairs)))
    sd = np.sqrt(np.clip(np.diag(cov), 0, None)) * infl
    par = {n_: float(v) for n_, v in zip(names, xv)}
    psd = {n_: float(v) for n_, v in zip(names, sd)}
    out = {"gains_mode": gains, "law_order": law_order if gains == "law" else None, "spec_mode": spec, "fit_o": fit_o,
           "k": float(k), "q": float(q), "spec": None if sp is None else [float(sp[0]), float(sp[1])], "o": o_.tolist(),
           "params": par, "params_sd_approx": psd, "sd_inflation_frames_per_point_segment": infl,
           "gains": np.exp(lg).tolist(), "log_gains": lg.tolist(),
           "rows_used": int(use.sum()), "points_used": int(len(np.unique(R.rp[use]))), "segments_used": int(len(np.unique(R.rv[use]))),
           "median_abs_resid_sigma": float(np.median(np.abs(sol.fun))), "cost": float(sol.cost),
           "rel_resid_rms": float(np.sqrt(np.mean(np.clip(rel[use], -1, 1) ** 2))), "rel_resid_abs_median": float(np.median(np.abs(rel[use]))),
           "_x": xv, "_use": use, "_model": model, "_rho_of": rho_of, "_names": names, "_cov": cov}
    if spec == "fit":
        out["spec_w_sd_deg_approx"] = float(math.exp(par["spec_log_w"]) * psd["spec_log_w"])
    if gains == "law":
        out["law"] = {"form": "loglinear_poly", "ref_deg": LAW_REF_DEG, "per_deg": LAW_PER_DEG,
                      "coef": [par[f"law{i + 1}"] for i in range(law_order)], "coef_sd_approx": [psd[f"law{i + 1}"] for i in range(law_order)]}
    thd = np.degrees(th0)
    bins = [spec_deg, 15, 20, 30, 45, 60, 75, 88]
    out["resid_by_theta"] = []
    for a, b in zip(bins[:-1], bins[1:]):
        mm = use & (thd >= a) & (thd < b)
        if mm.any():
            out["resid_by_theta"].append({"theta_lo": a, "theta_hi": b, "rows": int(mm.sum()), "rel_median": float(np.median(rel[mm])),
                                          "rel_abs_median": float(np.median(np.abs(rel[mm])))})
    out["resid_by_segment"] = []
    for v in range(nv):
        mm = use & (R.rv == v)
        out["resid_by_segment"].append({"segment": v, "elev_deg": float(seg_el[v]), "rows": int(mm.sum()),
                                        "rel_median": float(np.median(rel[mm])) if mm.any() else None, "gain": float(np.exp(lg[v]))})
    return out


def law_from_free_gains(free, seg_el, order=1):
    """自由各段比例的对数对仰角回归（没有常数项以外的约束；常数项与 ρ 不可分，回归里留着、不进规律）。
    返回系数、标准误、残差标准差（即闪光灯每次强度的随机波动加上模型没说明的部分）、Spearman 相关。"""
    from scipy.stats import spearmanr
    lg = np.asarray(free["log_gains"], float)
    used = np.array([r["rows"] > 0 for r in free["resid_by_segment"]])
    t = (np.asarray(seg_el, float) - LAW_REF_DEG) / LAW_PER_DEG
    A = np.stack([t[used] ** (i + 1) for i in range(order)] + [np.ones(used.sum())], axis=1)
    coef, *_ = np.linalg.lstsq(A, lg[used], rcond=None)
    res = lg[used] - A @ coef
    dof = max(1, used.sum() - A.shape[1])
    s2 = float(res @ res / dof)
    se = np.sqrt(np.diag(np.linalg.pinv(A.T @ A)) * s2)
    rho_s = spearmanr(np.asarray(seg_el)[used], np.exp(lg[used])).correlation if used.sum() > 2 else None
    return {"coef": coef[:order].tolist(), "coef_se": se[:order].tolist(), "intercept": float(coef[-1]),
            "resid_sd": float(math.sqrt(s2)), "segments": int(used.sum()), "spearman_gain_vs_elev": None if rho_s is None else float(rho_s),
            "drop_per_10deg_pct": float(100 * (1 - math.exp(coef[0]))) if order >= 1 else None}


def holdout_spec(data, P0, Nrm, R, o, seg_el, law_order, spec_deg, log=print):
    """留出检验：各段按段号奇偶分两半，用一半拟合（各段比例按仰角规律；有、无镜面项各一次），另一半的行用拟合出的模型预测
    （每点的 ρ 只用拟合那一半的行求），比较预测的相对残差；θ 在 [spec_deg, 20°) 的行单列，镜面项只在这里起作用。"""
    par = R.rv % 2
    out = []
    for h in (0, 1):
        train = par == h
        for spec in ("off", "fit"):
            f = fit_known(data, P0, Nrm, R, o, seg_el, gains="law", law_order=law_order, spec=spec, spec_deg=spec_deg, train=train)
            m = f["_model"](f["_x"])
            rho = f["_rho_of"](m, f["_use"])
            pred = rho[R.rp] * m
            ok = (~train) & np.isfinite(pred) & np.isfinite(R.dI)
            # 只评价与拟合同样条件的行（θ ≥ spec_deg、θ < 88°）
            th = np.zeros(len(R.rp))
            for fr in np.unique(R.rf):
                mm = R.rf == fr
                l, _, _, _ = light_terms(P0[R.rp[mm]], data.T[fr], np.asarray(f["o"]))
                th[mm] = np.degrees(np.arccos(np.clip(np.sum(l * Nrm[R.rp[mm]], axis=1), -1, 1)))
            ok &= (th >= spec_deg) & (th < 88.0)
            rel = (R.dI - pred) / np.maximum(pred, 1e-6)
            near = ok & (th < 20.0)
            rec = {"train_parity": h, "spec": spec, "test_rows": int(ok.sum()), "test_rel_abs_median": float(np.median(np.abs(rel[ok]))),
                   "test_rel_rms": float(np.sqrt(np.mean(np.clip(rel[ok], -1, 1) ** 2))),
                   "test_rows_theta_lt20": int(near.sum()),
                   "test_rel_median_theta_lt20": float(np.median(rel[near])) if near.any() else None,
                   "test_rel_rms_theta_lt20": float(np.sqrt(np.mean(np.clip(rel[near], -1, 1) ** 2))) if near.any() else None,
                   "spec_fit": f["spec"], "k": f["k"], "q": f["q"]}
            out.append(rec)
            log(f"    留出检验：拟合用段号{'偶' if h == 0 else '奇'}数段、镜面项{'拟合' if spec == 'fit' else '不要'}："
                f"另一半 {rec['test_rows']} 行相对残差 RMS {rec['test_rel_rms']:.4f}，θ<20° 的 {rec['test_rows_theta_lt20']} 行 "
                f"RMS {rec['test_rel_rms_theta_lt20'] if rec['test_rel_rms_theta_lt20'] is None else round(rec['test_rel_rms_theta_lt20'], 4)}"
                f"、中位 {rec['test_rel_median_theta_lt20'] if rec['test_rel_median_theta_lt20'] is None else round(rec['test_rel_median_theta_lt20'], 4)}"
                + ("" if f["spec"] is None else f"，A {f['spec'][0]:.3f}、w {f['spec'][1]:.2f}°"))
    return out


def strip_private(d):
    return {k: v for k, v in d.items() if not k.startswith("_")}


def fit_gains_known(data, pts, P0, R, gp, law_lg, sigma, iters=10, spec_deg=SPEC_DEG_DEFAULT, log=print, prop=None, sym=False):
    """--calib-known --calib-gains prior：k、q、镜面项、闪光灯位置固定；各段比例（对数）自由，但加先验 (lg − law_lg)/sigma，
    law_lg 为标定规律在本会话各段仰角上的值，sigma 为标定会话里各段比例偏离规律的标准差（闪光灯每次强度的随机波动）。
    与 fit_globals 一样和逐点法向交替求 iters 次；sym 时每次逐点解完也做两叶对称转动。返回 (gp, 记录)。"""
    from scipy.optimize import least_squares
    gp = dict(gp)
    lg = np.asarray(law_lg, float).copy()
    b_prev = None
    hist = []
    for it in range(iters):
        gp["gains"] = np.exp(lg)
        res = solve_points(data, pts, P0, R, gp, spec_deg=spec_deg, b_prev=b_prev)
        b_prev = [r["b"] if r is not None else None for r in res]
        use = np.zeros(len(R.rp), bool)
        rho = np.zeros(len(pts))
        nn = np.zeros((len(pts), 3))
        for p, r in enumerate(res):
            if r is None:
                continue
            use[r["idx"][r["keep"]]] = True
            rho[p] = r["rho"]
            nn[p] = r["n"]
        sym_rec = None
        if sym:
            delta, sym_rec = sym_rotation(prop, pts, [r["n"] if r is not None else None for r in res])
            Rd = rot_axis(prop.T_wp[:3, 2], delta)
            nn = nn @ Rd.T
            b_prev = [None if b is None else Rd @ b for b in b_prev]
            sym_rec["delta_deg"] = delta
        L, g0 = row_geometry(data, P0, R, gp["o"], gp["k"], None)
        th = np.arccos(np.clip(np.sum(L * nn[R.rp], axis=1), -1, 1))
        base = rho[R.rp] * g0 * reflect(th, gp["q"], gp.get("spec"))

        def resid(x):
            pred = base * np.exp(x[R.rv])
            return np.concatenate([((R.dI - pred) / (NOISE_DI + MODEL_REL * np.abs(pred)))[use], (x - law_lg) / sigma])
        sol = least_squares(resid, lg, loss="soft_l1", f_scale=2.0)
        lg = sol.x
        dev = lg - law_lg
        rec = {"k": gp["k"], "q": gp["q"], "gains": np.exp(lg).tolist(), "dev_from_law_sd": float(np.std(dev)),
               "median_abs_resid_sigma": float(np.median(np.abs(sol.fun[:int(use.sum())])))}
        if sym_rec is not None:
            rec["sym"] = sym_rec
        hist.append(rec)
        log(f"    各段比例（标定规律为先验，σ {sigma:.3f}）第 {it + 1} 次：偏离规律的标准差 {rec['dev_from_law_sd']:.3f}，"
            f"残差中位 {rec['median_abs_resid_sigma']:.2f} σ"
            + ("" if sym_rec is None else f"，对称约束绕展向转 {sym_rec['delta_deg']:+.2f}°"))
    gp["gains"] = np.exp(lg)
    return gp, hist


def calib_gp(calib, data, prop, o):
    """标定 JSON → solve 用的全局参数：k、q、镜面项取标定值，各段比例按本会话各段的仰角从规律算出（几何平均为 1），闪光灯位置用本会话的。"""
    mdl = calib["model"]
    el = seg_elevations(data, prop)
    lg = law_log_gains(mdl["law"]["coef"], el)
    lg = lg - np.mean(lg)
    gp = {"o": np.asarray(o, float), "k": float(mdl["k"]), "q": float(mdl["q"]), "gains": np.exp(lg),
          "spec": None if mdl.get("spec") is None else tuple(mdl["spec"])}
    return gp, el, lg


def truth_tilt_eval(prop, summ, truth_h, lo=0.40, hi=0.80, tilt_tol=2.0, depth_tol=0.10):
    """合成数据：逐站整体倾斜误差（去掉的倾斜 − 真值轮廓按同样办法外推出的倾斜）、含倾斜的轮廓误差（从后缘积分的 h 对真值），
    以及 10-05 验收线里能在合成数据上算的两条（逐站倾斜 ±tilt_tol°、凹深误差 ≤ depth_tol mm）。"""
    per = {}
    for key in sorted(prop.st):
        name = f"{key[0]:.2f}{key[1]}"
        v = summ.get(name)
        if not v or v.get("h_lete") is None or key not in truth_h:
            continue
        c = prop.st[key]["c"]
        ht = np.asarray(truth_h[key], float)
        xs = S_GRID * c
        cf = np.polyfit(xs[:3], ht[:3], 1)
        t_true = math.degrees(math.atan(float(np.polyval(cf, 0.0)) / c))
        h_te = np.asarray(v["h_te"], float)
        per[name] = {"tilt_true_deg": t_true, "tilt_removed_deg": v["tilt_removed_deg"], "tilt_err_deg": v["tilt_removed_deg"] - t_true,
                     "err_rms_te_mm": float(np.sqrt(np.mean((h_te - ht) ** 2))), "concave_depth_err_mm": v.get("concave_depth_err_mm"),
                     "err_rms_mm": v.get("err_rms_mm")}
    sel = {k: p for k, p in per.items() if lo - 1e-9 <= float(k[:4]) <= hi + 1e-9}
    hl = {"stations": len(sel)}
    for bl in ("A", "B"):
        te = [p["tilt_err_deg"] for k, p in sel.items() if k.endswith(bl)]
        if te:
            hl[f"tilt_err_median_{bl}"] = float(np.median(te))
            hl[f"tilt_err_absmax_{bl}"] = float(np.max(np.abs(te)))
    te = [p["tilt_err_deg"] for p in sel.values()]
    de = [p["concave_depth_err_mm"] for p in sel.values() if p["concave_depth_err_mm"] is not None]
    if te:
        hl["tilt_err_absmax"] = float(np.max(np.abs(te)))
        hl["tilt_within_tol"] = int(np.sum(np.abs(te) <= tilt_tol))
        hl["pass_tilt"] = bool(np.all(np.abs(te) <= tilt_tol))
    if de:
        hl["depth_err_median"] = float(np.median(de))
        hl["depth_err_absmax"] = float(np.max(np.abs(de)))
        hl["pass_depth"] = bool(np.all(np.abs(de) <= depth_tol))
    for nm in ("err_rms_te_mm", "err_rms_mm"):
        vals = [p[nm] for p in sel.values() if p[nm] is not None]
        if vals:
            hl[nm + "_median"] = float(np.median(vals))
            hl[nm + "_max"] = float(np.max(vals))
    return {"stations": per, "headline": hl, "tilt_tol_deg": tilt_tol, "depth_tol_mm": depth_tol, "range": [lo, hi]}


# ---------------------------------------------------------------- scene：合成场景（没有真机数据时给 synth、calib-known 用）

def scene_station(r_R, R):
    """合成桨的弦长、桨叶角、弦中点高度：弦长 c/R 由 0.30 处 0.19 线性降到 0.90 处 0.11；桨叶角按螺距 228.6 mm（9 英寸）；
    弦中点在桨系 x 4.0 mm 起，每 0.1 R 降 0.25 mm。只是与 APC 11x9 同量级的几何，不是它的实测值。"""
    c = (0.19 - 0.08 * (r_R - 0.3) / 0.6) * R
    beta = math.degrees(math.atan(228.6 / (2 * math.pi * r_R * R)))
    x_mid = 4.0 - 2.5 * (r_R - 0.3)
    return c, beta, x_mid


def scene_trajectory(rng, centre, rings, per_frame_mm=1.5):
    """绕桨的开灯段：rings = [(仰角°, 距离 mm, 段数)]，每段 3 张关灯、3 张开灯、3 张关灯，镜头沿圈的切向每帧挪 per_frame_mm，
    瞄准点在桨心附近随机偏 10 mm；手机不转（相机 x 轴水平）。返回 (segments, frames)。"""
    segs, frames = [], {}
    vi = 0
    for el, dist, n in rings:
        az0 = rng.uniform(0, 360)
        for j in range(n):
            az = math.radians(az0 + 360.0 * j / n + rng.normal(0, 4.0))
            e = math.radians(el + rng.normal(0, 2.0))
            tgt = centre + np.array([rng.normal(0, 10.0), rng.normal(0, 10.0), 0.0])
            C0 = tgt + dist * np.array([math.cos(e) * math.cos(az), math.cos(e) * math.sin(az), math.sin(e)])
            tan = np.array([-math.sin(az), math.cos(az), 0.0])
            base = 100 * vi + 100
            ids = list(range(base, base + 9))
            for jj, i in enumerate(ids):
                C = C0 + tan * (jj - 4) * per_frame_mm + rng.normal(0, 0.3, 3)
                z = tgt - C
                z /= np.linalg.norm(z)
                x = np.cross(z, np.array([0.0, 0.0, 1.0]))
                x /= np.linalg.norm(x)
                y = np.cross(z, x)
                Rcb = np.stack([x, y, z])
                T = np.eye(4)
                T[:3, :3] = Rcb
                T[:3, 3] = -Rcb @ C
                frames[i] = {"i": i, "K_full": [2640.0, 2640.0, 1919.5, 1079.5], "T_cam_from_board_mm": T.tolist(), "n_markers": 30,
                             "rms_px": 1.0, "pose_arkit": None, "t": i / 30.0, "exposure_s": 1 / 120, "iso": 100, "lens_pos": 0.8}
            segs.append({"segment": vi, "burst_id": vi, "cell": vi, "delay": 1, "on": ids[3:6], "off_before": ids[0:3], "off_after": ids[6:9],
                         "ring_elev_deg": el, "ring_dist_mm": dist})
            vi += 1
    return segs, frames


SCENE_RINGS = [(14.0, 260.0, 10), (35.0, 300.0, 10), (58.0, 300.0, 6), (76.0, 300.0, 2)]


def cmd_scene(args):
    """写一份合成会话（只有位姿、没有图像），格式与 extract、流水线的输出相同，供 synth 与 calib-known 用：
    <out>/data/frames.json、<out>/led.json（iPad 玻璃反光按真闪光灯位置算出）、<out>/recon/（alignment.json、sections.csv、
    compare.json；凸面朝上时另有 sections_contours.json）、<out>/solve/（chords.json、result.json：只为让原来的 synth 能读到真值，
    result.json 里标了 synthetic_scene）、<out>/scene.json（全部真值：k、q、闪光灯位置、镜面项、比例随仰角的规律、各段比例）。"""
    out = Path(args.out)
    for sub in ("data", "recon", "solve"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    R = 139.5
    T_wp = np.eye(4)
    T_wp[:3, :3] = np.stack([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]], axis=1)   # 桨系 x = 板 z（朝上），桨系 z（展向）= 板 x
    T_wp[:3, 3] = [0.0, 0.0, 60.0]
    T_pw = np.linalg.inv(T_wp)
    slope = 1 if args.face == "convex" else -1
    (out / "recon" / "alignment.json").write_text(json.dumps({"T_prop_from_world": T_pw.tolist(), "R_mm": R, "synthetic_scene": True}, indent=1))
    with open(out / "recon" / "sections.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["r_R", "c_R_A_sil", "beta_deg_A_sil", "c_R_B_sil", "beta_deg_B_sil"])
        for rr in STATIONS:
            c, b, _ = scene_station(rr, R)
            w.writerow([rr, c / R, b, c / R, b])
    est = {"chord_slope_sign": slope, "about_chord_deg": 0.0, "about_span_deg": 0.0,
           "stations": [{"r_R": rr, "chord_mid_x_A_mm": scene_station(rr, R)[2], "chord_mid_x_B_mm": scene_station(rr, R)[2]} for rr in STATIONS]}
    (out / "recon" / "compare.json").write_text(json.dumps({"meta": {"prop_tilt": {"estimate": est}}, "synthetic_scene": True}, indent=1))
    segs, frames = scene_trajectory(rng, T_wp[:3, 3].copy(), SCENE_RINGS)
    (out / "data" / "frames.json").write_text(json.dumps({"session": f"synthetic scene {args.face} seed {args.seed}", "segments": segs,
                                                          "frames": {str(k): v for k, v in frames.items()}, "linearise": "synthetic",
                                                          "scale": HALF, "inset_mm": 0.0}, indent=1))
    data = Data(out)
    prop = Prop(out / "recon")
    o = np.array([args.o_x, args.o_y, 0.0])
    hls = []
    for vi, s in enumerate(data.segs):
        a = s["on"][1]
        T, K = data.T[a], data.K(a)
        L = led_light_pos(T, o)
        uv, z = project(np.array([[L[0], L[1], 2 * GLASS_Z_MM - L[2]]]), T, K)
        if z[0] > 0 and 20 < uv[0, 0] < 1900 and 20 < uv[0, 1] < 1060:
            hls.append({"segment": vi, "frame": a, "uv": uv[0].tolist(), "area_px": 0, "peak": 0.0, "pred_at_lens": None})
    (out / "led.json").write_text(json.dumps({"highlights": hls, "fit": {"o_cam_mm": o.tolist()}, "synthetic_scene": True}, indent=1))
    el = seg_elevations(data, prop)
    coef = list(args.law)
    jit = rng.normal(0.0, args.jitter_sd, len(data.segs))
    lg = law_log_gains(coef, el) + jit
    gains = np.exp(lg - lg.mean())
    spec = None if args.spec_A <= 0 else [args.spec_A, args.spec_w]
    scene = {"face": args.face, "seed": args.seed, "k": args.k, "q": args.q, "o": o.tolist(), "rho": args.rho, "spec": spec,
             "law": {"form": "loglinear_poly", "ref_deg": LAW_REF_DEG, "per_deg": LAW_PER_DEG, "coef": coef}, "jitter_sd": args.jitter_sd,
             "jitter": jit.tolist(), "gains": gains.tolist(), "seg_elev_deg": el.tolist(), "noise": args.noise, "rel_err": args.rel_err,
             "brdf": args.brdf, "tc": args.tc, "rings": SCENE_RINGS, "R_mm": R, "slope_sign": slope}
    (out / "scene.json").write_text(json.dumps(scene, indent=1))
    (out / "solve" / "chords.json").write_text(json.dumps({f"{k[0]:.2f}{k[1]}": {"y_mid": 0.0} for k in prop.st}, indent=1))
    (out / "solve" / "result.json").write_text(json.dumps({"synthetic_scene": True, "variants": {"main_gains_free": {"globals": {
        "o": o.tolist(), "k": args.k, "q": args.q, "gains": gains.tolist()}}}}, indent=1))
    if args.face == "convex":
        crow = []
        sg = np.concatenate([[0.0], np.round(np.arange(0.01, 0.991, 0.01), 3), [1.0]])
        fine = sorted({round(x, 4) for x in np.arange(0.18, 0.98 + 1e-9, 0.02)} | {round(x, 4) for x in np.arange(0.35, 0.85 + 1e-9, 0.1)})
        for rr in fine:
            c, b, xm = scene_station(rr, R)
            u = np.array([math.sin(math.radians(b)), slope * math.cos(math.radians(b))])
            n = np.array([-u[1], u[0]])
            n = n if n[0] > 0 else -n
            mid = np.array([xm, 0.0])
            le, te = mid - 0.5 * c * u, mid + 0.5 * c * u
            rec = {"r_R": rr}
            for bl in ("A", "B"):
                up = le[None, :] + (sg * c)[:, None] * u[None, :] + (c * clark_y_upper(sg, args.tc))[:, None] * n[None, :]
                lw = le[None, :] + (sg * c)[::-1, None] * u[None, :] - (c * clark_y_lower(sg, args.tc))[::-1, None] * n[None, :]
                poly = np.concatenate([up, lw[1:-1]])
                if args.contour_noise_mm:
                    poly = poly + rng.normal(0.0, args.contour_noise_mm, poly.shape)
                rec[f"contour_{bl}"] = np.round(poly, 3).tolist()
                rec[f"chord_{bl}"] = np.round(np.array([le, te]), 3).tolist()
                rec[f"c_R_{bl}_sil"] = c / R
                rec[f"beta_deg_{bl}_sil"] = b
            crow.append(rec)
        (out / "recon" / "sections_contours.json").write_text(json.dumps({"R_mm": R, "R_measured_mm": R, "T_prop_from_world": T_pw.tolist(),
                                                                          "stations_from_to_step": [0.18, 0.98, 0.02], "synthetic_scene": True,
                                                                          "rows": crow}))
    print(f"写出合成场景 {out}：{args.face} 朝上，{len(data.segs)} 段（仰角 {np.round(el, 1).tolist()}），{len(frames)} 帧，"
          f"玻璃反光 {len(hls)} 处；各段比例 {np.round(gains, 3).tolist()}")


# ---------------------------------------------------------------- calib-known

def cmd_calib_known(args):
    out = Path(args.out)
    res_dir = out / f"calib_known{args.tag}"
    res_dir.mkdir(parents=True, exist_ok=True)
    logf = open(res_dir / "log.txt", "w")

    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()
    t_start = time.time()
    data = Data(out)
    prop = Prop(args.recon)
    contours = Path(args.contours) if args.contours else Path(args.recon) / "sections_contours.json"
    pk, surfaces, krec, missing = known_surfaces_from_contours(prop, contours, fit=args.known_fit, err_deg=args.known_err_deg,
                                                              err_mode=args.known_err_mode, seed=args.seed, log=log)
    fr = [v["fit_rms_mm"] for v in krec.values() if "fit_rms_mm" in v]
    log(f"已知面形：{contours}，{len(krec) - len(missing)}/{len(krec)} 站叶有轮廓，凸面拟合 RMS 中位 {np.median(fr) if fr else float('nan'):.3f} mm"
        + (f"；模拟轮廓误差：桨叶角加 {args.known_err_deg}°（{args.known_err_mode}）" if args.known_err_deg else ""))
    o_glass, o_sd, o_rms = led_offset_xy(out)
    log(f"闪光灯相对镜头（玻璃反光，o_z 取 0）：({o_glass[0]:.1f}, {o_glass[1]:.1f}) mm，标准差 ({o_sd[0]:.1f}, {o_sd[1]:.1f})，残差 {o_rms:.1f} 像素")
    sample_fn, truth, scene = None, None, None
    if args.synth_truth:
        scene = json.loads(Path(args.synth_truth).read_text())
        gp_true = {"o": np.array(scene["o"]), "k": scene["k"], "q": scene["q"], "gains": np.array(scene["gains"])}
        truth = SynthTruth(data, Prop(args.recon), "convex", gp_true, rho=scene["rho"],
                           spec=tuple(scene["spec"]) if scene["spec"] else (0.0, 5.0), noise=scene["noise"], rel_err=scene["rel_err"],
                           seed=args.seed, brdf=scene.get("brdf", "model"), tc=scene.get("tc", 0.10), bounds=True)
        sample_fn = truth.sample
        log(f"合成数据（{args.synth_truth}）：凸面 Clark Y 厚度比 {scene.get('tc')}，真值 k {scene['k']}、q {scene['q']}、镜面项 {scene['spec']}、"
            f"规律 {scene['law']['coef']}、各段随机波动 {scene['jitter_sd']}、反射 {scene.get('brdf', 'model')}")
    t0 = time.time()
    sampler = Sampler(data, pk, sample_fn=sample_fn, log=log)
    pts, P0, Nrm, rows, vis = sampler.run(surfaces)
    rows, part = filter_partial_rows(data, P0, rows)
    if missing:
        rows = [r for r in rows if pts[r[0]][0] not in missing]
    R = Rows(rows)
    log(f"取样：{len(pts)} 个凸面点，{len(rows)} 行，按行段去掉 {part['rows_before'] - part['rows_after']} 行，用时 {time.time() - t0:.0f} s")
    el = seg_elevations(data, pk)
    log(f"各段仰角：{np.round(el, 1).tolist()}")
    fits = {}
    for gm in ("free", "law"):
        for sp in ("off", "fit"):
            t0 = time.time()
            f = fit_known(data, P0, Nrm, R, o_glass, el, gains=gm, law_order=args.law_order, spec=sp, fit_o=args.fit_o, spec_deg=args.spec_deg)
            fits[f"{gm}_{'spec' if sp == 'fit' else 'nospec'}"] = f
            sd = f["params_sd_approx"]
            log(f"  拟合（各段比例 {'自由' if gm == 'free' else '按仰角规律'}，镜面项{'拟合' if sp == 'fit' else '不要'}）：k {f['k']:.3f}±{sd['k']:.3f}，"
                f"q {f['q']:.4f}±{sd['q']:.4f}"
                + ("" if f["spec"] is None else f"，A {f['spec'][0]:.3f}±{sd['spec_A']:.3f}、w {f['spec'][1]:.2f}±{f['spec_w_sd_deg_approx']:.2f}°")
                + ("" if gm != "law" else f"，规律系数 {np.round(f['law']['coef'], 4).tolist()}±{np.round(f['law']['coef_sd_approx'], 4).tolist()}")
                + f"；{f['rows_used']} 行 {f['points_used']} 点 {f['segments_used']} 段，相对残差 RMS {f['rel_resid_rms']:.4f}，用时 {time.time() - t0:.0f} s")
    laws = {nm: law_from_free_gains(fits[f"free_{nm}"], el, args.law_order) for nm in ("nospec", "spec")}
    for nm, lw in laws.items():
        log(f"  自由比例对仰角回归（镜面项{'拟合' if nm == 'spec' else '不要'}）：系数 {np.round(lw['coef'], 4).tolist()}±{np.round(lw['coef_se'], 4).tolist()}"
            f"（每 10° 降 {lw['drop_per_10deg_pct']:.1f}%），偏离规律的标准差 {lw['resid_sd']:.4f}，Spearman {lw['spearman_gain_vs_elev']}")
    log("  镜面项能不能分辨（留出检验）：")
    ho = holdout_spec(data, P0, Nrm, R, o_glass, el, args.law_order, args.spec_deg, log=log)
    f_sp = fits["free_spec"]          # 与 model 取同一组（各段比例自由）
    A, sdA = f_sp["spec"][0], f_sp["params_sd_approx"]["spec_A"]
    ci_ok = A - 2 * sdA > 0
    better = []
    for h in (0, 1):
        r_off = next(r for r in ho if r["train_parity"] == h and r["spec"] == "off")
        r_on = next(r for r in ho if r["train_parity"] == h and r["spec"] == "fit")
        better.append(r_on["test_rel_rms"] < r_off["test_rel_rms"]
                      and (r_on["test_rel_rms_theta_lt20"] or 9) < (r_off["test_rel_rms_theta_lt20"] or 9))
    resolvable = bool(ci_ok and all(better))
    use_spec = {"auto": resolvable, "on": True, "off": False}[args.spec]
    log(f"  镜面项：A {A:.3f}±{sdA:.3f}（2 倍标准差{'不含' if ci_ok else '含'} 0），留出检验两半{'都' if all(better) else '不都'}变好 → "
        f"{'能分辨' if resolvable else '分辨不出'}；--spec {args.spec}，标定结果{'带' if use_spec else '不带'}镜面项")
    law_fit = fits["law_spec" if use_spec else "law_nospec"]
    free = fits["free_spec" if use_spec else "free_nospec"]
    lw = laws["spec" if use_spec else "nospec"]
    # 合成检验（10-23）：各段比例按规律拟合时，闪光灯每次强度的随机波动（3%）没有地方去，k 偏 −0.09；各段比例自由时 k、q 几乎无偏。
    # 所以 k、q、镜面项取自由那组，规律取自由比例对仰角的回归，jitter_sd 是回归残差的标准差；按规律那组只作对照。
    model = {"k": free["k"], "q": free["q"], "spec": free["spec"],
             "law": {"form": "loglinear_poly", "ref_deg": LAW_REF_DEG, "per_deg": LAW_PER_DEG, "coef": lw["coef"], "coef_se": lw["coef_se"]},
             "k_sd_approx": free["params_sd_approx"]["k"], "q_sd_approx": free["params_sd_approx"]["q"],
             "jitter_sd": lw["resid_sd"], "spec_deg": args.spec_deg, "fit_from": "free_spec" if use_spec else "free_nospec",
             "law_fit_check": {"k": law_fit["k"], "q": law_fit["q"], "spec": law_fit["spec"], "coef": law_fit["law"]["coef"]},
             "note": "k、q、镜面项取各段比例自由的那组拟合；规律为自由比例（对数）对仰角的回归，jitter_sd 为回归残差的标准差；"
                     "law_fit_check 是各段比例直接按规律拟合的结果（对照）"}
    chosen = {"k": model["k"], "q": model["q"], "spec": model["spec"], "law": model["law"],
              "gains": list(law_gains(model["law"]["coef"], el))}
    res = {"kind": "torch_known_normal_calib", "version": 1, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
           "session": json.loads((out / "data" / "frames.json").read_text())["session"], "out": str(out), "recon": str(args.recon),
           "contours": str(contours), "known_fit": args.known_fit, "known_err": {"deg": args.known_err_deg, "mode": args.known_err_mode, "seed": args.seed},
           "led_glass_xy": {"o": o_glass, "sd": o_sd, "rms_px": o_rms}, "elevation_definition": "镜头相对桨毂（桨系 x 15 mm）在板面以上的仰角，取每段中间那张开灯帧",
           "seg_elev_deg": el, "model": model, "fits": {k: strip_private(v) for k, v in fits.items()}, "law_from_free_gains": laws,
           "spec_test": {"holdout": ho, "A": A, "A_sd_approx": sdA, "ci_excludes_zero": bool(ci_ok), "holdout_both_better": bool(all(better)),
                         "resolvable": resolvable, "used": bool(use_spec), "mode": args.spec},
           "known_surface": krec, "partial_filter": {k: v for k, v in part.items() if k != "ratios"},
           "segments": [{"segment": v, "cell": data.segs[v].get("cell"), "elev_deg": float(el[v]), "gain_free": free["gains"][v],
                         "gain_law": chosen["gains"][v], "rows": free["resid_by_segment"][v]["rows"]} for v in range(len(data.segs))]}
    if scene is not None:
        tr = {"k": scene["k"], "q": scene["q"], "spec": scene["spec"], "law_coef": scene["law"]["coef"], "jitter_sd": scene["jitter_sd"],
              "brdf": scene.get("brdf", "model")}
        g_true = np.log(np.asarray(scene["gains"]))
        err = {"k": chosen["k"] - scene["k"], "q": chosen["q"] - scene["q"],
               "law_coef": [a - b for a, b in zip(chosen["law"]["coef"], scene["law"]["coef"])],
               "free_gains_log_rms_vs_truth": float(np.sqrt(np.mean((np.log(free["gains"]) - (g_true - g_true.mean())) ** 2)))}
        if chosen["spec"] is not None and scene["spec"]:
            err["spec_A"] = chosen["spec"][0] - scene["spec"][0]
            err["spec_w"] = chosen["spec"][1] - scene["spec"][1]
        res["truth"] = tr
        res["truth_err"] = err
        log(f"  对真值：k 差 {err['k']:+.3f}，q 差 {err['q']:+.4f}，规律系数差 {np.round(err['law_coef'], 4).tolist()}"
            + ("" if "spec_A" not in err else f"，A 差 {err['spec_A']:+.3f}、w 差 {err['spec_w']:+.2f}°")
            + f"；自由各段比例（对数）对真值 RMS {err['free_gains_log_rms_vs_truth']:.4f}")
    (res_dir / "calib.json").write_text(json.dumps(json_safe(res), ensure_ascii=False, indent=1))
    write_rows_csv(res_dir / "segments.csv", res["segments"])
    log(f"标定结果：k {model['k']:.3f}，q {model['q']:.4f}，镜面项 {model['spec']}，规律系数 {np.round(model['law']['coef'], 4).tolist()}"
        f"（每 10° 变 {100 * (math.exp(model['law']['coef'][0]) - 1):+.1f}%），各段随机波动 {model['jitter_sd']:.4f}")
    log(f"写出 {res_dir / 'calib.json'}，用时 {time.time() - t_start:.0f} s")


# ---------------------------------------------------------------- 汇总与图

def summarize(prop, hist, pe0=None, truth=None):
    """每站两叶的结果表。truth：合成数据的真实轮廓（站 → h），给出时另报误差。"""
    last = hist[-1]
    out = {}
    for key in sorted(prop.st):
        rr, bl = key
        idx = [i for i, p in enumerate(last["pts"]) if p[0] == key]
        rs = [last["res"][i] for i in idx if last["res"][i] is not None]
        ig = last["ints"][key]
        rec = {"r_R": rr, "blade": bl, "c_mm": prop.st[key]["c"], "beta_deg": prop.st[key]["beta"],
               "y_mid_mm": prop.st[key]["y_mid"], "points_solved": len(rs), "points": len(idx),
               "segs_median": float(np.median([r["segs"] for r in rs])) if rs else 0,
               "segs_min": int(min([r["segs"] for r in rs])) if rs else 0,
               "rows_median": float(np.median([r["rows"] for r in rs])) if rs else 0,
               "resid_rel_rms_median": float(np.median([r["resid_rel_rms"] for r in rs])) if rs else None,
               "sd_n_deg_median": float(np.median([r["sd_n_deg"] for r in rs if r["sd_n_deg"] is not None])) if rs else None,
               "segments_used": sorted({int(v) for r in rs for v in r["segs_list"]})}
        if ig.get("h_lete") is not None:
            m = station_metrics(prop, key, ig["h_lete"])
            sdmax = float(np.max(ig["sd_h"]))
            rec.update(m)
            rec.update({"h_lete": ig["h_lete"], "h_te": ig["h"], "sd_h": ig["sd_h"], "sd_h_max_mm": sdmax, "class": classify(m, sdmax),
                        "tilt_removed_deg": ig["tilt_removed_deg"]})
        if pe0 is not None and rr in pe0 and ig.get("h_lete") is not None:
            pe = pe0[rr]
            cr = prop.st[key]["c"] / pe["c_mm"]
            rec["pe0"] = pe
            rec["area_est_mm2"] = pe["area_mm2"] * cr ** 2 - rec["concave_area_mm2"]
            rec["area_rel_diff"] = rec["area_est_mm2"] / pe["area_mm2"] - 1
            rec["area_rel_diff_concave_only"] = -rec["concave_area_mm2"] / pe["area_mm2"]
        if truth is not None and ig.get("h_lete") is not None:
            ht = np.asarray(truth[key])
            hr = np.asarray(ig["h_lete"])
            mt = station_metrics(prop, key, ht)
            # 整体倾斜定不准：另报去掉线性项后的误差
            Ax = np.stack([S_GRID, np.ones(len(S_GRID))], axis=1)
            cf, *_ = np.linalg.lstsq(Ax, hr - ht, rcond=None)
            rec["truth"] = {"concave_depth_mm": mt["concave_depth_mm"], "max_in_mm": mt["max_in_mm"], "max_out_mm": mt["max_out_mm"],
                            "flat_max_mm": mt["flat_max_mm"], "class": classify(mt, 0.0)}
            rec["err_rms_mm"] = float(np.sqrt(np.mean((hr - ht) ** 2)))
            rec["err_max_mm"] = float(np.max(np.abs(hr - ht)))
            rec["err_rms_detrended_mm"] = float(np.sqrt(np.mean((hr - ht - Ax @ cf) ** 2)))
            rec["concave_depth_err_mm"] = rec["concave_depth_mm"] - mt["concave_depth_mm"]
        out[f"{rr:.2f}{bl}"] = rec
    return out


def headline(prop, summ, lo=0.40, hi=0.80):
    keys = [k for k, v in summ.items() if lo - 1e-9 <= v["r_R"] <= hi + 1e-9 and "concave_depth_mm" in v]
    h = {"stations": len(keys)}
    for name in ("concave_depth_mm", "concave_area_mm2", "flat_max_mm", "resid_rel_rms_median", "sd_n_deg_median", "segs_median",
                 "area_rel_diff", "err_rms_mm", "err_rms_detrended_mm", "concave_depth_err_mm", "max_out_mm", "max_in_mm"):
        vals = [summ[k][name] for k in keys if summ[k].get(name) is not None]
        if vals:
            h[name + "_median"] = float(np.median(vals))
            h[name + "_absmax"] = float(np.max(np.abs(vals)))
    # 两叶之差：同站 A、B 的 h_lete 之差的 RMS
    d = []
    for rr in STATIONS:
        a, b = summ.get(f"{rr:.2f}A"), summ.get(f"{rr:.2f}B")
        if a and b and a.get("h_lete") and b.get("h_lete") and lo - 1e-9 <= rr <= hi + 1e-9:
            d.append(float(np.sqrt(np.mean((np.array(a["h_lete"]) - np.array(b["h_lete"])) ** 2))))
    if d:
        h["blade_diff_rms_mm_median"] = float(np.median(d))
        h["blade_diff_rms_mm_max"] = float(np.max(d))
    h["classes"] = {k: summ[k].get("class") for k in keys}
    return h


def write_station_csv(path, summ):
    cols = ["r_R", "blade", "c_mm", "beta_deg", "points_solved", "segs_median", "segs_min", "rows_median", "resid_rel_rms_median",
            "sd_n_deg_median", "class", "concave_depth_mm", "concave_xc", "concave_area_mm2", "max_out_mm", "max_in_mm", "flat_rms_mm",
            "flat_max_mm", "sd_h_max_mm", "tilt_removed_deg", "area_est_mm2", "area_rel_diff", "err_rms_mm", "err_rms_detrended_mm",
            "concave_depth_err_mm"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols + ["pe0_area_mm2", "pe0_t_mm", "pe0_flat_bottom", "pe0_nose_rise_mm"])
        for k, v in summ.items():
            pe = v.get("pe0") or {}
            w.writerow([("" if v.get(c) is None else (f"{v[c]:.4f}" if isinstance(v[c], float) else v[c])) for c in cols]
                       + [pe.get("area_mm2", ""), pe.get("t_mm", ""), pe.get("flat_bottom", ""), pe.get("nose_rise_mm", "")])


def plot_results(out_dir, prop, hist, summ, title, truth=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    last = hist[-1]
    out_dir = Path(out_dir)
    # 轮廓图
    fig, axes = plt.subplots(3, 5, figsize=(20, 10), sharex=True)
    for i, rr in enumerate(STATIONS):
        ax = axes.flat[i]
        for bl, col in (("A", "C0"), ("B", "C1")):
            v = summ.get(f"{rr:.2f}{bl}")
            if v and v.get("h_lete"):
                h = np.array(v["h_lete"])
                sd = np.array(last["ints"][(rr, bl)]["sd_h"])
                ax.plot(S_GRID, h, "-", color=col, label=f"{bl} {v.get('class', '')}")
                ax.fill_between(S_GRID, h - sd, h + sd, color=col, alpha=0.15)
            if truth is not None and (rr, bl) in truth:
                ax.plot(S_GRID, truth[(rr, bl)], "--", color=col, lw=0.8)
        ax.axhline(0, color="gray", lw=0.5)
        ax.set_title(f"r/R {rr:.2f}")
        ax.legend(fontsize=7)
        ax.set_ylim(-1.5, 1.5)
    for ax in axes.flat[len(STATIONS):]:
        ax.axis("off")
    fig.suptitle(f"{title}: pressure-face height above LE-TE chord (mm, outward +) vs x/c; band = 1 sd")
    fig.tight_layout()
    fig.savefig(out_dir / "profiles.png", dpi=90)
    plt.close(fig)
    # 法向图：法向相对弦面法向在截面内的偏角，和展向偏角；用到的段数；残差
    fig, axes = plt.subplots(2, 4, figsize=(20, 7))
    for j, bl in enumerate(("A", "B")):
        M = np.full((len(STATIONS), len(S_GRID)), np.nan)
        Ms = np.full_like(M, np.nan)
        Mn = np.full_like(M, np.nan)
        Mr = np.full_like(M, np.nan)
        for i, p in enumerate(last["pts"]):
            key, si, s = p
            if key[1] != bl or last["res"][i] is None:
                continue
            ri = STATIONS.index(key[0])
            r = last["res"][i]
            u, no = prop.chord_dir(key), prop.out_normal(key)
            n = prop.vec_prop_to_sec(key, prop.world_vec_to_prop(r["n"]))[0]
            m = prop.vec_prop_to_sec(key, prop.world_vec_to_prop(last["Nrm"][i]))[0]
            ang = lambda v: np.degrees(np.arctan2(-(v[:2] @ u), v[:2] @ no))
            M[ri, si] = ang(n) - ang(m)
            Ms[ri, si] = np.degrees(np.arcsin(np.clip(n[2], -1, 1)) - np.arcsin(np.clip(m[2], -1, 1)))
            Mn[ri, si] = r["segs"]
            Mr[ri, si] = r["resid_rel_rms"]
        for k, (A_, name, cmap, vr) in enumerate(((M, "in-section tilt vs model surface (deg, + toward LE)", "RdBu_r", (-10, 10)),
                                                  (Ms, "spanwise tilt (deg)", "RdBu_r", (-10, 10)),
                                                  (Mn, "segments used", "viridis", (0, 22)),
                                                  (Mr, "relative residual rms", "magma", (0, 0.2)))):
            ax = axes[j, k]
            im = ax.imshow(A_, origin="lower", aspect="auto", cmap=cmap, vmin=vr[0], vmax=vr[1],
                           extent=[S_GRID[0], S_GRID[-1], STATIONS[0] - 0.025, STATIONS[-1] + 0.025])
            ax.set_title(f"blade {bl}: {name}", fontsize=9)
            ax.set_xlabel("x/c (LE→TE)")
            ax.set_ylabel("r/R")
            fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_dir / "normal_map.png", dpi=90)
    plt.close(fig)


def json_safe(o):
    if isinstance(o, dict):
        return {str(k): json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_safe(v) for v in o]
    if isinstance(o, np.ndarray):
        return json_safe(o.tolist())
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def led_offset_xy(out):
    """led.json 的反光点重新按 o_z = 0 拟合（o_z 由 4 处反光定不准，标准差 19 mm）。"""
    from scipy.optimize import least_squares
    data = Data(out)
    led = json.loads((Path(out) / "led.json").read_text())
    hls = led["highlights"]

    def resid(p):
        r = []
        for h in hls:
            T, K = data.T[h["frame"]], data.K(h["frame"])
            L = led_light_pos(T, np.array([p[0], p[1], 0.0]))
            uv, _ = project(np.array([[L[0], L[1], 2 * GLASS_Z_MM - L[2]]]), T, K)
            r += list(uv[0] - np.array(h["uv"]))
        return np.array(r)
    sol = least_squares(resid, np.zeros(2))
    J = sol.jac
    s2 = float(sol.fun @ sol.fun) / max(1, len(sol.fun) - 2)
    sd = np.sqrt(np.diag(np.linalg.inv(J.T @ J) * s2))
    return np.array([sol.x[0], sol.x[1], 0.0]), sd, float(np.sqrt(np.mean(sol.fun ** 2)))


def visibility_report(data, prop, last):
    """每段：多少面点可见、背面或太斜、被遮挡，用到多少行；按明暗格列出。"""
    vis = last["vis"]
    R = last["R"]
    used = np.zeros(len(data.segs), int)
    for r in last["res"]:
        if r is None:
            continue
        for v in r["segs_list"]:
            used[v] += 1
    rows = []
    for vi, s in enumerate(data.segs):
        a = s["on"][len(s["on"]) // 2]
        C = data.C(a)
        hub = prop.T_wp[:3, :3] @ np.array([15.0, 0, 0]) + prop.T_wp[:3, 3]
        v = C - hub
        vp = prop.T_pw[:3, :3] @ v
        el = math.degrees(math.atan2(v[2], math.hypot(v[0], v[1])))
        az = math.degrees(math.atan2(vp[1], vp[2])) % 360
        rows.append({"segment": vi, "cell": s["cell"], "elev_deg": el, "az_prop_deg": az,
                     "visible": int((vis[:, vi] == 1).sum()), "backface": int((vis[:, vi] == 3).sum()),
                     "occluded": int((vis[:, vi] == 2).sum()), "points_using": int(used[vi]),
                     "rows": int((R.rv == vi).sum()), "dI_median": float(np.median(R.dI[R.rv == vi])) if (R.rv == vi).any() else None})
    return rows


def run_variant(data, prop, gp0, name, log, fit_gains, fit_o=False, sample_fn=None, n_iter=2, hub_weight=0.0, sym=False):
    log(f"== {name}")
    if not hub_weight and not sym:
        hist, glob = run_solve(data, prop, gp0, sample_fn=sample_fn, n_iter=n_iter, fit_global=True, fit_gains=fit_gains, fit_o=fit_o, log=log)
    else:
        hist, glob = run_solve(data, prop, gp0, sample_fn=sample_fn, n_iter=n_iter, fit_global=True, fit_gains=fit_gains, fit_o=fit_o, log=log,
                               hub_weight=hub_weight, sym=sym)
    return hist, glob


def run_calib_variant(data, prop, calib, o, gains_mode, gain_sd, sym, log, sample_fn=None, n_iter=2):
    """--calib-known：k、q、镜面项、比例随仰角的规律取标定值（calib_gp），只解法向与逐点反射率；取样、两遍、积分与其余 solve 相同。
    gains_mode=law：各段比例就是规律值（全局量全部固定）；prior：各段比例自由但以规律为先验中心（fit_gains_known），可与 --sym 合用。"""
    gp, el, lg = calib_gp(calib, data, prop, o)
    mdl = calib["model"]
    spec_deg = float(mdl.get("spec_deg", SPEC_DEG_DEFAULT))
    rec = {"model": mdl, "gains_mode": gains_mode, "seg_elev_deg": el, "gains_law": gp["gains"], "o": np.asarray(o, float)}
    log(f"== main_calib_known（已知法向标定：k {gp['k']:.3f}、q {gp['q']:.4f}、镜面项 {gp['spec']}、规律系数 {mdl['law']['coef']}；"
        f"各段比例{'按规律固定' if gains_mode == 'law' else '以规律为先验'}；闪光灯 ({o[0]:.1f}, {o[1]:.1f}) mm）")
    log(f"  各段仰角 {np.round(el, 1).tolist()}，规律给的比例 {np.round(gp['gains'], 3).tolist()}")
    if gains_mode == "law":
        if sym:
            log("  --calib-gains law 时全局量全部固定，--sym 不起作用")
        hist, glob = run_solve(data, prop, gp, sample_fn=sample_fn, n_iter=n_iter, fit_global=False, log=log, spec_deg=spec_deg)
    else:
        sigma = float(gain_sd) if gain_sd else max(float(mdl.get("jitter_sd") or 0.03), 0.005)
        rec["gain_prior_sd"] = sigma
        rec["sym"] = bool(sym)
        hist, glob = run_solve(data, prop, gp, sample_fn=sample_fn, n_iter=n_iter, fit_global=False, log=log, spec_deg=spec_deg, sym=sym,
                               known_gain_fit={"law_lg": lg, "sigma": sigma, "iters": GLOBAL_ITERS})
    rec["gains_final"] = hist[-1]["gp"]["gains"]
    return hist, glob, rec


def constraint_summary(data, summ, hist, hub_weight, sym):
    """--hub-weight、--sym 时另写进 result.json 的：两叶去掉的整体倾斜中位、毂面各段残差。"""
    tilts = {bl: [v["tilt_removed_deg"] for v in summ.values() if v["blade"] == bl and v.get("tilt_removed_deg") is not None]
             for bl in ("A", "B")}
    return {"hub_weight": hub_weight, "sym": bool(sym),
            "tilt_removed_median_deg": {bl: float(np.median(t)) if t else None for bl, t in tilts.items()},
            "hub": hub_report(data, hist[-1]["hub"], hist[-1]["gp"]) if "hub" in hist[-1] else None}


def cmd_solve(args):
    global HUB_MAX_THETA_DEG, GLOBAL_ITERS
    HUB_MAX_THETA_DEG = args.hub_max_theta_deg
    GLOBAL_ITERS = args.global_iters
    out = Path(args.out)
    res_dir = out / f"solve{args.tag}"
    res_dir.mkdir(parents=True, exist_ok=True)
    logf = open(res_dir / "log.txt", "w")

    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()
    data = Data(out)
    prop = Prop(args.recon)
    ch = find_chord_offsets(data, prop, log=log)
    (res_dir / "chords.json").write_text(json.dumps(json_safe(ch), ensure_ascii=False, indent=1))
    for k, v in ch.items():
        log(f"  弦线 {k}：横向位置 {v['y_mid']:+.2f} mm（{v['n_views']} 段，离散 {v['t_mid_spread']}），两边缘间距 {v['len_median']} mm，流水线弦长 {v['c_recon']:.2f} mm")
    shift_rec = None
    if args.chord_shift_mm:
        shift_rec = shift_chords(prop, args.chord_shift_mm)
        log(f"敏感性检验：各站弦线沿弦面法向挪 {args.chord_shift_mm:+.2f} mm（正为朝外、朝相机）；chords.json 记的是挪动前的位置")
    o_glass, o_sd, o_rms = led_offset_xy(out)
    log(f"闪光灯相对镜头（玻璃反光，o_z 取 0）：({o_glass[0]:.1f}, {o_glass[1]:.1f}) mm，标准差 ({o_sd[0]:.1f}, {o_sd[1]:.1f})，残差 {o_rms:.1f} 像素")
    pe0 = load_pe0(args.pe0) if args.pe0 else None
    gp0 = {"o": o_glass, "k": 3.0, "q": 0.0}
    variants = {}
    # --fix-gains（2026-10-13）：主变体各段亮度比例全固定为 1（fit_gains=False），检验“闪光灯每次强度相同”这个前提下凹深是否稳定；
    # 结果键名改为 main_gains_fixed，避免与比例自由的结果混淆。不带这个开关时与原来逐数相同。
    fix_gains = bool(getattr(args, "fix_gains", False))
    main_name = "main_gains_fixed" if fix_gains else "main_gains_free"
    cons = {"hub_weight": args.hub_weight, "sym": bool(args.sym)}
    if args.hub_weight or args.sym:
        log(f"不用参考卡的约束：桨毂顶面权重 {args.hub_weight}（毂面行夹角上限 {HUB_MAX_THETA_DEG or '不限'}），两叶对称 {'开' if args.sym else '关'}")
    calib = json.loads(Path(args.calib_known).read_text()) if getattr(args, "calib_known", None) else None
    cal_rec = None
    if calib is not None:
        # --calib-known（2026-10-23）：主变体用已知法向标定的模型；不带 --quick 时另算一组不用标定的默认做法作对照
        main_name = "main_calib_known"
        hist, glob, cal_rec = run_calib_variant(data, prop, calib, o_glass, args.calib_gains, args.calib_gain_sd, args.sym, log)
        cal_rec["path"] = str(args.calib_known)
        variants[main_name] = (hist, glob)
        if not args.quick:
            h_, g_ = run_variant(data, prop, gp0, "main_gains_free（对照：不用标定，各段增益自由，闪光灯位置取玻璃反光的值）", log,
                                 fit_gains=True, **cons)
            variants["main_gains_free"] = (h_, g_)
    else:
        hist, glob = run_variant(data, prop, gp0, main_name + ("（各段增益固定为 1，" if fix_gains else "（各段增益自由，") + "闪光灯位置取玻璃反光的值）",
                                 log, fit_gains=not fix_gains, **cons)
        variants[main_name] = (hist, glob)
        if not args.quick:
            for name, gp_, fg, fo, lut in (("no_gains", gp0, False, False, None),
                                           ("o_zero", {"o": np.zeros(3), "k": 3.0, "q": 0.0}, True, False, None),
                                           ("o_glass_plus_y8", {"o": o_glass + np.array([0, 8.0, 0]), "k": 3.0, "q": 0.0}, True, False, None),
                                           ("o_fitted_gains", gp0, True, True, None),
                                           ("lut_bt709", gp0, True, False, "bt709"),
                                           ("lut_srgb", gp0, True, False, "srgb")):
                d_ = data if lut is None else Data(out, lut_kind=lut)
                h_, g_ = run_variant(d_, prop, gp_, name, log, fit_gains=fg, fit_o=fo, **cons)
                variants[name] = (h_, g_)
    result = {"session": json.loads((out / "data" / "frames.json").read_text())["session"], "recon": str(args.recon),
              "pe0": args.pe0, "led_glass_xy": {"o": o_glass, "sd": o_sd, "rms_px": o_rms}, "variants": {}}
    if fix_gains:
        result["fix_gains"] = True
    if cal_rec is not None:
        result["calib_known"] = cal_rec
    for name, (h_, g_) in variants.items():
        summ = summarize(prop, h_, pe0)
        result["variants"][name] = {"globals": h_[-1]["gp"], "global_fit_history": g_, "headline": headline(prop, summ),
                                    "stations": summ, "partial_filter": {k: v for k, v in h_[-1]["partial"].items() if k != "ratios"}}
        if args.hub_weight or args.sym or cal_rec is not None:
            cs = constraint_summary(data, summ, h_, args.hub_weight, args.sym)
            result["variants"][name]["constraints"] = cs
            tm = cs["tilt_removed_median_deg"]
            log(f"[{name}] 去掉的整体倾斜中位 A {tm['A']:+.2f}° / B {tm['B']:+.2f}°"
                + ("" if cs["hub"] is None else f"；毂面相对残差绝对值中位 {cs['hub']['rel_resid_abs_median']:.3f}，"
                   f"各段 {[(r['segment'], round(r['theta_median_deg']), None if r['rel_resid_median'] is None else round(r['rel_resid_median'], 3)) for r in cs['hub']['segments']]}"))
        hl = result["variants"][name]["headline"]
        log(f"[{name}] r/R 0.40–0.80：凹深中位 {hl.get('concave_depth_mm_median', float('nan')):.3f} mm（最大 {hl.get('concave_depth_mm_absmax', float('nan')):.3f}），"
            f"偏离直线最大值中位 {hl.get('flat_max_mm_median', float('nan')):.3f} mm，两叶之差 RMS 中位 {hl.get('blade_diff_rms_mm_median', float('nan')):.3f} mm，"
            f"相对残差中位 {hl.get('resid_rel_rms_median_median', float('nan')):.3f}，面积差中位 {100 * hl.get('area_rel_diff_median', float('nan')):.1f}%")
    main_hist = variants[main_name][0]
    summ = result["variants"][main_name]["stations"]
    result["visibility"] = visibility_report(data, prop, main_hist[-1])
    result["iterations"] = []
    for it, h_ in enumerate(main_hist):
        s_ = summarize(prop, [h_], pe0)
        result["iterations"].append({k: {"h_lete": v.get("h_lete"), "concave_depth_mm": v.get("concave_depth_mm")} for k, v in s_.items()})
    # 每点的法向（主结果）
    pts_out = []
    last = main_hist[-1]
    for i, p in enumerate(last["pts"]):
        r = last["res"][i]
        rec = {"r_R": p[0][0], "blade": p[0][1], "s": p[2], "P_board_mm": last["P0"][i]}
        if r is not None:
            rec.update({"n_board": r["n"], "n_prop": prop.world_vec_to_prop(r["n"])[0], "rho": r["rho"], "segs": r["segs"],
                        "segs_list": r["segs_list"], "rows": r["rows"], "resid_rel_rms": r["resid_rel_rms"], "sd_n_deg": r["sd_n_deg"]})
        pts_out.append(rec)
    result["points_main"] = pts_out
    if shift_rec is not None:
        result["chord_shift"] = {"mm": args.chord_shift_mm, "stations": shift_rec}
    (res_dir / "result.json").write_text(json.dumps(json_safe(result), ensure_ascii=False, indent=1))
    write_station_csv(res_dir / "stations_main.csv", summ)
    plot_results(res_dir, prop, main_hist, summ, "real data, known-normal calibration" if cal_rec is not None else
                 ("real data, gains fixed to 1" if fix_gains else "real data, gains free"))
    cov = chord_view_coverage(data, prop, args.recon, main_hist[-1])
    write_rows_csv(res_dir / "coverage.csv", cov)
    (res_dir / "coverage.json").write_text(json.dumps(json_safe({"elev_tol_deg": GRAZE_ELEV_DEG, "min_az_deg": GRAZE_MIN_AZ_DEG,
                                                                 "chord_shift_mm": args.chord_shift_mm, "stations": cov}),
                                                       ensure_ascii=False, indent=1))
    for r in cov:
        me = r["used_on_min_abs_elev_deg"]
        log(f"  贴线帧 {r['r_R']:.2f}{r['blade']}：全部有板位姿 {r.get('all_board_graze', '-')}（后缘侧 {r.get('all_board_graze_te', '-')}）/"
            f"{r.get('all_board_n', '-')}，流水线选用 {r.get('selected_graze', '-')}/{r.get('selected_n', '-')}，"
            f"闪光灯开灯帧 {r['torch_on_graze']}/{r['torch_on_n']}，解算用到的 {r['used_on_graze']}/{r['used_on_n']}"
            f"（{r['used_segments']} 段，视线离弦面最近 {'-' if me is None else round(me, 1)}°）")
    log(f"写出 {res_dir}")


def cmd_synth(args):
    global HUB_MAX_THETA_DEG, GLOBAL_ITERS
    HUB_MAX_THETA_DEG = args.hub_max_theta_deg
    GLOBAL_ITERS = args.global_iters
    out = Path(args.out)
    res_dir = out / f"synth_{args.case}{args.tag}"
    res_dir.mkdir(parents=True, exist_ok=True)
    logf = open(res_dir / "log.txt", "w")

    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()
    data = Data(out)
    prop = Prop(args.recon)
    ch = json.loads((out / "solve" / "chords.json").read_text())
    for key in prop.st:
        prop.st[key]["y_mid"] = ch[f"{key[0]:.2f}{key[1]}"]["y_mid"]
    scene = json.loads(Path(args.truth_json).read_text()) if args.truth_json else None
    if scene is None:
        real = json.loads((out / "solve" / "result.json").read_text())
        g = real["variants"]["main_gains_free"]["globals"]
        gp_true = {"o": np.array(g["o"]), "k": g["k"], "q": g["q"], "gains": np.array(g["gains"]) if args.gains else None}
        truth = SynthTruth(data, prop, args.case, gp_true, rel_err=args.rel_err, seed=args.seed, brdf=args.brdf, err_mode=args.err_mode,
                           depth=args.concave_depth_mm)
    else:
        # --truth-json（scene 写的 scene.json）：真值 k、q、闪光灯位置、镜面项、各段比例（规律加随机波动）、噪声、反射模型都取它的；
        # 取样投到画面以外的为 nan
        g = {"o": scene["o"], "k": scene["k"], "q": scene["q"]}
        gp_true = {"o": np.array(scene["o"]), "k": scene["k"], "q": scene["q"], "gains": np.array(scene["gains"])}
        truth = SynthTruth(data, prop, args.case, gp_true, rho=scene["rho"], spec=tuple(scene["spec"]) if scene["spec"] else (0.0, 5.0),
                           noise=scene["noise"], rel_err=scene["rel_err"], seed=args.seed, brdf=scene.get("brdf", "model"),
                           err_mode=args.err_mode, depth=args.concave_depth_mm, tc=scene.get("tc", 0.10), bounds=True)
        log(f"真值取自 {args.truth_json}：镜面项 {scene['spec']}，比例随仰角规律 {scene['law']['coef']}、随机波动 {scene['jitter_sd']}，"
            f"各段比例 {np.round(scene['gains'], 3).tolist()}，反射 {scene.get('brdf', 'model')}，乘性误差 {scene['rel_err']}；凹深 {args.concave_depth_mm} mm")
    th = truth.truth_heights()
    if args.chord_shift_mm:
        shift_chords(prop, args.chord_shift_mm)      # 真实面已按原弦线建好（SynthTruth 里是拷贝），求解用挪过的弦线
        log(f"求解时弦线沿弦面法向挪 {args.chord_shift_mm:+.2f} mm（合成亮度按原弦线的真实面算）")
    gp0 = {"o": np.array(g["o"]) + np.array([args.o_err_x, args.o_err_y, 0.0]), "k": 3.0, "q": 0.0}
    if scene is None:
        log(f"合成：{args.case}，真值 k {g['k']:.2f}、q {g['q']:.3f}、闪光灯 {np.round(g['o'], 1).tolist()}、各段增益 {'用真机拟合值' if args.gains else '全为 1'}；"
            f"每段每点乘性误差 {args.rel_err:.2f}，噪声 {truth.noise}；求解时闪光灯位置偏 ({args.o_err_x}, {args.o_err_y}) mm，各段增益{'自由' if args.fit_gains else '固定为 1'}")
    else:
        log(f"合成：{args.case}，真值 k {g['k']:.2f}、q {g['q']:.3f}、闪光灯 {np.round(g['o'], 1).tolist()}、各段增益取 scene.json；"
            f"求解时闪光灯位置偏 ({args.o_err_x}, {args.o_err_y}) mm，"
            + ("用已知法向标定" if args.calib_known else f"各段增益{'自由' if args.fit_gains else '固定为 1'}"))
    calib = json.loads(Path(args.calib_known).read_text()) if args.calib_known else None
    cal_rec = None
    if calib is not None:
        hist, glob, cal_rec = run_calib_variant(data, prop, calib, gp0["o"], args.calib_gains, args.calib_gain_sd, args.sym, log,
                                                sample_fn=truth.sample)
        cal_rec["path"] = str(args.calib_known)
    elif not args.hub_weight and not args.sym:
        hist, glob = run_solve(data, prop, gp0, sample_fn=truth.sample, n_iter=2, fit_global=True, fit_gains=args.fit_gains, fit_o=False, log=log)
    else:
        log(f"不用参考卡的约束：桨毂顶面权重 {args.hub_weight}（合成毂面法向另转 {args.hub_err_deg}°），两叶对称 {'开' if args.sym else '关'}")
        hist, glob = run_solve(data, prop, gp0, sample_fn=truth.sample, n_iter=2, fit_global=True, fit_gains=args.fit_gains, fit_o=False, log=log,
                               hub_weight=args.hub_weight, sym=args.sym,
                               hub_sample_fn=lambda i, Pw, T, K: truth.sample_hub(i, Pw, T, K, args.hub_err_deg))
    pe0 = load_pe0(args.pe0) if args.pe0 else None
    summ = summarize(prop, hist, pe0, truth=th)
    hl = headline(prop, summ)
    settings = {k: v for k, v in vars(args).items() if not (k in SYNTH_NEW_DEFAULTS and v == SYNTH_NEW_DEFAULTS[k])}
    res = {"case": args.case, "gp_true": gp_true, "gp_solved": hist[-1]["gp"], "global_fit_history": glob, "headline": hl,
           "stations": summ, "settings": settings}
    if scene is not None:
        res["truth_eval"] = truth_tilt_eval(prop, summ, th)
        te = res["truth_eval"]["headline"]
        log(f"r/R 0.40–0.80 整体倾斜误差：A 中位 {te.get('tilt_err_median_A', float('nan')):+.2f}°、最大 {te.get('tilt_err_absmax_A', float('nan')):.2f}°；"
            f"B 中位 {te.get('tilt_err_median_B', float('nan')):+.2f}°、最大 {te.get('tilt_err_absmax_B', float('nan')):.2f}°；"
            f"±2° 以内 {te.get('tilt_within_tol')}/{te['stations']}；凹深误差最大 {te.get('depth_err_absmax', float('nan')):.3f} mm；"
            f"含倾斜的轮廓误差 RMS 中位 {te.get('err_rms_te_mm_median', float('nan')):.3f} mm")
    if cal_rec is not None:
        res["calib_known"] = cal_rec
    if args.hub_weight or args.sym:
        res["constraints"] = constraint_summary(data, summ, hist, args.hub_weight, args.sym)
        tm = res["constraints"]["tilt_removed_median_deg"]
        log(f"去掉的整体倾斜中位 A {tm['A']:+.2f}° / B {tm['B']:+.2f}°")
    (res_dir / "result.json").write_text(json.dumps(json_safe(res), ensure_ascii=False, indent=1))
    write_station_csv(res_dir / "stations.csv", summ)
    plot_results(res_dir, prop, hist, summ, f"synthetic {args.case}", truth=th)
    log(f"r/R 0.40–0.80：真值凹深中位 {np.median([v['truth']['concave_depth_mm'] for v in summ.values() if 0.4 <= v['r_R'] <= 0.8 and 'truth' in v]):.3f} mm，"
        f"解出 {hl.get('concave_depth_mm_median', float('nan')):.3f} mm；轮廓误差 RMS 中位 {hl.get('err_rms_mm_median', float('nan')):.3f} mm，"
        f"去掉线性项后 {hl.get('err_rms_detrended_mm_median', float('nan')):.3f} mm；类别 {hl['classes']}")


# synth 在 2026-10-23 新加的参数与默认值：取默认值时不写进 result.json 的 settings，使不带新参数时输出与原来逐字节相同
SYNTH_NEW_DEFAULTS = {"truth_json": None, "concave_depth_mm": 0.5, "calib_known": None, "calib_gains": "law", "calib_gain_sd": None}


# ---------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("extract")
    a.add_argument("session")
    a.add_argument("--torch-out", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--inset-mm", type=float, default=0.1927287238554763,
                   help="标记向内偏差（mm）；默认取流水线 recon_a/board_poses.json 的 marker_edge_inset_mm")
    a = sub.add_parser("led")
    a.add_argument("--out", required=True)
    a = sub.add_parser("calib")
    a.add_argument("--out", required=True)
    a = sub.add_parser("solve")
    a.add_argument("--out", required=True)
    a.add_argument("--recon", required=True, help="流水线输出目录（alignment.json、sections.csv、compare.json）")
    a.add_argument("--pe0", default=None)
    a.add_argument("--quick", action="store_true", help="只算主结果，不算对照")
    a.add_argument("--chord-shift-mm", type=float, default=0.0,
                   help="敏感性检验：各站弦线沿弦面法向整体挪这么多 mm（正为朝外、朝相机），默认 0 不挪")
    a.add_argument("--tag", default="", help="输出目录 <out>/solve<名字>/，默认 solve/")
    a.add_argument("--hub-weight", type=float, default=0.0,
                   help="不用参考卡：桨毂顶面（已知法向）的行按这个权重加进全局参数拟合，默认 0 不用")
    a.add_argument("--sym", action="store_true", help="不用参考卡：两叶对称约束（同站两叶整体倾斜之差的中位为 0），默认关")
    a.add_argument("--hub-max-theta-deg", type=float, default=None,
                   help="毂面行只用法向与光线夹角不超过这个角的（斜照时对毂面法向误差敏感），默认不限")
    a.add_argument("--global-iters", type=int, default=10, help="全局参数与逐点法向交替求的次数，默认 10（与原来相同）")
    a.add_argument("--fix-gains", action="store_true",
                   help="主变体各段亮度比例全固定为 1（不拟合），结果键 main_gains_fixed；默认关，不带时与原来相同")
    a.add_argument("--calib-known", default=None,
                   help="已知法向标定的 JSON（calib-known 的 calib.json）：k、q、镜面项、比例随仰角规律固定为标定值，只解法向与逐点反射率；"
                        "结果键 main_calib_known，不带 --quick 时另算 main_gains_free 作对照。默认不用")
    a.add_argument("--calib-gains", choices=["law", "prior"], default="law",
                   help="--calib-known 时各段比例：law 按规律固定（默认）；prior 自由但以规律为先验（可与 --sym 合用）")
    a.add_argument("--calib-gain-sd", type=float, default=None,
                   help="prior 时先验的标准差（对数），默认取标定 JSON 的 jitter_sd")
    a = sub.add_parser("synth")
    a.add_argument("--out", required=True)
    a.add_argument("--recon", required=True)
    a.add_argument("--pe0", default=None)
    a.add_argument("--case", choices=["concave", "flat"], required=True)
    a.add_argument("--tag", default="")
    a.add_argument("--gains", action="store_true", help="真值里各段增益用真机拟合值（默认全为 1）")
    a.add_argument("--fit-gains", action="store_true", help="求解时各段增益自由（与真机主结果相同）")
    a.add_argument("--rel-err", type=float, default=0.05)
    a.add_argument("--o-err-x", type=float, default=0.0)
    a.add_argument("--o-err-y", type=float, default=0.0)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--brdf", choices=["model", "minnaert"], default="model")
    a.add_argument("--err-mode", choices=["random", "smooth"], default="random")
    a.add_argument("--chord-shift-mm", type=float, default=0.0,
                   help="求解时弦线沿弦面法向挪这么多 mm（合成亮度仍按原弦线），默认 0")
    a.add_argument("--hub-weight", type=float, default=0.0, help="同 solve；合成数据里另造桨毂顶面的亮度")
    a.add_argument("--sym", action="store_true", help="同 solve")
    a.add_argument("--hub-max-theta-deg", type=float, default=None, help="同 solve")
    a.add_argument("--global-iters", type=int, default=10, help="同 solve")
    a.add_argument("--hub-err-deg", type=float, default=0.0,
                   help="合成毂面的真实法向比求解时假定的多绕展向转这么多度（检验毂面法向不准的影响），默认 0")
    a.add_argument("--truth-json", default=None, help="真值取自 scene 写的 scene.json（不再读 <out>/solve/result.json 的拟合值），默认不用")
    a.add_argument("--concave-depth-mm", type=float, default=0.5, help="concave 真值的凹深（mm），默认 0.5 与原来相同")
    a.add_argument("--calib-known", default=None, help="同 solve：用已知法向标定的 JSON 求解")
    a.add_argument("--calib-gains", choices=["law", "prior"], default="law", help="同 solve")
    a.add_argument("--calib-gain-sd", type=float, default=None, help="同 solve")
    a = sub.add_parser("scene", help="写一份合成会话（位姿、闪光灯、桨几何、真值），没有图像")
    a.add_argument("--out", required=True)
    a.add_argument("--face", choices=["concave", "convex"], required=True, help="哪一面朝上：concave 压力面（凹面），convex 吸力面（凸面）")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--k", type=float, default=3.3)
    a.add_argument("--q", type=float, default=0.15)
    a.add_argument("--rho", type=float, default=0.09)
    a.add_argument("--o-x", type=float, default=-15.3, help="闪光灯相对镜头（相机系 mm），默认取 10-04 玻璃反光的值")
    a.add_argument("--o-y", type=float, default=43.9)
    a.add_argument("--spec-A", type=float, default=0.3, help="镜面项强度（0 为没有），默认 0.3 与原来 synth 相同")
    a.add_argument("--spec-w", type=float, default=5.0, help="镜面项宽度（度），默认 5")
    a.add_argument("--law", type=float, nargs="+", default=[math.log(0.94)],
                   help="比例随仰角的规律系数（对数，t = (仰角−45°)/10°），默认 ln 0.94：每 10° 降 6%%")
    a.add_argument("--jitter-sd", type=float, default=0.03, help="各段比例在规律以外的随机波动（对数标准差），默认 0.03")
    a.add_argument("--noise", type=float, default=0.001)
    a.add_argument("--rel-err", type=float, default=0.05)
    a.add_argument("--brdf", choices=["model", "minnaert"], default="model")
    a.add_argument("--tc", type=float, default=0.10, help="凸面 Clark Y 的厚度比，默认 0.10")
    a.add_argument("--contour-noise-mm", type=float, default=0.0, help="凸面轮廓文件里每个点加的随机误差（mm），默认 0")
    a = sub.add_parser("calib-known", help="已知法向标定：用凸面朝上那次采集与它的外包轮廓标定 k、q、比例随仰角规律、镜面项")
    a.add_argument("--out", required=True, help="凸面朝上那次采集的 extract 输出（data/、led.json）")
    a.add_argument("--recon", required=True, help="这次采集的流水线输出目录（alignment.json、sections.csv、compare.json）")
    a.add_argument("--contours", default=None, help="外包轮廓文件，默认 <recon>/sections_contours.json（流水线 --contours-out）")
    a.add_argument("--tag", default="", help="输出目录 <out>/calib_known<名字>/")
    a.add_argument("--spec", choices=["auto", "on", "off"], default="auto",
                   help="标定结果带不带镜面项：auto 能分辨（A 的 2 倍标准差不含 0 且留出检验两半都变好）才带（默认）")
    a.add_argument("--law-order", type=int, default=1, help="比例随仰角规律的项数（1 为对数线性），默认 1")
    a.add_argument("--fit-o", action="store_true", help="闪光灯位置 x、y 也拟合（诊断）；默认取玻璃反光的值")
    a.add_argument("--spec-deg", type=float, default=SPEC_DEG_DEFAULT, help="θ 小于这个角的行不用，默认与 solve 相同")
    a.add_argument("--known-fit", choices=["poly", "interp"], default="poly", help="轮廓凸面怎么变成光滑面形，默认 poly")
    a.add_argument("--known-err-deg", type=float, default=0.0, help="模拟轮廓不准：各站桨叶角加这么多度（只给合成检验用），默认 0")
    a.add_argument("--known-err-mode", choices=["sys", "random"], default="sys")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--synth-truth", default=None, help="合成检验：亮度按 scene.json 的真值造（不读图像）")
    args = ap.parse_args(argv)
    if args.cmd == "solve":
        return cmd_solve(args)
    if args.cmd == "synth":
        return cmd_synth(args)
    if args.cmd == "calib":
        return cmd_calib(args)
    if args.cmd == "extract":
        return cmd_extract(args)
    if args.cmd == "led":
        return cmd_led(args)
    if args.cmd == "scene":
        return cmd_scene(args)
    if args.cmd == "calib-known":
        return cmd_calib_known(args)


if __name__ == "__main__":
    sys.exit(main())
