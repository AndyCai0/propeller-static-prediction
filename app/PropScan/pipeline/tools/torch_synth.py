#!/usr/bin/env python3
"""给 torch_check.py 做自测用的合成会话（2026-09-28 写；2026-10-03 加按位姿触发）：没有闪光灯试验的真机数据时，从一段已有会话造一份。

make：从已有会话（只读）取一段连续帧，缩小后按闪光灯试验的记录格式写成一个新会话。两种方式（--mode）：
  periodic  固定周期：先是起始标记段（开 --marker 帧、关 --marker 帧），之后第 k 帧计划状态为 ((k − 2×marker) // 周期) 为偶数时开；
            处理第 k 帧时按第 k+1 帧的计划下命令。
  pose      按位姿触发：按给定的触发时刻表（--bursts 逗号分隔的 torch_k；不给时按不规则的间隔自动排），在第 k 帧下达开灯命令、
            第 k + --burst 帧下达关灯命令，计划为开的帧是 k+1 到 k+burst（与手机端 TorchTrigger 相同）。每帧另记 torch_burst_id、
            torch_cell_id（按这一帧的 ARKit 位姿与源会话 coverage.json 的桨的位置算，做法与手机相同）、torch_reason、torch_cells_done、
            torch_bursts；events.jsonl 另记 torch_burst 与 torch_burst_end（手机端的估计，这里都写 valid = true）。
  两种方式都：每帧记 torch_k、torch_target、torch_cmd、torch_cmd_seq，events.jsonl 记 torch_strobe_start 与每条 torch_cmd；
  - 实际亮灯状态 = 延迟 --lag 帧后的命令状态（第 j 帧 = 第 j − lag 帧的 torch_cmd）；每隔 --partial-every 次切换，切换的那一帧只有上半部分变
    （模拟卷帘快门）；
  - 亮灯帧在线性亮度上加一项：amp × max(0, n·l) × (0.3 m / r)²，n 是竖直向上，l 是桨心指向相机的方向，r 是桨心到相机的距离。
    桨框投影（比 torch_check 用的桨框大 25%）里用 --amp-prop，框外用 --amp-bg。所以 torch_check 在桨掩码里算出的
    开、关差值应等于开帧的 amp_prop × 方向项（加上两帧之间本来的差别）；
  - 视频存成 MJPEG（质量 95），逐帧真值写进 truth.csv。
verify：读 torch_check 的输出与 truth.csv，逐项比较：延迟（按位姿触发时逐段）、分类、半亮帧、每对帧的差值平均、明暗格统计。

用法：
  torch_synth.py make <源会话> <新会话目录> [--mode periodic|pose] [--start-frame 900] [--frames 240] [--period 2] [--marker 10]
                 [--burst 4] [--bursts 12,47,...] [--lag 2] [--amp-prop 0.04] [--amp-bg 0.01] [--scale 0.5] [--partial-every 3]
  torch_synth.py verify <新会话目录> <torch_check 输出目录>
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import torch_check as TC  # noqa: E402
from propscan.session import arkit_pose_to_cv  # noqa: E402

cv2.setNumThreads(0)

# 不给 --bursts 时自动排的触发间隔（帧，循环使用）：不规则，冷却 1 秒（30 帧）以上
AUTO_GAPS = [37, 52, 41, 60, 45, 33]


def lin_to_srgb8(lin):
    lin = np.clip(lin, 0, 1)
    s = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1 / 2.4) - 0.055)
    return np.clip(np.round(s * 255), 0, 255).astype(np.uint8)


def make(a):
    src = TC.Session(Path(a.source))
    loc = src.coverage.get("location") or {}
    if not loc.get("centre_world_m"):
        raise SystemExit("源会话的 coverage.json 没有桨的位置")
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    (out / "raw").mkdir(parents=True)
    frames = src.frames[a.start_frame:a.start_frame + a.frames]
    w0, h0 = int(frames[0]["w"]), int(frames[0]["h"])
    W, H = int(round(w0 * a.scale)), int(round(h0 * a.scale))
    c_prop = np.array(loc["centre_world_m"], float)
    period, lag, lead, warm = a.period, a.lag, 1, a.warm
    pose_mode = a.mode == "pose"
    N = a.burst
    D_assumed = a.assumed_delay
    cells = TC.DEFAULT_CELLS
    nk = len(frames) - warm
    if pose_mode:
        if a.bursts:
            bursts = [int(x) for x in a.bursts.split(",") if x.strip()]
        else:
            bursts, k_, gi = [], 12, 0
            while k_ + N + lag + 8 < nk:
                bursts.append(k_)
                k_ += AUTO_GAPS[gi % len(AUTO_GAPS)]
                gi += 1
        burst_of = {}
        for bi, kb in enumerate(bursts):
            for kx in range(kb, kb + N + D_assumed + 3):
                burst_of[kx] = (bi + 1, kb)
    else:
        bursts, burst_of = [], {}

    st = {"writer": None, "cmd_on": False, "seq": 0, "cmd_t": None, "last_actual": False, "transitions": 0,
          "cells_done": set(), "n_bursts": 0}
    vpath = out / "raw" / "video.mov"
    truth, lines, events = [], [], []
    cmd_hist = {}
    M = a.marker

    def tgt(k):   # 固定周期，与 TorchStrobeSpec.targetOn 相同：起始标记段开 M 帧、关 M 帧，之后每 period 帧切换
        if k < 0:
            return False
        if k < M:
            return True
        if k < 2 * M:
            return False
        return ((k - 2 * M) // period) % 2 == 0

    def pose_target(k):   # 按位姿触发，与 TorchTrigger 相同：计划为开的帧是触发帧 +1 到 +burst
        return any(kb + lead <= k < kb + lead + N for kb in bursts)

    def pose_cmd(k):      # 处理第 k 帧时要下达的命令（None = 不下达）
        if k in bursts:
            return True
        if any(k == kb + N for kb in bursts):
            return False
        return None

    if pose_mode:
        spec = {"mode": "pose", "level": 1.0, "warmup_s": 2.0, "lead_frames": lead, "lock_camera": True, "marker_frames": 0,
                "burst_frames": N, "assumed_delay_frames": D_assumed, "cooldown_s": 1.0, "max_triggers_per_cell": 3,
                "min_pairs_per_cell": 1, "stable_mm_s": 20.0, "stable_deg_s": 10.0, "stable_frames": 5, "speed_span_s": 0.1,
                "cells": cells}
    else:
        spec = {"mode": "periodic", "period_frames": period, "level": 1.0, "warmup_s": 2.0, "lead_frames": lead, "lock_camera": True,
                "marker_frames": a.marker}
    wanted = set(range(a.start_frame, a.start_frame + len(frames)))
    events.append({"event": "session_start", "t": frames[0]["t"] - 0.5, "synthetic_from": str(src.dir), "torch_strobe": spec})

    def process(n, img_full):
        j = n - a.start_frame
        f = frames[j]
        img = cv2.resize(img_full, (W, H), interpolation=cv2.INTER_AREA)
        k = j - warm
        line = dict(f)
        line["i"] = j
        line["w"], line["h"] = W, H
        K = [float(x) for x in f["K"]]
        line["K"] = [K[0] * a.scale, K[1] * a.scale, (K[2] + 0.5) * a.scale - 0.5, (K[3] + 0.5) * a.scale - 0.5]
        line["frames_index"] = None
        line.pop("exif", None)
        actual = False
        partial = False
        Twc = arkit_pose_to_cv(f["pose"])
        az, el, _ = TC.view_angles(Twc[:3, 3], loc)
        cell = TC.cell_of(az, el, cells)
        burst_id = None
        if k < 0:
            line["torch_k"] = None
            line["torch_cmd"] = False
            line["torch_cmd_seq"] = 0
            if pose_mode:
                line["torch_reason"] = "waiting"
        else:
            if k == 0:
                ev = {"event": "torch_strobe_start", "t": f["t"], "frame_t": f["t"], "mode": spec["mode"], "level": 1.0,
                      "lead_frames": lead, "camera_locked": True, "synthetic": True}
                ev.update({"burst_frames": N, "assumed_delay_frames": D_assumed} if pose_mode
                          else {"period_frames": period, "marker_frames": a.marker})
                events.append(ev)
            line.update({"torch_k": k, "torch_target": pose_target(k) if pose_mode else tgt(k), "torch_cmd": st["cmd_on"],
                         "torch_cmd_seq": st["seq"], "torch_cmd_t": st["cmd_t"]})
            cmd_hist[k] = st["cmd_on"]
            if pose_mode:
                bo = burst_of.get(k)
                burst_id = bo[0] if bo else None
                if k in bursts:
                    st["n_bursts"] += 1
                    events.append({"event": "torch_burst", "t": f["t"], "burst_id": burst_id, "cell_id": cell,
                                   "cell_name": TC.cell_name(cell, cells) if cell is not None else None, "attempt": 1,
                                   "frame_k": k, "burst_frames": N, "off_command_k": k + N,
                                   "expected_on_k": [k + 1 + D_assumed, k + N + D_assumed], "judge_k": k + N + D_assumed + 2,
                                   "assumed_delay_frames": D_assumed, "az_deg": az, "el_deg": el, "synthetic": True})
                if bo and k == bo[1] + N + D_assumed + 2:
                    c0 = next((e["cell_id"] for e in events if e.get("event") == "torch_burst" and e.get("burst_id") == burst_id), None)
                    if c0 is not None:
                        st["cells_done"].add(c0)
                    events.append({"event": "torch_burst_end", "t": f["t"], "burst_id": burst_id, "cell_id": c0, "frame_k": k,
                                   "valid": True, "why_invalid": None, "cells_done": len(st["cells_done"]),
                                   "bursts": st["n_bursts"], "synthetic": True})
                line.update({"torch_burst_id": burst_id, "torch_cell_id": cell,
                             "torch_reason": "triggered" if k in bursts else ("burst" if burst_id else "synthetic"),
                             "torch_cells_done": len(st["cells_done"]), "torch_bursts": st["n_bursts"]})
                want = pose_cmd(k)
            else:
                want = tgt(k + lead)
            if want is not None and want != st["cmd_on"]:
                st["seq"] += 1
                st["cmd_on"] = want
                st["cmd_t"] = f["t"] + 0.004
                ct = st["cmd_t"]
                ev = {"event": "torch_cmd", "t": ct, "seq": st["seq"], "on": want, "level": 1.0, "frame_k": k,
                      "frame_t": f["t"], "t_request": ct, "t_start": ct + 0.0002, "t_done": ct + 0.0015, "ok": True,
                      "synthetic": True}
                if pose_mode:
                    ev["burst_id"] = burst_id
                events.append(ev)
            actual = cmd_hist.get(k - lag, False)
        last_actual = st["last_actual"]
        if actual != last_actual:
            st["transitions"] += 1
            partial = a.partial_every > 0 and st["transitions"] % a.partial_every == 0
        # 方向项
        v = Twc[:3, 3] - c_prop
        r = float(np.linalg.norm(v))
        fk = max(0.0, float(v[1] / r)) * (0.3 / r) ** 2
        lin = TC.SRGB_TO_LIN[img]
        if actual or (partial and last_actual):
            Tcw = np.linalg.inv(Twc)
            Kp = line["K"]
            uv_big = TC.project(TC.prop_box_world(loc, 1.25), Tcw, Kp)
            uv_one = TC.project(TC.prop_box_world(loc, 1.0), Tcw, Kp)
            hb = TC.hull_mask(uv_big, (H, W)).astype(np.float32) if uv_big is not None else np.zeros((H, W), np.float32)
            hb = cv2.GaussianBlur(hb, (0, 0), 4)
            if uv_one is not None:
                hb = np.maximum(hb, TC.hull_mask(uv_one, (H, W)).astype(np.float32))
            add = fk * (a.amp_prop * hb + a.amp_bg * (1 - hb))
            if a.amp_support > 0:
                # 支撑物（镀铬笔帽）上的镜面高光：只在支撑物圆柱里加，比桨强得多（2026-10-03 加）
                sw = TC.support_world(loc, 1000.0 * float((src.coverage.get("board") or {}).get("prop_above_board_m") or 0.0),
                                      a.support_radius_mm)
                uv_s = TC.project(sw, Tcw, Kp) if sw is not None else None
                if uv_s is not None:
                    add = add + fk * a.amp_support * TC.hull_mask(uv_s, (H, W)).astype(np.float32)
            if partial:
                # 切换发生在桨框所在行的中间（卷帘快门逐行曝光，上面的行先变）
                split = int(np.mean(uv_one[:, 1])) if uv_one is not None else H // 2
                split = min(max(split, 1), H - 1)
                rows = np.zeros((H, 1), np.float32)
                rows[:split] = 1.0
                # 上半部分已是新状态：新状态为开时只加上半，新状态为关时只加下半（上半已经关了）
                add = add * (rows if actual else (1 - rows))
            lin = lin + add[..., None]
        out_img = lin_to_srgb8(lin)
        if st["writer"] is None:
            wr_ = cv2.VideoWriter(str(vpath), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (W, H))
            wr_.set(cv2.VIDEOWRITER_PROP_QUALITY, 95)
            if not wr_.isOpened():
                raise SystemExit("VideoWriter 打不开")
            st["writer"] = wr_
        st["writer"].write(out_img)
        lines.append(line)
        truth.append({"i": j, "torch_k": k if k >= 0 else "", "actual_on": int(actual), "partial": int(partial),
                      "dir_factor": round(fk, 6), "add_prop": round(fk * a.amp_prop if actual else 0.0, 7),
                      "cam_dist_m": round(r, 4), "cam_elev_deg": round(float(np.degrees(np.arcsin(v[1] / r))), 2),
                      "burst_id": burst_id if burst_id is not None else "", "cell": cell if cell is not None else ""})
        st["last_actual"] = actual

    TC.decode(src, wanted, process, print)
    writer = st["writer"]
    transitions = st["transitions"]
    writer.release()
    with open(out / "raw" / "video_frames.jsonl", "w") as fh:
        for ln in lines:
            fh.write(json.dumps(ln, ensure_ascii=False) + "\n")
    with open(out / "raw" / "events.jsonl", "w") as fh:
        for e in sorted(events, key=lambda e: e["t"]):
            fh.write(json.dumps(e, ensure_ascii=False) + "\n")
    meta = dict(src.meta)
    meta["session_id"] = out.name
    meta["notes"] = f"synthetic torch {a.mode} from {src.dir.name} frames {a.start_frame}..{a.start_frame + a.frames - 1}"
    meta["torch_strobe"] = spec
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    shutil.copy(src.dir / "coverage.json", out / "coverage.json")
    with open(out / "truth.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(truth[0].keys()))
        wr.writeheader()
        wr.writerows(truth)
    params = vars(a).copy()
    params.update({"out_size": [W, H], "transitions": transitions, "bursts_k": bursts})
    (out / "synth_params.json").write_text(json.dumps(params, indent=2, ensure_ascii=False))
    print(f"写出 {out}：{len(lines)} 帧 {W}×{H}，{'按位姿触发 ' + str(len(bursts)) + ' 次，' if pose_mode else ''}"
          f"切换 {transitions} 次，其中半亮帧 {sum(t['partial'] for t in truth)} 个")


def verify(a):
    sdir, cdir = Path(a.session), Path(a.check)
    truth = {int(r["i"]): r for r in csv.DictReader(open(sdir / "truth.csv"))}
    params = json.loads((sdir / "synth_params.json").read_text())
    pose_mode = params.get("mode", "periodic") == "pose"
    res = json.loads((cdir / "torch_check.json").read_text())
    rows = list(csv.DictReader(open(cdir / "frames.csv")))
    lines = [f"方式：{'按位姿触发' if pose_mode else '固定周期'}"]
    ok_all = True

    def chk(cond, text):
        nonlocal ok_all
        ok_all &= bool(cond)
        lines.append(("PASS  " if cond else "FAIL  ") + text)

    L = res["lag"]["torch_cmd"]["best_lag_frames"]
    chk(L == params["lag"], f"延迟：工具给出 {L} 帧，真值 {params['lag']} 帧")
    segs = res.get("segments") or []
    ds = [s.get("delay") for s in segs]
    if pose_mode:
        chk(len(segs) == len(params["bursts_k"]) and all(d == params["lag"] for d in ds),
            f"逐段延迟：{len(segs)} 段（真值 {len(params['bursts_k'])} 次开灯），各段 {ds}，真值都是 {params['lag']}；"
            f"唯一的 {sum(1 for s in segs if s.get('unique'))} 段")
    else:
        nd = sum(1 for d in ds if d == params["lag"])
        lines.append(f"      逐段延迟（固定周期，参考）：{len(segs)} 段里 {nd} 段等于真值；分布 {res['lag']['per_segment']['histogram']}")
    tp = [r for r in rows if int(truth[int(r["video_i"])]["partial"])]
    tn = [r for r in rows if not int(truth[int(r["video_i"])]["partial"])]
    used = [r for r in tn if not int(r["partial"])]
    wrong = sum(int(r["actual_on"]) != int(truth[int(r["video_i"])]["actual_on"]) for r in used)
    chk(wrong == 0, f"分类：工具认为可用、真值也是完整帧的 {len(used)} 帧里与真值不同 {wrong} 个")
    found = sum(int(r["partial"]) for r in tp)
    false_p = sum(int(r["partial"]) for r in tn)
    chk(found >= 0.9 * len(tp) and false_p <= len(tn) // 5,
        f"半亮帧：真值 {len(tp)} 个，工具排除了 {found} 个；另排除完整帧 {false_p} 个（含两端与中间亮度的帧）")
    good = [p for p in res["signal_pairs"] if "diff_mean" in p]
    errs, rel, xs, ys = [], [], [], []
    for p in good:
        tv = float(truth[p["a"]]["add_prop"])
        errs.append(p["diff_mean"] - tv)
        rel.append((p["diff_mean"] - tv) / tv if tv > 0 else np.nan)
        xs.append(tv)
        ys.append(p["diff_mean"])
    if good:
        errs, rel = np.array(errs), np.array(rel)
        corr = float(np.corrcoef(xs, ys)[0, 1]) if len(xs) > 2 and np.std(xs) > 0 else float("nan")
        chk(np.nanmedian(np.abs(rel)) < 0.1,
            f"差值平均：{len(good)} 对，相对真值的误差中位 {100 * np.nanmedian(rel):+.1f}%，绝对值中位 {100 * np.nanmedian(np.abs(rel)):.1f}%，"
            f"最大 {100 * np.nanmax(np.abs(rel)):.1f}%；真值 {min(xs):.4f} 到 {max(xs):.4f}，与工具结果的相关系数 {corr:.3f}")
        wrong_on = sum(1 for p in good if not int(truth[p["a"]]["actual_on"]) or int(truth[p["b"]]["actual_on"]))
        chk(wrong_on == 0, f"帧对：{len(good)} 对里开帧真值不是开或关帧真值不是关的 {wrong_on} 对")
    else:
        chk(False, "没有可用的开、关帧对")
    # 明暗格统计
    cells = res.get("cells") or {}
    tab = cells.get("table") or []
    n_pairs = res["pairs_selection"]["signal_pairs_found"]
    chk(sum(c["pairs"] for c in tab) == n_pairs and sum(c["measured_pairs"] for c in tab) == len(good),
        f"明暗格统计：各格帧对之和 {sum(c['pairs'] for c in tab)} 等于帧对总数 {n_pairs}，算了的之和 {sum(c['measured_pairs'] for c in tab)} 等于 {len(good)}；"
        f"有有效帧对的格 {cells.get('cells_with_valid_pair')}：" + "、".join(f"{c['cell']} 号 {c['pairs']} 对" for c in tab))
    if pose_mode:
        tcells = {}
        for r in truth.values():
            if r["burst_id"] != "" and r["cell"] != "" and r["torch_k"] != "" and int(r["torch_k"]) in params["bursts_k"]:
                tcells[int(r["burst_id"])] = int(r["cell"])
        seg_cells = {s.get("burst_id"): s.get("cell") for s in segs}
        chk(all(seg_cells.get(b) == c for b, c in tcells.items()) and all(s.get("pairs", 0) > 0 for s in segs),
            f"按位姿触发：每段都有帧对，每段的格子与触发时的真值相同（{len(tcells)} 段）")
        pv = cells.get("phone_vs_tool") or {}
        chk(pv.get("compared") == len(segs) and pv.get("agree") == len(segs),
            f"手机端估计与工具逐段一致：{pv.get('agree')}/{pv.get('compared')}")
    s = res["summary"]
    lines.append(f"工具判断：{s.get('verdict')}，逐像素信噪比 {s.get('snr_per_pixel')}，5×5 后 {s.get('snr_5x5')}，闪光灯/环境 {s.get('ratio_median')}")
    lines.append("全部通过" if ok_all else "有未通过项")
    txt = "\n".join(lines)
    print(txt)
    (cdir / "verify.txt").write_text(txt + "\n")
    return 0 if ok_all else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("make")
    m.add_argument("source")
    m.add_argument("out")
    m.add_argument("--mode", choices=["periodic", "pose"], default="periodic")
    m.add_argument("--start-frame", type=int, default=900)
    m.add_argument("--frames", type=int, default=240)
    m.add_argument("--warm", type=int, default=10, help="开始前的帧数")
    m.add_argument("--period", type=int, default=2)
    m.add_argument("--marker", type=int, default=10, help="固定周期的起始标记段：先开、再关各这么多帧（与采集端默认相同）")
    m.add_argument("--burst", type=int, default=4, help="按位姿触发：每次开几帧")
    m.add_argument("--assumed-delay", type=int, default=2, help="按位姿触发：手机端假定的延迟（只影响 burst_id 的范围与事件）")
    m.add_argument("--bursts", default=None, help="按位姿触发的触发时刻表（逗号分隔的 torch_k）；不给时按不规则的间隔自动排")
    m.add_argument("--lag", type=int, default=2)
    m.add_argument("--amp-prop", type=float, default=0.04)
    m.add_argument("--amp-bg", type=float, default=0.01)
    m.add_argument("--scale", type=float, default=0.5)
    m.add_argument("--partial-every", type=int, default=3)
    m.add_argument("--amp-support", type=float, default=0.0,
                   help="开灯帧在支撑物圆柱（轴过桨心，从板面到桨心以下 6 mm）里另加的线性亮度，模拟镀铬笔帽的镜面高光；默认 0 不加")
    m.add_argument("--support-radius-mm", type=float, default=6.0, help="--amp-support 用的支撑物半径（默认 6 mm，笔帽）")
    v = sp.add_parser("verify")
    v.add_argument("session")
    v.add_argument("check")
    a = ap.parse_args(argv)
    return make(a) if a.cmd == "make" else verify(a)


if __name__ == "__main__":
    sys.exit(main() or 0)
