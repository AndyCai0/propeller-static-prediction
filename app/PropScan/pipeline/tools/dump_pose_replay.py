#!/usr/bin/env python3
"""把一份已定位的桌面模式会话导出成只含位姿的回放数据，给 Core/Tests/run_guide_replay.sh 的 --poses 用（2026-09-28）。

用途：检查覆盖统计（四环与测厚度的格子）在真机数据上的结果。不用画面，桨的位置直接取手机 coverage.json 里定下的位置，
所以很快，也不依赖找桨。找桨与定位的回放仍用 dump_guide_testdata.py。

输出 JSON：
  location        手机定下的桨心（世界系，米）、展向、标称半径；raised（桨比板面或桌面高 20 mm 以上）；located_at_s（从第一帧算起第几秒给出位置）
  frames          原始记录 raw/video_frames.jsonl 的每一帧：t、是否追踪正常、曝光时间、内参、画面大小、位姿（列主序 16 个数）、frames/ 里的帧号
  reference       本流水线 tabletop.coverage_report 在 frames/ 的帧上的结果（桌面坐标系取世界系竖直向上、原点在手机定的桨心、x 沿手机定的展向），
                  不按模糊筛选一份、模糊不超过 3 像素一份（流水线的模糊按"平移加转动"的上限估计，与手机的算法不同）

用法：python3 tools/dump_pose_replay.py <会话目录> --out <输出.json>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from propscan.session import Session  # noqa: E402
from propscan import tabletop as TT  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-reference", action="store_true", help="不算流水线的覆盖统计")
    ap.add_argument("--coverage", default=None,
                    help="手机端 coverage.json 的路径（2026-10-25 加）。不写时取会话目录里的；Mac 端实时接收写的会话文件夹（名字以 _2 结尾）里没有它，"
                         "手机的在从手机拷来的同名文件夹里，这时用这个选项指过去")
    a = ap.parse_args(argv)
    root = Path(a.session)
    cov = json.loads(Path(a.coverage or root / "coverage.json").read_text())
    loc = cov.get("location")
    if not loc:
        raise SystemExit("coverage.json 里没有定下的桨的位置")
    board = cov.get("board") or {}
    used = board.get("prop_above_board_used_m")
    raised = (used or 0) >= 0.020 if used is not None else (cov.get("prop_raise_m") or 0) > 0
    R = cov.get("nominal_radius_m") or loc["radius_est_m"]
    frames = []
    for line in (root / "raw" / "video_frames.jsonl").read_text().splitlines():
        d = json.loads(line)
        pose = d["pose"]
        if isinstance(pose, str):
            pose = json.loads(pose)
        frames.append([d["t"], 1 if d.get("tracking") == "追踪正常" else 0, d.get("exposure_s") or 0.0, *d["K"], d["w"], d["h"], *pose,
                       -1 if d.get("frames_index") is None else d["frames_index"]])
    out = {"session": root.name, "centre_world_m": loc["centre_world_m"], "axis_world": loc["axis_world"], "radius_m": R,
           "raised": bool(raised), "located_at_s": board.get("provisional_at_s"), "settled_at_s": board.get("settled_at_s"),
           "frame_fields": ["t", "tracked", "exposure_s", "fx", "fy", "cx", "cy", "w", "h", "pose16", "frames_index"],
           "frames": frames}
    if not a.no_reference:
        sess = Session(str(root))
        raw_info = TT.load_raw_info(sess)
        ok = TT.tracked_frames(sess, raw_info)
        blur = TT.estimate_blur_px(sess, raw_info, 300.0)
        n = np.array([0.0, 1.0, 0.0])
        T_tw = TT.table_frame(n, np.array(loc["centre_world_m"]) * 1000.0, x_hint=np.array(loc["axis_world"]))
        out["reference"] = {"frames_ok": len(ok),
                            "no_blur_limit": TT.coverage_report(sess, ok, blur, T_tw, R * 1000.0, max_blur_px=None, raised=raised),
                            "blur3": TT.coverage_report(sess, ok, blur, T_tw, R * 1000.0, max_blur_px=3.0, raised=raised)}
        for line in TT.coverage_lines(out["reference"]["no_blur_limit"]):
            print("  流水线，不按模糊筛选：" + line)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False))
    print(f"写出 {len(frames)} 帧到 {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
