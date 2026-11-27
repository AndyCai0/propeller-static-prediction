"""流水线 board_gate_v1（propscan/board_gate.py）逐帧判定。候选帧取已有 board_poses.json 里的帧（追踪正常的候选帧），会话只读。
输出 JSON：逐帧 frame_index、ok、reason、n_markers、rms_px，以及旧规则（该 board_poses.json）的判定。"""
import json, sys, time
from pathlib import Path
import cv2
sys.path.insert(0, "app/PropScan/pipeline")
from propscan.board import BoardPoseEstimator
from propscan import board_gate as BG
cv2.setNumThreads(1)
sess, bp_path, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
bp = json.load(open(bp_path))
meta = json.load(open(sess / "meta.json"))
gate = BG.BoardGateV1(BoardPoseEstimator(meta["board"], min_markers=BG.MIN_MARKERS))
rows = []; t0 = time.time()
for r in bp["frames"]:
    fi = r["frame_index"]
    K = json.load(open(sess / "frames" / f"{fi:06d}.json"))["intrinsics"]
    g = cv2.imread(str(sess / "frames" / f"{fi:06d}.jpg"), cv2.IMREAD_GRAYSCALE)
    e = gate.evaluate(g, *K)
    rows.append({"frame_index": fi, "t_sec": r["t_sec"], "ok": e["ok"], "reason": e["reason"], "n_markers": e["n_markers"], "rms_px": e["rms_px"],
                 "legacy_ok": r["rejection_reason"] is None, "legacy_reason": r["rejection_reason"], "legacy_n": r["n_markers"],
                 "legacy_rms": r["reprojection_rms_px"]})
json.dump({"session": str(sess), "constants": BG.constants(), "legacy_max_rms_px": bp["max_rms_px"],
           "legacy_inset_mm": bp["marker_edge_inset_mm"], "frames": rows, "elapsed_s": time.time() - t0}, open(out, "w"))
n = len(rows); a = sum(x["ok"] for x in rows); la = sum(x["legacy_ok"] for x in rows)
print(sess.name, n, "v1 ok", a, f"{a/n:.3f}", "legacy ok", la, f"{la/n:.3f}", f"{time.time()-t0:.0f}s")
