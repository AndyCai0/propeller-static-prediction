"""board_gate_v1 原型：比较几种“缩小图检测 + 原图细化”的做法与流水线 4K 直接检测的 RMS、标记数和用时。只读会话。"""
import json, sys, time
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, "app/PropScan/pipeline")
from propscan.board import BoardPoseEstimator, grid_board_corners, INWARD

cv2.setNumThreads(1)
BOARD = {"type": "aruco_grid", "dict": "DICT_4X4_50", "cols": 8, "rows": 6, "marker_mm": 22, "gap_mm": 6}

def box_down(g, f):
    h, w = g.shape[0] // f, g.shape[1] // f
    s = g[:h * f, :w * f].reshape(h, f, w, f).astype(np.uint32).sum(axis=(1, 3))
    n = f * f
    return ((s + n // 2) // n).astype(np.uint8)

class V1:
    def __init__(self, factor=4, small_refine="none", small_win=3, full_win=5, inset=0.22):
        self.f = factor; self.full_win = full_win
        p = cv2.aruco.DetectorParameters()
        if small_refine == "subpix":
            p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX; p.cornerRefinementWinSize = small_win
        else:
            p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE
        self.det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), p)
        self.est = BoardPoseEstimator(BOARD, min_markers=4, inset_mm=inset)
    def run(self, gray, K):
        f = self.f
        small = box_down(gray, f) if f > 1 else gray
        cs, ids, _ = self.det.detectMarkers(small)
        if ids is None: return 0, None, None
        keep = [(c.reshape(4, 2), int(i)) for c, i in zip(cs, ids.flatten()) if int(i) < 48]
        if not keep: return 0, None, None
        pts = np.concatenate([c for c, _ in keep]).astype(np.float32) * f + (f - 1) / 2.0
        if self.full_win > 0:
            pts = cv2.cornerSubPix(gray, pts.reshape(-1, 1, 2), (self.full_win, self.full_win), (-1, -1),
                                   (cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS, 30, 0.1)).reshape(-1, 2)
        corners = [pts[4 * k:4 * k + 4].astype(np.float64) for k in range(len(keep))]
        ids_ = [i for _, i in keep]
        if len(ids_) < 4: return len(ids_), None, None
        T, rms = self.est.solve(corners, ids_, *K)
        return len(ids_), T, rms

if __name__ == "__main__":
    sess = Path(sys.argv[1]); bp = json.load(open(sys.argv[2])); step = int(sys.argv[3]); out = sys.argv[4]
    variants = {
        "f4_none_w5": V1(4, "none", full_win=5),
        "f4_sub3_w5": V1(4, "subpix", 3, 5),
        "f4_sub3_w0": V1(4, "subpix", 3, 0),
        "f2_none_w5": V1(2, "none", full_win=5),
        "f2_sub3_w5": V1(2, "subpix", 3, 5),
    }
    ref = BoardPoseEstimator(BOARD, min_markers=4, inset_mm=bp["marker_edge_inset_mm"])
    ref22 = BoardPoseEstimator(BOARD, min_markers=4, inset_mm=0.22)
    rows = []; tm = {k: 0.0 for k in variants}; tm["ref"] = 0.0
    for r in bp["frames"][::step]:
        fi = r["frame_index"]
        fj = json.load(open(sess / "frames" / f"{fi:06d}.json"))
        g = cv2.imread(str(sess / "frames" / f"{fi:06d}.jpg"), cv2.IMREAD_GRAYSCALE)
        K = fj["intrinsics"]
        row = {"frame_index": fi, "pipe_n": r["n_markers"], "pipe_rms": r["reprojection_rms_px"], "pipe_reason": r["rejection_reason"]}
        t0 = time.perf_counter(); T, n, rms = ref.estimate(g, *K); tm["ref"] += time.perf_counter() - t0
        row["ref_n"] = n; row["ref_rms"] = rms
        if n >= 4:
            c, i = ref.last_detail["corners"], ref.last_detail["ids"]
            _, row["ref22_rms"] = ref22.solve(c, i, *K)
        for k, v in variants.items():
            t0 = time.perf_counter(); n, T, rms = v.run(g, K); tm[k] += time.perf_counter() - t0
            row[k + "_n"] = n; row[k + "_rms"] = rms
            row[k + "_above"] = None if T is None else bool(np.linalg.inv(T)[2, 3] > 0)
        rows.append(row)
    json.dump({"rows": rows, "time_s": tm, "n": len(rows)}, open(out, "w"), indent=1)
    print("frames", len(rows), {k: round(v / len(rows) * 1000, 1) for k, v in tm.items()}, "ms/frame")
