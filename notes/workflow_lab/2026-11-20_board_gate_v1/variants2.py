"""v1 细化方式的对照：在旧规则 RMS < 3.5 px 的帧（抽样）上比较 RMS、标记数、相机中心与 4K 直接检测（流水线原做法）的差。"""
import json, sys, time
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, "app/PropScan/pipeline")
from propscan.board import BoardPoseEstimator
from propscan.board_gate import box_downscale
cv2.setNumThreads(1)
sess = Path(sys.argv[1]); F = json.load(open(sys.argv[2]))["frames"]; step = int(sys.argv[3])
meta = json.load(open(sess / "meta.json"))
est = BoardPoseEstimator(meta["board"], inset_mm=0.22)
crit = (cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS, 30, 0.1)
def det(f, small_win):
    p = cv2.aruco.DetectorParameters(); p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX; p.cornerRefinementWinSize = small_win
    return cv2.aruco.ArucoDetector(est.dictionary, p)
D4, D2 = det(4, 3), det(2, 3)
def run(g, f, D, wins):
    s = box_downscale(g, f) if f > 1 else g
    cs, ids, _ = D.detectMarkers(s)
    if ids is None: return [], []
    keep = [(c.reshape(4, 2), int(i)) for c, i in zip(cs, ids.flatten()) if int(i) in est.obj]
    if not keep: return [], []
    pts = (np.concatenate([c for c, _ in keep]).astype(np.float32) * np.float32(f) + np.float32((f - 1) / 2)).reshape(-1, 1, 2)
    for w in wins: pts = cv2.cornerSubPix(g, pts, (w, w), (-1, -1), crit)
    pts = pts.reshape(-1, 2)
    return [pts[4*k:4*k+4].astype(np.float64) for k in range(len(keep))], [i for _, i in keep]
V = {"f4_w5": (4, D4, [5]), "f4_w9_w5": (4, D4, [9, 5]), "f4_w11_w5": (4, D4, [11, 5]), "f2_w5": (2, D2, [5]), "f2_w7_w5": (2, D2, [7, 5])}
res = {k: {"rms": [], "dc": [], "dn": [], "t": 0.0, "acc": 0} for k in V}
sel = [f for f in F if f["legacy_rms"] is not None][::step]
nref_acc = 0
for f in sel:
    fi = f["frame_index"]
    g = cv2.imread(str(sess / "frames" / f"{fi:06d}.jpg"), cv2.IMREAD_GRAYSCALE)
    K = json.load(open(sess / "frames" / f"{fi:06d}.json"))["intrinsics"]
    cr, ir = est.detect(g)
    if len(ir) < 4: continue
    Tr, rr = est.solve(cr, ir, *K)
    cref = -Tr[:3, :3].T @ Tr[:3, 3]
    good = rr < 3.5
    nref_acc += rr <= 4
    for k, (fac, D, wins) in V.items():
        t0 = time.perf_counter(); c, i = run(g, fac, D, wins); res[k]["t"] += time.perf_counter() - t0
        if len(i) < 4: continue
        T, r = est.solve(c, i, *K)
        res[k]["acc"] += r <= 4
        if good:
            res[k]["rms"].append(r); res[k]["dc"].append(np.linalg.norm(-T[:3, :3].T @ T[:3, 3] - cref)); res[k]["dn"].append(len(i) - len(ir))
print(f"{sess.name}: 抽 {len(sel)} 帧；4K 直接检测（偏差 0.22）≤4 px 的 {nref_acc}")
for k, r in res.items():
    print(f"  {k:10s} ≤4px {r['acc']:4d}  好帧 RMS 中位 {np.median(r['rms']):.3f} 90% {np.percentile(r['rms'],90):.3f}  相机中心差 mm 中位 {np.median(r['dc']):.2f} 90% {np.percentile(r['dc'],90):.2f}  "
          f"标记数差 中位 {np.median(r['dn']):+.0f}  用时 {1000*r['t']/len(sel):.0f} ms/帧(Python)")
