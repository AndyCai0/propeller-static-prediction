"""好帧（旧规则 RMS < 3 px）上 v1 与 4K 直接检测的标记集合与角点差：共同标记的角点差、只在一边检出的标记的单独残差。"""
import json, sys
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, "app/PropScan/pipeline")
from propscan.board import BoardPoseEstimator
from propscan import board_gate as BG
cv2.setNumThreads(1)
sess = Path(sys.argv[1]); F = json.load(open(sys.argv[2]))["frames"]; inset = float(sys.argv[3])
meta = json.load(open(sess / "meta.json"))
gate = BG.BoardGateV1(BoardPoseEstimator(meta["board"]))
ref = BoardPoseEstimator(meta["board"], inset_mm=inset)
sel = [f for f in F if f["legacy_rms"] is not None and f["legacy_rms"] < 3 and f["rms_px"] is not None][::12][:80]
cd, only_v1, only_ref, rms_common_v1, rms_common_ref, rv, rl = [], 0, 0, [], [], [], []
per_marker_err_onlyv1, per_marker_err_common = [], []
for f in sel:
    fi = f["frame_index"]
    g = cv2.imread(str(sess / "frames" / f"{fi:06d}.jpg"), cv2.IMREAD_GRAYSCALE)
    K = json.load(open(sess / "frames" / f"{fi:06d}.json"))["intrinsics"]
    cv_, iv = gate.detect(g); cr, ir = ref.detect(g)
    mv, mr = dict(zip(iv, cv_)), dict(zip(ir, cr))
    com = [i for i in iv if i in mr]
    only_v1 += len(set(iv) - set(ir)); only_ref += len(set(ir) - set(iv))
    for i in com: cd.append(np.abs(mv[i] - mr[i]).max())
    if len(com) >= 4:
        T1, r1 = gate.est.solve([mv[i] for i in com], com, *K); T2, r2 = ref.solve([mr[i] for i in com], com, *K)
        rms_common_v1.append(r1); rms_common_ref.append(r2)
        # 用 4K 解出的位姿（共同标记）量 v1 独有标记的残差
        T, _ = ref.solve([mr[i] for i in com], com, *K)
        Kc = np.array([[K[0], 0, K[2]], [0, K[1], K[3]], [0, 0, 1.]])
        rvec, _ = cv2.Rodrigues(T[:3, :3]); tvec = T[:3, 3]
        for i in set(iv):
            pr, _ = cv2.projectPoints(gate.est.obj[i].astype(np.float64), rvec, tvec, Kc, None)
            e = float(np.sqrt(np.mean(np.sum((pr.reshape(4, 2) - mv[i]) ** 2, axis=1))))
            (per_marker_err_common if i in mr else per_marker_err_onlyv1).append(e)
    rv.append(f["rms_px"]); rl.append(f["legacy_rms"])
cd = np.array(cd)
print(f"{len(sel)} 帧；共同标记角点差（px）中位 {np.median(cd):.3f} 90% {np.percentile(cd,90):.3f} 99% {np.percentile(cd,99):.3f}；只 v1 检出 {only_v1} 个、只 4K 检出 {only_ref} 个")
print(f"共同标记上 RMS：v1 中位 {np.median(rms_common_v1):.3f}、4K {np.median(rms_common_ref):.3f}；全部标记：v1 {np.median(rv):.3f}、4K {np.median(rl):.3f}")
print(f"按 4K 位姿量的单个标记残差：共同标记 中位 {np.median(per_marker_err_common):.2f} 90% {np.percentile(per_marker_err_common,90):.2f}；"
      f"只 v1 检出的 中位 {np.median(per_marker_err_onlyv1) if per_marker_err_onlyv1 else float('nan'):.2f} 90% {np.percentile(per_marker_err_onlyv1,90) if per_marker_err_onlyv1 else float('nan'):.2f}（{len(per_marker_err_onlyv1)} 个）")
