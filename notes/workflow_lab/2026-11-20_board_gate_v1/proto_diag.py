import json, sys
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).parent))
from proto import V1, BOARD, box_down
from propscan.board import BoardPoseEstimator
cv2.setNumThreads(1)
sess = Path(sys.argv[1]); d = json.load(open(sys.argv[2]))
R = [r for r in d["rows"] if r["ref_rms"] is not None and r["f4_sub3_w5_rms"] is not None]
R.sort(key=lambda r: -abs(r["f4_sub3_w5_rms"] - r["ref_rms"]))
ref = BoardPoseEstimator(BOARD, min_markers=4, inset_mm=0.22)
for win in [5]:
  v = V1(4, "subpix", 3, win)
  for r in R[:12]:
    fi = r["frame_index"]; g = cv2.imread(str(sess / "frames" / f"{fi:06d}.jpg"), cv2.IMREAD_GRAYSCALE)
    K = json.load(open(sess / "frames" / f"{fi:06d}.json"))["intrinsics"]
    c0, i0 = ref.detect(g)
    small = box_down(g, 4)
    cs, ids, _ = v.det.detectMarkers(small)
    keep = {int(i): c.reshape(4, 2) * 4 + 1.5 for c, i in zip(cs, ids.flatten()) if int(i) < 48}
    pts = np.concatenate(list(keep.values())).astype(np.float32)
    ref_pts = cv2.cornerSubPix(g, pts.reshape(-1, 1, 2).copy(), (5, 5), (-1, -1), (cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS, 30, 0.1)).reshape(-1, 4, 2)
    m0 = dict(zip(i0, c0))
    common = [i for i in keep if i in m0]
    init_err = [np.abs(keep[i] - m0[i]).max() for i in common]
    fin_err = [np.abs(ref_pts[k] - m0[i]).max() for k, i in enumerate(keep) if i in m0]
    _, rms_common_ref = ref.solve([m0[i] for i in common], common, *K)
    print(fi, "ref", r["ref_n"], round(r["ref_rms"], 2), "v1", r["f4_sub3_w5_n"], round(r["f4_sub3_w5_rms"], 2),
          "only_v1", sorted(set(keep) - set(m0)), "only_ref", sorted(set(m0) - set(keep)),
          "init err med/max %.2f/%.2f" % (np.median(init_err), np.max(init_err)), "final med/max %.2f/%.2f" % (np.median(fin_err), np.max(fin_err)),
          "ref rms on common %.2f" % rms_common_ref)
