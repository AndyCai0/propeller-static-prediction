"""输入来源对判定的影响（2026-11-20）：手机实时判定读的是相机原始亮度，流水线读保存的 JPEG（实时接收的会话：手机压 HEVC → Mac 解码 → 存 JPEG）。
没有原始亮度可比，这里量两种“多压一次”对 board_gate_v1 判定的影响：
  A. raw/video.mov 解出的帧（只压过 HEVC）对比 frames/*.jpg（HEVC 之后再存 JPEG）；
  B. frames/*.jpg 再按质量 85 压一次 JPEG 对比原 JPEG。
会话只读。用法：input_source.py <会话目录> <py_v1 逐帧 JSON> <最多视频帧数> <输出.json>"""
import json, sys
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, "app/PropScan/pipeline")
from propscan.board import BoardPoseEstimator
from propscan import board_gate as BG
cv2.setNumThreads(1)
sess = Path(sys.argv[1]); ref = {f["frame_index"]: f for f in json.load(open(sys.argv[2]))["frames"]}; nmax = int(sys.argv[3])
meta = json.load(open(sess / "meta.json"))
gate = BG.BoardGateV1(BoardPoseEstimator(meta["board"]))
vf = [json.loads(l) for l in open(sess / "raw" / "video_frames.jsonl")]
cap = cv2.VideoCapture(str(sess / "raw" / "video.mov"))
rows = []
for i, rec in enumerate(vf[:nmax]):
    ok, img = cap.read()
    if not ok: break
    fi = rec.get("frames_index", -1)
    if fi is None or fi < 0 or fi not in ref: continue
    K = json.load(open(sess / "frames" / f"{fi:06d}.json"))["intrinsics"]
    gv = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    gj = cv2.imread(str(sess / "frames" / f"{fi:06d}.jpg"), cv2.IMREAD_GRAYSCALE)
    if gv.shape != gj.shape: continue
    _, enc = cv2.imencode(".jpg", gj, [cv2.IMWRITE_JPEG_QUALITY, 85]); gr = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    ev, er = gate.evaluate(gv, *K), gate.evaluate(gr, *K)
    rj = ref[fi]
    rows.append({"frame_index": fi, "jpg_ok": rj["ok"], "jpg_rms": rj["rms_px"], "video_ok": ev["ok"], "video_rms": ev["rms_px"],
                 "rejpg_ok": er["ok"], "rejpg_rms": er["rms_px"], "mean_absdiff_video_jpg": float(np.mean(np.abs(gv.astype(int) - gj.astype(int))))})
json.dump(rows, open(sys.argv[4], "w"))
def summ(k):
    a = [(r["jpg_ok"], r[k + "_ok"], r["jpg_rms"], r[k + "_rms"]) for r in rows]
    agree = np.mean([x == y for x, y, _, _ in a])
    d = np.array([q - p for _, _, p, q in a if p is not None and q is not None])
    flips_rej = sum(1 for x, y, _, _ in a if x and not y); flips_acc = sum(1 for x, y, _, _ in a if not x and y)
    print(f"  {k}: 判定一致 {100*agree:.1f}%（JPEG 合格→不合格 {flips_rej}、不合格→合格 {flips_acc}）；RMS 差 中位 {np.median(d):+.3f}、|差| 中位 {np.median(np.abs(d)):.3f}、90% {np.percentile(np.abs(d),90):.3f} px")
print(f"{sess.name}：{len(rows)} 帧；视频帧与 JPEG 的灰度平均绝对差 {np.median([r['mean_absdiff_video_jpg'] for r in rows]):.2f}")
summ("video"); summ("rejpg")
# 门槛附近：JPEG 上 RMS 在 3.5 到 4.5 px 的帧
near = [r for r in rows if r["jpg_rms"] is not None and 3.5 <= r["jpg_rms"] <= 4.5]
print(f"  JPEG 上 RMS 在 3.5–4.5 px 的帧 {len(near)}；其中视频帧判定不同 {sum(r['jpg_ok'] != r['video_ok'] for r in near)}")
