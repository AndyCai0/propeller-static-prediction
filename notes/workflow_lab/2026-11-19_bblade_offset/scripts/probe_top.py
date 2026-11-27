"""用 r0 存下的逐视角掩码，查某站某叶凸面顶上的点被哪些视角切掉。
对量得轮廓凸面侧（0.2c–0.8c 每 0.1c）沿朝相机法向 h = 0、0.1、0.2 … 0.8 mm 外推的点，统计每个点：
看得到它的视角数、判为桨外（带符号距离 < −0.5 像素，与流水线 tol_px 一致）的视角数，以及这些视角与弦平面的夹角。
用法：probe_top.py <run 目录> <站 r/R> <叶>"""
import json, sys, math
from pathlib import Path
import numpy as np, cv2
d = Path(sys.argv[1]); st = float(sys.argv[2]); bl = sys.argv[3]
sys.path.insert(0, "app/PropScan/pipeline")
from propscan import silhouette as SIL
sc = json.load(open(d / "sections_contours.json")); R = sc["R_mm"]; T_pw = np.array(sc["T_prop_from_world"]); T_wp = np.linalg.inv(T_pw)
views = json.load(open(d / "masks_all/views.json"))
used = {x["index"] for x in json.load(open(d / "tabletop_masks.json")) if "skipped" not in x
        and not (x.get("span_cover") is not None and x["span_cover"] < 0.6) and not (x.get("area_ratio_to_ref") is not None and x["area_ratio_to_ref"] > 1.8)}
row = next(r for r in sc["rows"] if abs(r["r_R"] - st) < 1e-6)
sign = 1.0 if bl == "A" else -1.0
uv = np.array(row[f"contour_{bl}"]); P, Q = map(np.array, row[f"chord_{bl}"])
c = np.linalg.norm(Q-P); e = (Q-P)/c; n = np.array([-e[1], e[0]]); n = n if n[0] > 0 else -n
def to_world(p2):
    p = np.array([p2[0], sign*p2[1], sign*st*R, 1.0]); return (T_wp @ p)[:3]
# 凸面侧各 x 的最高点
rel = uv - P; xx = rel@e/c; yy = rel@n
tops = []
for xi in np.arange(0.2, 0.81, 0.1):
    m = np.abs(xx-xi) < 0.03
    j = np.argmax(np.where(m, yy, -1e9)); tops.append(uv[j])
# 弦平面（3D）法向：弦方向 (e 在 X,Y 上) × 展向
dch = np.array([e[0], sign*e[1], 0.0]); nrm3 = np.cross([0, 0, 1.0], dch); nrm3 /= np.linalg.norm(nrm3); nrm3 = nrm3 if nrm3[0] > 0 else -nrm3
Pm3 = np.array([(P+Q)[0]/2, sign*(P+Q)[1]/2, sign*st*R])
sdf_cache = {}
def sdf(fi):
    if fi not in sdf_cache:
        m = cv2.imread(str(d / f"masks_all/{fi:06d}.png"), cv2.IMREAD_GRAYSCALE)
        s = SIL.signed_distance_px((m == 255).astype(np.uint8)); s[m == 128] = np.nan; sdf_cache[fi] = s
    return sdf_cache[fi]
res = []
fis = sorted(int(k) for k in views if int(k) in used)
angs = {}
for fi in fis:
    v = views[str(fi)]; T = np.array(v["T_cam_from_world"]); Cw = -T[:3, :3].T @ T[:3, 3]
    Cp = (T_pw @ np.r_[Cw, 1])[:3]; vv = Cp - Pm3; angs[fi] = math.degrees(math.asin(vv @ nrm3 / np.linalg.norm(vv)))
print(f"{st} {bl}：视角 {len(fis)}，与弦平面夹角 ≤6° 的 {sum(abs(a) <= 6 for a in angs.values())} 张，≤10° 的 {sum(abs(a) <= 10 for a in angs.values())} 张；夹角最小的 8 张：",
      sorted(((round(a, 1), f) for f, a in angs.items()), key=lambda t: abs(t[0]))[:8])
for h in (-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6):
    cnt_seen, cnt_out, outs = [], [], []
    for t in tops:
        pw = to_world(t + h*n); seen = out = 0; ol = []
        for fi in fis:
            v = views[str(fi)]; T = np.array(v["T_cam_from_world"]); fx, fy, cx, cy = v["K"]; w, hh = v["size"]
            pc = T[:3, :3] @ pw + T[:3, 3]
            if pc[2] < 1: continue
            u = fx*pc[0]/pc[2]+cx; vv = fy*pc[1]/pc[2]+cy
            if not (3 <= u < w-4 and 3 <= vv < hh-4): continue
            s = cv2.remap(sdf(fi), np.float32([[u]]), np.float32([[vv]]), cv2.INTER_LINEAR)[0, 0]
            if not np.isfinite(s): continue
            seen += 1
            if s < -0.5: out += 1; ol.append(fi)
        cnt_seen.append(seen); cnt_out.append(out); outs.append(ol)
    allout = sorted({f for o in outs for f in o})
    print(f" h={h:+.1f} mm：各 x 判为外的视角数 {cnt_out}（看得到 {min(cnt_seen)}–{max(cnt_seen)}）；判外视角的夹角："
          + ", ".join(f"{f}:{angs[f]:+.1f}" for f in sorted(allout, key=lambda f: abs(angs[f]))[:12]))
