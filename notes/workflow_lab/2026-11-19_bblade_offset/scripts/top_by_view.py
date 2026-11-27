"""每个视角各自认为凸面顶在哪：沿量得轮廓凸面侧各 x（0.2c–0.8c）的法线 h ∈ [−1.5, +1.5] mm 取点，
找这一视角里带符号距离（像素）+0.5 过零的高度（与流水线 tol_px 0.5 一致）——这一视角允许的最高点。
贴着表面看的视角给出的是表面本身；其余视角给出的值更高。按视角列出各 x 的过零高度，标出与弦平面的夹角、帧号。
视角筛选按流水线：面积比（物方，相对第一遍中位）0.5–1.8、展向线比例 ≥0.6。
用法：top_by_view.py <run 目录> <站> <叶> [最多列几个视角]"""
import json, sys, math
from pathlib import Path
import numpy as np, cv2
d = Path(sys.argv[1]); st = float(sys.argv[2]); bl = sys.argv[3]; nshow = int(sys.argv[4]) if len(sys.argv) > 4 else 15
sys.path.insert(0, "app/PropScan/pipeline")
from propscan import silhouette as SIL
sc = json.load(open(d / "sections_contours.json")); R = sc["R_mm"]; T_pw = np.array(sc["T_prop_from_world"]); T_wp = np.linalg.inv(T_pw)
views = json.load(open(d / "masks_all/views.json"))
tm = {x["index"]: x for x in json.load(open(d / "tabletop_masks.json"))}
# 面积筛（第一遍）：物方面积 = 像素面积 ×（距离/焦距）²
hub_w = (T_wp @ np.array([0, 0, 0, 1.0]))[:3]
oa = {}
for k, v in views.items():
    x = tm.get(int(k));
    if not x or "skipped" in x: continue
    T = np.array(v["T_cam_from_world"]); z = (T[:3, :3] @ hub_w + T[:3, 3])[2]
    oa[int(k)] = x["area_px"] * (z / v["K"][0]) ** 2
first = [k for k in oa if not tm[k].get("chord_aligned")]
med = np.median([oa[k] for k in first])
used = []
for k in oa:
    x = tm[k]
    if x.get("span_cover") is not None and x["span_cover"] < 0.6: continue
    if not x.get("chord_aligned") and not (0.5 <= oa[k] / med <= 1.8): continue
    if x.get("chord_aligned") and x.get("area_ratio_to_ref") is not None and x["area_ratio_to_ref"] > 1.8: continue
    used.append(k)
row = next(r for r in sc["rows"] if abs(r["r_R"] - st) < 1e-6)
sign = 1.0 if bl == "A" else -1.0
uv = np.array(row[f"contour_{bl}"]); P, Q = map(np.array, row[f"chord_{bl}"])
c = np.linalg.norm(Q-P); e = (Q-P)/c; n = np.array([-e[1], e[0]]); n = n if n[0] > 0 else -n
rel = uv - P; xx = rel@e/c; yy = rel@n
xs = np.arange(0.2, 0.81, 0.1); tops = []
for xi in xs:
    m = np.abs(xx-xi) < 0.03; j = np.argmax(np.where(m, yy, -1e9)); tops.append(uv[j])
dch = np.array([e[0], sign*e[1], 0.0]); nrm3 = np.cross([0, 0, 1.0], dch); nrm3 /= np.linalg.norm(nrm3); nrm3 = nrm3 if nrm3[0] > 0 else -nrm3
Pm3 = np.array([(P+Q)[0]/2, sign*(P+Q)[1]/2, sign*st*R])
hs = np.arange(-1.5, 1.51, 0.05)
def W(p2): return (T_wp @ np.array([p2[0], sign*p2[1], sign*st*R, 1.0]))[:3]
out = []
for fi in sorted(used):
    v = views[str(fi)]; T = np.array(v["T_cam_from_world"]); fx, fy, cx, cy = v["K"]; w, hh = v["size"]
    Cw = -T[:3, :3].T @ T[:3, 3]; Cp = (T_pw @ np.r_[Cw, 1])[:3]; vv = Cp - Pm3
    ang = math.degrees(math.asin(vv @ nrm3 / np.linalg.norm(vv)))
    az = math.degrees(math.atan2(abs(vv[1]), abs(vv[2])))
    m = cv2.imread(str(d / f"masks_all/{fi:06d}.png"), cv2.IMREAD_GRAYSCALE)
    sdf = SIL.signed_distance_px((m == 255).astype(np.uint8)); sdf[m == 128] = np.nan
    cr = []
    for t in tops:
        pts = np.array([W(t + h*n) for h in hs]); pc = pts @ T[:3, :3].T + T[:3, 3]
        u = fx*pc[:, 0]/pc[:, 2]+cx; q = fy*pc[:, 1]/pc[:, 2]+cy
        ok = (u > 3) & (u < w-4) & (q > 3) & (q < hh-4)
        if not ok.all(): cr.append(np.nan); continue
        s = cv2.remap(sdf, u.astype(np.float32).reshape(-1, 1), q.astype(np.float32).reshape(-1, 1), cv2.INTER_LINEAR).ravel() + 0.5
        if not np.all(np.isfinite(s)): cr.append(np.nan); continue
        idx = np.nonzero(s < 0)[0]
        cr.append(hs[idx[0]] if len(idx) else np.inf)     # 从下往上第一次判为外的高度
    out.append((fi, ang, az, np.array(cr)))
print(f"== {st} {bl}：用到的视角 {len(used)}（面积/展向线筛后）。各视角允许的凸面最高点 h（mm，相对量得外包轮廓顶，按 x=0.2..0.8c）")
arr = np.array([o[3] for o in out])
for j, xi in enumerate(xs):
    col = arr[:, j]; order = np.argsort(np.where(np.isfinite(col), col, 9))
    print(f" x={xi:.1f}c 最低的 {nshow} 个："+", ".join(f"{out[i][0]}({out[i][1]:+.0f}°)={col[i]:+.2f}" for i in order[:nshow] if np.isfinite(col[i])))
json.dump([{"frame": o[0], "angle_deg": o[1], "az_deg": o[2], "h_cross": [None if not np.isfinite(x) else float(x) for x in o[3]]} for o in out],
          open(d.parent.parent / f"top_by_view_{d.name}_{st:.2f}{bl}.json", "w"))
