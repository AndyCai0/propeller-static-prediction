"""B 叶外侧站（及 A 叶对照）贴弦（≤3°/≤6°）的板位姿帧有哪些：方位（离展向）、仰角、距离、RMS、标记数、是否用到。
用法：b_edge_candidates.py <重建输出目录>"""
import json, sys, math
import numpy as np
d = sys.argv[1]
bp = json.load(open(f"{d}/board_poses.json"))["frames"]
T_pw = np.array(json.load(open(f"{d}/alignment.json"))["T_prop_from_world"])
cmp_ = json.load(open(f"{d}/compare.json")); R = cmp_["meta"]["R_mm"]
st = {round(s["r_R"], 2): s for s in cmp_["stations"]}
slope = cmp_["meta"]["prop_tilt"]["estimate"]["chord_slope_sign"]
xmid = float((T_pw @ np.array([0, 0, cmp_["meta"]["height_above_table_mm"], 1.0]))[0])
C = np.array([T_pw[:3, :3] @ (-np.array(f["T_cam_from_board_mm"])[:3, :3].T @ np.array(f["T_cam_from_board_mm"])[:3, 3]) + T_pw[:3, 3] for f in bp])
Cb = np.array([-np.array(f["T_cam_from_board_mm"])[:3, :3].T @ np.array(f["T_cam_from_board_mm"])[:3, 3] for f in bp])
for r_R, blade in [(0.7, "B"), (0.8, "B"), (0.7, "A")]:
    sign = 1.0 if blade == "A" else -1.0
    b = st[r_R][f"beta_{blade}_sil"]
    dd = np.array([slope*math.sin(math.radians(b)), sign*math.cos(math.radians(b)), 0.0])
    P = np.array([xmid, 0.0, sign*r_R*R]); n = np.cross([0, 0, 1.0], dd); n /= np.linalg.norm(n); n = n if n[0] > 0 else -n
    v = C - P; dist = np.linalg.norm(v, axis=1); ang = np.degrees(np.arcsin((v@n)/dist))
    az = np.degrees(np.arctan2(np.abs(v[:, 1]), np.abs(v[:, 2])))
    elev = np.degrees(np.arcsin(v[:, 0]/dist))
    idx = np.nonzero((np.abs(ang) <= 6))[0]
    print(f"== {r_R} {blade} β {b:.1f}：|角|≤6° 共 {len(idx)} 帧（板 {sum(bp[i]['source']=='board' for i in idx)}）")
    rows = []
    for i in idx:
        f = bp[i]
        rows.append((f['frame_index'], f['source'], round(ang[i], 1), round(az[i]), round(elev[i], 1), round(dist[i]), f['n_markers'], round(f['reprojection_rms_px'] or -1, 2), f['selected_for_reconstruction'] or f['chord_aligned']))
    import collections
    print("  板位姿帧 方位离展向分布（度）:", np.histogram([r[3] for r in rows if r[1]=='board'], bins=[0, 15, 30, 45, 60, 75, 90])[0].tolist(), "(0-15,15-30,30-45,45-60,60-75,75-90)")
    print("  桥接帧 方位离展向分布:", np.histogram([r[3] for r in rows if r[1]!='board'], bins=[0, 15, 30, 45, 60, 75, 90])[0].tolist())
    print("  桥接帧 标记数中位", np.median([r[6] for r in rows if r[1]!='board'] or [0]), "RMS 中位", np.median([r[7] for r in rows if r[1]!='board'] or [0]))
    print("  帧号段（板位姿）：", sorted(set(r[0]//100*100 for r in rows if r[1]=='board')))
    print("  帧号段（桥接）：", sorted(set(r[0]//100*100 for r in rows if r[1]!='board')))
    print("  方位≥60° 的板位姿帧：", [r for r in rows if r[1]=='board' and r[3] >= 60][:12])
    print("  方位≥60° 的桥接帧示例：", [r for r in rows if r[1]!='board' and r[3] >= 60][:8])
