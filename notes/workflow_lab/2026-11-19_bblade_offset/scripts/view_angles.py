"""每站每叶：各帧视线（弦中点 → 相机）与弦平面的夹角、从弦平面哪一侧看（+ = 凸面/朝上那侧）。
统计重建用到的视角与会话全部帧（板位姿合格 / ARKit 桥接）。
用法：view_angles.py <重建输出目录（有 board_poses.json、alignment.json、compare.json）> [chord_mid_x_mm]"""
import json, sys, math, collections
import numpy as np
d = sys.argv[1]
xmid = float(sys.argv[2]) if len(sys.argv) > 2 else None
bp = json.load(open(f"{d}/board_poses.json"))["frames"]
T_pw = np.array(json.load(open(f"{d}/alignment.json"))["T_prop_from_world"])
cmp_ = json.load(open(f"{d}/compare.json"))
R = cmp_["meta"]["R_mm"]
st = {round(s["r_R"], 2): s for s in cmp_["stations"]}
slope = cmp_["meta"]["prop_tilt"]["estimate"]["chord_slope_sign"]
# 桨中间高度：桨系 X 原点之上的截面高度（用 sections_contours 时可给；否则按 meta 的桨高与 T_pw 换算）
if xmid is None:
    h = cmp_["meta"]["height_above_table_mm"]
    xmid = float((T_pw @ np.array([0, 0, h, 1.0]))[0])
C = []
for f in bp:
    T = np.array(f["T_cam_from_board_mm"]); Cb = -T[:3, :3].T @ T[:3, 3]
    C.append((T_pw[:3, :3] @ Cb + T_pw[:3, 3]))
C = np.array(C)
src = np.array([f["source"] for f in bp]); sel = np.array([f["selected_for_reconstruction"] or f["chord_aligned"] for f in bp])
print(f"桨系弦中点 X 取 {xmid:.1f} mm；弦线斜向 {slope:+d}；重建用到的视角 {sel.sum()}（其中桥接 {(sel & (src != 'board')).sum()}）")
out = {}
print(" 站   叶  β    |  用到的视角里 |角|≤3° / ≤6° / ≤10°（板位姿）| 会话全部板位姿帧 ≤3/≤6/≤10 | 桥接帧 ≤6 | 用到的视角带符号角的分布 10/50/90 分位")
for r_R in [0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]:
    s = st[r_R]
    for blade, sign in (("A", 1.0), ("B", -1.0)):
        b = s[f"beta_{blade}_sil"]
        dd = np.array([slope * math.sin(math.radians(b)), sign * math.cos(math.radians(b)), 0.0])
        P = np.array([xmid, 0.0, sign * r_R * R])
        n = np.cross([0, 0, 1.0], dd); n /= np.linalg.norm(n)
        if n[0] < 0: n = -n            # 法向取朝上（推力轴 +X，朝相机）
        v = C - P; dist = np.linalg.norm(v, axis=1)
        ang = np.degrees(np.arcsin(np.clip((v @ n) / dist, -1, 1)))
        az = np.degrees(np.arctan2(np.abs(v[:, 1]), np.abs(v[:, 2])))
        okb = src == "board"
        def cnt(mask, lim): return int(((np.abs(ang) <= lim) & mask).sum())
        q = np.percentile(ang[sel], [10, 50, 90])
        print(f" {r_R:.2f} {blade} {b:5.1f} | {cnt(sel&okb,3):3d} / {cnt(sel&okb,6):3d} / {cnt(sel&okb,10):3d} | {cnt(okb,3):4d} / {cnt(okb,6):4d} / {cnt(okb,10):4d} | {cnt(~okb,6):4d} | {q[0]:5.1f} {q[1]:5.1f} {q[2]:5.1f}")
        out[f"{r_R:.2f}{blade}"] = {"beta": b, "angles_used": ang[sel].round(2).tolist(), "frames_used": np.nonzero(sel)[0].tolist()}
json.dump(out, open(sys.argv[3] if len(sys.argv) > 3 else "/dev/null", "w"))
