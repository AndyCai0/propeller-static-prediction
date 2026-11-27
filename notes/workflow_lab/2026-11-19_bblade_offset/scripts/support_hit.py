"""检查某站点到各相机的视线是否穿过支撑物圆柱（桨系：轴沿 X，半径、上下端取 compare.json meta.support）。
穿过的帧里该点在流水线中记为"不知道"，而 masks_all 存的是切掉圆柱之前的"不是物体"，探针会误判为切掉。
用法：support_hit.py <run 目录> <站> <叶> <帧...>"""
import json, sys
import numpy as np
d = sys.argv[1]; st = float(sys.argv[2]); bl = sys.argv[3]; frames = [int(x) for x in sys.argv[4:]]
c = json.load(open(f"{d}/compare.json")); sup = c["meta"]["support"]
sc = json.load(open(f"{d}/sections_contours.json")); T_pw = np.array(sc["T_prop_from_world"]); R = sc["R_mm"]
views = json.load(open(f"{d}/masks_all/views.json"))
sign = 1 if bl == "A" else -1
row = next(r for r in sc["rows"] if abs(r["r_R"] - st) < 1e-6); ch = np.array(row[f"chord_{bl}"]).mean(0)
P = np.array([ch[0], sign*ch[1], sign*st*R])
for fi in frames:
    T = np.array(views[str(fi)]["T_cam_from_world"]); Cw = -T[:3, :3].T @ T[:3, 3]; C = (T_pw @ np.r_[Cw, 1])[:3]
    ts = np.linspace(-0.5, 1.5, 4001); L = C[None] + ts[:, None]*(P-C)[None]
    hit = (L[:, 1]**2 + L[:, 2]**2 <= sup["radius_mm"]**2) & (L[:, 0] <= sup["z_top_mm"]) & (L[:, 0] >= sup["z_bottom_mm"]) & (ts > 0)
    print(fi, "穿过圆柱" if hit.any() else "不穿过")
