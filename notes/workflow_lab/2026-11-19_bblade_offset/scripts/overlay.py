"""在原图上画：掩码边（绿）、量得外包轮廓（红，r0 的 sections_contours）、按 10-11 对齐平移放好的设计截面（黄，近似位置）。
裁剪到该站附近并放大。用法：overlay.py <run 目录> <站 r/R> <叶> <输出目录> <帧号...>"""
import json, sys
from pathlib import Path
import numpy as np, cv2
d = Path(sys.argv[1]); st = float(sys.argv[2]); bl = sys.argv[3]; od = Path(sys.argv[4]); od.mkdir(parents=True, exist_ok=True)
frames = [int(x) for x in sys.argv[5:]]
S = Path('/Volumes/研究/PropScan/sessions/20260923_210107_rear_APC_11_5/frames')
JS = '交付物/52_figures/prop3d_11x5_data.js'
s = open(JS).read(); s = s[s.index('{'):s.rstrip().rstrip(';').rindex('}')+1]
des = {(round(x['r_R'], 2), x['blade']): x for x in json.loads(s)['sessions']['front']['secs']}
sc = json.load(open(d / "sections_contours.json")); R = sc["R_mm"]; T_wp = np.linalg.inv(np.array(sc["T_prop_from_world"]))
views = json.load(open(d / "masks_all/views.json"))
row = next(r for r in sc["rows"] if abs(r["r_R"] - st) < 1e-6)
sign = 1.0 if bl == "A" else -1.0
def W(uv):
    uv = np.asarray(uv, float); P = np.c_[uv[:, 0], sign*uv[:, 1], np.full(len(uv), sign*st*R), np.ones(len(uv))]
    return (T_wp @ P.T).T[:, :3]
meas = W(row[f"contour_{bl}"]); dz = W(des[(round(st, 2), bl)]["design_uv"]) if (round(st, 2), bl) in des else None
for fi in frames:
    v = views[str(fi)]; T = np.array(v["T_cam_from_world"]); fx, fy, cx, cy = v["K"]
    def proj(Pw):
        pc = Pw @ T[:3, :3].T + T[:3, 3]; return np.c_[fx*pc[:, 0]/pc[:, 2]+cx, fy*pc[:, 1]/pc[:, 2]+cy]
    pm = proj(meas); img = cv2.imread(str(S / f"{fi:06d}.jpg")); m = cv2.imread(str(d / f"masks_all/{fi:06d}.png"), cv2.IMREAD_GRAYSCALE)
    c0 = pm.mean(0); half = max(60, int(np.ptp(pm, 0).max()*1.5))
    x0, y0 = int(c0[0]-half), int(c0[1]-half); x1, y1 = x0+2*half, y0+2*half
    x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, img.shape[1]), min(y1, img.shape[0])
    k = max(2, int(800/(x1-x0)))
    crop = cv2.resize(img[y0:y1, x0:x1], None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    mc = cv2.resize(m[y0:y1, x0:x1], None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
    cnt, _ = cv2.findContours((mc == 255).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(crop, cnt, -1, (0, 255, 0), 1)
    unk, _ = cv2.findContours((mc == 128).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(crop, unk, -1, (255, 255, 0), 1)
    def poly(p, col):
        q = np.round((p - [x0, y0]) * k).astype(np.int32); cv2.polylines(crop, [q], True, col, 1, cv2.LINE_AA)
    poly(pm, (0, 0, 255))
    if dz is not None: poly(proj(dz), (0, 255, 255))
    cv2.putText(crop, f"{fi} r/R {st} {bl} x{k}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.imwrite(str(od / f"ov_{st:.2f}{bl}_{fi:06d}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(od / f"ov_{st:.2f}{bl}_{fi:06d}.jpg")
