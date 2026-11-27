"""二维外包区域模拟：设计截面（PE0 放样的 Clark Y，取自 prop3d 数据文件）当真桨，只用这次重建实际用到的视角
（相机位置投到截面平面），求理想的外包区域（每帧剪影精确、位姿无误差、无判错名额），看凸面侧比设计高多少。
只考虑视角分布这一项。用法：hull_sim2d.py <重建输出目录> [data.js] [--drop-near A|B 角度]  """
import json, sys, math
import numpy as np
d = sys.argv[1]
js = '交付物/52_figures/prop3d_11x5_data.js'
args = sys.argv[2:]
print("参数", args)
drop = None
KOUT = int(args[args.index('--kout')+1]) if '--kout' in args else 0
MINAZ = float(args[args.index('--min-az')+1]) if '--min-az' in args else 0.0
TRUST = float(args[args.index('--trust')+1]) if '--trust' in args else 0.0
if '--drop-near' in args:
    i = args.index('--drop-near'); drop = (args[i+1], float(args[i+2]))
s = open(js).read(); s = s[s.index('{'):s.rstrip().rstrip(';').rindex('}')+1]
secs = {(round(x['r_R'], 2), x['blade']): x for x in json.loads(s)['sessions']['front']['secs']}
bp = json.load(open(f"{d}/board_poses.json"))["frames"]
T_pw = np.array(json.load(open(f"{d}/alignment.json"))["T_prop_from_world"])
masks = {x['index']: x for x in json.load(open(f"{d}/tabletop_masks.json"))}
used = []
for k, x in masks.items():
    if 'skipped' in x: continue
    if x.get('span_cover') is not None and x['span_cover'] < 0.6: continue
    if x.get('area_ratio_to_ref') is not None and x['area_ratio_to_ref'] > 1.8: continue
    used.append(k)
byidx = {f['frame_index']: f for f in bp}
C = []
for k in used:
    T = np.array(byidx[k]["T_cam_from_board_mm"]); Cb = -T[:3, :3].T @ T[:3, 3]
    C.append(T_pw[:3, :3] @ Cb + T_pw[:3, 3])
C = np.array(C)
print(f"视角 {len(C)}")

def frame(P, Q):
    c = np.linalg.norm(Q-P); e = (Q-P)/c; return c, e, np.array([-e[1], e[0]])

def densify(poly, step=0.05):
    out = []
    for a, b in zip(poly, np.roll(poly, -1, 0)):
        n = max(1, int(np.ceil(np.linalg.norm(b-a)/step)))
        out.append(a + (b-a)*np.arange(n)[:, None]/n)
    return np.vstack(out)

def simulate(poly, cams, trusted=None, k_out=0, spare_from=4):
    """k_out：不可信视角的判错名额（流水线 --sil-outlier-frac × 视角数）；trusted：每视角 bool，可信视角每 spare_from 张容 1 张。"""
    lo = poly.min(0) - 2.5; hi = poly.max(0) + 2.5
    xs = np.arange(lo[0], hi[0], 0.02); ys = np.arange(lo[1], hi[1], 0.02)
    X, Y = np.meshgrid(xs, ys, indexing='ij'); pts = np.stack([X.ravel(), Y.ravel()], 1)
    if trusted is None: trusted = np.zeros(len(cams), bool)
    n_u = np.zeros(len(pts), int); n_t = np.zeros(len(pts), int)
    for c2, tr in zip(cams, trusted):
        a_poly = np.arctan2(poly[:, 1]-c2[1], poly[:, 0]-c2[0]); ref = np.median(a_poly)
        ap = np.angle(np.exp(1j*(a_poly-ref)))
        a = np.angle(np.exp(1j*(np.arctan2(pts[:, 1]-c2[1], pts[:, 0]-c2[0])-ref)))
        out = ~((a >= ap.min()) & (a <= ap.max()))
        if tr: n_t += out
        else: n_u += out
    nt = int(np.sum(trusted)); kt = nt // spare_from
    keep = (n_u <= k_out) & ((n_t <= kt) if nt else True)
    return pts[keep]

def upmax(pts, P, Q, sgn, xs):
    c, e, n = frame(P, Q); rel = pts-P; x = rel@e/c; y = sgn*(rel@n)
    return np.array([y[np.abs(x-xi) < 0.012].max() if (np.abs(x-xi) < 0.012).any() else np.nan for xi in xs])

xs = np.linspace(0.1, 0.9, 33)
print(" r/R  A:凸面高出 中位/最大(mm) 视角数  |  B:凸面高出 中位/最大  视角数 | B−A")
for r in [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85]:
    res = {}
    for blade, sign in (("A", 1.0), ("B", -1.0)):
        sec = secs.get((r, blade))
        if sec is None: continue
        poly = densify(np.array(sec['design_uv'])); P, Q = map(np.array, sec['design_chord'])
        c, e, n = frame(P, Q); sgn = 1.0 if np.mean((poly-P)@n) > 0 else -1.0
        cams = np.stack([C[:, 0], sign*C[:, 1]], 1)
        # 只保留看得到这一站的相机（相机不在截面后面：粗略按全部）
        Pst = np.array([0.0, 0.0, sign*r*139.7])
        azv = np.degrees(np.arctan2(np.abs(C[:, 1]), np.abs(C[:, 2]-Pst[2])))
        if MINAZ > 0:
            cams = cams[azv >= MINAZ]; Cuse = C[azv >= MINAZ]
        else:
            Cuse = C
        if drop and drop[0] == blade:
            # 去掉视线与设计弦平面夹角不超过 drop[1] 度的视角（模拟另一叶的视角分布）
            Pm = (P+Q)/2; v = cams - Pm; ang = np.degrees(np.arcsin(np.abs(v@n)/np.linalg.norm(np.c_[v, Cuse[:, 2]-sign*r*139.7], axis=1)))
            keepc = ang > drop[1]; cams = cams[keepc]; Csel = Cuse[keepc]
        else:
            Csel = Cuse
        Pm = (P+Q)/2; v3 = np.c_[cams - Pm, Csel[:, 2]-sign*r*139.7]
        ang_all = np.degrees(np.arcsin(np.abs((cams-Pm)@n)/np.linalg.norm(v3, axis=1)))
        if drop and drop[0] == blade:
            pass
        trusted = (ang_all <= TRUST) if TRUST > 0 else None
        hull = simulate(poly, cams, trusted, KOUT)
        dd = upmax(hull, P, Q, sgn, xs) - upmax(poly, P, Q, sgn, xs)
        res[blade] = (np.nanmedian(dd), np.nanmax(dd), len(cams), int(np.sum(trusted)) if trusted is not None else 0)
    a, b = res['A'], res['B']
    print(f" {r:.2f}  {a[0]:+.2f} / {a[1]:+.2f}  {a[2]:3d} 可信{a[3]:2d} |  {b[0]:+.2f} / {b[1]:+.2f}  {b[2]:3d} 可信{b[3]:2d} | {b[0]-a[0]:+.2f}")
