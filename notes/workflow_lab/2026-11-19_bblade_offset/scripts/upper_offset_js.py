"""复算的口径：每站把量得轮廓与设计截面放进设计前后缘连线坐标，x 在 0.1c-0.9c，
每个 x 取轮廓最大 y（朝相机一侧）与设计最大 y 之差。用法：upper_offset_js.py [data.js] [session]"""
import json, sys
import numpy as np
fn = sys.argv[1] if len(sys.argv) > 1 else '交付物/52_figures/prop3d_11x5_data.js'
ses = sys.argv[2] if len(sys.argv) > 2 else 'front'
s = open(fn).read(); s = s[s.index('{'):s.rstrip().rstrip(';').rindex('}')+1]
d = json.loads(s); f = d['sessions'][ses]

def upper(pts, P, Q, xs, sgn):
    c = np.linalg.norm(Q-P); e = (Q-P)/c; n = np.array([-e[1], e[0]])
    rel = pts - P; x = rel@e/c; y = rel@n
    out = []
    for xi in xs:
        m = np.abs(x-xi) < 0.01
        out.append(np.max(sgn*y[m]) if m.any() else np.nan)
    return np.array(out)

xs = np.linspace(0.1, 0.9, 41)
rows = {}
for sec in f['secs']:
    P, Q = map(np.array, sec['design_chord']); uv = np.array(sec['uv']); du = np.array(sec['design_uv'])
    # 朝相机方向：设计截面质心相对弦线的一侧（凸面在上）
    c = np.linalg.norm(Q-P); e = (Q-P)/c; n = np.array([-e[1], e[0]])
    sgn = 1.0 if np.mean((du-P)@n) > 0 else -1.0
    dd = upper(uv, P, Q, xs, sgn) - upper(du, P, Q, xs, sgn)
    rows[(sec['r_R'], sec['blade'])] = (np.nanmedian(dd), np.nanmax(dd), sec['up_med'], sec['views'])
for r in sorted({k[0] for k in rows}):
    a = rows.get((r, 'A')); b = rows.get((r, 'B'))
    if a and b and 0.33 <= r <= 0.87:
        print(f"{r:.2f}  A med {a[0]:+.2f} max {a[1]:+.2f} up_med {a[2]}  v{a[3]} | B med {b[0]:+.2f} max {b[1]:+.2f} up_med {b[2]} v{b[3]} | B-A {b[0]-a[0]:+.2f}")
