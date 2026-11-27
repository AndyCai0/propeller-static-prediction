"""把 B 叶偏高拆成两部分：量得弦线（前后缘点）相对设计弦线的法向偏移（整体抬高/转动）与
凸面相对量得弦线的高度差（剪影变厚）。用法：chord_split_js.py [data.js] [session]"""
import json, sys
import numpy as np
fn = sys.argv[1] if len(sys.argv) > 1 else '交付物/52_figures/prop3d_11x5_data.js'
ses = sys.argv[2] if len(sys.argv) > 2 else 'front'
s = open(fn).read(); s = s[s.index('{'):s.rstrip().rstrip(';').rindex('}')+1]
f = json.loads(s)['sessions'][ses]
def frame(P, Q):
    c = np.linalg.norm(Q-P); e = (Q-P)/c; return c, e, np.array([-e[1], e[0]])
def upmax(pts, P, Q, sgn, xs):
    c, e, n = frame(P, Q); rel = pts-P; x = rel@e/c; y = sgn*(rel@n)
    return np.array([y[np.abs(x-xi) < 0.01].max() if (np.abs(x-xi) < 0.01).any() else np.nan for xi in xs])
xs = np.linspace(0.1, 0.9, 41)
print(" r/R bl  LEoff TEoff(mm,沿设计法向,+朝相机)  dbeta(meas-des)  up_vs_measchord - design_up_vs_designchord")
res = {}
for sec in f['secs']:
    if not (0.33 <= sec['r_R'] <= 0.87): continue
    P, Q = map(np.array, sec['design_chord']); mP, mQ = map(np.array, sec['chord'])
    c, e, n = frame(P, Q); du = np.array(sec['design_uv']); uv = np.array(sec['uv'])
    sgn = 1.0 if np.mean((du-P)@n) > 0 else -1.0
    # 量得端点：取离设计 LE (P) 近的为 LE
    if np.linalg.norm(mP-P) > np.linalg.norm(mQ-P): mP, mQ = mQ, mP
    le = sgn*((mP-P)@n); te = sgn*((mQ-Q)@n)
    thick = np.nanmedian(upmax(uv, mP, mQ, sgn, xs) - upmax(du, P, Q, sgn, xs))
    res[(sec['r_R'], sec['blade'])] = (le, te, sec['beta']-sec['design_beta'], thick)
for r in sorted({k[0] for k in res}):
    if (r, 'A') in res and (r, 'B') in res:
        a = res[(r, 'A')]; b = res[(r, 'B')]
        print(f"{r:.2f} A le {a[0]:+.2f} te {a[1]:+.2f} dβ {a[2]:+.2f} 厚差 {a[3]:+.2f} | B le {b[0]:+.2f} te {b[1]:+.2f} dβ {b[2]:+.2f} 厚差 {b[3]:+.2f}")
