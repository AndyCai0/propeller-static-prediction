"""每站两叶量得弦中点相对设计弦中点的 u 差（u = 推力轴方向，对齐只平移），拟合 B−A 对 r 的直线
（倾斜：ΔX = 2r·tanγ）与常数。用法：mid_height_js.py [data.js] [session]"""
import json, sys, math
import numpy as np
fn = sys.argv[1] if len(sys.argv) > 1 else '交付物/52_figures/prop3d_11x5_data.js'
for ses in (sys.argv[2:] or ['front', 'back']):
    s = open(fn).read(); s = s[s.index('{'):s.rstrip().rstrip(';').rindex('}')+1]
    f = json.loads(s)['sessions'][ses]
    m = {}
    for sec in f['secs']:
        mid = np.mean(sec['chord'], axis=0); dmid = np.mean(sec['design_chord'], axis=0)
        m[(sec['r_R'], sec['blade'])] = (mid - dmid, sec['r_mm'])
    rr, dd = [], []
    print(ses, f.get('face_up'), 'conv', f.get('conv'))
    for r in sorted({k[0] for k in m}):
        if (r, 'A') in m and (r, 'B') in m and 0.3 <= r <= 0.9:
            a, rm = m[(r, 'A')]; b, _ = m[(r, 'B')]
            rr.append(rm); dd.append(b[0]-a[0])
            if abs(r*20 - round(r*20)) < 1e-6:
                print(f"  {r:.2f} du_A {a[0]:+.2f} du_B {b[0]:+.2f} B-A {b[0]-a[0]:+.2f}  dv_A {a[1]:+.2f} dv_B {b[1]:+.2f}")
    rr = np.array(rr); dd = np.array(dd)
    k = np.sum(rr*dd)/np.sum(rr*rr)
    A = np.stack([rr, np.ones_like(rr)], 1); sol = np.linalg.lstsq(A, dd, rcond=None)[0]
    print(f"  过原点直线 B-A = {k:.5f}·r → 倾斜 {math.degrees(math.atan(k/2)):.3f}°（B 叶尖高为正）, 残差 RMS {np.sqrt(np.mean((dd-k*rr)**2)):.3f} mm")
    print(f"  带常数 B-A = {sol[0]:.5f}·r + {sol[1]:+.3f}；常数模型 {dd.mean():+.3f}±{dd.std():.3f}")
