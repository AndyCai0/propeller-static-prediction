"""读一次重建的 sections_contours.json，按 prop3d_11x5_data.js 里 10-11 那次的设计截面位置（只平移的对齐）逐站比较：
凸面（朝相机一侧）在设计前后缘连线坐标里 0.1c–0.9c 每个 x 的最高点与设计之差（中位，mm），两叶之差；
另报量得弦中点沿推力轴的高度差 B−A。用法：analyse_contours.py <sections_contours.json> [名字]"""
import json, sys
import numpy as np
JS = '交付物/52_figures/prop3d_11x5_data.js'
s = open(JS).read(); s = s[s.index('{'):s.rstrip().rstrip(';').rindex('}')+1]
des = {(round(x['r_R'], 2), x['blade']): x for x in json.loads(s)['sessions']['front']['secs']}
sc = json.load(open(sys.argv[1])); name = sys.argv[2] if len(sys.argv) > 2 else sys.argv[1]
rows = {round(r['r_R'], 2): r for r in sc['rows']}

def densify(poly, step=0.05):
    out = []
    for a, b in zip(poly, np.roll(poly, -1, 0)):
        n = max(1, int(np.ceil(np.linalg.norm(b-a)/step))); out.append(a + (b-a)*np.arange(n)[:, None]/n)
    return np.vstack(out)
def frame(P, Q):
    c = np.linalg.norm(Q-P); e = (Q-P)/c; return c, e, np.array([-e[1], e[0]])
def upmax(pts, P, Q, sgn, xs):
    c, e, n = frame(P, Q); rel = pts-P; x = rel@e/c; y = sgn*(rel@n)
    return np.array([y[np.abs(x-xi) < 0.012].max() if (np.abs(x-xi) < 0.012).any() else np.nan for xi in xs])
xs = np.linspace(0.1, 0.9, 33)
res = {}
for (r, bl), d in des.items():
    row = rows.get(r)
    if row is None or f'contour_{bl}' not in row or not (0.33 <= r <= 0.87): continue
    P, Q = map(np.array, d['design_chord']); du = densify(np.array(d['design_uv']))
    c, e, n = frame(P, Q); sgn = 1.0 if np.mean((du-P)@n) > 0 else -1.0
    uv = densify(np.array(row[f'contour_{bl}']))
    dd = upmax(uv, P, Q, sgn, xs) - upmax(du, P, Q, sgn, xs)
    ch = np.array(row[f'chord_{bl}'])
    res[(r, bl)] = dict(up=float(np.nanmedian(dd)), upmax=float(np.nanmax(dd)), midx=float(ch[:, 0].mean()), beta=row.get(f'beta_deg_{bl}_sil'),
                        tv=row.get(f'trusted_views_{bl}_sil'))
print(f"== {name}（视角 {sc.get('n_views')}）")
print(" r/R | A 凸面−设计 中位/最大 | B 凸面−设计 中位/最大 | B−A 凸面 | B−A 弦中点高度 | β A/B | 可信帧 A/B")
tab = []
for r in sorted({k[0] for k in res}):
    if (r, 'A') in res and (r, 'B') in res:
        a, b = res[(r, 'A')], res[(r, 'B')]
        tab.append((r, a['up'], b['up'], b['up']-a['up'], b['midx']-a['midx']))
        print(f" {r:.2f} | {a['up']:+.2f} / {a['upmax']:+.2f} | {b['up']:+.2f} / {b['upmax']:+.2f} | {b['up']-a['up']:+.2f} | {b['midx']-a['midx']:+.2f} | {a['beta']:.2f}/{b['beta']:.2f} | {a['tv']}/{b['tv']}")
t = np.array(tab)
for lo, hi in ((0.33, 0.5), (0.5, 0.65), (0.65, 0.87), (0.35, 0.85)):
    m = (t[:, 0] >= lo-1e-9) & (t[:, 0] <= hi+1e-9)
    print(f"  r/R {lo}–{hi}：A 中位 {np.median(t[m,1]):+.2f}，B 中位 {np.median(t[m,2]):+.2f}，B−A 中位 {np.median(t[m,3]):+.2f}（最大 {t[m,3].max():+.2f}），弦中点高度差 B−A 中位 {np.median(t[m,4]):+.2f} mm")
