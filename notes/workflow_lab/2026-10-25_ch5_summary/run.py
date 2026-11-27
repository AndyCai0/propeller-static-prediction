"""期末版第 5 章：按 3.3.1 口径（每桨内先对各转速取相对误差绝对值的平均，再对桨取中位数、四分位、平均、90 分位）
从子项目 B 各实验保存的逐桨结果重新汇总。只读旧结果文件，不重新求解、不重新标定。输出 result.json、tables.md。
来源：
  76 支 APC：2026-09-21_bemt/apc_props.csv（第一版不标定）、2026-09-24_bemt_v2/calib_*_props.csv（第二版不标定与四组标定留出）、
             re_lift/calib_all5_q_props.csv（all5_q 留出）、uiuc_volumes/volume_bias_rows.csv（第 1 卷换算 S2 的逐行实测与留出预测）
  117 支 UIUC：2026-10-13_geom_tiers/props_T*.csv（四档几何）、2026-10-25_polar_grouping/props_*.csv（参数分组）、
             2026-10-25_apc_params_on_uiuc/props_*.csv（APC 参数用到 117 支；10-25 结果，未入 git 时已读）
  手机桨：2026-10-25_nb_geom_bemt/result.json（现行默认流水线几何）
  MS1101：2026-09-24_bemt_v2/enola_ms1101/results.json、re_lift/ms1101_relift.json
"""
import csv, json, math, statistics as st
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
WL = ROOT / 'notes/workflow_lab'
OUT = Path(__file__).resolve().parent
def q(xs, p):
    xs = sorted(xs); n = len(xs)
    if n == 1: return xs[0]
    k = (n - 1) * p; f = int(k); c = min(f + 1, n - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)
def summ(xs, bias=None):
    xs = [100 * x for x in xs]
    d = dict(n=len(xs), median=st.median(xs), q1=q(xs, .25), q3=q(xs, .75), mean=st.mean(xs), p90=q(xs, .9), max=max(xs), n_le10=sum(x <= 10 for x in xs))
    if bias is not None: d['bias_median'] = 100 * st.median(bias)
    return d
def corr(a, b):
    ma, mb = st.mean(a), st.mean(b)
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
def rd(p): return list(csv.DictReader(open(p, encoding='utf-8')))
res = {}
# ---------- 1. 76 支 APC ----------
V2 = WL / '2026-09-24_bemt_v2'
v1 = {r['prop']: r for r in rd(WL / '2026-09-21_bemt/apc_props.csv')}
apc = {}
apc['第一版不标定'] = dict(CT=summ([float(r['CT_MAPE']) for r in v1.values()], [float(r['CT_bias']) for r in v1.values()]),
                         CQ=summ([float(r['CQ_MAPE']) for r in v1.values()], [float(r['CQ_bias']) for r in v1.values()]))
props = {}
for name, f, col in [('第二版不标定', V2 / 'calib_v2_4p_props.csv', 'uncal'), ('v2_4p 留出', V2 / 'calib_v2_4p_props.csv', 'heldout'),
                     ('v1_4p 留出', V2 / 'calib_v1_4p_props.csv', 'heldout'), ('v2_2p 留出', V2 / 'calib_v2_2p_props.csv', 'heldout'),
                     ('v2L_4p 留出', V2 / 'calib_v2L_4p_props.csv', 'heldout'), ('v2R_4p 留出', V2 / 'calib_v2R_4p_props.csv', 'heldout'),
                     ('all5_q 留出', V2 / 're_lift/calib_all5_q_props.csv', 'heldout')]:
    rows = rd(f); assert len(rows) == 76, (f, len(rows))
    props[name] = rows
    ct = [float(r[f'CT_MAPE_{col}']) for r in rows]; cq = [float(r[f'CQ_MAPE_{col}']) for r in rows]
    if col == 'heldout':
        ctb = [float(r['CT_bias_heldout']) for r in rows]; cqb = [float(r['CQ_bias_heldout']) for r in rows]
        D = [float(r['D_in']) for r in rows]
        apc[name] = dict(CT=summ(ct, ctb), CQ=summ(cq, cqb), corr_CTbias_D=corr(ctb, D), corr_CQbias_D=corr(cqb, D))
    else:
        apc[name] = dict(CT=summ(ct), CQ=summ(cq))
# 配对差：all5_q 留出 − v2_4p 留出
a = {r['prop']: r for r in props['all5_q 留出']}; b = {r['prop']: r for r in props['v2_4p 留出']}
dct = [100 * (float(a[p]['CT_MAPE_heldout']) - float(b[p]['CT_MAPE_heldout'])) for p in a]
dcq = [100 * (float(a[p]['CQ_MAPE_heldout']) - float(b[p]['CQ_MAPE_heldout'])) for p in a]
apc['配对 all5_q−v2_4p'] = dict(CT=dict(median=st.median(dct), q1=q(dct, .25), q3=q(dct, .75), worse=sum(x > 0 for x in dct)),
                               CQ=dict(median=st.median(dcq), q1=q(dcq, .25), q3=q(dcq, .75), worse=sum(x > 0 for x in dcq)))
# 按系列、按直径（all5_q 留出）
by = defaultdict(lambda: defaultdict(list))
for r in props['all5_q 留出']:
    D = float(r['D_in']); band = '≤10' if D <= 10 else ('11–12' if D <= 12 else '≥13')
    for key in (('系列', r['series']), ('直径', band)):
        by[key]['CT'].append(float(r['CT_MAPE_heldout'])); by[key]['CTb'].append(float(r['CT_bias_heldout']))
        by[key]['CQ'].append(float(r['CQ_MAPE_heldout'])); by[key]['CQb'].append(float(r['CQ_bias_heldout']))
apc['all5_q 分组'] = {f'{k[0]}:{k[1]}': dict(n=len(v['CT']), CT=100 * st.median(v['CT']), CTbias=100 * st.median(v['CTb']), CTbias_mean=100 * st.mean(v['CTb']),
                                            CQ=100 * st.median(v['CQ']), CQbias=100 * st.median(v['CQb'])) for k, v in by.items()}
# 桨内 CT 升幅
apc['all5_q 桨内升幅'] = dict(meas_median=100 * st.median(float(r['CT_rise_meas']) for r in props['all5_q 留出']),
                             pred_median=100 * st.median(float(r['CT_rise_pred_heldout']) for r in props['all5_q 留出']))
# 第 1 卷换算 S2：逐行重算每桨 MAPE（预测为留出预测）
rows = rd(V2 / 'uiuc_volumes/volume_bias_rows.csv')
per = defaultdict(lambda: defaultdict(list)); vol = {}
for r in rows:
    p = r['prop']; vol[p] = r['volume_prop']
    for model in ('v2_4p', 'all5_q'):
        for meas_col, tag in (('CT_meas', 'S0'), ('CT_meas_S2', 'S2')):
            per[(model, tag)][p].append(float(r[f'CT_pred_{model}']) / float(r[meas_col]) - 1)
        per[(model, 'CQ')][p].append(float(r[f'CQ_pred_{model}']) / float(r['CQ_meas']) - 1)
apc['第1卷换算'] = {}
for (model, tag), d in per.items():
    mape = {p: st.mean(abs(e) for e in es) for p, es in d.items()}; bias = {p: st.mean(es) for p, es in d.items()}
    D = {r['prop']: float(r['D_in']) for r in props['v2_4p 留出']}
    ps = sorted(mape)
    apc['第1卷换算'][f'{model}|{tag}'] = dict(**summ([mape[p] for p in ps], [bias[p] for p in ps]), corr_bias_D=corr([bias[p] for p in ps], [D[p] for p in ps]))
    apc['第1卷换算'][f'{model}|{tag}']['per_prop'] = {p: mape[p] for p in ps}
# S0 核对：应等于留出结果
chk = apc['第1卷换算']['v2_4p|S0']['median'] - apc['v2_4p 留出']['CT']['median']
assert abs(chk) < 0.05, chk
res['apc76'] = apc
res['apc76_volume'] = vol
# ---------- 2. 117 支：四档几何 ----------
GT = WL / '2026-10-13_geom_tiers'
tiers = {}
for t in ('T0', 'T1c', 'T1b', 'T2'):
    rows = rd(GT / f'props_{t}.csv'); assert len(rows) == 117
    tiers[t] = dict(uncal=dict(CT=summ([float(r['CT_MAPE_uncal']) for r in rows]), CQ=summ([float(r['CQ_MAPE_uncal']) for r in rows])),
                    heldout=dict(CT=summ([float(r['CT_MAPE_heldout']) for r in rows], [float(r['CT_bias_heldout']) for r in rows]),
                                 CQ=summ([float(r['CQ_MAPE_heldout']) for r in rows], [float(r['CQ_bias_heldout']) for r in rows])))
    if t == 'T2':
        byf = defaultdict(lambda: defaultdict(list))
        for r in rows:
            byf[r['family']]['CT'].append(float(r['CT_MAPE_heldout'])); byf[r['family']]['CTb'].append(float(r['CT_bias_heldout'])); byf[r['family']]['CQ'].append(float(r['CQ_MAPE_heldout']))
        tiers['T2_by_family'] = {k: dict(n=len(v['CT']), CT=100 * st.median(v['CT']), CTbias=100 * st.median(v['CTb']), CQ=100 * st.median(v['CQ'])) for k, v in byf.items() if len(v['CT']) >= 5}
res['tiers117'] = tiers
# ---------- 3. 117 支：参数分组 ----------
PG = WL / '2026-10-25_polar_grouping'
grp = {}; gser = defaultdict(dict)
for name, f in [('一组参数', 'props_pooled.csv'), ('按系列', 'props_series.csv'), ('按品牌', 'props_brand.csv'), ('最近邻 K=12', 'props_nn.csv'),
                ('新系列：一组参数', 'props_pooled_loso.csv'), ('新系列：最近邻', 'props_nn_loso.csv')]:
    rows = rd(PG / f); assert len(rows) == 117, f
    grp[name] = dict(CT=summ([float(r['CT_MAPE']) for r in rows], [float(r['CT_bias']) for r in rows]), CQ=summ([float(r['CQ_MAPE']) for r in rows], [float(r['CQ_bias']) for r in rows]))
    byf = defaultdict(lambda: defaultdict(list))
    for r in rows: byf[r['family']]['CT'].append(float(r['CT_MAPE'])); byf[r['family']]['CQ'].append(float(r['CQ_MAPE']))
    for k, v in byf.items():
        if len(v['CT']) >= 5: gser[k][name] = dict(n=len(v['CT']), CT=100 * st.median(v['CT']), CQ=100 * st.median(v['CQ']))
res['grouping117'] = grp; res['grouping117_by_family'] = gser
# ---------- 4. 117 支：APC 参数直接用 ----------
AP = WL / '2026-10-25_apc_params_on_uiuc'
cross = {}; cser = defaultdict(dict)
for name, f in [('默认不标定', 'props_a_default.csv'), ('v2_4p（APC 标定）', 'props_b_v2_4p.csv'), ('all5_q（APC 标定）', 'props_c_all5_q.csv'), ('117 支自身五折', 'props_d_T2_cv.csv')]:
    rows = rd(AP / f); assert len(rows) == 117, f
    for sub, sel in (('全部', lambda r: True), ('非 APC', lambda r: r['is_apc'] == '0'), ('APC', lambda r: r['is_apc'] == '1')):
        rs = [r for r in rows if sel(r)]
        cross[f'{name}|{sub}'] = dict(CT=summ([float(r['CT_MAPE']) for r in rs], [float(r['CT_bias']) for r in rs]), CQ=summ([float(r['CQ_MAPE']) for r in rs], [float(r['CQ_bias']) for r in rs]),
                                       corr_CTbias_D=corr([float(r['CT_bias']) for r in rs], [float(r['D_in']) for r in rs]))
    byf = defaultdict(lambda: defaultdict(list))
    for r in rows: byf[r['series']]['CT'].append(float(r['CT_MAPE'])); byf[r['series']]['CQ'].append(float(r['CQ_MAPE'])); byf[r['series']]['CQb'].append(float(r['CQ_bias']))
    for k, v in byf.items():
        if len(v['CT']) >= 5: cser[k][name] = dict(n=len(v['CT']), CT=100 * st.median(v['CT']), CQ=100 * st.median(v['CQ']), CQbias=100 * st.median(v['CQb']))
    byd = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r['is_apc'] == '0':
            D = float(r['D_in']); band = '≤5' if D <= 5 else ('5–8' if D < 9 else ('9–11' if D <= 11 else '≥12'))
            byd[band]['CT'].append(float(r['CT_MAPE'])); byd[band]['CQ'].append(float(r['CQ_MAPE']))
    cross[f'{name}|非 APC 按直径'] = {k: dict(n=len(v['CT']), CT=100 * st.median(v['CT']), CQ=100 * st.median(v['CQ'])) for k, v in byd.items()}
# 配对：(c) − (d)、(b) − (d)，非 APC
d = {r['prop']: r for r in rd(AP / 'props_d_T2_cv.csv')}
for name, f in [('all5_q−自身', 'props_c_all5_q.csv'), ('v2_4p−自身', 'props_b_v2_4p.csv')]:
    rs = [r for r in rd(AP / f) if r['is_apc'] == '0']
    dct = [100 * (float(r['CT_MAPE']) - float(d[r['prop']]['CT_MAPE'])) for r in rs]; dcq = [100 * (float(r['CQ_MAPE']) - float(d[r['prop']]['CQ_MAPE'])) for r in rs]
    cross[f'配对 {name}|非 APC'] = dict(n=len(rs), CT=dict(median=st.median(dct), worse=sum(x > 0 for x in dct)), CQ=dict(median=st.median(dcq), worse=sum(x > 0 for x in dcq)))
res['cross117'] = cross; res['cross117_by_series'] = cser
# ---------- 5. 手机桨（nb_geom_bemt 的结果文件） ----------
NB = json.load(open(WL / '2026-10-25_nb_geom_bemt/result.json'))
phone = {}
for prop, case in NB['cases'].items():
    for run, v in case['runs'].items():
        phone[f'{prop}|{run}'] = {k: v[k] for k in ('ct_err', 'ct_bias', 'ct_bias_lo', 'ct_bias_hi', 'cq_err', 'cq_bias', 'cq_bias_lo', 'cq_bias_hi', 'rise_meas', 'rise_model')}
res['phone_bemt'] = phone
res['phone_geom'] = [{k: g[k] for k in ('prop', 'capture', 'version', 'uiuc', 'pe0', 'n_reliable', 'n_band')} for g in NB['geom_precision']]
# ---------- 6. MS1101 ----------
E = json.load(open(V2 / 'enola_ms1101/results.json')); R = json.load(open(V2 / 're_lift/ms1101_relift.json'))
ms = {}
meas_CT, meas_CQ = R['CT_meas'], R['CQ_meas']
for name, s in [('不标定', E['settings']['a']), ('v2_4p', E['settings']['b']), ('自带极曲线', E['settings']['c0'])]:
    ect = [a / m - 1 for a, m in zip(s['CT'], meas_CT)]; ecq = [a / m - 1 for a, m in zip(s['CQ'], meas_CQ)]
    ms[name] = dict(CT_mean_abs=100 * st.mean(abs(e) for e in ect), CT_mean_signed=100 * st.mean(ect), CQ_mean_abs=100 * st.mean(abs(e) for e in ecq), CQ_mean_signed=100 * st.mean(ecq),
                    CT_rise_first_last=100 * (s['CT'][-1] / s['CT'][0] - 1))
for name in ('b_v2', 'all5_q'):
    s = R['settings'][name]; ms[f'relift:{name}'] = dict(CT_mean_abs=100 * s['CT']['mean_abs'], CT_mean_signed=100 * s['CT']['mean_signed'], CT_range=(100 * s['CT']['min'], 100 * s['CT']['max']),
                                                       CQ_mean_abs=100 * s['CQ']['mean_abs'], CQ_mean_signed=100 * s['CQ']['mean_signed'], CQ_range=(100 * s['CQ']['min'], 100 * s['CQ']['max']), CT_rise_first_last=100 * s['CT_rise_first_last'])
ms['meas_rise'] = 100 * R['measured_CT_rise_first_last']
res['ms1101'] = ms
json.dump(res, open(OUT / 'result.json', 'w'), ensure_ascii=False, indent=1)
# ---------- tables.md ----------
def row(name, d, extra=''):
    c, qq = d['CT'], d['CQ']
    return f"| {name} | {c['median']:.1f}（{c['q1']:.1f}–{c['q3']:.1f}） | {c['mean']:.1f} | {c['p90']:.1f} | {c.get('bias_median', float('nan')):+.1f} | {qq['median']:.1f}（{qq['q1']:.1f}–{qq['q3']:.1f}） | {qq['mean']:.1f} | {qq['p90']:.1f} | {qq.get('bias_median', float('nan')):+.1f} |{extra}"
L = ['# 第 5 章汇总表（run.py 写出；单位 %，中位（Q1–Q3）、平均、90 分位、偏差中位）', '', '## 76 支 APC', '', '| 配置 | CT 中位 | CT 平均 | CT p90 | CT 偏差 | CQ 中位 | CQ 平均 | CQ p90 | CQ 偏差 |', '|---|---|---|---|---|---|---|---|---|']
for k in ('第一版不标定', '第二版不标定', 'v2_4p 留出', 'v1_4p 留出', 'v2_2p 留出', 'v2L_4p 留出', 'v2R_4p 留出', 'all5_q 留出'): L.append(row(k, apc[k]))
for k, v in apc['第1卷换算'].items():
    if not k.endswith('CQ'): L.append(row(f'第1卷换算 {k}', dict(CT=v, CQ=apc['第1卷换算'][k.split('|')[0] + '|CQ'])))
L += ['', f"相关 CT 偏差–直径：v2_4p {apc['v2_4p 留出']['corr_CTbias_D']:.2f}，all5_q {apc['all5_q 留出']['corr_CTbias_D']:.2f}；S2 后 v2_4p {apc['第1卷换算']['v2_4p|S2']['corr_bias_D']:.2f}，all5_q {apc['第1卷换算']['all5_q|S2']['corr_bias_D']:.2f}",
      f"配对 all5_q−v2_4p：CT {apc['配对 all5_q−v2_4p']['CT']}，CQ {apc['配对 all5_q−v2_4p']['CQ']}", f"all5_q 桨内升幅：{apc['all5_q 桨内升幅']}", '', '### all5_q 留出分组', '', '| 组 | n | CT | CT 偏差中位 | CT 偏差平均 | CQ | CQ 偏差 |', '|---|---|---|---|---|---|---|']
for k, v in sorted(apc['all5_q 分组'].items()): L.append(f"| {k} | {v['n']} | {v['CT']:.1f} | {v['CTbias']:+.1f} | {v['CTbias_mean']:+.1f} | {v['CQ']:.1f} | {v['CQbias']:+.1f} |")
L += ['', '## 117 支 四档几何', '', '| 档 | 不标定 CT | 不标定 CQ | 留出 CT 中位（Q1–Q3） | p90 | 偏差 | 留出 CQ 中位（Q1–Q3） | p90 | 偏差 | CT ≤10% |', '|---|---|---|---|---|---|---|---|---|---|']
for t in ('T0', 'T1c', 'T1b', 'T2'):
    u, h = tiers[t]['uncal'], tiers[t]['heldout']
    L.append(f"| {t} | {u['CT']['median']:.1f} | {u['CQ']['median']:.1f} | {h['CT']['median']:.1f}（{h['CT']['q1']:.1f}–{h['CT']['q3']:.1f}） | {h['CT']['p90']:.1f} | {h['CT']['bias_median']:+.1f} | {h['CQ']['median']:.1f}（{h['CQ']['q1']:.1f}–{h['CQ']['q3']:.1f}） | {h['CQ']['p90']:.1f} | {h['CQ']['bias_median']:+.1f} | {h['CT']['n_le10']} |")
L += ['', '不标定 T2 四分位：CT ' + f"{tiers['T2']['uncal']['CT']['q1']:.1f}–{tiers['T2']['uncal']['CT']['q3']:.1f}，CQ {tiers['T2']['uncal']['CQ']['q1']:.1f}–{tiers['T2']['uncal']['CQ']['q3']:.1f}", '', '## 117 支 参数分组', '', '| 分法 | CT 中位 | CT 平均 | CT p90 | CT 偏差 | CQ 中位 | CQ 平均 | CQ p90 | CQ 偏差 |', '|---|---|---|---|---|---|---|---|---|']
for k, v in grp.items(): L.append(row(k, v))
L += ['', '| 系列 | n | ' + ' | '.join(f'{m} CT/CQ' for m in grp) + ' |', '|---|---|' + '---|' * len(grp)]
for fam, d in sorted(gser.items(), key=lambda kv: -list(kv[1].values())[0]['n']):
    L.append(f"| {fam} | {list(d.values())[0]['n']} | " + ' | '.join(f"{d[m]['CT']:.1f}/{d[m]['CQ']:.1f}" if m in d else '' for m in grp) + ' |')
L += ['', '## 117 支 APC 参数直接用', '', '| 配置 | CT 中位 | CT 平均 | CT p90 | CT 偏差 | CQ 中位 | CQ 平均 | CQ p90 | CQ 偏差 | r(CT 偏差, D) |', '|---|---|---|---|---|---|---|---|---|---|']
for k, v in cross.items():
    if 'CT' in v and 'median' in v['CT'] and 'corr_CTbias_D' in v: L.append(row(k, v, f" {v['corr_CTbias_D']:.2f} |"))
for k, v in cross.items():
    if '配对' in k or '按直径' in k: L.append(f"- {k}: {json.dumps(v, ensure_ascii=False)}")
L += ['', '| 系列 | n | ' + ' | '.join(f'{m} CT/CQ(CQ 偏差)' for m in ('默认不标定', 'v2_4p（APC 标定）', 'all5_q（APC 标定）', '117 支自身五折')) + ' |', '|---|---|---|---|---|---|']
for fam, d in sorted(cser.items(), key=lambda kv: -list(kv[1].values())[0]['n']):
    L.append(f"| {fam} | {list(d.values())[0]['n']} | " + ' | '.join(f"{d[m]['CT']:.1f}/{d[m]['CQ']:.1f}({d[m]['CQbias']:+.0f})" for m in ('默认不标定', 'v2_4p（APC 标定）', 'all5_q（APC 标定）', '117 支自身五折')) + ' |')
L += ['', '## 手机桨（现行默认流水线几何）', '', '| 桨 | 几何 | 参数 | CT 误差中位 | CT 偏差中位 | CT 偏差 低→高转速 | CQ 误差中位 | CQ 偏差中位 | 升幅 实测/程序 |', '|---|---|---|---|---|---|---|---|---|']
for k, v in phone.items():
    prop, run = k.split('|', 1); geom, par = run.split(' | ')
    L.append(f"| {prop} | {geom} | {par} | {100*v['ct_err']:.1f} | {100*v['ct_bias']:+.1f} | {100*v['ct_bias_lo']:+.1f} → {100*v['ct_bias_hi']:+.1f} | {100*v['cq_err']:.1f} | {100*v['cq_bias']:+.1f} | {100*v['rise_meas']:+.1f}/{100*v['rise_model']:+.1f} |")
L += ['', '| 桨 | 采集 | 版本 | c/R 对 UIUC 中位/带符号/最大 | β 对 UIUC 中位/带符号/最大 | c/R 对 PE0 | β 对 PE0 | 可信站 |', '|---|---|---|---|---|---|---|---|']
for g in res['phone_geom']:
    u, p = g['uiuc'], g['pe0']
    L.append(f"| {g['prop']} | {g['capture']} | {g['version']} | {100*u['c_abs']:.2f}/{100*u['c_signed']:+.2f}/{100*u['c_max']:.2f} | {u['b_abs']:.2f}/{u['b_signed']:+.2f}/{u['b_max']:.2f} | {100*p['c_abs']:.2f}/{100*p['c_signed']:+.2f} | {p['b_abs']:.2f}/{p['b_signed']:+.2f} | {g['n_reliable']}/{g['n_band']} |")
L += ['', '## MS1101', '', json.dumps(ms, ensure_ascii=False, indent=1)]
(OUT / 'tables.md').write_text('\n'.join(x for x in L if x is not None), encoding='utf-8')
print('ok')
