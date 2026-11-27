"""期末版第 4 章：按 3.3.1 口径（每桨/型号内先平均相对误差，再对桨取中位数）重新汇总子项目 A 的两组实验。
只读旧实验保存的逐桨结果，不重新训练，不读保留型号的性能。输出 result.json、tables.md。
"""
import csv, json, statistics as st
from collections import defaultdict, Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
def q(xs, p):
    xs = sorted(xs); n = len(xs)
    if n == 1: return xs[0]
    k = (n - 1) * p; f = int(k); c = min(f + 1, n - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)
def summ(xs):
    return dict(n=len(xs), median=st.median(xs), q1=q(xs, .25), q3=q(xs, .75), mean=st.mean(xs), p90=q(xs, .9), max=max(xs))
res = {}
# ---------- 1. 37/31 型号开发比较 ----------
E = ROOT / 'notes/workflow_lab/2026-09-09_category_photo_prediction/experiment'
per = defaultdict(dict)   # (cohort,setting,method,target) -> {test_id: MAPE}
brand = {}
for r in csv.DictReader(open(E / 'MODEL_METRICS.csv', encoding='utf-8')):
    per[(r['cohort'], r['setting'], r['method'], r['target'])][r['test_id']] = float(r['MAPE'])
    brand[r['test_id']] = r['brand']
dev = {}
for key, d in sorted(per.items()):
    s = summ(list(d.values())); s['worst'] = max(d, key=d.get)
    dev['|'.join(key)] = s
# 配对差（同一型号、同一 cohort/setting/target）
pairs = {'EXTENDED': [('B1', 'B0'), ('B2M', 'B1'), ('B2D', 'B1'), ('B2A', 'B1'), ('B2ALL', 'B1'), ('INT', 'B2ALL'), ('B2ALL', 'B0')],
         'PHOTO': [('P', 'B1'), ('B2ALL', 'B1'), ('ALLP', 'B2ALL'), ('ALLP', 'P'), ('ALLP', 'B1')]}
paired = {}
for cohort, pl in pairs.items():
    for setting in ('fixed', 'nested'):
        for target in ('CT', 'CQ'):
            for a, b in pl:
                da, db = per[(cohort, setting, a, target)], per[(cohort, setting, b, target)]
                ids = sorted(set(da) & set(db)); diffs = [da[i] - db[i] for i in ids]
                paired[f'{cohort}|{setting}|{target}|{a}-{b}'] = dict(n=len(ids), median_diff=st.median(diffs), mean_diff=st.mean(diffs),
                    improved=sum(x < 0 for x in diffs), worsened=sum(x > 0 for x in diffs))
# 按品牌：B1 与 B2ALL（EXTENDED fixed）
bybrand = {}
for target in ('CT', 'CQ'):
    for m in ('B0', 'B1', 'B2ALL'):
        d = per[('EXTENDED', 'fixed', m, target)]
        g = defaultdict(list)
        for i, v in d.items(): g[brand[i]].append(v)
        bybrand[f'{target}|{m}'] = {b: dict(n=len(v), median=st.median(v), mean=st.mean(v)) for b, v in sorted(g.items())}
# 文献公式同名单
lit = {}; litpair = {}
pf = ROOT / 'notes/app/category_photo_experiment/paper_comparison_figures/model_errors.csv'
lper = defaultdict(dict)
for r in csv.DictReader(open(pf, encoding='utf-8')):
    lper[(r['cohort'], r['setting'], r['method'], r['target'])][r['test_id']] = float(r['MAPE'])
for key, d in sorted(lper.items()):
    if key[2] in ('L225', 'P181'):
        s = summ(list(d.values())); s['worst'] = max(d, key=d.get); lit['|'.join(key)] = s
for cohort in ('EXTENDED', 'PHOTO'):
    for target in ('CT', 'CQ'):
        for (ms, m) in [('published', 'L225'), ('calibrated', 'P181'), ('published', 'P181')]:
            dl = lper.get((cohort, ms, m, target), {})
            if not dl: continue
            for ref in (('fixed', 'B0'), ('fixed', 'B2ALL'), ('fixed', 'ALLP')):
                dr = per.get((cohort,) + ref + (target,), {})
                ids = sorted(set(dl) & set(dr))
                if not ids: continue
                diffs = [dr[i] - dl[i] for i in ids]
                litpair[f'{cohort}|{target}|{ref[1]}-{m}({ms})'] = dict(n=len(ids), median_diff=st.median(diffs), improved=sum(x < 0 for x in diffs), worsened=sum(x > 0 for x in diffs))
res['dev'] = dev; res['paired'] = paired; res['bybrand'] = bybrand; res['lit'] = lit; res['litpair'] = litpair
# ---------- 1b. 答案总表的逐题状态（110 型号；其中现行问卷 34 型号） ----------
mx = list(csv.DictReader(open(ROOT / 'notes/app/current_answer_matrix/matrix.csv', encoding='utf-8')))
qids = [f'Q{i:02d}' for i in range(1, 21)] + ['PL01', 'PL02', 'PHOTO01', 'PHOTO02', 'PHOTO03']
cur = [r for r in mx if r['source_version'] in ('revised24', 'current25')]
matrix = {'n_all': len(mx), 'n_current': len(cur), 'versions': dict(Counter(r['source_version'] for r in mx)), 'by_q_all': {}, 'by_q_current': {}}
for qid in qids:
    matrix['by_q_all'][qid] = dict(Counter(r[qid + '_status'] for r in mx))
    matrix['by_q_current'][qid] = dict(Counter(r[qid + '_status'] for r in cur))
res['matrix'] = matrix
# ---------- 2. 84 支属性价值：阶段一、阶段二 ----------
A = ROOT / 'notes/workflow_lab/2026-09-07_attribute_value'
s1 = defaultdict(dict)  # (target,task,algorithm,arm) -> {prop: APE}
for r in csv.DictReader(open(A / 'results_stage1/prop_predictions.csv', encoding='utf-8')):
    if r['scope'] != 'all': continue
    s1[(r['target'], r['task'], r['algorithm'], r['arm'])][r['prop_id']] = float(r['APE']) * 100
stage1 = {'|'.join(k): summ(list(d.values())) for k, d in sorted(s1.items())}
arms = ['core', 'identity', 'missingness', 'attributes']
s1pair = {}
for target in ('CT', 'CQ'):
    for task in ('known_line_prop_holdout', 'line_holdout', 'brand_holdout'):
        for alg in ('ridge', 'tree'):
            for a, b in [('identity', 'core'), ('missingness', 'identity'), ('attributes', 'missingness'), ('attributes', 'identity')]:
                da, db = s1[(target, task, alg, a)], s1[(target, task, alg, b)]
                ids = sorted(set(da) & set(db)); diffs = [da[i] - db[i] for i in ids]
                s1pair[f'{target}|{task}|{alg}|{a}-{b}'] = dict(n=len(ids), median_diff=st.median(diffs), mean_diff=st.mean(diffs),
                    improved=sum(x < 0 for x in diffs), worsened=sum(x > 0 for x in diffs))
res['stage1'] = stage1; res['stage1_paired'] = s1pair
p2 = A / 'results_stage2/per_prop.csv'
stage2 = {}
if p2.exists():
    rows = list(csv.DictReader(open(p2, encoding='utf-8'))); res['stage2_columns'] = list(rows[0].keys())
    s2 = defaultdict(list)
    for r in rows:
        if r.get('scope') != 'all': continue   # 另一档 accepted_core_range 不用
        ape = r.get('APE') or r.get('MAPE')
        if ape is None: break
        key = (r.get('target'), r.get('task') or r.get('scenario'), r.get('algorithm'), r.get('arm'))
        s2[key].append(float(ape) * 100)   # per_prop.csv 的 APE 是比例
    stage2 = {'|'.join(map(str, k)): summ(v) for k, v in sorted(s2.items())}
res['stage2'] = stage2
json.dump(res, open(OUT / 'result.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
# ---------- tables.md ----------
L = ['# 第 4 章数字（3.3.1 口径：型号/桨内平均相对误差，再对型号取中位；单位 %）\n']
L.append('## 37 型号开发比较（EXTENDED）与 31 型号照片子集（PHOTO）\n')
L.append('| 子集 | λ | 组合 | 目标 | n | 中位 | Q1 | Q3 | 均值 | P90 | 最大 | 最差型号 |\n|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|')
for k, s in dev.items():
    c, se, m, t = k.split('|')
    L.append(f"| {c} | {se} | {m} | {t} | {s['n']} | {s['median']:.2f} | {s['q1']:.2f} | {s['q3']:.2f} | {s['mean']:.2f} | {s['p90']:.2f} | {s['max']:.2f} | {s['worst']} |")
L.append('\n## 配对差（同一型号，后者减前者；负为改善）\n')
L.append('| 键 | n | 中位差 | 均值差 | 改善 | 变差 |\n|---|---:|---:|---:|---:|---:|')
for k, s in paired.items():
    L.append(f"| {k} | {s['n']} | {s['median_diff']:+.2f} | {s['mean_diff']:+.2f} | {s['improved']} | {s['worsened']} |")
L.append('\n## 按品牌（EXTENDED，固定 λ）\n')
L.append('| 目标|组合 | 品牌 | n | 中位 | 均值 |\n|---|---|---:|---:|---:|')
for k, g in bybrand.items():
    for b, s in g.items(): L.append(f"| {k} | {b} | {s['n']} | {s['median']:.2f} | {s['mean']:.2f} |")
L.append('\n## 文献公式同名单（逐型号 MAPE 再取中位）\n')
L.append('| 键 | n | 中位 | Q1 | Q3 | 均值 | 最大 | 最差 |\n|---|---:|---:|---:|---:|---:|---:|---|')
for k, s in lit.items(): L.append(f"| {k} | {s['n']} | {s['median']:.2f} | {s['q1']:.2f} | {s['q3']:.2f} | {s['mean']:.2f} | {s['max']:.2f} | {s['worst']} |")
L.append('\n| 配对（岭回归减公式） | n | 中位差 | 改善 | 变差 |\n|---|---:|---:|---:|---:|')
for k, s in litpair.items(): L.append(f"| {k} | {s['n']} | {s['median_diff']:+.2f} | {s['improved']} | {s['worsened']} |")
L.append(f"\n## 答案总表逐题状态（{matrix['n_all']} 型号；现行问卷 {matrix['n_current']} 型号）\n")
L.append('| 题 | 全部 110 | 现行问卷 34 |\n|---|---|---|')
for qid in qids: L.append(f"| {qid} | {matrix['by_q_all'][qid]} | {matrix['by_q_current'][qid]} |")
L.append('\n## 84 支属性价值阶段一（逐桨 APE，scope=all）\n')
L.append('| 目标 | 留出 | 算法 | 组合 | n | 中位 | Q1 | Q3 | 均值 | 最大 |\n|---|---|---|---|---:|---:|---:|---:|---:|---:|')
for k, s in stage1.items():
    t, task, alg, arm = k.split('|')
    L.append(f"| {t} | {task} | {alg} | {arm} | {s['n']} | {s['median']:.2f} | {s['q1']:.2f} | {s['q3']:.2f} | {s['mean']:.2f} | {s['max']:.2f} |")
L.append('\n## 阶段一配对差（逐桨）\n')
L.append('| 键 | n | 中位差 | 均值差 | 改善 | 变差 |\n|---|---:|---:|---:|---:|---:|')
for k, s in s1pair.items():
    L.append(f"| {k} | {s['n']} | {s['median_diff']:+.2f} | {s['mean_diff']:+.2f} | {s['improved']} | {s['worsened']} |")
L.append('\n## 阶段二（9 支）\n')
L.append('| 键 | n | 中位 | 均值 | 最大 |\n|---|---:|---:|---:|---:|')
for k, s in stage2.items(): L.append(f"| {k} | {s['n']} | {s['median']:.2f} | {s['mean']:.2f} | {s['max']:.2f} |")
(OUT / 'tables.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
print('dev keys', len(dev), 'stage1 keys', len(stage1), 'stage2 keys', len(stage2))
print('check B0 fixed CT median', dev['EXTENDED|fixed|B0|CT']['median'], 'B2ALL fixed CQ median', dev['EXTENDED|fixed|B2ALL|CQ']['median'])
print('stage2 cols', res.get('stage2_columns'))

# ---------- 5. 10-25 补充：整条产品线、整个品牌留出与 4 个保留型号（2026-10-25_subA_group_holdout） ----------
G = ROOT / 'notes/workflow_lab/2026-10-25_subA_group_holdout'
grp = defaultdict(dict)
for r in csv.DictReader(open(G / 'model_metrics.csv', encoding='utf-8')):
    grp[(r['cohort'], r['setting'], r['holdout'], r['method'], r['target'])][r['test_id']] = float(r['MAPE'])
res['group_holdout'] = {}
for key, d in sorted(grp.items()):
    s = summ(list(d.values())); s['worst'] = max(d, key=d.get); res['group_holdout']['|'.join(key)] = s
# 配对：同一型号 B2ALL − B0、B1 − B0（EXTENDED，fixed，三种留出）
res['group_paired'] = {}
for ho in ('LOMO', 'LINE', 'BRAND'):
    for a, b in (('B2ALL', 'B0'), ('B1', 'B0'), ('B2ALL', 'B1')):
        for t in ('CT', 'CQ'):
            da, db = grp[('EXTENDED', 'fixed', ho, a, t)], grp[('EXTENDED', 'fixed', ho, b, t)]
            diffs = [da[k] - db[k] for k in da if k in db]
            res['group_paired'][f'{ho}|{a}-{b}|{t}'] = dict(n=len(diffs), median=st.median(diffs), better=sum(x < 0 for x in diffs), worse=sum(x > 0 for x in diffs))
rsv = defaultdict(dict)
for r in csv.DictReader(open(G / 'reserved_models.csv', encoding='utf-8')):
    rsv[(r['setting'], r['method'], r['target'])][r['test_id']] = float(r['MAPE'])
res['reserved'] = {'|'.join(k): dict(**summ(list(d.values())), per_model=d, worst=max(d, key=d.get)) for k, d in sorted(rsv.items())}
json.dump(res, open(OUT / 'result.json', 'w'), ensure_ascii=False, indent=1)
with open(OUT / 'tables.md', 'a', encoding='utf-8') as f:
    f.write('\n\n## 10-25 补充：整组留出与保留型号（固定 λ，37 型号 EXTENDED / 31 型号 PHOTO；中位（Q1–Q3）、均值、最差）\n\n| 队列 | 留出 | 输入 | 目标 | 中位 | Q1–Q3 | 均值 | 最差 |\n|---|---|---|---|---|---|---|---|\n')
    for k, s in res['group_holdout'].items():
        c, se, ho, m, t = k.split('|')
        if se == 'fixed': f.write(f"| {c} | {ho} | {m} | {t} | {s['median']:.2f} | {s['q1']:.2f}–{s['q3']:.2f} | {s['mean']:.2f} | {s['max']:.2f}（{s['worst']}） |\n")
    f.write('\n配对：\n')
    for k, v in res['group_paired'].items(): f.write(f"- {k}: 中位差 {v['median']:+.2f}，改善 {v['better']}，变差 {v['worse']}（n={v['n']}）\n")
    f.write('\n保留型号：\n')
    for k, v in res['reserved'].items(): f.write(f"- {k}: 中位 {v['median']:.2f}，均值 {v['mean']:.2f}，最差 {v['max']:.2f}（{v['worst']}）；逐型号 {json.dumps({a: round(b, 2) for a, b in v['per_model'].items()}, ensure_ascii=False)}\n")
print('group_holdout ok')
