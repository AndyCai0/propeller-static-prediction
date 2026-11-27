"""子项目 A：整条产品线留出、整个品牌留出，以及 4 个保留型号的最终评分。

用法（从仓库根目录，低优先级运行）：
  nice -n 15 /usr/bin/python3 notes/workflow_lab/2026-10-25_subA_group_holdout/run.py holdout
  nice -n 15 /usr/bin/python3 notes/workflow_lab/2026-10-25_subA_group_holdout/run.py reserved   # 只允许运行一次
  nice -n 15 /usr/bin/python3 notes/workflow_lab/2026-10-25_subA_group_holdout/run.py figure

只读 9-09 实验目录（DATA.csv、COHORT.json、FREEZE.json、MODEL_METRICS.csv、PREDICTIONS.csv、SUMMARY.csv）
与 4 个保留型号的准入记录和 UIUC 静态原件；所有输出只写本目录。
feature_pair、predict、choose、stats 四个函数逐字复制自
notes/workflow_lab/2026-09-09_category_photo_prediction/experiment/run_executed.py（无副作用的纯函数），
没有 import 那边的模块。
"""
from pathlib import Path
import csv, json, math, hashlib, sys, time, datetime
from collections import Counter, defaultdict
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXP = ROOT / 'notes/workflow_lab/2026-09-09_category_photo_prediction/experiment'
FOCUSED = ROOT / 'notes/workflow_lab/2026-09-09_focused24_analysis'
ROLES = ['manufacturer_line', 'dealer_line', 'manufacturer_application']
ALPHAS = [.001, .0125, .1, 1.]
FIXED = .0125
ROLEMAP = {'B2M': ROLES[:1], 'B2D': ROLES[1:2], 'B2A': ROLES[2:], 'B2ALL': ROLES, 'ALLP': ROLES, 'INT': ROLES}
METHODS = {'EXTENDED': ['B0', 'B1', 'B2ALL'], 'PHOTO': ['B0', 'B1', 'B2ALL', 'P', 'ALLP']}
MM_COLS = ['cohort', 'setting', 'method', 'target', 'test_id', 'brand', 'manufacturer_line', 'dealer_line',
           'manufacturer_application', 'n_rows', 'MAPE', 'MAE', 'sMAPE', 'bias_pct']


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def csvout(name, rows, fields=None):
    with (HERE / name).open('w', newline='') as f:
        fields = fields or list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def dump(name, v): (HERE / name).write_text(json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


# ---------- 以下四个函数逐字复制自 9-09 run_executed.py ----------
def feature_pair(train,test,method):
    def base(rs):
        d=np.log([r['D'] for r in rs]);q=np.array([r['p']/r['D'] for r in rs]);n=np.log([r['rpm'] for r in rs])
        return np.array([d,q,[r['blades'] for r in rs],n,d*d,q*q,n*n,d*q,q*n]).T
    x,z=base(train),base(test);labels=['logD','PD','blades','logRPM','logD2','PD2','logRPM2','logD_PD','PD_logRPM']
    identities={r['id']:r for r in train};brands=sorted({r['brand'] for r in train})
    if method!='B0':
        x=np.c_[x,[[float(r['brand']==b) for b in brands] for r in train]];z=np.c_[z,[[float(r['brand']==b) for b in brands] for r in test]];labels += ['brand:'+b for b in brands]
    for role in ROLEMAP.get(method,[]):
        cats=sorted({(r['brand'],r.get(role)) for r in train if r.get(role)})
        counts=Counter((r['brand'],r.get(role)) for r in identities.values() if r.get(role))
        totals=Counter(r['brand'] for r in identities.values() if r.get(role))
        def encode(rs):
            return np.array([[float(r.get(role)==c)-counts[(b,c)]/totals[b] if r['brand']==b and (r['brand'],r.get(role)) in counts else 0. for b,c in cats] for r in rs]).reshape(len(rs),len(cats))
        a,b=encode(train),encode(test);x=np.c_[x,a];z=np.c_[z,b];labels += [role+':'+br+':'+c for br,c in cats]
        if method=='INT':
            for ix,nm in [(0,'logD'),(1,'PD')]:
                x=np.c_[x,a*x[:,ix,None]];z=np.c_[z,b*z[:,ix,None]];labels += [role+':'+br+':'+c+'*'+nm for br,c in cats]
    if method in ['P','ALLP']:
        x=np.c_[x,[r['photo'] for r in train]];z=np.c_[z,[r['photo'] for r in test]];labels+=['PHOTO01']
    return x,z,labels

def predict(train,test,target,method,alpha,check=False):
    counts=Counter(r['id'] for r in train);w=np.array([1/len(counts)/counts[r['id']] for r in train]);x,z,names=feature_pair(train,test,method)
    mu=w@x;sd=np.sqrt(w@((x-mu)**2));constant=np.ptp(x,axis=0)<1e-12;sd[constant]=1
    x=(x-mu)/sd;z=(z-mu)/sd;x[:,constant]=0;z[:,constant]=0;x=np.c_[np.ones(len(x)),x];z=np.c_[np.ones(len(z)),z];y=np.log([r[target] for r in train])
    penalty=np.diag([0]+[alpha]*(x.shape[1]-1));beta=np.linalg.solve(x.T@(w[:,None]*x)+penalty,x.T@(w*y));p=np.exp(z@beta)
    assert np.isfinite(p).all() and (p>0).all()
    delta=0.
    if check:
        aug=np.vstack([x*np.sqrt(w[:,None]),np.sqrt(penalty)]);rhs=np.r_[y*np.sqrt(w),np.zeros(x.shape[1])];b=np.linalg.lstsq(aug,rhs,rcond=None)[0];delta=float(np.max(abs(np.exp(z@b)/p-1)));assert delta<1e-7
    return p,{'dimension':x.shape[1],'rank':int(np.linalg.matrix_rank(x)) if check else 0,'constants':int(sum(constant)),'svd_relative':delta}

def choose(train,target,method):
    losses=[];ids=sorted({r['id'] for r in train})
    for alpha in ALPHAS:
        e=[]
        for pid in ids:
            tr=[r for r in train if r['id']!=pid];te=[r for r in train if r['id']==pid];p,_=predict(tr,te,target,method,alpha);e.append(float(np.mean(abs(p/np.array([r[target] for r in te])-1))))
        losses.append(float(np.mean(e)))
    return ALPHAS[int(np.argmin(losses))],losses

def stats(actual,p):
    e=abs(p-actual);return dict(MAPE=float(np.mean(e/actual)*100),MAE=float(np.mean(e)),sMAPE=float(np.mean(2*e/(p+actual))*100),bias_pct=float(np.mean((p-actual)/actual)*100))
# ---------- 复制结束 ----------


def choose_group(train, target, method, gkey):
    """敏感性用：训练内按与外层相同的单位（整条线或整个品牌）留出选 alpha，其余与 choose 相同。"""
    losses = []; groups = sorted({gkey(r) for r in train})
    if len(groups) < 2:
        return None, []
    for alpha in ALPHAS:
        e = []
        for g in groups:
            tr = [r for r in train if gkey(r) != g]; te = [r for r in train if gkey(r) == g]
            p, _ = predict(tr, te, target, method, alpha); act = np.array([r[target] for r in te])
            ids = [r['id'] for r in te]
            for pid in sorted(set(ids)):
                m = np.array([i == pid for i in ids]); e.append(float(np.mean(abs(p[m] / act[m] - 1))))
        losses.append(float(np.mean(e)))
    return ALPHAS[int(np.argmin(losses))], losses


def line_of(r):
    vals = [r.get(k) for k in ROLES if r.get(k)]
    assert len(vals) == 1, (r['id'], vals)
    return r['brand'] + ' / ' + vals[0]


def load_dev():
    with (EXP / 'DATA.csv').open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ['D', 'p', 'blades', 'rpm', 'CT', 'CQ', 'CP']: r[k] = float(r[k])
        r['photo'] = float(r['photo']) if r['photo'] else None
        for k in ROLES: r[k] = r[k] or None
    cohort = json.loads((EXP / 'COHORT.json').read_text())
    meta = {c['id']: c for c in cohort}
    for r in rows:  # 与 COHORT 核对属性
        c = meta[r['id']]
        assert all(r[k] == c[k] for k in ['brand', 'D', 'p']) and r['blades'] == c['blades'] and all(r[k] == c[k] for k in ROLES)
    return rows, meta


def model_row(cohort, setting, method, target, ident, te, p):
    actual = np.array([r[target] for r in te])
    return dict(cohort=cohort, setting=setting, method=method, target=target, test_id=ident['id'], brand=ident['brand'],
                **{k: ident.get(k) or '' for k in ROLES}, n_rows=len(te), **stats(actual, p))


def holdout():
    start = time.monotonic()
    rows, meta = load_dev()
    units = {'LOMO': lambda r: r['id'], 'LINE': line_of, 'BRAND': lambda r: r['brand']}
    metrics = []; preds = []; sens = []; fitlog = []
    for scope in ['EXTENDED', 'PHOTO']:
        srows = [r for r in rows if scope == 'EXTENDED' or r['photo'] is not None]
        for hname, gkey in units.items():
            for g in sorted({gkey(r) for r in srows}):
                tr = [r for r in srows if gkey(r) != g]; te_all = [r for r in srows if gkey(r) == g]
                test_ids = sorted({r['id'] for r in te_all})
                for target in ['CT', 'CQ']:
                    for method in METHODS[scope]:
                        a_nest, losses = choose(tr, target, method)
                        settings = [('fixed', FIXED), ('nested', a_nest)]
                        if hname != 'LOMO':
                            a_grp, glosses = choose_group(tr, target, method, gkey)
                            if a_grp is not None: settings.append(('nested_group', a_grp))
                        else:
                            glosses = []
                        for setting, a in settings:
                            p, diag = predict(tr, te_all, target, method, a, True)
                            fitlog.append(dict(holdout=hname, cohort=scope, unit=g, setting=setting, method=method, target=target, alpha=a,
                                               n_train_models=len({r['id'] for r in tr}), n_test_models=len(test_ids),
                                               train_brands='|'.join(sorted({r['brand'] for r in tr})),
                                               inner_losses=json.dumps(losses if setting == 'nested' else glosses if setting == 'nested_group' else []),
                                               **diag))
                            for pid in test_ids:
                                m = np.array([r['id'] == pid for r in te_all]); te = [r for r in te_all if r['id'] == pid]
                                row = model_row(scope, setting, method, target, meta[pid], te, p[m])
                                row.update(holdout=hname, holdout_unit=g, alpha=a)
                                (sens if setting == 'nested_group' else metrics).append(row)
                                if setting != 'nested_group':
                                    for r, pp in zip(te, p[m]):
                                        preds.append(dict(holdout=hname, holdout_unit=g, cohort=scope, setting=setting, method=method, target=target,
                                                          test_id=pid, row_id=r['row_id'], rpm=r['rpm'], actual=r[target], predicted=float(pp), alpha=a))
                print(scope, hname, 'done', round(time.monotonic() - start, 1), 's', flush=True)
    csvout('model_metrics.csv', metrics, MM_COLS + ['holdout', 'holdout_unit', 'alpha'])
    csvout('predictions.csv', preds)
    csvout('sensitivity_nested_group.csv', sens, MM_COLS + ['holdout', 'holdout_unit', 'alpha'])
    csvout('fit_log.csv', fitlog)
    check = verify(metrics, preds)
    summary = summarize(metrics, sens, rows, meta)
    dump('result.json', dict(created=datetime.datetime.now().isoformat(timespec='seconds'), seconds=round(time.monotonic() - start, 1),
                             python=sys.version.split()[0], numpy=np.__version__,
                             inputs={str(p.relative_to(ROOT)): sha(p) for p in [EXP / 'DATA.csv', EXP / 'COHORT.json', EXP / 'MODEL_METRICS.csv', EXP / 'PREDICTIONS.csv', EXP / 'SUMMARY.csv', EXP / 'run_executed.py']},
                             reproduction_check=check, **summary))
    print('seconds', round(time.monotonic() - start, 1))


def verify(metrics, preds):
    """把逐型号留一的复现结果与 9-09 MODEL_METRICS.csv、PREDICTIONS.csv 逐项比较。"""
    with (EXP / 'MODEL_METRICS.csv').open() as f:
        old = {(r['cohort'], r['setting'], r['method'], r['target'], r['test_id']): r for r in csv.DictReader(f)}
    with (EXP / 'PREDICTIONS.csv').open() as f:
        oldp = {(r['cohort'], r['setting'], r['method'], r['target'], r['row_id']): (float(r['predicted']), float(r['alpha'])) for r in csv.DictReader(f)}
    out = {}; maxd = defaultdict(float); n = Counter(); missing = Counter()
    for r in metrics:
        if r['holdout'] != 'LOMO': continue
        k = (r['cohort'], r['setting'], r['method'], r['target'], r['test_id'])
        tag = f"{r['cohort']}|{r['method']}|{r['setting']}"
        if k not in old: missing[tag] += 1; continue
        n[tag] += 1
        for c in ['MAPE', 'MAE', 'sMAPE', 'bias_pct']:
            maxd[tag + '|' + c] = max(maxd[tag + '|' + c], abs(r[c] - float(old[k][c])))
    pmax = defaultdict(float); amis = Counter()
    for r in preds:
        if r['holdout'] != 'LOMO': continue
        k = (r['cohort'], r['setting'], r['method'], r['target'], r['row_id'])
        if k not in oldp: continue
        tag = f"{r['cohort']}|{r['method']}|{r['setting']}"
        pmax[tag] = max(pmax[tag], abs(r['predicted'] / oldp[k][0] - 1))
        if r['alpha'] != oldp[k][1]: amis[tag] += 1
    for tag in sorted(n):
        out[tag] = dict(models_compared=n[tag], max_abs_diff_MAPE_pp=maxd[tag + '|MAPE'], max_abs_diff_bias_pp=maxd[tag + '|bias_pct'],
                        max_rel_diff_prediction=pmax[tag], alpha_mismatch_rows=amis[tag])
    out['not_in_0909'] = dict(missing)  # PHOTO B0 在 9-09 没有做
    ok = all(v['max_abs_diff_MAPE_pp'] < 1e-6 and v['max_rel_diff_prediction'] < 1e-6 and v['alpha_mismatch_rows'] == 0 for t, v in out.items() if t != 'not_in_0909')
    out['all_within_1e-6'] = ok
    print('reproduction ok:', ok, flush=True)
    return out


def describe(vals, ids):
    v = np.array(vals); i = int(np.argmax(v))
    return dict(n=len(v), median=float(np.median(v)), mean=float(np.mean(v)), q1=float(np.quantile(v, .25)), q3=float(np.quantile(v, .75)),
                max=float(v[i]), worst_id=ids[i])


def summarize(metrics, sens, rows, meta):
    g = defaultdict(list)
    for r in metrics: g[(r['holdout'], r['cohort'], r['setting'], r['method'], r['target'])].append(r)
    overall = []
    for (h, c, s, m, t), rs in sorted(g.items()):
        overall.append(dict(holdout=h, cohort=c, setting=s, method=m, target=t, **describe([r['MAPE'] for r in rs], [r['test_id'] for r in rs])))
    # 配对：同一型号 B0→B1、B0→B2ALL、B1→B2ALL 等
    pairs = []
    comps = {'EXTENDED': [('B0', 'B1'), ('B0', 'B2ALL'), ('B1', 'B2ALL')], 'PHOTO': [('B0', 'B2ALL'), ('B1', 'B2ALL'), ('B1', 'P'), ('B1', 'ALLP'), ('B2ALL', 'ALLP'), ('P', 'ALLP')]}
    for (h, c, s, m, t), rs in g.items():
        for a, b in comps[c]:
            if m != a: continue
            A = {r['test_id']: r['MAPE'] for r in rs}; B = {r['test_id']: r['MAPE'] for r in g[(h, c, s, b, t)]}
            ids = sorted(A); d = np.array([B[i] - A[i] for i in ids])
            pairs.append(dict(holdout=h, cohort=c, setting=s, target=t, left=a, right=b, n=len(ids),
                              median_left=float(np.median([A[i] for i in ids])), median_right=float(np.median([B[i] for i in ids])),
                              median_change_pp=float(np.median([B[i] for i in ids]) - np.median([A[i] for i in ids])),
                              mean_change_pp=float(np.mean(d)), median_of_paired_diff_pp=float(np.median(d)),
                              improved=int(sum(d < -1e-10)), worse=int(sum(d > 1e-10))))
    # 逐留出单位
    units = []
    gu = defaultdict(list)
    for r in metrics:
        if r['holdout'] == 'LOMO': continue
        gu[(r['holdout'], r['cohort'], r['setting'], r['holdout_unit'], r['method'], r['target'])].append(r)
    for (h, c, s, u, m, t), rs in sorted(gu.items()):
        units.append(dict(holdout=h, cohort=c, setting=s, unit=u, method=m, target=t, n_models=len(rs),
                          median=float(np.median([r['MAPE'] for r in rs])), mean=float(np.mean([r['MAPE'] for r in rs])),
                          mean_bias_pct=float(np.mean([r['bias_pct'] for r in rs])), alpha=rs[0]['alpha']))
    gs = defaultdict(list)
    for r in sens: gs[(r['holdout'], r['cohort'], r['setting'], r['method'], r['target'])].append(r)
    sens_overall = [dict(holdout=h, cohort=c, setting=s, method=m, target=t, **describe([r['MAPE'] for r in rs], [r['test_id'] for r in rs]))
                    for (h, c, s, m, t), rs in sorted(gs.items())]
    # 单位规模
    sizes = {}
    for scope in ['EXTENDED', 'PHOTO']:
        ids = sorted({r['id'] for r in rows if scope == 'EXTENDED' or r['photo'] is not None})
        lines = Counter(line_of(meta[i]) for i in ids); brands = Counter(meta[i]['brand'] for i in ids)
        sizes[scope] = dict(models=len(ids), points=sum(1 for r in rows if r['id'] in ids),
                            lines={k: dict(models=v, train_models=len(ids) - v) for k, v in sorted(lines.items())},
                            brands={k: dict(models=v, train_models=len(ids) - v, lines_in_brand=sorted({line_of(meta[i]) for i in ids if meta[i]['brand'] == k})) for k, v in sorted(brands.items())})
    # 9-09 SUMMARY.csv 中的逐型号留一中位数，供并列照搬
    with (EXP / 'SUMMARY.csv').open() as f:
        s0909 = [dict(cohort=r['cohort'], setting=r['setting'], method=r['method'], target=r['target'], mean=float(r['MAPE']), median=float(r['median_MAPE']),
                      max=float(r['max_MAPE']), worst_id=r['worst_id']) for r in csv.DictReader(f) if r['scope'] == 'all']
    return dict(overall=overall, paired=pairs, per_unit=units, sensitivity_nested_group=sens_overall, unit_sizes=sizes, summary_0909_all=s0909)


# ---------------- 4 个保留型号 ----------------
RESERVED_LOCK = HERE / 'reserved_models.csv'


def reserved_identities():
    """按 9-09 build_audit.py 对 focused20 的同一规则取属性：
    品牌、D、p 来自 focused24 COHORT.json；产品线来自 INPUT_ROSTER.csv 所指准入记录的 PL01，
    要求 classification_role=design_line 且 line_provenance=manufacturer_explicit，并与 COHORT 的 line 一致；
    叶数取准入记录 Q04（admitted）并与 COHORT 的 blades 核对。"""
    freeze = json.loads((EXP / 'FREEZE.json').read_text())
    focused = {r['id']: r for r in json.loads((FOCUSED / 'COHORT.json').read_text())}
    with (FOCUSED / 'input_review/INPUT_ROSTER.csv').open() as f:
        roster = {r['prop_id']: r for r in csv.DictReader(f)}
    out = []
    for pid in freeze['reserved']:
        c = focused[pid]; assert c['development'] is False
        ap = Path(roster[pid]['admission_path']); a = json.loads(ap.read_text()); fl = {x['qid']: x for x in a['fields']}
        pl = fl['PL01']['product_line']
        assert fl['PL01']['status'] == 'admitted' and pl['classification_role'] == 'design_line' and pl['line_provenance'] == 'manufacturer_explicit'
        assert pl['line_name'] == c['line']
        assert fl['Q04']['status'] == 'admitted' and int(fl['Q04']['original_answer']) == c['blades']
        assert sha(ap) == roster[pid]['admission_sha256']
        out.append(dict(id=pid, brand=c['brand'], line='', D=c['D'], p=c['p'], blades=c['blades'], photo=None,
                        manufacturer_line=c['line'], dealer_line=None, manufacturer_application=None,
                        static_files=c['static_files'], admission_path=str(ap.relative_to(ROOT)), admission_sha256=sha(ap),
                        photo_status=fl['PHOTO01']['status'], roster_role=roster[pid]['role'], roster_history_status=roster[pid]['history_status']))
        assert set(c['static_files']) <= set(freeze['reserved_paths'])
        rmeta = {r['id']: r for r in json.loads((EXP.parent / 'cohort_audit/RESERVED_METADATA.json').read_text())}
        assert rmeta[pid]['static_files'] == c['static_files']
    return out


def read_targets(ident):
    """与 9-09 所用 read_targets 同一读取规则：跳过表头，三列 RPM CT CP，非有限或非正的行剔除，CQ=CP/(2π)。"""
    rows = []; rejected = []; hashes = {}
    for rel in ident['static_files']:
        p = ROOT / rel; hashes[rel] = sha(p)
        for i, line in enumerate(p.read_text().splitlines(), 1):
            fields = line.split()
            if not fields or fields[0] == 'RPM': continue
            values = list(map(float, fields)); assert len(values) == 3
            rpm, ct, cp = values
            if not all(math.isfinite(v) and v > 0 for v in values):
                rejected.append(dict(id=ident['id'], file=rel, line=i)); continue
            rows.append({k: ident[k] for k in ['id', 'brand', 'line', 'D', 'p', 'blades', 'photo'] + ROLES} |
                        dict(rpm=rpm, CT=ct, CQ=cp / (2 * math.pi), CP=cp, source_file=rel, source_line=i, row_id=f"{ident['id']}:{Path(rel).name}:{i}"))
    return rows, rejected, hashes


def reserved():
    if RESERVED_LOCK.exists():
        sys.exit('reserved_models.csv 已存在：保留型号只评分一次，拒绝再次运行。')
    start = time.monotonic()
    train, meta = load_dev()
    idents = reserved_identities()
    # 先在读性能之前把训练、alpha 选择全部完成并记录
    plan = {}
    for target in ['CT', 'CQ']:
        for method in METHODS['EXTENDED']:
            a, losses = choose(train, target, method)
            plan[(target, method)] = dict(nested_alpha=a, inner_losses=losses)
    support = {}
    for ident in idents:
        tr_ids = sorted(meta)
        support[ident['id']] = dict(same_brand=sum(meta[i]['brand'] == ident['brand'] for i in tr_ids),
                                    same_line=sum(meta[i]['brand'] == ident['brand'] and meta[i]['manufacturer_line'] == ident['manufacturer_line'] for i in tr_ids),
                                    D_inside=min(meta[i]['D'] for i in tr_ids) <= ident['D'] <= max(meta[i]['D'] for i in tr_ids),
                                    PD_inside=min(meta[i]['p'] / meta[i]['D'] for i in tr_ids) <= ident['p'] / ident['D'] <= max(meta[i]['p'] / meta[i]['D'] for i in tr_ids),
                                    PD=ident['p'] / ident['D'])
    unsealed_at = datetime.datetime.now().isoformat(timespec='seconds')
    allrows = {}; rejected = []; hashes = {}
    for ident in idents:
        r, rj, h = read_targets(ident); allrows[ident['id']] = r; rejected += rj; hashes.update(h)
        assert r, ident['id']
    out = []; preds = []
    for ident in idents:
        te = allrows[ident['id']]
        for target in ['CT', 'CQ']:
            for method in METHODS['EXTENDED']:
                for setting, a in [('fixed', FIXED), ('nested', plan[(target, method)]['nested_alpha'])]:
                    p, diag = predict(train, te, target, method, a, True)
                    row = model_row('RESERVED', setting, method, target, ident, te, p); row.update(alpha=a); out.append(row)
                    for r, pp in zip(te, p):
                        preds.append(dict(cohort='RESERVED', setting=setting, method=method, target=target, test_id=ident['id'], row_id=r['row_id'],
                                          rpm=r['rpm'], actual=r[target], predicted=float(pp), alpha=a))
    csvout('reserved_predictions.csv', preds)
    agg = []
    g = defaultdict(list)
    for r in out: g[(r['setting'], r['method'], r['target'])].append(r)
    for (s, m, t), rs in sorted(g.items()):
        agg.append(dict(setting=s, method=m, target=t, **describe([r['MAPE'] for r in rs], [r['test_id'] for r in rs])))
    rec = dict(note='封存于 2026-10-25 由 Andy 批准解除，只评分一次。', unsealed_at=unsealed_at, seconds=round(time.monotonic() - start, 1),
               identities=[{k: v for k, v in i.items()} for i in idents], support_in_37=support, alpha_plan={f'{t}|{m}': v for (t, m), v in plan.items()},
               target_file_sha256=hashes, rejected_rows=rejected, n_rows={k: len(v) for k, v in allrows.items()}, summary=agg,
               case='四个保留型号的品牌和产品线都在 37 个训练型号中出现过，属于“同产品线新桨”情况。')
    dump('reserved_result.json', rec)
    csvout('reserved_models.csv', out, MM_COLS + ['alpha'])  # 最后写，作为只评分一次的标记
    print(json.dumps(agg, ensure_ascii=False, indent=1))


# ---------------- 图 ----------------
def figure():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['PingFang HK', 'Arial Unicode MS', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    res = json.loads((HERE / 'result.json').read_text())
    look = {(r['holdout'], r['method'], r['target']): r['median'] for r in res['overall'] if r['cohort'] == 'EXTENDED' and r['setting'] == 'fixed'}
    hold = [('LOMO', '同产品线新桨\n（逐型号留一）'), ('LINE', '新产品线\n（整条线留出）'), ('BRAND', '新品牌\n（整个品牌留出）')]
    methods = [('B0', 'B0 只用尺寸', '#2a78d6'), ('B1', 'B1 加品牌', '#eb6834'), ('B2ALL', 'B2ALL 加三种产品线分类', '#1baf7a')]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    ymax = max(look.values()) * 1.18
    for ax, (t, tl) in zip(axes, [('CT', '推力系数 C_T'), ('CQ', '扭矩系数 C_Q')]):
        xs = np.arange(len(hold)); wdt = 0.26
        for j, (m, ml, col) in enumerate(methods):
            vals = [look[(h, m, t)] for h, _ in hold]
            bars = ax.bar(xs + (j - 1) * wdt, vals, wdt - 0.03, color=col, label=ml)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + ymax * 0.012, f'{v:.1f}', ha='center', va='bottom', fontsize=8.5, color='#3a3a38')
        ax.set_xticks(xs); ax.set_xticklabels([h[1] for h in hold], fontsize=9.5)
        ax.set_title(tl, fontsize=11, loc='left', color='#1f1f1e')
        ax.set_ylim(0, ymax); ax.grid(axis='y', color='#e4e3df', lw=0.8); ax.set_axisbelow(True)
        for s in ['top', 'right']: ax.spines[s].set_visible(False)
        for s in ['left', 'bottom']: ax.spines[s].set_color('#bdbcb6')
        ax.tick_params(colors='#5c5b57')
    axes[0].set_ylabel('型号误差中位数（%）', fontsize=10, color='#3a3a38')
    axes[0].legend(frameon=False, fontsize=9, loc='upper left')
    fig.suptitle('三种留出方式下的型号误差中位数（37 型号，λ = 0.0125）', fontsize=12, x=0.01, ha='left', color='#1f1f1e')
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(HERE / 'holdout_median_error.png', dpi=180, facecolor='white')
    print('figure saved')


# ---------------- 表 ----------------
HN = {'LOMO': '同产品线新桨（逐型号留一）', 'LINE': '新产品线（整条线留出）', 'BRAND': '新品牌（整个品牌留出）'}


def tables():
    res = json.loads((HERE / 'result.json').read_text())
    rr = json.loads((HERE / 'reserved_result.json').read_text())
    O = {(o['holdout'], o['cohort'], o['setting'], o['method'], o['target']): o for o in res['overall']}
    S = {(s['cohort'], s['setting'], s['method'], s['target']): s for s in res['summary_0909_all']}
    # 逐型号留一与 9-09 SUMMARY.csv 的中位数、平均值核对
    for (h, c, st, m, t), o in O.items():
        if h == 'LOMO' and (c, st, m, t) in S:
            assert abs(o['median'] - S[(c, st, m, t)]['median']) < 1e-6 and abs(o['mean'] - S[(c, st, m, t)]['mean']) < 1e-6
    P = {(p['holdout'], p['cohort'], p['setting'], p['target'], p['left'], p['right']): p for p in res['paired']}
    f2 = lambda v: f'{v:.2f}'
    L = ['# 表：整条产品线留出、整个品牌留出与 4 个保留型号', '',
         '型号误差 = 该型号各转速测点 |预测/实测 − 1| 的平均（%）。所有数字由本目录 run.py 运行得到。'
         '“同产品线新桨”一列由本目录复现，与 9-09 SUMMARY.csv 的中位数、平均值核对一致（差小于 1e-6）。', '']
    sz = res['unit_sizes']
    L += ['## 表 1　留出单位与型号数', '', '| 留出单位 | 37 型号队列中型号数 | 留出时训练型号数 | 31 照片型号中型号数 | 留出时训练型号数 |', '|---|---:|---:|---:|---:|']
    for k in sz['EXTENDED']['lines']:
        e = sz['EXTENDED']['lines'][k]; ph = sz['PHOTO']['lines'][k]
        L.append(f"| 线：{k} | {e['models']} | {e['train_models']} | {ph['models']} | {ph['train_models']} |")
    for k in sz['EXTENDED']['brands']:
        e = sz['EXTENDED']['brands'][k]; ph = sz['PHOTO']['brands'][k]
        L.append(f"| 品牌：{k} | {e['models']} | {e['train_models']} | {ph['models']} | {ph['train_models']} |")
    L.append('')
    n = 2
    for cohort, methods, label in [('EXTENDED', ['B0', 'B1', 'B2ALL'], '37 型号'), ('PHOTO', ['B0', 'B1', 'B2ALL', 'P', 'ALLP'], '31 照片型号')]:
        for setting, sl in [('fixed', 'λ 固定 0.0125'), ('nested', '训练内选 λ')]:
            for t, tl in [('CT', 'C_T'), ('CQ', 'C_Q')]:
                L += [f'## 表 {n}　{label}，{sl}，{tl} 型号误差（%）', '', '| 留出方式 | 输入 | 中位数 | 平均值 | 下四分位 | 上四分位 | 最差型号 | 最差误差 |', '|---|---|---:|---:|---:|---:|---|---:|']
                for h in ['LOMO', 'LINE', 'BRAND']:
                    for m in methods:
                        o = O[(h, cohort, setting, m, t)]
                        L.append(f"| {HN[h]} | {m} | {f2(o['median'])} | {f2(o['mean'])} | {f2(o['q1'])} | {f2(o['q3'])} | {o['worst_id']} | {f2(o['max'])} |")
                L.append(''); n += 1
    # 改进表
    L += [f'## 表 {n}　加分类、加品牌、加照片的改进（型号误差中位数变化，百分点；负数表示误差下降）', '',
          '“中位数之差”= 右侧方法中位数 − 左侧方法中位数；“逐型号差的中位数”= 同一型号右减左后取中位数；“改善/变差”为型号数。', '',
          '| 队列 | λ | 比较 | 目标 | 同产品线新桨 中位数之差 | 新产品线 中位数之差 | 新品牌 中位数之差 | 同产品线新桨 逐型号差中位数 | 新产品线 逐型号差中位数 | 新品牌 逐型号差中位数 | 改善/变差（三种依次） |',
          '|---|---|---|---|---:|---:|---:|---:|---:|---:|---|']
    for cohort, comps in [('EXTENDED', [('B0', 'B2ALL'), ('B0', 'B1'), ('B1', 'B2ALL')]), ('PHOTO', [('B0', 'B2ALL'), ('B1', 'P'), ('B1', 'ALLP'), ('B2ALL', 'ALLP'), ('P', 'ALLP')])]:
        for setting in ['fixed', 'nested']:
            for a, b in comps:
                for t in ['CT', 'CQ']:
                    ps = [P[(h, cohort, setting, t, a, b)] for h in ['LOMO', 'LINE', 'BRAND']]
                    L.append(f"| {cohort} | {'0.0125' if setting == 'fixed' else '训练内选'} | {a}→{b} | {t} | " + ' | '.join(f"{p['median_change_pp']:+.2f}" for p in ps) + ' | ' +
                             ' | '.join(f"{p['median_of_paired_diff_pp']:+.2f}" for p in ps) + ' | ' + '；'.join(f"{p['improved']}/{p['worse']}" for p in ps) + ' |')
    L.append(''); n += 1
    U = defaultdict(dict)
    for u in res['per_unit']: U[(u['holdout'], u['cohort'], u['setting'], u['unit'], u['target'])][u['method']] = u
    for h, cohort, methods in [('LINE', 'EXTENDED', ['B0', 'B1', 'B2ALL']), ('BRAND', 'EXTENDED', ['B0', 'B1', 'B2ALL']), ('LINE', 'PHOTO', ['B0', 'B2ALL', 'P', 'ALLP']), ('BRAND', 'PHOTO', ['B0', 'B2ALL', 'P', 'ALLP'])]:
        units = sorted({k[3] for k in U if k[0] == h and k[1] == cohort})
        L += [f"## 表 {n}　逐留出单位：{HN[h]}，{'37 型号' if cohort == 'EXTENDED' else '31 照片型号'}，λ 固定 0.0125", '',
              '每格为该单位内型号误差的中位数（%），括号内为该单位型号的平均偏差（预测/实测 − 1 的平均，%，正数表示预测偏高）。', '',
              '| 留出单位 | 型号数 | ' + ' | '.join(f'C_T {m}' for m in methods) + ' | ' + ' | '.join(f'C_Q {m}' for m in methods) + ' |',
              '|---|---:|' + '---:|' * (2 * len(methods))]
        for u in units:
            ct = U[(h, cohort, 'fixed', u, 'CT')]; cq = U[(h, cohort, 'fixed', u, 'CQ')]
            L.append(f"| {u} | {ct[methods[0]]['n_models']} | " + ' | '.join(f"{ct[m]['median']:.1f}（{ct[m]['mean_bias_pct']:+.1f}）" for m in methods) + ' | ' +
                     ' | '.join(f"{cq[m]['median']:.1f}（{cq[m]['mean_bias_pct']:+.1f}）" for m in methods) + ' |')
        L.append(''); n += 1
    # 保留型号
    with (HERE / 'reserved_models.csv').open() as f: R = list(csv.DictReader(f))
    sup = rr['support_in_37']
    L += [f'## 表 {n}　4 个保留型号逐型号误差（%），用全部 37 型号训练', '', '封存于 2026-10-25 由 Andy 批准解除，只评分一次。', '',
          '| 型号 | 品牌 / 产品线 | p/D | 在 37 型号 p/D 范围内 | λ | C_T B0 | C_T B1 | C_T B2ALL | C_Q B0 | C_Q B1 | C_Q B2ALL |', '|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|']
    for i in rr['identities']:
        for setting in ['fixed', 'nested']:
            v = {(r['method'], r['target']): float(r['MAPE']) for r in R if r['test_id'] == i['id'] and r['setting'] == setting}
            L.append(f"| {i['id']} | {i['brand']} / {i['manufacturer_line']} | {sup[i['id']]['PD']:.3f} | {'是' if sup[i['id']]['PD_inside'] else '否'} | {'0.0125' if setting == 'fixed' else '训练内选'} | " +
                     ' | '.join(f"{v[(m, t)]:.2f}" for t in ['CT', 'CQ'] for m in ['B0', 'B1', 'B2ALL']) + ' |')
    L.append(''); n += 1
    L += [f'## 表 {n}　4 个保留型号汇总（%）', '', '| λ | 输入 | C_T 中位数 | C_T 平均值 | C_T 最差（型号） | C_Q 中位数 | C_Q 平均值 | C_Q 最差（型号） |', '|---|---|---:|---:|---|---:|---:|---|']
    A = {(s['setting'], s['method'], s['target']): s for s in rr['summary']}
    for setting in ['fixed', 'nested']:
        for m in ['B0', 'B1', 'B2ALL']:
            ct = A[(setting, m, 'CT')]; cq = A[(setting, m, 'CQ')]
            L.append(f"| {'0.0125' if setting == 'fixed' else '训练内选'} | {m} | {f2(ct['median'])} | {f2(ct['mean'])} | {f2(ct['max'])}（{ct['worst_id']}） | {f2(cq['median'])} | {f2(cq['mean'])} | {f2(cq['max'])}（{cq['worst_id']}） |")
    L.append(''); n += 1
    L += [f'## 表 {n}　训练内 λ 选择的 λ（4 个保留型号，用全部 37 型号按逐型号留一选）', '', '| 目标 | B0 | B1 | B2ALL |', '|---|---:|---:|---:|']
    for t in ['CT', 'CQ']:
        L.append(f'| {t} | ' + ' | '.join(str(rr['alpha_plan'][f'{t}|{m}']['nested_alpha']) for m in ['B0', 'B1', 'B2ALL']) + ' |')
    L.append(''); n += 1
    SG = {(o['holdout'], o['cohort'], o['method'], o['target']): o for o in res['sensitivity_nested_group']}
    L += [f'## 表 {n}　敏感性：训练内按同一单位留出选 λ（中位数 %，与主选参方式对照）', '',
          '主选参方式沿用 9-09：训练内逐型号留一选 λ。这里改为训练内也整条线或整个品牌留出来选 λ。', '',
          '| 留出方式 | 队列 | 输入 | C_T 主方式 | C_T 同单位选 | C_Q 主方式 | C_Q 同单位选 |', '|---|---|---|---:|---:|---:|---:|']
    for h in ['LINE', 'BRAND']:
        for cohort, methods in [('EXTENDED', ['B0', 'B1', 'B2ALL']), ('PHOTO', ['B0', 'B1', 'B2ALL', 'P', 'ALLP'])]:
            for m in methods:
                L.append(f"| {HN[h]} | {cohort} | {m} | {f2(O[(h, cohort, 'nested', m, 'CT')]['median'])} | {f2(SG[(h, cohort, m, 'CT')]['median'])} | {f2(O[(h, cohort, 'nested', m, 'CQ')]['median'])} | {f2(SG[(h, cohort, m, 'CQ')]['median'])} |")
    L.append(''); n += 1
    rc = res['reproduction_check']
    L += [f'## 表 {n}　逐型号留一复现核对（与 9-09 MODEL_METRICS.csv、PREDICTIONS.csv 比较）', '',
          '| 队列 / 输入 / λ | 比较型号次数 | 型号误差最大绝对差（百分点） | 逐点预测最大相对差 | λ 不一致的测点数 |', '|---|---:|---:|---:|---:|']
    for k, v in rc.items():
        if isinstance(v, dict) and 'models_compared' in v:
            L.append(f"| {k.replace(chr(124), ' / ')} | {v['models_compared']} | {v['max_abs_diff_MAPE_pp']:.1e} | {v['max_rel_diff_prediction']:.1e} | {v['alpha_mismatch_rows']} |")
    L.append('')
    L.append('PHOTO 队列的 B0 在 9-09 没有做，本表无对照；它是本次新增。')
    (HERE / 'tables.md').write_text('\n'.join(L) + '\n'); print('tables.md written')


if __name__ == '__main__':
    {'holdout': holdout, 'reserved': reserved, 'figure': figure, 'tables': tables}[sys.argv[1]]()
