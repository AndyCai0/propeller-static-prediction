from pathlib import Path
import csv,json,hashlib,time
from collections import defaultdict
import numpy as np
from independent_math import design,solve,legacy_matrices
HERE=Path(__file__).resolve().parent;E=HERE.parent/'experiment';ROOT=HERE.parents[3]
roles=['manufacturer_line','dealer_line','manufacturer_application']
rolemap={'B2M':roles[:1],'B2D':roles[1:2],'B2A':roles[2:],'B2ALL':roles,'INT':roles,'ALLP':roles}
def read(name):return list(csv.DictReader((E/name).open()))
def key(r):return tuple(r[k] for k in ['cohort','setting','method','target','test_id'])
def dump(name,x): (HERE/name).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
start=time.monotonic();meta=json.loads((E/'COHORT.json').read_text());freeze=json.loads((E/'FREEZE.json').read_text());reserved=set(freeze['reserved']);assert not reserved&{r['id'] for r in meta}
for r in meta:
    if r['manufacturer_line']:assert r['brand'] in ['APC','Master Airscrew'] and not r['dealer_line'] and not r['manufacturer_application']
    if r['dealer_line']:assert r['brand']=='Graupner' and not r['manufacturer_line'] and not r['manufacturer_application']
    if r['manufacturer_application']:assert r['brand']=='GWS' and not r['manufacturer_line'] and not r['dealer_line']
for path,digest in freeze['hashes'].items():
    assert not any(path==q for q in freeze['reserved_paths'])
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
rows=read('DATA.csv');byid=defaultdict(list)
for r in rows:
    assert r['id'] not in reserved and r['source_file'] not in freeze['reserved_paths']
    for k in ['D','p','blades','rpm','CT','CQ','CP']:r[k]=float(r[k])
    r['photo']=float(r['photo']) if r['photo'] else None
    assert abs(r['CQ']*2*np.pi-r['CP'])<1e-14
    byid[r['id']].append(r)
assert len({r['row_id'] for r in rows})==len(rows)
folds=json.loads((E/'FOLDS.json').read_text());sets={'EXTENDED':{r['id'] for r in meta},'PHOTO':{r['id'] for r in meta if r['photo'] is not None}}
for c,fs in folds.items():
    assert {f['test_id'] for f in fs}==sets[c]
    for f in fs:assert set(f['train_ids'])==sets[c]-{f['test_id']} and len(f['train_ids'])==len(sets[c])-1
# Producer artifacts only; no producer code or raw performance files are opened.
pred=read('PREDICTIONS.csv');fit=read('FIT_LOG.csv');metric={key(r):r for r in read('MODEL_METRICS.csv')};groups=defaultdict(list)
for r in pred:groups[key(r)].append(r)
maxrel=0.;maxmetric=0.;checks=[]
for f in fit:
    k=key(f);c,setting,method,target,pid=k;ids=f['train_ids'].split('|');assert set(ids)==sets[c]-{pid}
    tr=[r for i in ids for r in byid[i]];te=byid[pid];got={r['row_id']:r for r in groups[k]};assert set(got)=={r['row_id'] for r in te}
    p=solve(tr,te,target,float(f['alpha']),design(tr,te,method,rolemap.get(method,[])))
    q=np.array([float(got[r['row_id']]['predicted']) for r in te]);y=np.array([r[target] for r in te]);err=float(np.max(abs(p/q-1)));maxrel=max(maxrel,err);assert err<1e-7,(k,err)
    assert all(float(got[r['row_id']]['actual'])==r[target] for r in te)
    calc={'MAPE':np.mean(abs(q-y)/y)*100,'MAE':np.mean(abs(q-y)),'sMAPE':np.mean(2*abs(q-y)/(q+y))*100,'bias_pct':np.mean((q-y)/y)*100}
    for name,v in calc.items():
        diff=abs(v-float(metric[k][name]));maxmetric=max(maxmetric,diff);assert diff<1e-9,(k,name,diff)
print('all outer predictions verified',len(fit),maxrel,flush=True)
# Deterministic spread: two outer folds for every scope/method/target, all alpha and all inner folds.
nested=defaultdict(list)
for f in fit:
    if f['setting']=='nested':nested[(f['cohort'],f['method'],f['target'])].append(f)
for group,fs in nested.items():
    fs=sorted(fs,key=lambda f:f['test_id']);selected=[fs[0],fs[len(fs)//2]]
    for f in selected:
        ids=f['train_ids'].split('|');target=f['target'];method=f['method'];loss=[]
        for alpha in [.001,.0125,.1,1.]:
            vals=[]
            for held in ids:
                tr=[r for i in ids if i!=held for r in byid[i]];te=byid[held]
                p=solve(tr,te,target,alpha,design(tr,te,method,rolemap.get(method,[])));y=np.array([r[target] for r in te]);vals.append(np.mean(abs(p/y-1)))
            loss.append(float(np.mean(vals)))
        expected=json.loads(f['inner_losses']);diff=float(max(abs(np.array(loss)-expected)));assert diff<1e-8,(group,diff)
        chosen=[.001,.0125,.1,1.][int(np.argmin(loss))];assert chosen==float(f['alpha'])
        checks.append(dict(cohort=f['cohort'],method=method,target=target,test_id=f['test_id'],alpha=chosen,max_loss_difference=diff));print('nested',group,f['test_id'],'passed',flush=True)
# Independent old20 using original metadata; current DATA provides identical row values.
oldmeta=json.loads((ROOT/'notes/workflow_lab/2026-09-09_focused24_analysis/COHORT.json').read_text());oldmeta={r['id']:r for r in oldmeta if r['development']};oldrows=[]
for i,m in oldmeta.items():
    for r in byid[i]:oldrows.append(r|{k:m[k] for k in ['brand','line','D','p','blades','photo']})
oldgroups=defaultdict(list)
for r in read('OLD20_REPRODUCTION.csv'):oldgroups[(r['test_id'],r['target'],r['method'])].append(r)
oldmax=0
for (pid,target,method),rs in oldgroups.items():
    tr=[r for r in oldrows if r['id']!=pid];te=[r for r in oldrows if r['id']==pid];p=solve(tr,te,target,.0125,legacy_matrices(tr,te,method));prior={r['row_id']:float(r['old_prediction']) for r in rs};q=np.array([prior[r['row_id']] for r in te]);oldmax=max(oldmax,float(max(abs(p/q-1))))
assert oldmax<1e-7
# Summary means must average model metrics, not individual RPM rows.
for s in read('SUMMARY.csv'):
    rs=[r for r in metric.values() if all(r[k]==s[k] for k in ['cohort','setting','method','target'])]
    scope=s['scope']
    if scope!='all':field,val=scope.split(':',1);rs=[r for r in rs if r[field]==val]
    assert len(rs)==int(s['n_models'])
    for name in ['MAPE','MAE','sMAPE']:assert abs(np.mean([float(r[name]) for r in rs])-float(s[name]))<1e-9
    vals=[float(r['MAPE']) for r in rs]
    for name,v in [('median_MAPE',np.median(vals)),('p90_MAPE',np.quantile(vals,.9)),('max_MAPE',max(vals))]:assert abs(v-float(s[name]))<1e-9
# Recompute paired point estimates and score deletion separately from actual refits.
rng=np.random.default_rng(20260909)
for pair in read('PAIRED.csv'):
    subset=[r for r in metric.values() if all(r[k]==pair[k] for k in ['cohort','setting','target'])]
    if pair['scope']!='all':
        field,val=pair['scope'].split(':',1);subset=[r for r in subset if r[field]==val]
    a={r['test_id']:float(r['MAPE']) for r in subset if r['method']==pair['left']};b={r['test_id']:float(r['MAPE']) for r in subset if r['method']==pair['right']}
    assert a.keys()==b.keys() and len(a)==int(pair['n_models'])
    av=np.array([a[i] for i in sorted(a)]);bv=np.array([b[i] for i in sorted(a)]);d=bv-av
    assert abs(np.mean(d)-float(pair['change_pp']))<1e-9
    draws=rng.integers(0,len(d),(10000,len(d)));means=d[draws].mean(axis=1)
    assert abs(np.quantile(means,.025)-float(pair['ci_low']))<1e-9
    assert abs(np.quantile(means,.975)-float(pair['ci_high']))<1e-9
    assert abs((1-np.mean(bv)/np.mean(av))*100-float(pair['relative_improvement_pct']))<1e-9
    for field,value in [('improved',sum(d < -1e-10)),('worse',sum(d > 1e-10)),('ties',sum(abs(d)<=1e-10))]:assert value==int(pair[field])
for row in read('DELETE_SCORE_SENSITIVITY.csv'):
    assert row['type']=='score_composition_only_no_refit'
    subset=[r for r in metric.values() if all(r[k]==row[k] for k in ['cohort','setting','target']) and r['test_id']!=row['deleted_test_id']]
    a={r['test_id']:float(r['MAPE']) for r in subset if r['method']==row['left']};b={r['test_id']:float(r['MAPE']) for r in subset if r['method']==row['right']}
    assert a.keys()==b.keys();assert abs(np.mean([b[i]-a[i] for i in a])-float(row['change_pp']))<1e-9
out=dict(status='PASS',seconds=time.monotonic()-start,outer_fits=len(fit),prediction_rows=len(pred),max_relative_prediction_difference=maxrel,max_metric_difference=maxmetric,nested_folds_checked=len(checks),nested_scope='Two deterministic outer folds per scope/method/target; every inner fold and four candidate alpha values independently solved.',nested_checks=checks,old20_relative_difference=oldmax,reserved_target_files_read=0,source='Independent reconstructed features and numpy.linalg.lstsq on weighted augmented system; producer functions never imported.',artifact_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in E.iterdir() if p.name in ['COHORT.json','FREEZE.json','DATA.csv','FIT_LOG.csv','PREDICTIONS.csv','MODEL_METRICS.csv','SUMMARY.csv','OLD20_REPRODUCTION.csv']})
dump('REVIEW.json',out);print(json.dumps({k:v for k,v in out.items() if k not in ['nested_checks','artifact_sha256']},indent=2))
