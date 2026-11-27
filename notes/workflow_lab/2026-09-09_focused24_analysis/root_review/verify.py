"""Independent frozen-result verification. Reads only result targets; no source datasets."""
from pathlib import Path
import csv,json,math,itertools,hashlib
from collections import Counter,defaultdict
import numpy as np
from independent_formulas import p181,l225_model_b,NOMINAL
HERE=Path(__file__).resolve().parent
SRC=HERE.parent
A=[.001,.0125,.1,1.]

def read(name):
    with (SRC/'results'/name).open() as f:return list(csv.DictReader(f))

def features(r,arm):
    d=math.log(r['D']);p=r['p']/r['D'];n=math.log(r['rpm'])
    v=[d,p,r['blades'],n,d*d,p*p,n*n,d*p,p*n]
    if arm!='B0':v += [1 if r['brand']=='APC' else -1]
    if arm in ('B2','B3'):
        v += [{'Thin Electric':1,'Sport':-1}.get(r['line'],0),{'GF Series':1,'Scimitar Series':-1}.get(r['line'],0)]
    if arm=='B3':v += [r['photo']]
    return v

def fit(train,test,t,arm,alpha):
    counts=Counter(r['id'] for r in train)
    weights=np.array([1/len(counts)/counts[r['id']] for r in train])
    assert abs(weights.sum()-1)<1e-12
    for pid in counts:assert abs(sum(w for r,w in zip(train,weights) if r['id']==pid)-1/len(counts))<1e-12
    raw=np.array([features(r,arm) for r in train]);new=np.array([features(r,arm) for r in test])
    # Column-wise independently calculated weighted centering/scaling.
    for j in range(raw.shape[1]):
        col=raw[:,j].copy()
        if max(col)-min(col)<1e-12:raw[:,j]=0;new[:,j]=0;continue
        mu=sum(weights*col);sd=math.sqrt(sum(weights*(col-mu)**2))
        raw[:,j]=(col-mu)/sd;new[:,j]=(new[:,j]-mu)/sd
    x=np.column_stack((np.ones(len(train)),raw));z=np.column_stack((np.ones(len(test)),new))
    ridge=np.eye(x.shape[1])*math.sqrt(alpha);ridge[0,0]=0
    augmented=np.concatenate((x*np.sqrt(weights)[:,None],ridge))
    y=np.concatenate((np.log([r[t] for r in train])*np.sqrt(weights),np.zeros(x.shape[1])))
    beta=np.linalg.lstsq(augmented,y,rcond=None)[0]
    return np.exp(z@beta)

def alpha_select(train,t):
    ids=sorted({r['id'] for r in train});scores=[]
    for alpha in A:
        loss=[]
        for pid in ids:
            tr=[r for r in train if r['id']!=pid];te=[r for r in train if r['id']==pid]
            pred=fit(tr,te,t,'B1',alpha)
            loss.append(sum(abs(p/r[t]-1) for r,p in zip(te,pred))/len(te))
        scores.append(sum(loss)/len(ids))
    return A[min(range(len(A)),key=lambda i:scores[i])],scores

def grid():
    ans=[NOMINAL.copy()]
    for values in itertools.product((5.,6.,7.,8.),(.85,.9,.95),(.7,.8,.9),(.4,.5,.6,.7),(.7,.8,.9),(-math.pi/36,-math.pi/72,0.)):
        ans.append(dict(zip(('A','eps','lam','zeta','e','alpha0'),values),cfd=.015,K0=6.11))
    return ans

def select_p181(train):
    by=defaultdict(list)
    for r in train:by[r['id']].append(r)
    candidates=grid();loss=[]
    for c in candidates:
        per=[]
        for pid in sorted(by):
            rs=by[pid];r=rs[0];val=p181(r['D'],r['p'],r['blades'],**c)
            per.append(sum(abs(val[t.lower()]/r[t]-1) for r in rs for t in ('CT','CQ'))/(2*len(rs)))
        loss.append(sum(per)/len(per))
    j=min(range(len(loss)),key=lambda i:loss[i])
    return candidates[j],j,loss[j]

def run():
    cohort=json.loads((SRC/'COHORT.json').read_text());allowed={r['id'] for r in cohort if r['development']};reserved={r['id'] for r in cohort if not r['development']}
    raw=read('DATA.csv');data=[]
    for r in raw:
        assert r['id'] in allowed and r['id'] not in reserved
        for k in ('D','p','blades','rpm','CT','CQ','CP'):r[k]=float(r[k])
        r['photo']=float(r['photo']) if r['photo'] else None
        assert math.isclose(r['CQ'],r['CP']/math.tau,rel_tol=1e-14)
        data.append(r)
    byrow={r['row_id']:r for r in data};assert len(byrow)==len(data)
    supplement='Master-Airscrew_scimitar_9x5'
    sets={'ALL20':data,'APC10':[r for r in data if r['brand']=='APC'],'MA10':[r for r in data if r['brand']!='APC'],'PHOTO14':[r for r in data if r['photo'] is not None],'STRICT19':[r for r in data if r['id']!=supplement],'PHOTO_STRICT13':[r for r in data if r['photo'] is not None and r['id']!=supplement]}
    folds=read('FOLDS.csv');predictions=read('PREDICTIONS.csv');index={}
    for r in predictions:
        assert r['test_id'] not in reserved
        k=tuple(r[n] for n in ('cohort','setting','method','target','row_id'))
        assert k not in index;index[k]=r
    seen=set();maxdiff=0.;relmax=0.;foldcount=0;calchecks=0;innerchecks=0
    calibration={};indep_preds=[]
    def check_record(r,p):
        nonlocal maxdiff,relmax
        a=float(r['predicted']);diff=abs(a-p);maxdiff=max(maxdiff,diff);relmax=max(relmax,diff/max(abs(p),1e-300))
        assert math.isclose(a,p,rel_tol=1e-9,abs_tol=1e-12),(r,a,p)
        key=tuple(r[n] for n in ('cohort','setting','method','target','row_id'));seen.add(key)
        assert float(r['actual'])==byrow[r['row_id']][r['target']]
        indep_preds.append(r|{'predicted':p,'actual':float(r['actual'])})
    for f in folds:
        group=sets[f['cohort']];tr=[r for r in group if r['id']!=f['test_id']];te=[r for r in group if r['id']==f['test_id']]
        assert sorted({r['id'] for r in tr})==f['train_ids'].split('|')
        assert f['test_id'] not in {r['id'] for r in tr}
        t=f['target'];setting=f['setting'];alpha=.0125 if setting=='main' else None
        if setting.startswith('alpha_'):alpha=float(setting.split('_')[1])
        if setting=='nested_B1':
            alpha,scores=alpha_select(tr,t);innerchecks+=1
            assert np.allclose(scores,json.loads(f['inner_B1_losses']),rtol=1e-9,atol=1e-12)
        assert alpha==float(f['alpha'])
        inside=(min(r['D'] for r in tr)<=te[0]['D']<=max(r['D'] for r in tr) and min(r['p']/r['D'] for r in tr)<=te[0]['p']/te[0]['D']<=max(r['p']/r['D'] for r in tr))
        assert str(inside)==f['inside_D_PD']
        arms=['B1','B2','B3'] if f['cohort'].startswith('PHOTO') else ['B0','B1','B2']
        for arm in arms:
            p=fit(tr,te,t,arm,alpha)
            for r,v in zip(te,p):check_record(index[(f['cohort'],setting,arm,t,r['row_id'])],float(v))
        ck=(f['cohort'],f['test_id'])
        if f['P181_grid_index']:
            if ck not in calibration:calibration[ck]=select_p181(tr);calchecks+=1
            c,j,loss=calibration[ck]
            assert j==int(f['P181_grid_index']) and c==json.loads(f['P181_constants'])
            assert math.isclose(loss,float(f['P181_train_objective']),rel_tol=1e-12,abs_tol=1e-14)
            if setting=='main':
                for r in te:
                    for arm in ('L225','P181_nominal','P181_train_calibrated'):
                        val=l225_model_b(r['D'],r['p']) if arm=='L225' else p181(r['D'],r['p'],r['blades'],**(c if arm=='P181_train_calibrated' else NOMINAL))
                        check_record(index[(f['cohort'],setting,arm,t,r['row_id'])],val[t.lower()])
        foldcount+=1
        if foldcount%50==0:print('Verified folds',foldcount,flush=True)
    assert seen==set(index),(len(seen),len(index))
    metrics=defaultdict(list)
    for r in indep_preds:metrics[tuple(r[k] for k in ('cohort','setting','method','target','test_id'))].append(r)
    computed={}
    for k,rs in metrics.items():
        n=len(rs);errors=[abs(r['actual']-r['predicted']) for r in rs]
        computed[k]=dict(MAPE=sum(e/abs(r['actual']) for e,r in zip(errors,rs))/n*100,MAE=sum(errors)/n,sMAPE=sum(2*e/(abs(r['actual'])+abs(r['predicted'])) for e,r in zip(errors,rs))/n*100,bias_pct=sum((r['predicted']-r['actual'])/r['actual'] for r in rs)/n*100)
    published=read('MODEL_METRICS.csv')
    assert len(published)==len(computed)
    for r in published:
        k=tuple(r[n] for n in ('cohort','setting','method','target','test_id'))
        for m,v in computed[k].items():assert math.isclose(v,float(r[m]),rel_tol=1e-8,abs_tol=1e-9),(k,m,v,r[m])
    # Match all declared aggregate scopes, equally weighted across models.
    for r in read('SUMMARY.csv'):
        matches=[q for q in published if all(q[k]==r[k] for k in ('cohort','setting','method','target'))]
        scope=r['scope']
        if scope!='all':
            label,value=scope.split(':',1);field={'brand':'brand','line':'product_line','range':'inside_D_PD'}[label]
            matches=[q for q in matches if q[field]==value]
        vals=[computed[tuple(q[k] for k in ('cohort','setting','method','target','test_id'))] for q in matches]
        assert len(vals)==int(r['n_models'])
        x=[v['MAPE'] for v in vals]
        sums={m:sum(v[m] for v in vals)/len(vals) for m in ('MAPE','MAE','sMAPE')}
        sums |= dict(median_MAPE=float(np.median(x)),p90_MAPE=float(np.quantile(x,.9)),max_MAPE=max(x))
        for k,v in sums.items():assert math.isclose(v,float(r[k]),rel_tol=1e-8,abs_tol=1e-9)
        assert matches[int(np.argmax(x))]['test_id']==r['worst_id']
    # Paired quantities and exact RNG stream in published ordering.
    rng=np.random.default_rng(20260909);pairchecks=0
    for r in read('PAIRED.csv'):
        vals={}
        for arm in (r['left'],r['right']):
            selected=[q for q in published if all(q[k]==r[k] for k in ('cohort','setting','target')) and q['method']==arm]
            if r['scope']!='all':
                label,value=r['scope'].split(':',1);field={'brand':'brand','line':'product_line','range':'inside_D_PD'}[label];selected=[q for q in selected if q[field]==value]
            vals[arm]={q['test_id']:computed[tuple(q[k] for k in ('cohort','setting','method','target','test_id'))]['MAPE'] for q in selected}
        left,right=vals[r['left']],vals[r['right']];assert left.keys()==right.keys()
        changes=np.array([right[k]-left[k] for k in sorted(left)])
        assert len(changes)==int(r['n'])
        assert math.isclose(float(np.mean(changes)),float(r['change_pp']),rel_tol=1e-8,abs_tol=1e-9)
        for label,v in [('improved',sum(changes< -1e-10)),('worse',sum(changes>1e-10)),('ties',sum(abs(changes)<=1e-10))]:assert int(r[label])==v
        boot=changes[rng.integers(len(changes),size=(10000,len(changes)))].mean(axis=1)
        for label,q in [('descriptive_ci_low',.025),('descriptive_ci_high',.975)]:assert math.isclose(float(np.quantile(boot,q)),float(r[label]),rel_tol=1e-8,abs_tol=1e-9)
        pairchecks+=1
    report=dict(status='PASS',implementation='weighted augmented least squares, no root matrix/predict imports',data_rows=len(data),development_ids=len(allowed),reserved_ids=len(reserved),folds=foldcount,predictions=len(seen),nested_alpha_checks=innerchecks,independent_grid_selections=calchecks,model_metrics=len(computed),paired_checks=pairchecks,max_absolute_prediction_difference=maxdiff,max_relative_prediction_difference=relmax,read_policy='Only COHORT.json and result CSVs; no reserved target files or dataset source files opened',hashes={str(p.relative_to(SRC)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [SRC/'COHORT.json',SRC/'PROTOCOL.md',SRC/'run_analysis.py',HERE/'verify.py',*sorted((SRC/'results').glob('*.csv'))]})
    (HERE/'VERIFICATION.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':run()
