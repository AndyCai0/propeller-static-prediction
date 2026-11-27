from pathlib import Path
import ast,csv,json,hashlib,datetime,sys,platform,time
from collections import Counter,defaultdict
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
OLD=ROOT/'notes/workflow_lab/2026-09-09_focused24_analysis'
ROLES=['manufacturer_line','dealer_line','manufacturer_application']
ALPHAS=[.001,.0125,.1,1.]
METHODS=['B0','B1','B2M','B2D','B2A','B2ALL','INT']
ROLEMAP={'B2M':ROLES[:1],'B2D':ROLES[1:2],'B2A':ROLES[2:],'B2ALL':ROLES,'ALLP':ROLES,'INT':ROLES}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(n,v): (HERE/n).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def csvout(n,rs):
    with (HERE/n).open('w',newline='') as f:
        if rs:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rs for k in r)));w.writeheader();w.writerows(rs)
def pure(names):
    tree=ast.parse((OLD/'run_analysis.py').read_text());ns={'np':np,'math':__import__('math'),'ROOT':ROOT,'Path':Path,'digest':sha}
    exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),'old_pure','exec'),ns);return ns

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

def prepare(path):
    assert not (HERE/'FREEZE.json').exists()
    source=Path(path).resolve();cohort=json.loads(source.read_text());cohort=cohort.get('cohort',cohort) if isinstance(cohort,dict) else cohort
    old=json.loads((OLD/'COHORT.json').read_text());reserved=[r['id'] for r in old if not r['development']];reserved_paths={p for r in old if not r['development'] for p in r['static_files']}
    assert not set(reserved)&{r['id'] for r in cohort}
    paths=[]
    for r in cohort:
        assert r['development'] and r['D']>0 and r['p']>0 and r['blades']>0 and r['static_files'];assert all(k in r for k in ROLES+['photo'])
        r.setdefault('line','');paths+=r['static_files']
    assert len(paths)==len(set(paths)) and not set(paths)&reserved_paths
    dump('COHORT.json',cohort);sets={'EXTENDED':sorted(r['id'] for r in cohort),'PHOTO':sorted(r['id'] for r in cohort if r['photo'] is not None)}
    dump('FOLDS.json',{k:[dict(test_id=i,train_ids=[j for j in ids if j!=i]) for i in ids] for k,ids in sets.items()})
    dump('FREEZE.json',dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),reserved=reserved,reserved_paths=sorted(reserved_paths),hashes={str(p):sha(p) for p in [source,HERE/'PROTOCOL.md',HERE/'run.py',HERE/'COHORT.json',HERE/'FOLDS.json',OLD/'run_analysis.py',OLD/'COHORT.json']},target_read_before_freeze=(HERE/'PAUSE_DISCLOSURE.json').exists()))
    dump('ENVIRONMENT.json',dict(python=sys.version,numpy=np.__version__,platform=platform.platform()));print('FROZEN', {k:len(v) for k,v in sets.items()},flush=True)

def stats(actual,p):
    e=abs(p-actual);return dict(MAPE=float(np.mean(e/actual)*100),MAE=float(np.mean(e)),sMAPE=float(np.mean(2*e/(p+actual))*100),bias_pct=float(np.mean((p-actual)/actual)*100))

def run():
    start=time.monotonic();freeze=json.loads((HERE/'FREEZE.json').read_text())
    for p,h in freeze['hashes'].items():assert sha(p)==h,p
    cohort=json.loads((HERE/'COHORT.json').read_text());meta={r['id']:r for r in cohort};old=pure(['read_targets','matrix','predict']);rows,rejected,hashes=old['read_targets'](cohort)
    for r in rows:r.update({k:meta[r['id']].get(k) for k in ROLES})
    csvout('DATA.csv',rows);csvout('REJECTED_ROWS.csv',rejected);dump('TARGET_SHA256.json',hashes)
    byid={i:[r for r in rows if r['id']==i] for i in meta};folds=json.loads((HERE/'FOLDS.json').read_text());predictions=[];metrics=[];fitlog=[];fits=0
    for scope,fs in folds.items():
        methods=METHODS if scope=='EXTENDED' else ['B1','P','B2ALL','ALLP']
        for f in fs:
            tr=[r for i in f['train_ids'] for r in byid[i]];te=byid[f['test_id']];identity=meta[f['test_id']]
            for target in ['CT','CQ']:
                for method in methods:
                    alpha,losses=choose(tr,target,method);fits+=len(ALPHAS)*len(f['train_ids'])
                    for setting,a in [('fixed',.0125),('nested',alpha)]:
                        p,diag=predict(tr,te,target,method,a,True);fits+=1;actual=np.array([r[target] for r in te]);key=dict(cohort=scope,setting=setting,method=method,target=target,test_id=f['test_id'])
                        metrics.append(key|dict(brand=identity['brand'],**{k:identity.get(k) for k in ROLES},n_rows=len(te))|stats(actual,p))
                        fitlog.append(key|dict(alpha=a,train_ids='|'.join(f['train_ids']),inner_losses=json.dumps(losses) if setting=='nested' else '',same_brand_support=sum(meta[i]['brand']==identity['brand'] for i in f['train_ids']),role_support=json.dumps({k:sum(meta[i]['brand']==identity['brand'] and meta[i].get(k)==identity.get(k) for i in f['train_ids']) if identity.get(k) else 0 for k in ROLES}),inside_D_PD=min(r['D'] for r in tr)<=identity['D']<=max(r['D'] for r in tr) and min(r['p']/r['D'] for r in tr)<=identity['p']/identity['D']<=max(r['p']/r['D'] for r in tr),**diag))
                        for r,pp in zip(te,p):predictions.append(key|dict(row_id=r['row_id'],actual=r[target],predicted=float(pp),alpha=a))
            print(scope,f['test_id'],'complete',flush=True)
    csvout('PREDICTIONS.csv',predictions);csvout('MODEL_METRICS.csv',metrics);csvout('FIT_LOG.csv',fitlog);aggregate(metrics)
    # Old20 exact-code check on the same original metadata; reserved targets omitted by reader.
    original=json.loads((OLD/'COHORT.json').read_text());orows,_,_=old['read_targets']([r for r in original if r['development']]);checkrows=[]
    with (OLD/'results/PREDICTIONS.csv').open() as f: prior={(r['method'],r['target'],r['row_id']):float(r['predicted']) for r in csv.DictReader(f) if r['cohort']=='ALL20' and r['setting']=='main' and r['method'] in ['B0','B1','B2']}
    for pid in sorted({r['id'] for r in orows}):
        tr=[r for r in orows if r['id']!=pid];te=[r for r in orows if r['id']==pid]
        for target in ['CT','CQ']:
            for method in ['B0','B1','B2']:
                p=old['predict'](tr,te,target,method,.0125)
                for r,pp in zip(te,p):checkrows.append(dict(test_id=pid,target=target,method=method,row_id=r['row_id'],old_prediction=prior[(method,target,r['row_id'])],reproduced=float(pp),absolute_difference=abs(float(pp)-prior[(method,target,r['row_id'])])))
    csvout('OLD20_REPRODUCTION.csv',checkrows);assert max(r['absolute_difference'] for r in checkrows)<1e-10
    dump('RUN.json',dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),seconds=time.monotonic()-start,fits=fits,n_models=len(meta),n_rows=len(rows),predictions=len(predictions),max_svd_relative=max(r['svd_relative'] for r in fitlog),old20_max_absolute=max(r['absolute_difference'] for r in checkrows),reserved_unread=freeze['reserved']))

def aggregate(metrics):
    groups=defaultdict(list)
    for r in metrics:
        scopes=['all','brand:'+r['brand']]+[k+':'+str(r[k]) for k in ROLES if r.get(k)]
        for scope in scopes:groups[(r['cohort'],r['setting'],r['method'],r['target'],scope)].append(r)
    summary=[]
    for (c,s,m,t,scope),rs in groups.items():
        vals=np.array([r['MAPE'] for r in rs]);summary.append(dict(cohort=c,setting=s,method=m,target=t,scope=scope,n_models=len(rs),**{k:float(np.mean([r[k] for r in rs])) for k in ['MAPE','MAE','sMAPE']},median_MAPE=float(np.median(vals)),p90_MAPE=float(np.quantile(vals,.9)),max_MAPE=float(max(vals)),worst_id=rs[int(np.argmax(vals))]['test_id']))
    csvout('SUMMARY.csv',summary);pairs=[];deleted=[];rng=np.random.default_rng(20260909)
    comparisons={'EXTENDED':[('B0','B1'),('B1','B2M'),('B1','B2D'),('B1','B2A'),('B1','B2ALL'),('B2M','B2ALL'),('B2ALL','INT')],'PHOTO':[('B1','P'),('B1','B2ALL'),('B2ALL','ALLP'),('P','ALLP')]}
    for c,s,_,t,scope in list(groups):
        for a,b in comparisons[c]:
            key=(c,s,t,scope,a,b)
            if any(tuple(r[k] for k in ['cohort','setting','target','scope','left','right'])==key for r in pairs):continue
            aa={r['test_id']:r['MAPE'] for r in groups.get((c,s,a,t,scope),[])};bb={r['test_id']:r['MAPE'] for r in groups.get((c,s,b,t,scope),[])}
            if not aa or aa.keys()!=bb.keys():continue
            ids=sorted(aa);av=np.array([aa[i] for i in ids]);bv=np.array([bb[i] for i in ids]);d=bv-av;sample=rng.integers(0,len(ids),(10000,len(ids)));boot=np.mean(d[sample],axis=1);base=dict(cohort=c,setting=s,target=t,scope=scope,left=a,right=b)
            pairs.append(base|dict(n_models=len(ids),change_pp=float(np.mean(d)),relative_improvement_pct=float((1-np.mean(bv)/np.mean(av))*100),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)),improved=int(sum(d< -1e-10)),worse=int(sum(d>1e-10)),ties=int(sum(abs(d)<=1e-10))))
            if scope=='all':
                for j,i in enumerate(ids):deleted.append(base|dict(deleted_test_id=i,remaining_models=len(ids)-1,change_pp=float(np.mean(np.delete(d,j))),type='score_composition_only_no_refit'))
    csvout('PAIRED.csv',pairs);csvout('DELETE_SCORE_SENSITIVITY.csv',deleted)

def delete_refit():
    freeze=json.loads((HERE/'FREEZE.json').read_text())
    for p,h in freeze['hashes'].items():assert sha(p)==h,p
    with (HERE/'DATA.csv').open() as f:rows=list(csv.DictReader(f))
    for r in rows:
        for k in ['D','p','blades','rpm','CT','CQ']:r[k]=float(r[k])
        r['photo']=float(r['photo']) if r['photo'] else None
    fs=json.loads((HERE/'FOLDS.json').read_text());metrics=[]
    for scope,folds in fs.items():
        ids=[r['test_id'] for r in folds];methods=['B0','B1','B2M','B2D','B2A','B2ALL'] if scope=='EXTENDED' else ['B1','P','B2ALL','ALLP']
        for removed in ids:
            for test in ids:
                if test==removed:continue
                tr=[r for r in rows if r['id'] in ids and r['id'] not in [removed,test]];te=[r for r in rows if r['id']==test]
                for t in ['CT','CQ']:
                    actual=np.array([r[t] for r in te])
                    for m in methods:
                        p,_=predict(tr,te,t,m,.0125);metrics.append(dict(cohort=scope,deleted_id=removed,test_id=test,target=t,method=m,**stats(actual,p)))
            print('REFIT',scope,removed,flush=True)
    csvout('DELETE_REFIT_METRICS.csv',metrics)
    groups=defaultdict(dict)
    for r in metrics:groups[(r['cohort'],r['deleted_id'],r['target'])].setdefault(r['method'],[]).append(r['MAPE'])
    out=[]
    for (c,d,t),methods in groups.items():
        for a,b in ([('B0','B1'),('B1','B2M'),('B1','B2D'),('B1','B2A'),('B1','B2ALL'),('B2M','B2ALL')] if c=='EXTENDED' else [('B1','P'),('B1','B2ALL'),('B2ALL','ALLP'),('P','ALLP')]):
            out.append(dict(cohort=c,deleted_id=d,target=t,left=a,right=b,n_models=len(methods[a]),left_MAPE=float(np.mean(methods[a])),right_MAPE=float(np.mean(methods[b])),change_pp=float(np.mean(methods[b])-np.mean(methods[a])),type='actual_removed_identity_refit_fixed_alpha'))
    csvout('DELETE_REFIT_SUMMARY.csv',out)

if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare(sys.argv[2])
    elif sys.argv[1]=='run':run()
    elif sys.argv[1]=='delete_refit':delete_refit()
