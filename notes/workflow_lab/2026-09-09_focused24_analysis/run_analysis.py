"""Frozen focused cohort analysis. prepare reads metadata only; run reads development targets."""
from pathlib import Path
import argparse, ast, csv, hashlib, itertools, json, math, datetime, shutil
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
BATCH=ROOT/'notes/workflow_lab/2026-09-08_focused_line_batch'
ALPHAS=[.001,.0125,.1,1.]
PRIMARY=.0125
NOMINAL=dict(A=5.,eps=.85,lam=.75,zeta=.5,e=.83,cfd=.015,alpha0=0.,K0=6.11)
SUPPLEMENT='Master-Airscrew_scimitar_9x5'

def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x): Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def csvout(p,rows):
    if not rows: Path(p).write_text('');return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def loadcsv(p):
    with Path(p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def pure_functions(path,names):
    tree=ast.parse(path.read_text());ns={'math':math}
    exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),str(path),'exec'),ns)
    return ns
P181_PATH=ROOT/'notes/workflow_lab/2026-08-23_G21_flyeval_baseline/g21lib.py'
FUN=pure_functions(P181_PATH,{'p181_ct','p181_cd','p181_cm'})

def prepare():
    assert not (HERE/'FREEZE.json').exists(),'freeze already exists'
    assert (HERE/'input_review/INPUT_AUDIT.md').exists()
    summary=json.loads((BATCH/'execution/BATCH_SUMMARY.json').read_text())
    summaries={x['prop_id']:x for x in summary['props']}
    metadata={x['key']:x for x in json.loads((BATCH/'selection_audit/UIUC_STATIC_METADATA.json').read_text())['records']}
    source_hashes={}
    def record(p):source_hashes[str(p.relative_to(ROOT))]=digest(p)
    for p in [HERE/'PROTOCOL.md',Path(__file__),P181_PATH,BATCH/'execution/BATCH_SUMMARY.json',BATCH/'selection_audit/COORDINATOR_MANIFEST.csv',BATCH/'selection_audit/UIUC_STATIC_METADATA.json']:
        record(p)
    rows=[]
    for x in loadcsv(BATCH/'selection_audit/COORDINATOR_MANIFEST.csv'):
        pid=x['suggested_prop_id']; s=summaries[pid]
        p=BATCH/'execution/review'/pid/'admission_export/admission.json'; record(p)
        a=json.loads(p.read_text());f={t['qid']:t for t in a['fields']};mi=a['model_inputs']
        assert f['PL01']['status']=='admitted'
        line=mi['product_line'];assert line['line_provenance']=='manufacturer_explicit'
        assert a['execution_identity']['producer']['session_id']!=a['execution_identity']['reviewer']['session_id']
        q04=f['Q04'];supp=pid==SUPPLEMENT
        assert q04['status']=='admitted' or supp
        blades=int(s['Q04_blades']); assert blades==2
        photo=mi.get('photo_local_cR_075',{}).get('value')
        if photo is not None:assert f['PHOTO01']['status']=='admitted'
        rows.append(dict(id=pid,number=int(x['number']),brand=x['brand'],line=line['value'],D=float(x['diameter_in']),p=float(x['pitch_in']),blades=blades,role=x['provisional_role'],development=x['provisional_role'].startswith('development'),photo=photo,photo_tier=s['PHOTO01'].get('tier'),q04_status=q04['status'],q04_supplement=supp,package_status=a['package_status'],fields={q:t['status'] for q,t in f.items()},static_files=[y['path'] for y in metadata[x['key']]['static_files']]))
    assert len(rows)==24 and sum(x['development'] for x in rows)==20
    assert sum(x['photo'] is not None and x['development'] for x in rows)==14
    for p in sorted((HERE/'input_review').glob('*')):
        if p.is_file():record(p)
    dump(HERE/'COHORT.json',rows);record(HERE/'COHORT.json')
    dump(HERE/'FREEZE.json',dict(frozen_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),description='Before root target loading/scoring; source auditor fetched only two named development target files for byte verification, no target rows returned; historical development evidence exists.',hashes=source_hashes,reserved=[x['id'] for x in rows if not x['development']],alphas=ALPHAS,primary_alpha=PRIMARY))
    csvout(HERE/'COVERAGE.csv',[{k:v for k,v in r.items() if k not in ['fields','static_files']} | {'static_files':'|'.join(r['static_files'])} for r in rows])
    print('Frozen 24 coverage / 20 development / 14 photo; reserved targets unread.')

def read_targets(cohort):
    rows=[];reject=[];sources={}
    for c in cohort:
        if not c['development']:continue
        for relative in c['static_files']:
            p=ROOT/relative;sources[relative]=digest(p)
            for i,line in enumerate(p.read_text().splitlines(),1):
                fields=line.split()
                if not fields or fields[0]=='RPM':continue
                try:values=list(map(float,fields))
                except ValueError:raise ValueError(f'unexpected source line {relative}:{i}')
                assert len(values)==3
                rpm,ct,cp=values
                if not all(math.isfinite(v) and v>0 for v in values):
                    reject.append(dict(id=c['id'],file=relative,line=i,reason='nonfinite_or_nonpositive'));continue
                rows.append({k:c[k] for k in ['id','brand','line','D','p','blades','photo']} | dict(rpm=rpm,CT=ct,CQ=cp/(2*math.pi),CP=cp,source_file=relative,source_line=i,row_id=f'{c["id"]}:{Path(relative).name}:{i}'))
    assert set(r['id'] for r in rows)=={c['id'] for c in cohort if c['development']}
    return rows,reject,sources

def matrix(rows,method):
    D=np.log([r['D'] for r in rows]); ratio=np.array([r['p']/r['D'] for r in rows]);rpm=np.log([r['rpm'] for r in rows])
    cols=[D,ratio,np.array([r['blades'] for r in rows]),rpm,D**2,ratio**2,rpm**2,D*ratio,ratio*rpm]
    if method!='B0':cols.append(np.array([1. if r['brand']=='APC' else -1. for r in rows]))
    if method in ['B2','B3']:
        cols.extend([np.array([1. if r['line']=='Thin Electric' else -1. if r['line']=='Sport' else 0. for r in rows]),np.array([1. if r['line']=='GF Series' else -1. if r['line']=='Scimitar Series' else 0. for r in rows])])
    if method=='B3':cols.append(np.array([r['photo'] for r in rows],dtype=float))
    return np.column_stack(cols)

def predict(train,test,target,method,alpha):
    counts={k:sum(r['id']==k for r in train) for k in {r['id'] for r in train}}
    w=np.array([1/(len(counts)*counts[r['id']]) for r in train])
    x=matrix(train,method);z=matrix(test,method)
    mean=w@x; scale=np.sqrt(w@((x-mean)**2))
    constant=np.ptp(x,axis=0)<1e-12
    scale[constant]=1.; x=(x-mean)/scale;z=(z-mean)/scale;x[:,constant]=0;z[:,constant]=0
    x=np.column_stack([np.ones(len(x)),x]);z=np.column_stack([np.ones(len(z)),z]);y=np.log([r[target] for r in train])
    penalty=np.diag([0]+[alpha]*(x.shape[1]-1))
    coefficient=np.linalg.solve(x.T@(w[:,None]*x)+penalty,x.T@(w*y))
    pred=np.exp(z@coefficient)
    assert np.isfinite(pred).all() and (pred>0).all()
    return pred

def choose_alpha(train,target):
    out=[]
    for alpha in ALPHAS:
        errors=[]
        for pid in sorted({r['id'] for r in train}):
            tr=[r for r in train if r['id']!=pid];te=[r for r in train if r['id']==pid]
            pred=predict(tr,te,target,'B1',alpha)
            errors.append(np.mean(abs(pred/np.array([r[target] for r in te])-1)))
        out.append(float(np.mean(errors)))
    return ALPHAS[int(np.argmin(out))],out

def literature(row,method,consts=None):
    if method=='L225':
        beta=2*row['p']/row['D']
        return {'CT':-.034*beta**2+.13306*beta-.00287,'CQ':(.017716*beta**2+.0064*beta+.014084)/(2*math.pi)}
    c=NOMINAL if consts is None else consts
    return {'CT':FUN['p181_ct'](row['D'],row['p'],row['blades'],**c),'CQ':FUN['p181_cm'](row['D'],row['p'],row['blades'],**c)}

def grid():
    keys=['A','eps','lam','zeta','e','alpha0']
    vals=[[5.,6.,7.,8.],[.85,.9,.95],[.7,.8,.9],[.4,.5,.6,.7],[.7,.8,.9],[-math.pi/36,-math.pi/72,0.]]
    return [NOMINAL]+[dict(zip(keys,v))|dict(cfd=.015,K0=6.11) for v in itertools.product(*vals)]

def calibrated(train):
    identities=sorted({r['id'] for r in train});g=grid();scores=[]
    for c in g:
        es=[]
        for pid in identities:
            rs=[r for r in train if r['id']==pid];p=literature(rs[0],'P181',c)
            es.append(np.mean([abs(p[t]/r[t]-1) for r in rs for t in ['CT','CQ']]))
        scores.append(np.mean(es))
    j=int(np.argmin(scores));return g[j],j,float(scores[j])

def run():
    freeze=json.loads((HERE/'FREEZE.json').read_text())
    for path,h in freeze['hashes'].items(): assert digest(ROOT/path)==h,f'changed frozen file: {path}'
    cohort=json.loads((HERE/'COHORT.json').read_text());rows,rejected,hashes=read_targets(cohort)
    out=HERE/'results';out.mkdir(exist_ok=True)
    csvout(out/'DATA.csv',rows);csvout(out/'REJECTED_ROWS.csv',rejected)
    sets={'ALL20':rows,'APC10':[r for r in rows if r['brand']=='APC'],'MA10':[r for r in rows if r['brand']!='APC'],'PHOTO14':[r for r in rows if r['photo'] is not None],'STRICT19':[r for r in rows if r['id']!=SUPPLEMENT],'PHOTO_STRICT13':[r for r in rows if r['photo'] is not None and r['id']!=SUPPLEMENT]}
    predictions=[];folds=[];fits=0
    for name,rs in sets.items():
        ids=sorted({r['id'] for r in rs});photo=name.startswith('PHOTO');methods=['B1','B2','B3'] if photo else ['B0','B1','B2']
        settings=['main','alpha_0.001','alpha_0.1','alpha_1','nested_B1'] if name in ['ALL20','PHOTO14'] else ['main']
        for pid in ids:
            tr=[r for r in rs if r['id']!=pid];te=[r for r in rs if r['id']==pid]
            assert not set(r['id'] for r in tr)&set(r['id'] for r in te)
            constants,gridindex,gridscores=calibrated(tr) if name in ['ALL20','APC10','MA10','PHOTO14'] else (None,None,None)
            d=te[0]['D'];pd=te[0]['p']/d
            inside=min(r['D'] for r in tr)<=d<=max(r['D'] for r in tr) and min(r['p']/r['D'] for r in tr)<=pd<=max(r['p']/r['D'] for r in tr)
            for target in ['CT','CQ']:
                for setting in settings:
                    if setting=='nested_B1':alpha,losses=choose_alpha(tr,target);fits+=len(ALPHAS)*len(ids[:-1])
                    else:alpha=PRIMARY if setting=='main' else float(setting.split('_')[1]);losses=[]
                    folds.append(dict(cohort=name,test_id=pid,target=target,setting=setting,alpha=alpha,train_ids='|'.join(sorted(set(r['id'] for r in tr))),inner_B1_losses=json.dumps(losses),P181_constants=json.dumps(constants),P181_grid_index=gridindex,P181_train_objective=gridscores,inside_D_PD=inside))
                    for method in methods:
                        preds=predict(tr,te,target,method,alpha);fits+=1
                        for r,y in zip(te,preds):predictions.append(dict(cohort=name,setting=setting,method=method,target=target,test_id=pid,brand=r['brand'],product_line=r['line'],row_id=r['row_id'],actual=r[target],predicted=float(y),alpha=alpha,inside_D_PD=inside))
                if constants is not None:
                    for method in ['L225','P181_nominal','P181_train_calibrated']:
                        for r in te:
                            vals=literature(r,'L225' if method=='L225' else 'P181',constants if method=='P181_train_calibrated' else None)
                            predictions.append(dict(cohort=name,setting='main',method=method,target=target,test_id=pid,brand=r['brand'],product_line=r['line'],row_id=r['row_id'],actual=r[target],predicted=vals[target],alpha='',inside_D_PD=inside))
        print(name,'completed',len(ids),'models',flush=True)
    csvout(out/'PREDICTIONS.csv',predictions);csvout(out/'FOLDS.csv',folds)
    aggregate(out,predictions)
    dump(out/'RUN.json',dict(completed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),n_models=20,n_rows=len(rows),fits_including_inner=fits,predictions=len(predictions),reserved_unread=freeze['reserved'],target_hashes=hashes,freeze_sha256=digest(HERE/'FREEZE.json'),rejected_rows=len(rejected),source_policy='All listed development static files, row weighting within model, no reserved files opened.'))

def aggregate(out,predictions):
    from collections import defaultdict
    grouped=defaultdict(list)
    for r in predictions:grouped[tuple(r[k] for k in ['cohort','setting','method','target','test_id'])].append(r)
    metrics=[]
    for (cohort,setting,method,target,pid),rs in grouped.items():
        a=np.array([r['actual'] for r in rs]);p=np.array([r['predicted'] for r in rs]);err=abs(p-a)
        metrics.append(dict(cohort=cohort,setting=setting,method=method,target=target,test_id=pid,brand=rs[0]['brand'],product_line=rs[0]['product_line'],inside_D_PD=rs[0]['inside_D_PD'],n_rows=len(rs),MAPE=float(np.mean(err/abs(a))*100),MAE=float(np.mean(err)),sMAPE=float(np.mean(2*err/(abs(p)+abs(a)))*100),bias_pct=float(np.mean((p-a)/a)*100)))
    csvout(out/'MODEL_METRICS.csv',metrics)
    groups=defaultdict(list)
    for r in metrics:
        for scope in ['all','brand:'+r['brand'],'line:'+r['product_line'],'range:'+str(r['inside_D_PD'])]:groups[(r['cohort'],r['setting'],r['method'],r['target'],scope)].append(r)
    summary=[]
    for (cohort,setting,method,target,scope),rs in groups.items():
        x=np.array([r['MAPE'] for r in rs]);worst=rs[int(np.argmax(x))]
        summary.append(dict(cohort=cohort,setting=setting,method=method,target=target,scope=scope,n_models=len(rs),MAPE=float(np.mean(x)),MAE=float(np.mean([r['MAE'] for r in rs])),sMAPE=float(np.mean([r['sMAPE'] for r in rs])),median_MAPE=float(np.median(x)),p90_MAPE=float(np.quantile(x,.9)),max_MAPE=float(max(x)),worst_id=worst['test_id']))
    csvout(out/'SUMMARY.csv',summary)
    pairs=[];rng=np.random.default_rng(20260909)
    for cohort,setting,_,target,scope in groups:
        for left,right in [('B0','B1'),('B1','B2'),('B2','B3'),('L225','B2'),('P181_nominal','B2'),('P181_train_calibrated','B2')]:
            if any(r['cohort']==cohort and r['setting']==setting and r['target']==target and r['scope']==scope and r['left']==left and r['right']==right for r in pairs):continue
            a=groups.get((cohort,setting,left,target,scope));b=groups.get((cohort,setting,right,target,scope))
            if not a or not b:continue
            aa={r['test_id']:r['MAPE'] for r in a};bb={r['test_id']:r['MAPE'] for r in b};assert aa.keys()==bb.keys()
            vals=np.array([bb[k]-aa[k] for k in sorted(aa)]);boot=np.mean(vals[rng.integers(0,len(vals),(10000,len(vals)))],axis=1)
            pairs.append(dict(cohort=cohort,setting=setting,target=target,scope=scope,left=left,right=right,n=len(vals),change_pp=float(np.mean(vals)),improved=int(sum(vals< -1e-10)),worse=int(sum(vals>1e-10)),ties=int(sum(abs(vals)<=1e-10)),descriptive_ci_low=float(np.quantile(boot,.025)),descriptive_ci_high=float(np.quantile(boot,.975))))
    csvout(out/'PAIRED.csv',pairs)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run']);args=p.parse_args()
    prepare() if args.mode=='prepare' else run()
