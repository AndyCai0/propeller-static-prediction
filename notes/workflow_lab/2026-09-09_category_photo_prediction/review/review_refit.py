import csv,json,time
from pathlib import Path
from collections import defaultdict
import numpy as np
from independent_math import design,solve
P=Path(__file__).resolve().parent;E=P.parent/'experiment';start=time.monotonic()
def read(n):return list(csv.DictReader((E/n).open()))
rows=read('DATA.csv');reserved=set(json.load(open(E/'FREEZE.json'))['reserved'])
for r in rows:
 assert r['id'] not in reserved
 for k in ['D','p','rpm','blades','CT','CQ']:r[k]=float(r[k])
 r['photo']=float(r['photo']) if r['photo'] else None
metrics=read('DELETE_REFIT_METRICS.csv');summaries=read('DELETE_REFIT_SUMMARY.csv');cohort=json.load(open(E/'COHORT.json'));sets={'EXTENDED':{r['id'] for r in cohort},'PHOTO':{r['id'] for r in cohort if r['photo'] is not None}}
roles=['manufacturer_line','dealer_line','manufacturer_application'];rm={'B2M':roles[:1],'B2D':roles[1:2],'B2A':roles[2:],'B2ALL':roles,'ALLP':roles,'INT':roles}
byid=defaultdict(list)
for r in rows:byid[r['id']].append(r)
maxdiff=0;checked=0;groups=defaultdict(list)
for r in metrics:groups[(r['cohort'],r['deleted_id'],r['target'],r['method'])].append(r)
for k,rs in groups.items():
 c,deleted,t,m=k;assert {r['test_id'] for r in rs}==sets[c]-{deleted}
for s in summaries:
 a=groups[(s['cohort'],s['deleted_id'],s['target'],s['left'])];b=groups[(s['cohort'],s['deleted_id'],s['target'],s['right'])]
 av=np.mean([float(r['MAPE']) for r in a]);bv=np.mean([float(r['MAPE']) for r in b]);assert len(a)==int(s['n_models'])
 for field,v in [('left_MAPE',av),('right_MAPE',bv),('change_pp',bv-av)]:assert abs(float(s[field])-v)<1e-9
for r in metrics:
 c=r['cohort'];selected=[min(sets[c]),max(sets[c])]
 if r['deleted_id'] not in selected:continue
 tr=[rr for i in sorted(sets[c]-{r['deleted_id'],r['test_id']}) for rr in byid[i]];te=byid[r['test_id']];target=r['target'];method=r['method']
 p=solve(tr,te,target,.0125,design(tr,te,method,rm.get(method,[])));y=np.array([rr[target] for rr in te]);v=np.mean(abs(p/y-1))*100;diff=abs(v-float(r['MAPE']));maxdiff=max(maxdiff,diff);assert diff<1e-8;checked+=1
out=dict(status='PASS',checked_independent_refits=checked,selection={c:[min(v),max(v)] for c,v in sets.items()},all_summary_rows_checked=len(summaries),all_model_metric_rows=len(metrics),max_MAPE_difference_pp=maxdiff,seconds=time.monotonic()-start,reserved_targets_read=0)
(P/'REFIT_REVIEW.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
