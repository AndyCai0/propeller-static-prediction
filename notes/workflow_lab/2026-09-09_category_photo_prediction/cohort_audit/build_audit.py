from pathlib import Path
import json,csv,hashlib
ROOT=Path(__file__).resolve().parents[4];OUT=Path(__file__).parent
sources={}
def read(p):
 p=ROOT/p if not Path(p).is_absolute() else Path(p);sources[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest();return json.loads(p.read_text())
def csvread(p):
 p=ROOT/p;sources[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest();return list(csv.DictReader(p.open()))
def rel(p):return str(Path(p).relative_to(ROOT)) if Path(p).is_absolute() else str(p)
fpath='notes/workflow_lab/2026-09-09_focused24_analysis/COHORT.json';focused=read(fpath)
reserved=[r['id'] for r in focused if not r['development']]
roster={r['prop_id']:r for r in csvread('notes/workflow_lab/2026-09-09_focused24_analysis/input_review/INPUT_ROSTER.csv')}
rows=[]
for r in focused:
 if not r['development']:continue
 a=read(roster[r['id']]['admission_path']);f={x['qid']:x for x in a['fields']};line=f['PL01']['product_line']
 assert line['classification_role']=='design_line' and line['line_provenance']=='manufacturer_explicit'
 rows.append(dict(prop_id=r['id'],canonical_id=Path(r['static_files'][0]).name.split('_static_')[0],group='focused20',role=r['role'],brand=r['brand'],D=r['D'],P=r['p'],blades=r['blades'],blade_overlay=r['q04_supplement'],PHOTO01=r['photo'],PHOTO01_status=f['PHOTO01']['status'],strict_line=True,design_line=r['line'],line_provenance='manufacturer_explicit',classification_role='design_line',application=None,admission_path=rel(roster[r['id']]['admission_path']),static_files=r['static_files']))
rev=csvread('notes/workflow_lab/2026-09-09_sample_expansion/inventory/REVISED12_ADMISSION_METADATA.csv')
dec=read('notes/workflow_lab/2026-09-09_cost_value/recheck/FIELD_DECISIONS.json');dec={r['prop_id']:r for r in dec['rows']}
review=read('notes/workflow_lab/2026-09-09_cost_value/review/FIELD_REVIEW.json');review={r['id']:r for r in review['rows']}
duplicates=[]
for r in rev:
 pid=r['source_identity_key']
 if pid in {x['canonical_id'] for x in rows}:duplicates.append(pid);continue
 ap=r['admission_export_path']+'/admission.json';a=read(ap);f={x['qid']:x for x in a['fields']};mi=a['model_inputs'];pl=mi.get('product_line',{})
 if pid in dec:
  assert review[pid]['historical_identity']=='verified';application=next((x['value'] for x in dec[pid]['alternative_records'] if x['kind']=='manufacturer_application_category'),None)
  sf='notes/datasets/UIUC_propDB/UIUC-propDB/volume-1/'+dec[pid]['fields']['measurement_identity']['value'];files=[sf]
 else:application=None;files=[str(p.relative_to(ROOT)) for p in (ROOT/'notes/datasets/UIUC_propDB/UIUC-propDB').glob('volume-*/data/'+pid+'_static_*.txt')]
 rows.append(dict(prop_id=pid,canonical_id=pid,group='old8' if pid in dec else 'optional_apcsf2',role='development_reuse',brand=r['brand'],D=float(r['diameter_in']),P=float(r['pitch_in']),blades=2,blade_overlay=f['Q04']['status']!='admitted',PHOTO01=mi['photo_local_cR_075']['value'],PHOTO01_status=f['PHOTO01']['status'],strict_line=pl.get('line_provenance')=='manufacturer_explicit' and r['pl01_classification_role']=='design_line',design_line=pl.get('value') if r['pl01_classification_role']=='design_line' else None,line_provenance=r['pl01_line_provenance'],classification_role=r['pl01_classification_role'],application=application,admission_path=ap,static_files=files))
scoped=read('notes/workflow_lab/2026-09-09_sourcing_batch/SCOPED_INPUTS.json')
for r in scoped['models']:
 pid=r['prop_id'];ap='notes/workflow_lab/2026-09-09_sourcing_batch/admission/'+pid+'/admission.json';a=read(ap);assert sources[ap]==r['source_admission_sha256'];f={x['qid']:x for x in a['fields']};assert f['PHOTO01']['status']=='admitted';pl=f['PL01']['product_line'];D,P=map(float,pid.split('_')[1].split('x'))
 files=[str(p.relative_to(ROOT)) for p in (ROOT/'notes/datasets/UIUC_propDB/UIUC-propDB').glob('volume-*/data/'+pid+'_static_*.txt')]
 rows.append(dict(prop_id=pid,canonical_id=pid,group='new7',role='development_candidate_user_authorized',brand='GWS' if pid.startswith('gws') else 'Graupner',D=D,P=P,blades=int(f['Q04']['original_answer']),blade_overlay=False,PHOTO01=r['reviewed_development_candidate_inputs']['photo_local_cR_075']['value'],PHOTO01_status=f['PHOTO01']['status'],strict_line=False,design_line=pl['line_name'] if r['classification_role']=='design_line' else None,line_provenance=r['line_provenance'],classification_role=r['classification_role'],application=pl['line_name'] if r['classification_role']=='application' else None,admission_path=ap,static_files=files))
assert len(rows)==len({r['canonical_id'] for r in rows})==37
assert not set(reserved)&{r['prop_id'] for r in rows}
assert all(r['static_files'] and all((ROOT/p).exists() for p in r['static_files']) for r in rows)
summary={g:dict(models=len(rs),photo_models=sum(r['PHOTO01'] is not None for r in rs),strict_line_models=sum(r['strict_line'] for r in rs)) for g in ['focused20','old8','new7','optional_apcsf2'] for rs in [[r for r in rows if r['group']==g]]}
result=dict(scope='Metadata only; no performance files read; no training; no network; no previous files modified.',rows=rows,reserved_ids_metadata_only=reserved,duplicate_revised_ids_excluded=duplicates,counts=summary,default_35=dict(models=35,photos=29),optional_37=dict(models=37,photos=31),sources_sha256=sources,notes=['Old eight accepted for scoped development overlay, not formal admission upgrades.','GWS manufacturer application is a separate exploratory variable and never a strict design line.','Preserve focused20 latest photo values for duplicate APC e models.','Normalize CAM PROP/CAM Prop and SuperNylon/Super Nylon only as named aliases; retain original strings.','Photo quality tiers differ. Admitted PHOTO01 means allowed candidate, not externally measured geometric accuracy.','Use train-fold generic brand and category encoding; historical matrix only supports APC and Master Airscrew.'])
(OUT/'AUDIT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
md=['# 样本与字段核查','', '已完成元数据核查，可采用原开发型号、新七支和旧八支作同样本开发比较。原四支保留对象的性能文件未读取。','', '| 来源 | 型号 | PHOTO01可用 | 严格厂商设计线 |','|---|---:|---:|---:|']
for g,s in summary.items():md.append(f"| {g} | {s['models']} | {s['photo_models']} | {s['strict_line_models']} |")
md+=['','默认合并35个型号，其中29个有PHOTO01。另两支APC Slow Flyer可供主任务决定是否扩入，扩入后为37个型号和31个照片型号。两支重复APC Thin Electric保留focused20版本，不能重复计数。','','## 使用条件','','1. Graupner产品线属于经销商支持的设计线，不能升级为厂商设计线。CAM PROP与CAM Prop、SuperNylon与Super Nylon可作显式别名归一，同时保留原值。','2. GWS厂商原文的直驅槳和電動槳属于用途分类，只能另列探索变量。旧数据库Direct-Drive或Slow Flyer不能代替厂商设计线。','3. 旧grcp_10x6的Q04原状态仍pending，cost_value独立复核已确认两叶。如采用，应记录研究用字段补核，不更改正式admission。focused Scimitar 9×5同样保留前轮叶数补核及排除敏感性。','4. PHOTO01全部指半径75%处的局部弦长半径比。沿用现有逐字段准入，不将包级pending自动排除。不同质量层级和程序版本须保留，其获准使用不代表真实几何误差已经测定。','5. 旧run_analysis.py把品牌写死为APC与其余、设计线写死为四条APC/MA分类，不能直接用于新品牌。应按训练折拟合类别编码，避免未见类别获取测试信息。','6. 比较照片增益时，各方法必须使用同一照片完整型号集。按整型号留出，全部转速和多份文件同组，不能按单行随机切分。','','## 型号与路径','','完整字段、原始准入路径和静态文件路径保存在AUDIT.json。下表不含任何性能值。','','| 型号 | 来源 | 照片 | 设计线来源与类别 |','|---|---|---|---|']
for r in rows:md.append(f"| {r['prop_id']} | {r['group']} | {r['PHOTO01_status']} | {r['line_provenance']} / {r['classification_role']} |")
md+=['','## 保留名单','','仅从名单读取：'+', '.join(reserved)+'。','', '复现：python3 notes/workflow_lab/2026-09-09_category_photo_prediction/cohort_audit/build_audit.py。脚本只读取元数据并检查性能文件是否存在，不打开性能文件。']
(OUT/'AUDIT.md').write_text('\n'.join(md)+'\n');print(json.dumps(summary,ensure_ascii=False));print('Wrote AUDIT.json and AUDIT.md')
# Root selected both previously admitted APC Slow Flyer models before scoring.
training=[]
for r in rows:
 a=read(r['admission_path']);f={x['qid']:x for x in a['fields']}
 if r['group']=='optional_apcsf2':
  assert a['execution_identity']['producer']['session_id']!=a['execution_identity']['reviewer']['session_id']
  assert all(f[q]['status']=='admitted' for q in ['Q04','PL01','PHOTO01'])
  assert int(f['Q04']['original_answer'])==2
 line=r['design_line'];normalized={'CAM PROP':'CAM Prop','SuperNylon':'Super Nylon'}.get(line,line)
 training.append(dict(id=r['prop_id'],canonical_id=r['canonical_id'],brand=r['brand'],D=r['D'],p=r['P'],blades=r['blades'],development=True,role=r['role'],source_group=r['group'],static_files=r['static_files'],photo=r['PHOTO01'],line='',manufacturer_line=normalized if r['strict_line'] else None,dealer_line=normalized if r['line_provenance']=='reseller' and r['classification_role']=='design_line' else None,manufacturer_application=r['application'],admission_path=r['admission_path'],admission_sha256=sources[r['admission_path']],photo_status=r['PHOTO01_status'],blade_overlay=r['blade_overlay'],blade_overlay_source='notes/workflow_lab/2026-09-09_cost_value/review/FIELD_REVIEW.json' if r['prop_id']=='grcp_10x6' else 'notes/workflow_lab/2026-09-09_focused24_analysis/input_review/SCIMITAR9x5_SUPPLEMENT.json' if r['blade_overlay'] else None,application_source='notes/workflow_lab/2026-09-09_cost_value/recheck/FIELD_DECISIONS.json' if r['group']=='old8' and r['application'] else r['admission_path'] if r['application'] else None))
(OUT/'TRAINING_COHORT.json').write_text(json.dumps(training,ensure_ascii=False,indent=2)+'\n')
(OUT/'RESERVED_METADATA.json').write_text(json.dumps([{'id':r['id'],'static_files':r['static_files']} for r in focused if not r['development']],indent=2)+'\n')
with (OUT/'AUDIT.md').open('a') as h:h.write('\n## 主任务选定范围\n\n主任务在查看本轮性能前选择纳入已准入的APC Slow Flyer两支。固定37型号、31照片。Slow Flyer只有两支，外折同线仅剩一支，内折可能没有同线，需单列这一限制。TRAINING_COHORT.json为分开保存三种分类来源的训练接口。\n')
reserved_paths={p for r in focused if not r['development'] for p in r['static_files']}
reserved_canonical={Path(p).name.split('_static_')[0] for p in reserved_paths}
assert not reserved_canonical & {r['canonical_id'] for r in rows}
assert not reserved_paths & {p for r in rows for p in r['static_files']}
file_inventory=[]
for r,t in zip(rows,training):
 allfiles=sorted(str(p.relative_to(ROOT)) for p in (ROOT/'notes/datasets/UIUC_propDB/UIUC-propDB').glob('volume-*/data/'+r['canonical_id']+'_static_*.txt'))
 assert set(r['static_files'])<=set(allfiles)
 file_inventory.append({'id':r['prop_id'],'prior_files':r['static_files'],'all_files':allfiles,'added_metadata_only':sorted(set(allfiles)-set(r['static_files']))})
 r['static_files']=allfiles;t['static_files']=allfiles
 a=read(r['admission_path']);f={x['qid']:x for x in a['fields']};ph=f['PHOTO01']
 photo_meta={'status':ph['status'],'quality_status':ph.get('geometry_quality_status'),'quality_tier':roster[r['prop_id']]['photo_quality_tier'] if r['prop_id'] in roster else 'controlled_diagnostic','admission_sha256':sources[r['admission_path']],'geometry_artifact_hashes':ph.get('geometry_artifact_hashes',{}),'execution':a['execution_identity']}
 if r['PHOTO01'] is None:photo_meta['quality_tier']=None
 r['photo_metadata']=photo_meta;t['photo_metadata']=photo_meta
 if r['group']=='old8':
  r['independent_review_path']='notes/workflow_lab/2026-09-09_cost_value/review/FIELD_REVIEW.json';t['independent_review_path']=r['independent_review_path']
  if r['application']:t['application_review_path']=r['independent_review_path']
 if r['blade_overlay']:r['blade_overlay_source']=t['blade_overlay_source']
result.pop('optional_37',None);result['confirmed_37']={'models':37,'photos':31};result['selected_scope']='confirmed37';result['rows']=rows;result['sources_sha256']=sources;result['static_file_inventory']=file_inventory;result['reserved_disjoint_checks']={'canonical_disjoint':True,'static_paths_disjoint':True,'reserved_canonical_ids':sorted(reserved_canonical)}
for name,obj in [('AUDIT.json',result),('TRAINING_COHORT.json',training)]: (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
p=OUT/'AUDIT.md';s=p.read_text();s=s.replace('默认合并35个型号，其中29个有PHOTO01。另两支APC Slow Flyer可供主任务决定是否扩入，扩入后为37个型号和31个照片型号。','已确定合并37个型号，其中31个有PHOTO01，包括两支APC Slow Flyer。');p.write_text(s)
print('Static file additions',[(r['id'],r['added_metadata_only']) for r in file_inventory if r['added_metadata_only']])
# Metadata-only bilingual application alias audit, before target access.
import re
cnpath='notes/workflow_lab/2026-09-09_cost_value/recheck/archive/pages/gws_catalog.txt'
enpath='notes/workflow_lab/2026-09-09_sourcing_batch/reviewed/gwssf_9x7/archive/pages/reused_official_reduction.txt'
cn=(ROOT/cnpath).read_text();en=(ROOT/enpath).read_text()
csection=cn.split('L48: 電動槳',1)[1].split('L74:',1)[0]
esection=en.split('REDUCTION SERIES\nITEM',1)[1].split('FOR IPS',1)[0]
cids=re.findall(r'GW/EP\d+',csection);eids=re.findall(r'GW/EP\d+',esection)
assert cids==eids and len(cids)==18
alias={'raw_values':['電動槳','REDUCTION SERIES'],'normalized_value':'REDUCTION SERIES','classification_role':'application','affected_ids':['gwssf_10x4.7','gwssf_11x4.7','gwssf_9x7','gwssf_11x8'],'basis':'Both stored official pages place the same ordered 18 product codes under these headings; four affected codes EP1047, EP1147, EP9070, EP1180 appear in both. This is a scoped category equivalence from membership, not a general translation claim or design-line admission.','matched_ordered_codes':cids,'sources':[{'path':p,'sha256':hashlib.sha256((ROOT/p).read_bytes()).hexdigest()} for p in [cnpath,enpath]],'chinese_location':'L48 heading; L56-L73 membership; selected L61,L62,L64,L65','english_location':'REDUCTION SERIES first ITEM table before FOR IPS /IPSD/LPS/EPS SERIES','limitations':['English EP1390 dimension has a source typo 30x228 versus Chinese 330x228; alias uses product membership, not this dimension.','Shared motor recommendation table below is not used because it also lists direct-drive products.','Current product role remains application; no admission states changed.']}
(OUT/'APPLICATION_ALIAS.json').write_text(json.dumps(alias,ensure_ascii=False,indent=2)+'\n')
for r,t in zip(rows,training):
 t['manufacturer_application_raw']=t['manufacturer_application'];r['application_raw']=r['application']
 if r['prop_id'] in alias['affected_ids']:
  assert t['manufacturer_application'] in alias['raw_values'];t['manufacturer_application']='REDUCTION SERIES';r['application']='REDUCTION SERIES'
  t['application_alias_audit']='notes/workflow_lab/2026-09-09_category_photo_prediction/cohort_audit/APPLICATION_ALIAS.json';r['application_alias_audit']=t['application_alias_audit']
result['application_alias']=alias;result['rows']=rows
for p in [cnpath,enpath]:sources[p]=hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
result['sources_sha256']=sources
for name,obj in [('AUDIT.json',result),('TRAINING_COHORT.json',training)]: (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
with (OUT/'AUDIT.md').open('a') as h:h.write('\n## GWS用途分类名称核对\n\n已存厂商中文目录的電動槳与英文页面REDUCTION SERIES栏目列出完全相同、顺序一致的18个产品代码。当前四支相关型号GW/EP1047、GW/EP1147、GW/EP9070、GW/EP1180均位于两个栏目内。因此在本轮用途分类变量中统一为REDUCTION SERIES，保留manufacturer_application_raw和APPLICATION_ALIAS.json中的原件指纹与位置。不把它升级为设计产品线。英文页面后半部分的电机配桨表包含其他用途型号，没有用于这项归一。\n')
print('Bilingual category membership matched:',len(cids))
