from pathlib import Path
import csv,json,hashlib,collections,re
base=Path('.'); b=base/'notes/workflow_lab/2026-09-08_focused_line_batch'; out=Path('/private/tmp/aero24_input_audit')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
manifest=b/'selection_audit/COORDINATOR_MANIFEST.csv'; rows=list(csv.DictReader(manifest.open(encoding='utf-8-sig'))); result=[]; checks=[]
for r in rows:
 pid=r['suggested_prop_id'];ad=b/'execution/review'/pid/'admission_export';a=json.loads((ad/'admission.json').read_text());p=Path(a['pack']);f={x['qid']:x for x in a['fields']};af=json.loads((ad/'admitted_features.json').read_text());cf=list(csv.DictReader((ad/'candidate_features.csv').open()));fields=list(csv.DictReader((ad/'field_admission.csv').open()))
 checks.append(dict(prop_id=pid,answer_hash_ok=sha(p/'answers.json')==a['source_hashes']['answers_sha256'],review_hash_ok=sha(p/'review.json')==a['source_hashes']['review_sha256'],field_count=len(fields),admitted_field_ids_equal=sorted(x['qid'] for x in af['fields'])==sorted(x['qid'] for x in a['fields'] if x['status']=='admitted'),photo_candidate_rows=len(cf),candidate_photo_matches=not cf or abs(float(cf[0]['cR_075'])-float(f['PHOTO01']['original_value']))<1e-12))
 answer=json.loads((p/'answers.json').read_text()); photo=next(x for x in answer['items'] if x['qid']=='PHOTO01');m=photo.get('measurement') or {}
 result.append(dict(prop_id=pid,role=r['provisional_role'],development=not r['provisional_role'].startswith('validation_candidate'),history_status=r['history_status'],blade_count_status=f['Q04']['status'],blade_count_value=f['Q04']['original_value'],blade_count_round_override=2 if pid=='Master-Airscrew_scimitar_9x5' else '',line=f['PL01']['original_answer'],line_status=f['PL01']['status'],photo_status=f['PHOTO01']['status'],photo_input_allowed=f['PHOTO01']['model_input_allowed'],photo_source=cf[0]['source_id'] if cf else '',same_model_version=m.get('same_model_version'),photo_quality_tier=m.get('photo_quality_tier'),static_source_link_status='unresolved_unlinked_in_index' if pid in ['Master-Airscrew_g_f_10x6','Master-Airscrew_scimitar_11x6'] else 'present_in_previous_metadata_audit',admission_path=str(ad/'admission.json'),admission_sha256=sha(ad/'admission.json')))
with (out/'INPUT_ROSTER.csv').open('w') as h:
 w=csv.DictWriter(h,fieldnames=result[0]);w.writeheader();w.writerows(result)
(out/'INTEGRITY_CHECKS.json').write_text(json.dumps(checks,indent=2))
p=b/'execution/review/Master-Airscrew_scimitar_9x5/Master-Airscrew_scimitar_9x5_review_input'; evidence=[]
for fn,quote,url in [
 ('mas_collection_scimitar_series__page.html','<input id="checkbox-template--20597625356311__main--drawer-filter-p-m-custom-number_of_blades-2" class="checkbox" type="checkbox" name="filter.p.m.custom.number_of_blades" value="2"><label for="checkbox-template--20597625356311__main--drawer-filter-p-m-custom-number_of_blades-2">2 (36)</label>','https://www.masterairscrew.com/collections/scimitar-series'),
 ('mas_collection_scimitar_series__page.html','36 products','https://www.masterairscrew.com/collections/scimitar-series'),
 ('mas_product_scimitar_9x5__page.html','name : "Scimitar - 9x5 Propeller", price : "3.97", currency : "USD", sku : "MA.SC09x50N01", brand : "Master Airscrew", variant : "Default Title", category : "Scimitar Series - Model Airplanes"','https://www.masterairscrew.com/products/scimitar-9x5-propeller')]:
 f=p/'archive/pages'/fn;t=f.read_text();i=t.index(quote);evidence.append(dict(path=str(f),sha256=sha(f),url=url,quote=quote,char_start=i,char_end=i+len(quote),byte_start=len(t[:i].encode()),byte_end=len(t[:i+len(quote)].encode())))
(out/'SCIMITAR9x5_SUPPLEMENT.json').write_text(json.dumps(dict(prop_id='Master-Airscrew_scimitar_9x5',blade_count=2,status='round_only_supplement_confirmed',original_admission_status='pending',basis='exact manufacturer SKU membership plus exhaustive collection blade-count facet; no change to original package; not proof of historical manufacturing-version equivalence',evidence=evidence),ensure_ascii=False,indent=2))
print(json.dumps(checks,indent=2));print('ROSTER',collections.Counter((r['development'],r['photo_status']) for r in result))
