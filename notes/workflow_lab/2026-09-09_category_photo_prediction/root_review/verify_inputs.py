"""Root audit of frozen inputs against original development static files.

Does not import producer code or open any reserved performance file.
"""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import math
import re

HERE = Path(__file__).resolve().parent
BATCH = HERE.parent
ROOT = BATCH.parents[2]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    exp = BATCH / 'experiment'
    freeze = json.loads((exp / 'FREEZE.json').read_text())
    checked = []
    for path, expected in freeze['hashes'].items():
        assert sha(path) == expected, path
        checked.append(path)
    cohort = json.loads((exp / 'COHORT.json').read_text())
    source = json.loads((BATCH / 'cohort_audit/TRAINING_COHORT.json').read_text())
    assert cohort == source
    assert len(cohort) == len({r['id'] for r in cohort}) == 37
    assert len({r['canonical_id'] for r in cohort}) == 37
    protected = set(freeze['reserved_paths'])
    protected_ids = set(freeze['reserved'])
    allowed = [p for c in cohort for p in c['static_files']]
    assert len(allowed) == len(set(allowed))
    assert not protected.intersection(allowed)
    assert not protected_ids.intersection(r['id'] for r in cohort)
    assert sum(r['photo'] is not None for r in cohort) == 31
    target_hashes = json.loads((exp / 'TARGET_SHA256.json').read_text())
    assert set(target_hashes) == set(allowed)
    with (exp / 'DATA.csv').open() as handle:
        exported = list(csv.DictReader(handle))
    lookup = {r['row_id']: r for r in exported}
    assert len(lookup) == len(exported)
    consumed = set()
    rejected = []
    admission_checks = 0
    photo_hashes = {}
    for c in cohort:
        admission = ROOT / c['admission_path']
        assert sha(admission) == c['admission_sha256']
        data = json.loads(admission.read_text())
        field = {f['qid']: f for f in data['fields']}
        if c['photo'] is not None:
            assert field['PHOTO01']['status'] == 'admitted'
            assert data['model_inputs']['photo_local_cR_075']['value'] == c['photo']
        admission_checks += 1
        for path, digest in c.get('photo_metadata', {}).get('geometry_artifact_hashes', {}).items():
            p = Path(path)
            if not p.is_absolute():
                p = ROOT / p
            assert sha(p) == digest, path
            photo_hashes[str(p)] = digest
        for path in c['static_files']:
            assert path not in protected
            p = ROOT / path
            assert sha(p) == target_hashes[path]
            for number, text in enumerate(p.read_text().splitlines(), 1):
                cells = text.split()
                if not cells or cells[0] == 'RPM':
                    continue
                assert len(cells) == 3
                rpm, ct, cp = map(float, cells)
                if not all(math.isfinite(v) and v > 0 for v in (rpm, ct, cp)):
                    rejected.append((c['id'], path, number))
                    continue
                key = f"{c['id']}:{p.name}:{number}"
                r = lookup[key]
                assert r['id'] == c['id'] and r['source_file'] == path
                assert int(r['source_line']) == number
                assert all(float(r[k]) == v for k, v in {'rpm': rpm, 'CT': ct, 'CP': cp, 'CQ': cp / (2 * math.pi), 'D': c['D'], 'p': c['p'], 'blades': c['blades']}.items())
                assert (float(r['photo']) if r['photo'] else None) == c['photo']
                for role in ['manufacturer_line', 'dealer_line', 'manufacturer_application']:
                    assert (r[role] or None) == c[role]
                consumed.add(key)
    assert consumed == set(lookup)
    alias = json.loads((BATCH / 'cohort_audit/APPLICATION_ALIAS.json').read_text())
    originals = []
    for item in alias['sources']:
        p = ROOT / item['path']
        assert sha(p) == item['sha256']
        originals.append(p.read_text())
    chinese = originals[0].split('L48: 電動槳', 1)[1].split('L74:', 1)[0]
    english = originals[1].split('ITEM', 1)[1].split('FOR IPS', 1)[0]
    assert re.findall(r'GW/EP\d+', chinese) == re.findall(r'GW/EP\d+', english) == alias['matched_ordered_codes']
    result = dict(status='PASS', models=len(cohort), brands=dict(Counter(c['brand'] for c in cohort)), photos=31, original_static_files=len(allowed), original_static_rows=len(consumed), rejected_rows=len(rejected), frozen_source_files_checked=len(checked), admissions_checked=admission_checks, geometry_artifact_hashes_checked=len(photo_hashes), bilingual_category_codes_verified=len(alias['matched_ordered_codes']), reserved_files_opened=0, limitations='Input and arithmetic provenance audit; not external predictive validation. Development data reused. Separate numerical review evaluates fitted predictions.')
    (HERE / 'INPUT_VALIDATION.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
