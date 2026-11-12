"""Post hoc label-rule sensitivity from archived metrics; no simulation or fitting.

Run with Python from any directory. Only this directory's two derived outputs
are written. The original 15 nm labels and model predictions are read-only.
"""
from pathlib import Path
import csv
import hashlib
import json
import math

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
BASE = ROOT / 'GNN_HSD_reproduction/via_experiment'
SOURCES = {}
COUNTS = ('missing_target_components', 'merged_printed_components',
          'split_target_components', 'extra_printed_components')


def read(path, lines=False):
    raw = path.read_bytes()
    SOURCES[str(path.relative_to(ROOT)).replace('\\', '/')] = hashlib.sha256(raw).hexdigest()
    return ([json.loads(s) for s in raw.decode('utf-8').splitlines()]
            if lines else json.loads(raw))


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def signature(m):
    d = m['symmetric_boundary_Linf_max_nm']
    assert d is None or (math.isfinite(d) and d >= 0 and int(d) == d)
    topo = all(m[k] == 0 for k in COUNTS)
    if 'one_to_one_component_correspondence' in m:
        assert topo == m['one_to_one_component_correspondence']
    if 'boundary_distance_valid' in m:
        assert (d is not None) == m['boundary_distance_valid']
    return {'distance_nm': d, 'topology_pass': topo}


def label(m, tau):
    d = m['distance_nm']
    return int(not (m['topology_pass'] and d is not None and d <= tau))


def main():
    old = BASE / 'ilt_proxy_dataset_20261029'
    data = BASE / 'aes_expansion_20261029'
    metrics = {r['id']: signature(r['targets']['nominal'])
               for r in read(old / 'regression_targets.jsonl', lines=True)}
    for path in sorted((data / 'label_cache').glob('*.json')):
        r = read(path)
        if not r.get('quality_pass'):
            continue
        m = signature(r['metrics'])
        assert label(m, 15) == r['nominal_label']
        if r['id'] in metrics:
            assert metrics[r['id']] == m
        metrics[r['id']] = m
    rows = read(data / 'samples.jsonl', lines=True)
    samples = {r['id']: r for r in rows}
    assert len(samples) == len(rows)
    cohorts = read(data / 'active_cohorts.json')
    manifest = read(data / 'data_manifest.json')
    provenance = [BASE / 'independent_labels_20261028/plan.json',
                  old / 'label_plan.json', old / 'endpoint_export_plan.json',
                  BASE / 'independent_labels_20261028/upstream/pyilt/evaluation.py']
    for path in provenance:
        raw = path.read_bytes()
        SOURCES[str(path.relative_to(ROOT)).replace('\\', '/')] = hashlib.sha256(raw).hexdigest()
    ordered = ['fit', 'small_fit', 'calibration', 'AES_spatial_review', 'GCD_development_review']
    unique = set()
    result = []
    for name in ordered:
        ids = cohorts[name]
        assert len(ids) == len(set(ids))
        if name != 'small_fit':
            assert not unique.intersection(ids)
            unique.update(ids)
        else:
            assert set(ids) <= set(cohorts['fit'])
        baseline = [label(metrics[i], 15) for i in ids]
        assert baseline == [samples[i]['nominal_label'] for i in ids]
        assert {str(y): baseline.count(y) for y in (0, 1)} == manifest['counts'][name]
        for tau in (13, 14, 15, 16, 17):
            yy = [label(metrics[i], tau) for i in ids]
            pass_to_fail = sum(a == 0 and b == 1 for a, b in zip(baseline, yy))
            fail_to_pass = sum(a == 1 and b == 0 for a, b in zip(baseline, yy))
            result.append(dict(cohort=name, tolerance_nm=tau, windows=len(ids),
                passing=yy.count(0), failures=yy.count(1),
                pass_to_failure_vs_15nm=pass_to_fail,
                failure_to_pass_vs_15nm=fail_to_pass,
                changed_pct=100*(pass_to_fail+fail_to_pass)/len(ids),
                baseline_passes=baseline.count(0),
                topology_failures=sum(not metrics[i]['topology_pass'] for i in ids),
                undefined_distances=sum(metrics[i]['distance_nm'] is None for i in ids),
                finite_boundary_band_14_to_16=sum(metrics[i]['distance_nm'] is not None
                    and 14 <= metrics[i]['distance_nm'] <= 16 for i in ids)))
    for rel, digest in SOURCES.items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest
    path = OUT / 'threshold_counts.csv'
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)
    audit = dict(analysis='post_hoc_13_to_17nm_label_rule_sensitivity',
        baseline_nm=15, threshold_choice='symmetric integer-grid diagnostic, not model-selected',
        fixed_factors=['supplied masks', 'nominal simulated prints', '8-connectivity',
                      'one-pixel component overlap', 'boundary extraction'],
        scope='count-only hypothetical labels; no predictions, performance inference or physical calibration',
        unique_windows=len(unique), small_fit_is_nested=True,
        baseline_labels_reproduced=True, archived_inputs_unchanged=True,
        connectivity_or_overlap_sensitivity_tested=False,
        original_metrics_sha256=fingerprint({i: metrics[i] for i in sorted(unique)}),
        sources_sha256=SOURCES,
        output_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
    print('POST HOC LABEL-RULE AUDIT: baseline labels reproduced; archived inputs unchanged; no training.')
    print('Cohort | tau nm | pass/failure | pass->fail / fail->pass vs 15 nm | changed %')
    for r in result:
        print(f"{r['cohort']} | {r['tolerance_nm']} | {r['passing']}/{r['failures']} | "
              f"{r['pass_to_failure_vs_15nm']}/{r['failure_to_pass_vs_15nm']} | {r['changed_pct']:.2f}")
    print('Physical calibration, 4-vs-8 connectivity and overlap-cutoff robustness remain unestablished.')


if __name__ == '__main__':
    main()
