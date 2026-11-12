from pathlib import Path
import json
root = Path(__file__).resolve().parents[2]
project = root / 'GNN_HSD_reproduction'
for rel in ['via_experiment/task_matched_ce_20261029/cohorts.json',
            'via_experiment/task_matched_ce_20261029/runs/GEOM_LR/calibration_predictions.json',
            'via_experiment/ilt_proxy_dataset_20261029/endpoint_labels.json']:
    obj = json.loads((project / rel).read_text(encoding='utf-8'))
    print(rel, 'keys=',list(obj)[:20])
    for k, v in obj.items():
        if 'sensi' in k.lower() or 'uncertain' in k.lower():
            print(k, (str(v)[:1200] if not isinstance(v,list) else 'list length '+str(len(v))))
    if 'endpoint_labels' in rel:
        print(str(obj)[:1000])
rows = [json.loads(line) for line in (project/'via_experiment/aes_expansion_20261029/samples.jsonl').read_text(encoding='utf-8').splitlines()]
gcd = next(r for r in rows if r['design']=='gcd_via1')
print('GCD row:',str(gcd)[:1700])
print('GCD spatial components:',set(r.get('spatial_component') for r in rows if r['design']=='gcd_via1'))
old = json.loads((project/'via_experiment/task_matched_ce_20261029/cohorts.json').read_text(encoding='utf-8'))
reg = {r['id']:r['targets']['nominal'] for r in map(json.loads,(project/'via_experiment/ilt_proxy_dataset_20261029/regression_targets.jsonl').read_text(encoding='utf-8').splitlines())}
for name in ['calibration','GCD_development_review']:
    ids = old[name]
    selected = [i for i in ids if i not in old['uncertain_nominal_ids']]
    print('Old retained',name,len(ids),len(selected))
