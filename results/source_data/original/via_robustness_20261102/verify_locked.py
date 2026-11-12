"""Independently validate fixed- and two-stage operating-point intervals."""
from pathlib import Path
import csv
import json
import math
import numpy as np
out=Path(__file__).resolve().parent;root=out.parents[1];base=root/'GNN_HSD_reproduction/via_experiment'
study=base/'aes_data_scale_refit_20261030'
rows={r['id']:r for r in map(json.loads,(base/'aes_expansion_20261029/samples.jsonl').read_text(encoding='utf-8').splitlines())}
keys=['GEOM_SMALL','GEOM_LARGE']+[f'{m}_s{s}' for m in ['SMALL','LARGE'] for s in [20261003,20261004,20261005]]
inputs={}
for cohort,seed in [('calibration',2026110201),('GCD_development_review',2026110203)]:
    files=[json.loads((study/'runs'/k/(cohort+'_predictions.json')).read_text(encoding='utf-8')) for k in keys]
    y=np.array(files[0]['y']);scores=np.array([f['margin64'] for f in files]);ids=files[0]['ids']
    groups=sorted(set(rows[i]['spatial_component'] for i in ids));lookup={g:j for j,g in enumerate(groups)}
    member=np.array([lookup[rows[i]['spatial_component']] for i in ids]);rng=np.random.default_rng(seed)
    weights=np.array([np.bincount(rng.integers(0,len(groups),len(groups)),minlength=len(groups))[member] for b in range(3000)])
    inputs[cohort]=(y,scores,weights)
cal_y,cal_s,cal_w=inputs['calibration'];y,scores,weights=inputs['GCD_development_review']
decision=json.loads((study/'AES_decision.json').read_text(encoding='utf-8'))
cutoffs=np.array([decision['thresholds95_98'][k]['98'] for k in keys])
recal=np.empty((3000,8))
for j,s in enumerate(cal_s):
    order=np.argsort(-s,kind='stable')
    positive=np.cumsum(cal_w[:,order]*cal_y[order],axis=1)
    ranks=np.ceil(.98*positive[:,-1]).astype(int)
    positions=np.argmax(positive>=ranks[:,None],axis=1)
    recal[:,j]=s[order[positions]]
values={}
for scope,cuts in [('GCD_resampling_threshold_fixed',np.broadcast_to(cutoffs,(3000,8))),('AES_calibration_plus_GCD_resampling',recal)]:
    distribution=np.empty((3000,8,2))
    for j,s in enumerate(scores):
        selected=s[None,:]>=cuts[:,j,None]
        distribution[:,j,0]=100*np.sum(weights[:,y==1]*selected[:,y==1],axis=1)/np.sum(weights[:,y==1],axis=1)
        distribution[:,j,1]=100*np.sum(weights[:,y==0]*selected[:,y==0],axis=1)/np.sum(weights[:,y==0],axis=1)
    values[scope]=np.quantile(distribution,[.025,.975],axis=0)
checks=0
with (out/'locked_point_intervals.csv').open(encoding='utf-8') as f:
    for row in csv.DictReader(f):
        j=keys.index(row['configuration']);k=['recall_pct','FPR_pct'].index(row['metric'])
        expected=values[row['uncertainty_scope']][:,j,k]
        assert np.allclose(expected,[float(row['ci95_low']),float(row['ci95_high'])],atol=2e-12,rtol=0)
        classmask=y==(1 if k==0 else 0)
        point=100*np.mean(scores[j,classmask]>=cutoffs[j])
        assert abs(point-float(row['estimate']))<1e-12
        checks+=3
v=json.loads((out/'verification.json').read_text(encoding='utf-8'))
v['independent_locked_interval_field_checks']=checks
(out/'verification.json').write_text(json.dumps(v,indent=2)+'\n',encoding='utf-8')
print('LOCKED INTERVALS VERIFIED:',checks,'point/interval field checks; original thresholds retained.')
