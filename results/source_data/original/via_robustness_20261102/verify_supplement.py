"""Independently replay bootstrap distributions with multiplicity weights."""
from pathlib import Path
import csv
import hashlib
import json
import math
import numpy as np

out=Path(__file__).resolve().parent;root=out.parents[1];base=root/'GNN_HSD_reproduction/via_experiment'
data=base/'aes_expansion_20261029';study=base/'aes_data_scale_refit_20261030'
rows={r['id']:r for r in map(json.loads,(data/'samples.jsonl').read_text(encoding='utf-8').splitlines())}
keys=['GEOM_SMALL','GEOM_LARGE']+[f'{m}_s{s}' for m in ['SMALL','LARGE'] for s in [20261003,20261004,20261005]]
draws=np.load(out/'bootstrap_distributions.npz')
checks=0
for ci,cohort in enumerate(['calibration','AES_spatial_review','GCD_development_review']):
    files=[json.loads((study/'runs'/key/(cohort+'_predictions.json')).read_text(encoding='utf-8')) for key in keys]
    ids=files[0]['ids'];y=np.array(files[0]['y'])
    groups=sorted(set(rows[i]['spatial_component'] for i in ids));mapping={g:j for j,g in enumerate(groups)}
    member=np.array([mapping[rows[i]['spatial_component']] for i in ids]);rng=np.random.default_rng(2026110201+ci)
    sort_info=[]
    for obj in files:
        s=np.array(obj['margin64']);order=np.argsort(-s,kind='stable');ends=np.r_[np.flatnonzero(np.diff(s[order])!=0),len(y)-1]
        sort_info.append((s,order,ends))
    for b in range(draws[cohort].shape[0]):
        weights=np.bincount(rng.integers(0,len(groups),len(groups)),minlength=len(groups))[member]
        p=int(weights[y==1].sum());n=int(weights[y==0].sum())
        if not p or not n:
            assert np.isnan(draws[cohort][b]).all();continue
        for j,(s,order,ends) in enumerate(sort_info):
            tp=np.cumsum(weights[order]*y[order]);fp=np.cumsum(weights[order]*(1-y[order]))
            fprs=[]
            for recall in [.95,.98]:
                threshold=s[order[np.searchsorted(tp,math.ceil(recall*p))]]
                fprs.append(100*float(weights[(y==0)&(s>=threshold)].sum()/n))
            t=tp[ends];f=fp[ends];precision=np.divide(t,t+f,out=np.zeros(len(ends),float),where=(t+f)>0)
            ap=float(np.sum(np.diff(np.r_[0.,t/p])*precision))
            assert np.allclose(fprs+[ap],draws[cohort][b,j],rtol=0,atol=2e-12),(cohort,b,j)
            checks+=3
    print('WEIGHTED REPLAY VERIFIED',cohort,flush=True)
manifest=json.loads((out/'source_hashes.json').read_text(encoding='utf-8'))
for rel,h in manifest.items():assert hashlib.sha256((root/rel).read_bytes()).hexdigest()==h
protected=json.loads((base/'paired_data_audit_20261029/protected_artifacts_before.json').read_text(encoding='utf-8'))
for rel,h in protected.items():assert hashlib.sha256((root/'GNN_HSD_reproduction'/rel).read_bytes()).hexdigest()==h
verification={'independent_bootstrap_metric_checks':checks,'source_hashes_unchanged':len(manifest),
 'protected_artifacts_unchanged':len(protected),'training_updates':0,'default_scope':'LAST',
 'method':'Independent fixed-order multiplicity-weighted thresholds/AP versus expanded-index bootstrap'}
(out/'verification.json').write_text(json.dumps(verification,indent=2)+'\n',encoding='utf-8')
print('VERIFIED',verification)
