"""Post hoc uncertainty and label-support analysis of archived model predictions."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import math
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
PROJECT = ROOT / 'GNN_HSD_reproduction'
BASE = PROJECT / 'via_experiment'
STUDY = BASE / 'aes_data_scale_refit_20261030'
DATA = BASE / 'aes_expansion_20261029'
OLD = BASE / 'ilt_proxy_dataset_20261029'
B = 3000
COHORTS = ['calibration', 'AES_spatial_review', 'GCD_development_review']
KEYS = ['GEOM_SMALL','GEOM_LARGE'] + [f'{m}_s{s}' for m in ['SMALL','LARGE'] for s in [20261003,20261004,20261005]]
METHODS = {'GEOM_SMALL':[0], 'GEOM_LARGE':[1], 'SMALL':[2,3,4], 'LARGE':[5,6,7]}
METRICS = ['FPR95_pct', 'FPR98_pct', 'AP']
SOURCES = {}

def read(path):
    raw = path.read_bytes()
    SOURCES[str(path.relative_to(ROOT)).replace('\\','/')] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)

def readlines(path):
    raw = path.read_bytes()
    SOURCES[str(path.relative_to(ROOT)).replace('\\','/')] = hashlib.sha256(raw).hexdigest()
    return [json.loads(s) for s in raw.decode('utf-8').splitlines()]

def save(name, obj):
    (OUT/name).write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')

def table(name, rows):
    with (OUT/name).open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def metrics(y, s):
    positive=np.sort(s[y==1])[::-1]
    fprs=[100*float(np.mean(s[y==0]>=positive[math.ceil(r*len(positive))-1])) for r in [.95,.98]]
    order=np.argsort(-s,kind='stable');yy=y[order];ss=s[order]
    ends=np.r_[np.flatnonzero(np.diff(ss)!=0),len(yy)-1]
    tp=np.cumsum(yy)[ends];recall=tp/len(positive)
    ap=float(np.sum(np.diff(np.r_[0.,recall]) * tp/(ends+1)))
    return np.array(fprs+[ap])

def threshold(y, s):
    return np.sort(s[y==1])[::-1][math.ceil(.98*int(y.sum()))-1]

def op(y, scores, thresholds):
    selected=scores>=np.asarray(thresholds)[:,None]
    return np.stack([100*selected[:,y==1].mean(1),100*selected[:,y==0].mean(1)],axis=1)

def interval(a):
    return np.quantile(a,[.025,.975],axis=0,method='linear')

rows={r['id']:r for r in readlines(DATA/'samples.jsonl')}
cohorts=read(DATA/'active_cohorts.json')
decision=read(STUDY/'AES_decision.json')
summary=read(STUDY/'current_summary.json')
protection=read(BASE/'paired_data_audit_20261029/protected_artifacts_before.json')
for rel,digest in protection.items():assert hashlib.sha256((PROJECT/rel).read_bytes()).hexdigest()==digest

preds={};absolute=[];differences=[];seed_ranges=[];group_info=[];replicates={};indices={};thresholds={}
for ci,cohort in enumerate(COHORTS):
    files=[read(STUDY/'runs'/key/(cohort+'_predictions.json')) for key in KEYS]
    ids=files[0]['ids'];y=np.asarray(files[0]['y'],dtype=int)
    for item in files:assert item['ids']==ids and item['y']==files[0]['y']
    scores=np.asarray([item['margin64'] for item in files],dtype=float)
    assert np.isfinite(scores).all()
    preds[cohort]=(ids,y,scores)
    pools={}
    for j,sample_id in enumerate(ids):
        group=rows[sample_id]['spatial_component'];assert group is not None
        pools.setdefault(group,[]).append(j)
    clusters=[np.array(v,dtype=int) for _,v in sorted(pools.items())]
    rng=np.random.default_rng(2026110201+ci)
    draws=[];takes=[];cutoffs=[]
    original=np.array([metrics(y,s) for s in scores])
    for j,item in enumerate(files):
        expected=[100*item['metrics']['curve']['95']['fpr'],100*item['metrics']['curve']['98']['fpr'],item['metrics']['auprc']]
        assert np.allclose(original[j],expected,atol=1e-12,rtol=0)
    for b in range(B):
        take=np.concatenate([clusters[k] for k in rng.integers(len(clusters),size=len(clusters))])
        yy=y[take]
        if np.unique(yy).size!=2:
            draws.append(np.full((8,3),np.nan));takes.append(None);cutoffs.append(np.full(8,np.nan));continue
        draws.append(np.array([metrics(yy,s[take]) for s in scores]))
        takes.append(take)
        cutoffs.append(np.array([threshold(yy,s[take]) for s in scores]))
    draws=np.array(draws);cutoffs=np.array(cutoffs);valid=np.isfinite(draws).all((1,2))
    assert valid.mean()>=.95
    replicates[cohort]=draws;indices[cohort]=takes;thresholds[cohort]=cutoffs
    group_info.append({'cohort':cohort,'windows':len(ids),'positive':int(y.sum()),'negative':int((y==0).sum()),
                       'resampling_units':len(clusters),'minimum_cluster_size':min(map(len,clusters)),
                       'maximum_cluster_size':max(map(len,clusters)),'valid_replicates':int(valid.sum()),
                       'skipped_replicates':int((~valid).sum()),'rng_seed':2026110201+ci,
                       'unit_definition':'archived 16x16 source-index block' if ci==2 else 'archived merged spatial component'})
    for method,which in METHODS.items():
        estimate=original[which].mean(0);distribution=draws[valid][:,which].mean(1);bounds=interval(distribution)
        for k,metric in enumerate(METRICS):
            absolute.append({'cohort':cohort,'method':method,'metric':metric,'estimate':estimate[k],
                             'ci95_low':bounds[0,k],'ci95_high':bounds[1,k],
                             'seed_min':original[which,k].min(),'seed_max':original[which,k].max(),
                             'n_seeds':len(which),'n_resampling_units':len(clusters)})
            src=summary['method_means'][method][cohort][{'FPR95_pct':'fpr95','FPR98_pct':'fpr98','AP':'AP'}[metric]]
            assert abs(estimate[k]-src*(100 if 'pct' in metric else 1))<1e-10
    for reference in ['SMALL','GEOM_LARGE']:
        estimate=original[METHODS['LARGE']].mean(0)-original[METHODS[reference]].mean(0)
        delta=draws[valid][:,METHODS['LARGE']].mean(1)-draws[valid][:,METHODS[reference]].mean(1)
        bounds=interval(delta)
        for k,metric in enumerate(METRICS):
            differences.append({'cohort':cohort,'comparison':'LARGE_minus_'+reference,'metric':metric,
                                'estimate':estimate[k],'ci95_low':bounds[0,k],'ci95_high':bounds[1,k],
                                'n_resampling_units':len(clusters),'valid_replicates':int(valid.sum())})
        paired=original[METHODS['LARGE']]-original[METHODS[reference]]
        for j,seed in enumerate([20261003,20261004,20261005]):
            for k,metric in enumerate(METRICS):
                seed_ranges.append({'cohort':cohort,'reference':reference,'seed':seed,'metric':metric,'difference':paired[j,k]})
    print('BOOTSTRAP',cohort,group_info[-1],flush=True)

ids,y,scores=preds['GCD_development_review']
locked=np.array([decision['thresholds95_98'][key]['98'] for key in KEYS])
original_op=op(y,scores,locked)
fixed_dist=[];two_stage=[]
for b,take in enumerate(indices['GCD_development_review']):
    if take is None:continue
    yy=y[take];ss=scores[:,take]
    fixed_dist.append(op(yy,ss,locked))
    if np.isfinite(thresholds['calibration'][b]).all():two_stage.append(op(yy,ss,thresholds['calibration'][b]))
locked_rows=[]
for scope,distribution in [('GCD_resampling_threshold_fixed',np.array(fixed_dist)),('AES_calibration_plus_GCD_resampling',np.array(two_stage))]:
    bounds=interval(distribution)
    for j,key in enumerate(KEYS):
        for k,metric in enumerate(['recall_pct','FPR_pct']):
            locked_rows.append({'configuration':key,'uncertainty_scope':scope,'metric':metric,
                                'estimate':original_op[j,k],'ci95_low':bounds[0,j,k],
                                'ci95_high':bounds[1,j,k],'valid_replicates':len(distribution)})

oldmetrics={r['id']:r['targets']['nominal'] for r in readlines(OLD/'regression_targets.jsonl')}
boundary={i:obj['symmetric_boundary_Linf_max_nm'] for i,obj in oldmetrics.items()}
# Reuse new cached optical metrics; no simulator is invoked.
cache_count=0
for path in sorted((DATA/'label_cache').glob('*.json')):
    item=read(path)
    if item.get('quality_pass'):
        boundary[item['id']]=item['metrics']['symmetric_boundary_Linf_max_nm']
    cache_count+=1
oldcohorts=read(BASE/'task_matched_ce_20261029/cohorts.json')
screen=read(BASE/'task_matched_ce_20261029/label_uncertainty_screen.json')
conflicts=read(BASE/'task_matched_ce_20261029/label_uncertainty_verification.json')
assert conflicts['label_conflict_groups']==0 and conflicts['printed_variant_groups_checked']==15
assert len(screen['printed_variant_groups'])==15
counts=[];sensitive_metrics=[]
for phase,names in [('historical',['calibration','GCD_development_review']),('current',COHORTS)]:
    for cohort in names:
        if phase=='historical':
            obj=read(BASE/'task_matched_ce_20261029/runs/GEOM_LR'/(cohort+'_predictions.json'))
            ids=obj['ids'];yy=np.array(obj['y'])
        else:ids,yy,_=preds[cohort]
        assert set(ids).issubset(boundary)
        exclude=np.array([boundary[i] is not None and abs(boundary[i]-15)<=1 for i in ids])
        selected=~exclude;kept=yy[selected]
        a=int(kept.sum());b=int((kept==0).sum());eligible=min(a,b)>=20
        counts.append({'phase':phase,'cohort':cohort,'n_full':len(ids),'excluded':int(exclude.sum()),
                       'retained_failures':a,'retained_passes':b,'eligible':eligible,
                       'excluded_passes':int(np.sum(exclude & (yy==0))),
                       'full_passes':int(np.sum(yy==0))})
        if phase=='historical':
            assert a==obj['noncritical_sensitivity']['counts']['1'] and b==obj['noncritical_sensitivity']['counts']['0']
            assert eligible==obj['noncritical_sensitivity']['eligible']
            assert set(i for i,e in zip(ids,exclude) if e)==set(ids)&set(oldcohorts['uncertain_nominal_ids'])
        else:
            for j,key in enumerate(KEYS):
                v=metrics(kept,preds[cohort][2][j,selected]) if eligible else [None]*3
                sensitive_metrics.append({'cohort':cohort,'configuration':key,'eligible':eligible,
                                          **{name:value for name,value in zip(METRICS,v)}})
endpoint=read(OLD/'endpoint_labels.json');corner_counts=[]
for prefix in ['aes_via1','gcd_via1']:
    subset={i:v for i,v in endpoint.items() if i.startswith('ViaSet/'+prefix+'__')}
    for name in ['nominal','maximum','minimum','any_corner_failure']:
        values=[v[name] for v in subset.values()]
        corner_counts.append({'historical_design':prefix,'endpoint':name,'n':len(values),
                              'failures':sum(values),'passes':len(values)-sum(values),
                              'changed_from_nominal':sum(v[name]!=v['nominal'] for v in subset.values())})

table('main_absolute_intervals.csv',absolute);table('paired_differences.csv',differences)
table('all_seed_differences.csv',seed_ranges);table('locked_point_intervals.csv',locked_rows)
table('label_sensitivity_counts.csv',counts);table('label_sensitivity_metrics.csv',sensitive_metrics)
table('historical_corner_counts.csv',corner_counts);table('bootstrap_units.csv',group_info)
np.savez_compressed(OUT/'bootstrap_distributions.npz',**{c:a for c,a in replicates.items()})
save('results.json',{'analysis':'post_hoc_conditional_uncertainty_and_archived_label_sensitivity',
                    'replicates':B,'cohorts':group_info,'label_sensitivity':counts,
                    'printed_variant_groups':15,'same_target_label_conflicts':0,
                    'native_label_cache_records_read':cache_count,
                    'main_FPR98_differences':[r for r in differences if r['metric']=='FPR98_pct'],
                    'independent_designs':2,'new_training_updates':0,'default_scope':'LAST',
                    'strict_calibration_gate_changed':False})
save('source_hashes.json',SOURCES)
for row in differences:
    if row['metric']=='FPR98_pct':print('FPR98',row,flush=True)
for row in counts:print('LABEL SUPPORT',row,flush=True)
