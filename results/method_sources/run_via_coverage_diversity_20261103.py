"""Fixed-count geometry selection and class-specific exposure controls; isolated outputs."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.prepare_via_ilt_proxy import read,write,sha,fp
OUT=ROOT/'via_experiment/coverage_diversity_20261103'
DATA=ROOT/'via_experiment/aes_expansion_20261029'
PRIOR=ROOT/'via_experiment/aes_data_scale_refit_20261030'
SEEDS=(20261003,20261004,20261005)
NEW_ARMS=('C1_COMPACT','C2_DIVERSE','E_SMALL','E_LARGE')

def event(name,detail):
    path=OUT/'events.jsonl'
    rows=[json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    obj={'name':name,'utc':datetime.now(timezone.utc).isoformat(),
         'previous':rows[-1]['fingerprint'] if rows else None,'detail':detail}
    obj['fingerprint']=fp(obj)
    with path.open('a',encoding='utf-8') as f:f.write(json.dumps(obj,separators=(',',':'))+'\n')

def protect():
    values=read(ROOT/'via_experiment/paired_data_audit_20261029/protected_artifacts_before.json')
    for rel,h in values.items():assert sha(ROOT/rel.replace('\\','/'))==h,rel
    return len(values)

def feature_family(name):
    if name.startswith(('equivalent_size','rectangle_aspect')):return 'size'
    if name.startswith(('nearest_gap','nearest_diagonal')):return 'local_gap'
    if name.startswith('pair_center_distance'):return 'pair_distribution'
    if name.startswith(('g3_degree','isolated_fraction','nearest_edge_coverage')):return 'graph'
    if name.startswith(('node_context','node_max_context')):return 'directional_context'
    return 'window_geometry'

def prepare():
    import numpy as np
    import tools.run_aes_data_scale as base
    from tools.run_ilt_proxy_ce_baselines import descriptor_matrix
    assert not (OUT/'plan.json').exists(),'Use the sealed prepare result, do not reselect'
    OUT.mkdir(parents=True,exist_ok=True)
    bank=base.Bank();cohorts=read(DATA/'active_cohorts.json');fit=sorted(cohorts['fit'])
    assert len(fit)==2541 and len(cohorts['small_fit'])==822
    assert Counter(bank.labels[i] for i in cohorts['small_fit'])=={1:705,0:117}
    assert read(PRIOR/'verification.json')['status']=='verified';protect()
    x,names=descriptor_matrix(fit,bank)
    # All transformation parameters and distances use FIT targets only.
    center=np.median(x,axis=0);sd=x.std(0);iqr=np.quantile(x,.75,axis=0)-np.quantile(x,.25,axis=0)
    active=sd>1e-12;scale=np.where(iqr>1e-12,iqr,np.where(active,sd,1.))
    z=np.clip((x-center)/scale,-5,5)[:,active]
    active_names=[n for n,a in zip(names,active) if a]
    family_counts=Counter(feature_family(n) for n in active_names)
    weights=np.array([1/math.sqrt(family_counts[feature_family(n)]) for n in active_names])
    z*=weights
    sq=np.maximum(np.sum(z*z,axis=1)[:,None]+np.sum(z*z,axis=1)[None,:]-2*z@z.T,0.)
    np.fill_diagonal(sq,0.)
    selected={arm:[] for arm in ('C1_COMPACT','C2_DIVERSE')};selection_records=[]
    for label,number in [(0,117),(1,705)]:
        pool=np.array([k for k,i in enumerate(fit) if bank.labels[i]==label]);d=sq[np.ix_(pool,pool)]
        medoid=int(np.argmin(d.mean(1)))
        compact=np.argsort(d[medoid],kind='stable')[:number]
        chosen=[medoid];nearest=d[medoid].copy();nearest[chosen]=-1.
        for _ in range(number-1):
            j=int(np.argmax(nearest));chosen.append(j);nearest=np.minimum(nearest,d[j]);nearest[chosen]=-1.
        for arm,indices in [('C1_COMPACT',compact),('C2_DIVERSE',np.array(chosen))]:
            selected[arm].extend(fit[int(k)] for k in pool[indices])
            subset=d[np.ix_(indices,indices)];pairs=np.sqrt(subset[np.triu_indices(len(indices),1)])
            cover=np.sqrt(d[:,indices].min(1))
            selection_records.append({'arm':arm,'label':label,'selected':number,'pool':len(pool),
                                      'pairwise_mean':float(pairs.mean()),'pairwise_median':float(np.median(pairs)),
                                      'pool_to_subset_mean':float(cover.mean()),'pool_to_subset_p95':float(np.quantile(cover,.95)),
                                      'pool_to_subset_max':float(cover.max()),'medoid_id':fit[int(pool[medoid])]})
        compact_stats=selection_records[-2];diverse_stats=selection_records[-1]
        assert diverse_stats['pairwise_mean']>compact_stats['pairwise_mean']
        assert diverse_stats['pool_to_subset_mean']<compact_stats['pool_to_subset_mean']
    for arm in selected:
        selected[arm]=sorted(selected[arm]);assert len(selected[arm])==len(set(selected[arm]))==822
        assert Counter(bank.labels[i] for i in selected[arm])=={0:117,1:705}
    selected.update({'A_SMALL':cohorts['small_fit'],'B_LARGE':cohorts['fit'],
                     'E_SMALL':cohorts['small_fit'],'E_LARGE':cohorts['fit']})
    write(OUT/'subsets.json',selected);write(OUT/'geometry_selection_audit.json',selection_records)
    np.savez_compressed(OUT/'fit_descriptors.npz',ids=np.array(fit),raw=x,names=np.array(names),
                        center=center,scale=scale,active=active,transformed=z,family_weights=weights)
    sources=['tools/run_via_coverage_diversity_20261103.py','tools/verify_via_coverage_diversity_20261103.py',
             'tools/run_aes_data_scale.py','tools/run_ilt_proxy_fpr_round2.py',
             'tools/run_ilt_proxy_ce_baselines.py','src/via/ilt_proxy_ce.py','src/via/error_geometry.py',
             'src/via/local_topology.py','src/via/ilt_proxy_evaluation.py','tools/evaluate_ilt_proxy_frozen_baseline.py',
             'tools/run_via_deterministic_round.py']
    old={}
    for arm in ['SMALL','LARGE']:
        for seed in SEEDS:
            for name in ['summary.json','final.pt','calibration_predictions.json','AES_spatial_review_predictions.json','GCD_development_review_predictions.json']:
                p=PRIOR/'runs'/f'{arm}_s{seed}'/name;old[str(p.relative_to(ROOT))]=sha(p)
    plan={'schema':'geometry-diversity-and-exposure-v1','created_utc':datetime.now(timezone.utc).isoformat(),
      'authorization':'User prioritizes fixed-count compact/diverse geometry controls and per-sample exposure-matched SMALL/LARGE controls.',
      'scope':'New isolated development experiment; existing labels, original splits/weights and LAST policy read-only.',
      'historical_exposure':'A/B/calibration/AES review/GCD scores already known. This is a new frozen prospective comparison within exposed development domains, not an independent test.',
      'arms':{'A_SMALL':{'n':822,'steps':600,'new_training':False},'B_LARGE':{'n':2541,'steps':600,'new_training':False},
              'C1_COMPACT':{'n':822,'steps':600,'class_counts':{'0':117,'1':705}},
              'C2_DIVERSE':{'n':822,'steps':600,'class_counts':{'0':117,'1':705}},
              'E_SMALL':{'n':822,'steps':598,'class_exposures':{'0':164,'1':27},'presentations':38223},
              'E_LARGE':{'n':2541,'steps':1905,'class_exposures':{'0':164,'1':27},'presentations':121900}},
      'geometry':'FIT-only existing target/graph D4-invariant geometry summaries; robust median/IQR scaling, SD fallback, clip +/-5, six equal-weight feature families. C1 nearest to class medoid; C2 deterministic farthest-first from same medoid. Fixed class counts. No evaluation geometries/scores, optical distance, hard flags or predictions in selection.',
      'selection_scope':'One deterministic subset per strategy, three initialization seeds; seed repeats do not measure subset-selection uncertainty. Geometry-summary diversity is operational, not a unique causal scalar.',
      'C_training':'Original REG_CE four-layer G3/N4,dropout.25,Adam lr.001 wd.02,CE,32negative+32positive replacement samples,600updates,LR drops at300/450 by.3. Match original A initial/RNG/class-rank sampling patterns.',
      'exposure_training':'Both E arms use the same NEW sampler: per-class complete shuffled cycles,27 visits per positive and164 per negative. Merge class streams into <=64 windows per step with cumulative class quotas. Average positive/negative CE means with weight .5 each to preserve balanced objective. E arms are compared to each other; direct E-vs-A/B changes sampler as well as exposure. LR drops at ceil(.5*T)/ceil(.75*T); batch sizes/composition vary slightly and are reported.',
      'exposure_scope':'Exactly matched within-class individual presentation counts, not same gradients, optimization path or compute. Pos/negative base expected exposures are rounded down from original SMALL600. Original A/B exposures are reported from actual draw histories.',
      'seeds':list(SEEDS),'new_fits':12,'new_effective_update_budget':11109,
      'physical_update_upper_bound':11397,'recovery':'25-step atomic checkpoints; at most one interrupted resume/run,<=24 lost updates/run explicitly counted conservatively. Stop rather than silently extend budget.',
      'evaluation':'No early stopping/checkpoint or method/seed selection. Complete all fixed fits before AES calibration decision/thresholds. Lock every 95/98 threshold and protocol report before unified AES spatial/GCD inference. GCD development only, no adaptation; no new-design scores.',
      'primary_contrasts':['C2_DIVERSE minus C1_COMPACT at fixed822/600','E_LARGE minus E_SMALL at class-specific exposure match'],
      'secondary_contrasts':['C1/C2 vs A_SMALL','B_LARGE vs A_SMALL reused600step comparison','E_LARGE vs B_LARGE descriptive sampler/compute change'],
      'metrics':'FPR98 primary;FPR95,stepwise AP,predefined hard recall,actual recall/FPR under locked AES98. Report all3seed values/mean and1000 paired archived-group bootstrap intervals,pointwise conditional on fixed fits/seeds/designs.',
      'interpretation':'No additive causal decomposition. Fixed-count selection comparison changes geometric composition; A/B pool size also changes repetition; exposure contrast changes optimizer-step budget and cannot identify a compute-free coverage effect.',
      'default_scope':'LAST','data_sha256':{n:sha(DATA/n) for n in ['samples.jsonl','active_cohorts.json','nominal_g3_w0_graphs.npz','data_manifest.json']},
      'subset_sha256':sha(OUT/'subsets.json'),'geometry_audit_sha256':sha(OUT/'geometry_selection_audit.json'),
      'geometry_cache_sha256':sha(OUT/'fit_descriptors.npz'),
      'implementation_sha256':{n:sha(ROOT/n) for n in sources},'inherited_artifact_sha256':old}
    plan['fingerprint']=fp(plan);write(OUT/'plan.json',plan)
    snapshot=OUT/'protocol_sources';snapshot.mkdir(exist_ok=True)
    import shutil
    for name in sources:shutil.copy2(ROOT/name,snapshot/Path(name).name)
    event('protocol_and_geometry_subsets_locked',{'fingerprint':plan['fingerprint']})
    print('SEALED',plan['fingerprint'],flush=True)
    print('GEOMETRY AUDIT',selection_records,flush=True)

def locked():
    p=read(OUT/'plan.json');assert fp({k:v for k,v in p.items() if k!='fingerprint'})==p['fingerprint']
    replacements={}
    if (OUT/'technical_amendment.json').exists():
        a=read(OUT/'technical_amendment.json')
        assert a['plan_fingerprint']==p['fingerprint'] and fp({k:v for k,v in a.items() if k!='fingerprint'})==a['fingerprint']
        for n,change in a['source_changes'].items():
            assert change['before']==p['implementation_sha256'][n]
            assert sha(OUT/'protocol_sources'/Path(n).name)==change['before']
            replacements[n]=change['after']
    for n,h in p['implementation_sha256'].items():assert sha(ROOT/n)==replacements.get(n,h),n
    for n,h in p['data_sha256'].items():assert sha(DATA/n)==h,n
    for n,h in p['inherited_artifact_sha256'].items():assert sha(ROOT/n)==h,n
    assert sha(OUT/'subsets.json')==p['subset_sha256']
    assert sha(OUT/'geometry_selection_audit.json')==p['geometry_audit_sha256']
    assert sha(OUT/'fit_descriptors.npz')==p['geometry_cache_sha256'];protect();return p

def draws_for(arm,seed,subsets,labels):
    import numpy as np
    from src.via.ilt_proxy_ce import ordered_draws
    ids=subsets[arm]
    if not arm.startswith('E_'):return ordered_draws(ids,labels,seed,600,64)
    rng=np.random.default_rng(seed);streams={}
    for value,repeat in [(0,164),(1,27)]:
        pool=sorted(i for i in ids if labels[i]==value)
        streams[value]=np.concatenate([rng.permutation(pool) for _ in range(repeat)]).tolist()
    total=sum(map(len,streams.values()));positive=len(streams[1]);draws=[];cursor={0:0,1:0};seen=0
    while seen<total:
        count=min(64,total-seen);p=(seen+count)*positive//total-seen*positive//total;n=count-p
        batch=streams[0][cursor[0]:cursor[0]+n]+streams[1][cursor[1]:cursor[1]+p]
        cursor[0]+=n;cursor[1]+=p;draws.append(np.array(batch)[rng.permutation(count)].tolist());seen+=count
    assert cursor=={k:len(v) for k,v in streams.items()}
    return draws

def draw_audit(draws,ids,labels):
    import numpy as np
    visits=Counter(i for batch in draws for i in batch)
    result={'steps':len(draws),'presentations':sum(visits.values()),'unique_visited':len(visits),'classes':{},
            'batch_size_range':[min(map(len,draws)),max(map(len,draws))]}
    for value in [0,1]:
        count=np.array([visits[i] for i in ids if labels[i]==value])
        result['classes'][str(value)]={'n':len(count),'min':int(count.min()),'mean':float(count.mean()),'max':int(count.max()),'sd':float(count.std()),'unvisited':int((count==0).sum()),'presentations':int(count.sum())}
    return result

def preflight():
    import numpy as np
    import torch
    import tools.run_aes_data_scale as base
    from tools.run_ilt_proxy_fpr_round2 import build_model
    from tools.evaluate_ilt_proxy_frozen_baseline import state_hash
    from tools.run_ilt_proxy_ce_baselines import predict
    from tools.run_via_deterministic_round import strict_settings
    p=locked();strict_settings();bank=base.Bank();subsets=read(OUT/'subsets.json');cohorts=read(DATA/'active_cohorts.json')
    audit={};rank_hashes={}
    for arm in ['A_SMALL','B_LARGE',*NEW_ARMS]:
        audit[arm]={}
        for seed in SEEDS:
            draws=draws_for(arm,seed,subsets,bank.labels)
            assert len(draws)==p['arms'][arm]['steps'];audit[arm][str(seed)]=draw_audit(draws,subsets[arm],bank.labels)
            if arm in ['A_SMALL','C1_COMPACT','C2_DIVERSE']:
                pools={v:[i for i in subsets[arm] if bank.labels[i]==v] for v in [0,1]}
                rank={i:(v,j) for v,pool in pools.items() for j,i in enumerate(pool)}
                rank_hashes[arm,seed]=fp([[rank[i] for i in batch] for batch in draws])
        if arm.startswith('E_'):
            for item in audit[arm].values():
                for value,repeats in [('0',164),('1',27)]:assert item['classes'][value]['min']==item['classes'][value]['max']==repeats
    for seed in SEEDS:
        assert len(set(rank_hashes[a,seed] for a in ['A_SMALL','C1_COMPACT','C2_DIVERSE']))==1
        model=build_model(seed,'cuda');initial=state_hash(model.state_dict())
        for arm in ['SMALL','LARGE']:
            directory=PRIOR/'runs'/f'{arm}_s{seed}';s=read(directory/'summary.json')
            assert initial==s['initial_state_sha256']
            inherited_draws=draws_for('A_SMALL' if arm=='SMALL' else 'B_LARGE',seed,subsets,bank.labels)
            assert fp(inherited_draws)==s['draws_fingerprint']
            model.load_state_dict(torch.load(directory/'final.pt',map_location='cpu',weights_only=True)['state_dict'])
            logits,_=predict(model,cohorts['calibration'],bank,'cuda')
            old=read(directory/'calibration_predictions.json')
            assert np.array_equal(np.asarray(logits),np.asarray(old['logits32'])),(arm,seed)
        del model
    write(OUT/'sampling_audit.json',audit)
    write(OUT/'preflight.json',{'plan_fingerprint':p['fingerprint'],'CUDA':torch.cuda.get_device_name(0),
          'torch':torch.__version__,'bitwise_baseline_calibration_replays':6,'shared_class_rank_draws_A_C1_C2':True,
          'exact_class_exposure_verified':True,'new_optimizer_updates':0})
    event('preflight_passed',{'old_baseline_bitwise_replays':6,'optimizer_updates':0})
    print('PREFLIGHT PASS: old6model bitwise replays;C1/C2/A rankdraws equal;exactE class exposure.',flush=True)
    print('SAMPLING AUDIT',audit,flush=True)

def record(ids,model,bank):
    import numpy as np
    from tools.run_ilt_proxy_ce_baselines import predict
    from src.via.ilt_proxy_evaluation import metrics
    logits,_=predict(model,ids,bank,'cuda');s=np.asarray(logits,dtype=float)[:,1]-np.asarray(logits,dtype=float)[:,0]
    y=[bank.labels[i] for i in ids];hard=[bank.rows[i]['hard'] for i in ids]
    return {'ids':ids,'y':y,'hard_mask':hard,'logits32':np.asarray(logits).tolist(),'margin64':s.tolist(),'metrics':metrics(y,s,hard)}

def train_one(arm,seed,bank,subsets,cohorts,plan):
    import torch
    from torch.nn import functional as F
    from tools.run_ilt_proxy_fpr_round2 import build_model
    from tools.evaluate_ilt_proxy_frozen_baseline import state_hash
    from src.via.ilt_proxy_ce import bn_counters
    directory=OUT/'runs'/f'{arm}_s{seed}';directory.mkdir(parents=True,exist_ok=True)
    if (directory/'summary.json').exists():return
    draws=draws_for(arm,seed,subsets,bank.labels);steps=len(draws)
    model=build_model(seed,'cuda');initial=state_hash(model.state_dict())
    assert initial==read(PRIOR/'runs'/f'SMALL_s{seed}'/'summary.json')['initial_state_sha256']
    optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.02)
    milestones=[math.ceil(.5*steps),math.ceil(.75*steps)]
    scheduler=torch.optim.lr_scheduler.MultiStepLR(optimizer,milestones=milestones,gamma=.3)
    torch.manual_seed(seed+20000);torch.cuda.manual_seed_all(seed+20000)
    start=0;elapsed=0.;resumes=0;history=[];latest=directory/'latest.pt'
    if latest.exists():
        saved=torch.load(latest,map_location='cpu',weights_only=True)
        assert saved['plan_fingerprint']==plan['fingerprint'] and saved['draws_fingerprint']==fp(draws)
        resumes=saved.get('resumes',0)+1;assert resumes<=1,'Recovery budget exhausted'
        model.load_state_dict(saved['state_dict']);optimizer.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler'])
        for state in optimizer.state.values():
            for k,v in state.items():
                if torch.is_tensor(v):state[k]=v.to('cuda')
        torch.set_rng_state(saved['cpu_rng']);torch.cuda.set_rng_state_all(saved['cuda_rng'])
        start=saved['step'];elapsed=saved['elapsed'];history=saved['history']
        event('run_resume',{'arm':arm,'seed':seed,'from_step':start,'discarded_updates_upper_bound':24})
    tick=time.monotonic();sum_loss=0.;seen=0
    for step in range(start,steps):
        model.train();optimizer.zero_grad(set_to_none=True);batch=bank.batch(draws[step],'cuda');y=batch.y.reshape(-1)
        logits=model(batch)
        if arm.startswith('E_'):
            assert bool((y==0).any()) and bool((y==1).any())
            per=F.cross_entropy(logits,y,reduction='none');loss=.5*(per[y==0].mean()+per[y==1].mean())
        else:loss=F.cross_entropy(logits,y)
        assert torch.isfinite(loss);loss.backward()
        assert all(v.grad is None or bool(torch.isfinite(v.grad).all()) for v in model.parameters())
        optimizer.step();scheduler.step();sum_loss+=float(loss.detach());seen+=1
        if (step+1)%25==0 or step+1==steps:
            if (step+1)%100==0 or step+1==steps:
                row={'step':step+1,'mean_loss':sum_loss/seen,'elapsed_seconds':elapsed+time.monotonic()-tick}
                history.append(row);print(f'{arm}_s{seed} {step+1}/{steps} loss={row["mean_loss"]:.5f}',flush=True);sum_loss=0.;seen=0
            checkpoint={'state_dict':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
              'step':step+1,'plan_fingerprint':plan['fingerprint'],'draws_fingerprint':fp(draws),
              'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),
              'elapsed':elapsed+time.monotonic()-tick,'resumes':resumes,'history':history}
            temp=directory/'latest.tmp';torch.save(checkpoint,temp);os.replace(temp,latest)
    torch.cuda.synchronize();seconds=elapsed+time.monotonic()-tick
    torch.save({'state_dict':model.state_dict(),'seed':seed,'steps':steps,'arm':arm,'plan_fingerprint':plan['fingerprint']},directory/'final.pt')
    prediction=record(cohorts['calibration'],model,bank);write(directory/'calibration_predictions.json',prediction)
    write(directory/'summary.json',{'arm':arm,'seed':seed,'optimizer_updates':steps,'seconds':seconds,
      'initial_state_sha256':initial,'final_state_sha256':state_hash(model.state_dict()),'draws_fingerprint':fp(draws),
      'sampling':draw_audit(draws,subsets[arm],bank.labels),'LR_milestones':milestones,'BN_final':bn_counters(model),
      'checkpoint_sha256':sha(directory/'final.pt'),'resumes':resumes,'discarded_updates_upper_bound':resumes*24,
      'balanced_class_mean_loss':arm.startswith('E_'),'calibration':prediction['metrics']})
    event('run_completed',{'arm':arm,'seed':seed,'steps':steps,'seconds':seconds})
    del model;torch.cuda.empty_cache()

def train():
    import torch
    import tools.run_aes_data_scale as base
    from tools.run_via_deterministic_round import strict_settings
    p=locked();assert read(OUT/'preflight.json')['plan_fingerprint']==p['fingerprint'];strict_settings()
    bank=base.Bank();subsets=read(OUT/'subsets.json');cohorts=read(DATA/'active_cohorts.json')
    for arm in NEW_ARMS:
        for seed in SEEDS:train_one(arm,seed,bank,subsets,cohorts,p)
    summaries=[read(OUT/'runs'/f'{a}_s{s}'/'summary.json') for a in NEW_ARMS for s in SEEDS]
    effective=sum(s['optimizer_updates'] for s in summaries);upper=effective+sum(s['discarded_updates_upper_bound'] for s in summaries)
    assert effective==p['new_effective_update_budget'] and upper<=p['physical_update_upper_bound']
    accounting={'new_fits':12,'new_effective_updates':effective,'physical_updates_upper_bound':upper,
                'inherited_models':6,'inherited_updates_not_reexecuted':3600,'default_scope':'LAST'}
    write(OUT/'training_accounting.json',accounting);event('all_fits_completed',accounting);locked()
    print('ALL TRAINING COMPLETE',accounting,flush=True)

def evaluation():
    import torch
    import tools.run_aes_data_scale as base
    from tools.run_ilt_proxy_fpr_round2 import build_model
    from tools.run_via_deterministic_round import strict_settings
    p=locked();read(OUT/'training_accounting.json');strict_settings();cohorts=read(DATA/'active_cohorts.json')
    keys=[f'{a}_s{s}' for a in ['A_SMALL','B_LARGE',*NEW_ARMS] for s in SEEDS]
    cuts={};calibration={}
    for key in keys:
        if key.startswith(('A_','B_')):
            arm='SMALL' if key.startswith('A_') else 'LARGE';seed=key.split('_s')[1]
            pred=read(PRIOR/'runs'/f'{arm}_s{seed}'/'calibration_predictions.json')
        else:pred=read(OUT/'runs'/key/'calibration_predictions.json')
        calibration[key]=pred['metrics'];cuts[key]={r:v['threshold_margin'] for r,v in pred['metrics']['curve'].items()}
    report={'plan_fingerprint':p['fingerprint'],'all_seeds_retained':True,'thresholds95_98':cuts,
            'calibration_metrics':calibration,'automatic_promotion':False,'default_scope':'LAST'}
    if (OUT/'calibration_locked.json').exists():assert read(OUT/'calibration_locked.json')==report
    else:write(OUT/'calibration_locked.json',report);event('calibration_report_thresholds_locked',{'sha256':sha(OUT/'calibration_locked.json')})
    bank=base.Bank()
    for arm in NEW_ARMS:
        for seed in SEEDS:
            key=f'{arm}_s{seed}';directory=OUT/'runs'/key
            model=build_model(seed,'cuda');model.load_state_dict(torch.load(directory/'final.pt',map_location='cpu',weights_only=True)['state_dict'])
            for domain in ['AES_spatial_review','GCD_development_review']:
                path=directory/(domain+'_predictions.json')
                if path.exists():continue
                pred=record(cohorts[domain],model,bank)
                import numpy as np
                y=np.array(pred['y']);s=np.array(pred['margin64']);hard=np.array(pred['hard_mask'])
                pred['AES_calibration_locked_points']={r:{'threshold':t,'recall':float((s[y==1]>=t).mean()),'fpr':float((s[y==0]>=t).mean()),'hard_recall':float((s[hard]>=t).mean())} for r,t in cuts[key].items()}
                write(path,pred)
            del model;torch.cuda.empty_cache()
    event('all_development_review_predictions_complete',{'new_configs':12,'new_design_scores':0});locked()
    print('REVIEW INFERENCE COMPLETE; all18fixedconfigs including6inherited, no selection/default change.',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','preflight','train','evaluate'])
    args=parser.parse_args();{'prepare':prepare,'preflight':preflight,'train':train,'evaluate':evaluation}[args.action]()
