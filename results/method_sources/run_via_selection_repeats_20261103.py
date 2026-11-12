"""Three independent selection replicates per policy, crossed with three model seeds."""
import argparse
from collections import Counter
from datetime import datetime,timezone
import json
import math
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tools.prepare_via_ilt_proxy import read,write,sha,fp
import tools.run_via_coverage_diversity_20261103 as previous
OUT=ROOT/'via_experiment/coverage_selection_repeats_20261103'
PRIOR=previous.OUT;DATA=previous.DATA
MODEL_SEEDS=(20261003,20261004,20261005)
ARMS=tuple(f'{policy}_r{r}' for policy in ['C1','C2'] for r in [1,2,3])
SELECTION_SEEDS={f'C1_r{r}':20261103100+r for r in [1,2,3]}
SELECTION_SEEDS.update({f'C2_r{r}':20261103200+r for r in [1,2,3]})

def event(name,detail):
    path=OUT/'events.jsonl';rows=[json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    obj={'name':name,'utc':datetime.now(timezone.utc).isoformat(),'previous':rows[-1]['fingerprint'] if rows else None,'detail':detail};obj['fingerprint']=fp(obj)
    with path.open('a',encoding='utf-8') as f:f.write(json.dumps(obj,separators=(',',':'))+'\n')

class FitLabels(dict):
    def __getitem__(self,key):
        if key not in self:raise AssertionError('Forbidden non-FIT label access: '+str(key))
        return super().__getitem__(key)

def clean_geometry_bank(bank,ids):
    clean_rows={};clean_graphs={}
    for i in ids:
        clean_rows[i]={'records':bank.rows[i]['records']}
        graph=bank.graphs[i].clone()
        if 'y' in graph:del graph['y']
        clean_graphs[i]=graph
    return SimpleNamespace(rows=clean_rows,graphs=clean_graphs,labels=FitLabels())

def select(fit,z,labels,policy,seed):
    import numpy as np
    rng=np.random.default_rng(seed);selection=[];trace=[]
    for value,number in [(0,117),(1,705)]:
        pool=np.array([j for j,i in enumerate(fit) if labels[i]==value]);zz=z[pool]
        d=np.maximum(np.sum(zz*zz,1)[:,None]+np.sum(zz*zz,1)[None,:]-2*zz@zz.T,0.)
        np.fill_diagonal(d,0.);medoid=int(np.argmin(d.mean(1)))
        if policy=='C1':
            # Fixed before performance: stochastic version of the compact-neighborhood policy.
            candidate_count=min(len(pool),math.ceil(1.25*number))
            candidate=np.argsort(d[medoid],kind='stable')[:candidate_count]
            chosen=rng.choice(candidate,size=number,replace=False).tolist();start=medoid
        else:
            candidate_count=len(pool);start=int(rng.integers(len(pool)));chosen=[start]
            nearest=d[start].copy();nearest[chosen]=-1.
            for _ in range(number-1):
                best=nearest.max();ties=np.flatnonzero(np.isclose(nearest,best,rtol=0,atol=1e-12))
                j=int(rng.choice(ties));chosen.append(j);nearest=np.minimum(nearest,d[j]);nearest[chosen]=-1.
        actual=pool[np.array(chosen)];selection.extend(fit[int(j)] for j in actual)
        trace.append({'class':value,'pool_n':len(pool),'selected_n':number,'candidate_n':candidate_count,
                      'start_id':fit[int(pool[start])],'medoid_id':fit[int(pool[medoid])],
                      'ordered_selected_ids':[fit[int(j)] for j in actual]})
    return sorted(selection),trace

def prepare():
    import numpy as np
    import tools.run_aes_data_scale as base
    from tools.run_ilt_proxy_ce_baselines import descriptor_matrix
    previous.locked();assert not (OUT/'plan.json').exists();OUT.mkdir(exist_ok=True)
    bank=base.Bank();cohorts=read(DATA/'active_cohorts.json');fit=sorted(cohorts['fit'])
    labels=FitLabels({i:bank.labels[i] for i in fit})
    with np.load(PRIOR/'fit_descriptors.npz') as a:
        assert a['ids'].tolist()==fit
        x=a['raw'];names=a['names'].tolist();z=a['transformed'];center=a['center'];scale=a['scale'];active=a['active'];weights=a['family_weights']
    # Features must reproduce after removing every label/hard/optical field and graph.y.
    sanitized=clean_geometry_bank(bank,fit);xx,nn=descriptor_matrix(fit,sanitized)
    assert nn==names and np.allclose(xx,x,atol=1e-12,rtol=0)
    rebuilt=np.clip((xx-center)/scale,-5,5)[:,active]*weights
    assert np.array_equal(rebuilt,z)
    subsets={};traces={}
    for arm in ARMS:
        ids,t=select(fit,z,labels,arm.split('_')[0],SELECTION_SEEDS[arm])
        assert len(ids)==len(set(ids))==822 and Counter(labels[i] for i in ids)=={0:117,1:705}
        subsets[arm]=ids;traces[arm]=t
    for policy in ['C1','C2']:
        assert len({fp(subsets[f'{policy}_r{r}']) for r in [1,2,3]})==3,'Repeated subset identity: report qualification failure, do not redraw'
    write(OUT/'subsets.json',subsets);write(OUT/'selection_traces.json',traces)
    np.savez_compressed(OUT/'fit_geometry.npz',ids=np.array(fit),raw=x,names=np.array(names),transformed=z,center=center,scale=scale,active=active,weights=weights)
    # Radius and unlabeled modes depend only on the full FIT geometry, never on a selected policy's outcome.
    unique=np.unique(np.round(z,10),axis=0)
    ud=np.maximum(np.sum(unique*unique,1)[:,None]+np.sum(unique*unique,1)[None,:]-2*unique@unique.T,0.);np.fill_diagonal(ud,np.inf)
    nearest=np.sqrt(ud.min(1));radii={'q50':float(np.quantile(nearest,.5)),'q90':float(np.quantile(nearest,.9))}
    assert radii['q90']>0
    write(OUT/'coverage_contract.json',{'distance':'Euclidean in inherited FIT-only standardized geometry summaries; no label argument',
      'primary_targets':'all FIT and FIT minus selected IDs, all selected classes combined',
      'radii':radii,'radius_definition':'50th/90th quantile of nearest-neighbor distances among distinct FIT descriptor vectors rounded to10decimalplaces',
      'not_a_physical_coverage_guarantee':True,
      'FIT_optical_modes':['passing_clear:d<14','passing_boundary:14<=d<=15','topology_failure','near_boundary_failure:15<d<=18','other_boundary_failure:d>18'],
      'target_only_motifs':'rectangle count 1/2-4/5-8/9+ crossed with nearest edge gap <=142nm/>142nm; no validation-label definition',
      'diagnostic_mode_use':'FIT labels/stored optical metrics only AFTER all subsets sealed; never subset selection or scaler/radius fitting',
      'unlabeled_review_geometry':'optional CAL/AES/GCD target descriptors transformed using frozen FIT scaler; coverage routine receives no labels',
      'forbidden':'Using calibration/review labels, hard masks, optical results or model scores to select subsets or define the geometry metric/radius'})
    write(OUT/'feature_dataflow_audit.json',{'FIT_ids_exactly_match_original':True,'feature_matrix_matches_after_removing_graph_y_and_row_label_optical_fields':True,
       'selection_label_scope':'FIT quota labels only; guarded lookup rejects non-FIT IDs',
       'validation_labels_used_for_selection_or_coverage_metric':False,
       'original_metric':'class-conditioned FIT nearest-subset distance, not a percentage or failure-mechanism coverage',
       'new_primary_metric':'label-blind mean/p95 distance and fixed-radius fraction; selected self-matches excluded in a separate score'})
    sources=['tools/run_via_selection_repeats_20261103.py','tools/verify_via_selection_repeats_20261103.py',
             'tools/diagnose_via_selection_modes_20261103.py','tools/analyze_via_selection_repeats_20261103.py',
             'tools/run_via_coverage_diversity_20261103.py','src/via/error_geometry.py',
             *read(PRIOR/'plan.json')['implementation_sha256'].keys()]
    sources=list(dict.fromkeys(sources))
    inherited={str((PRIOR/n).relative_to(ROOT)):sha(PRIOR/n) for n in ['plan.json','technical_amendment.json','subsets.json','fit_descriptors.npz','results.json','verification.json']}
    for arm in ['C1_COMPACT','C2_DIVERSE']:
        for seed in MODEL_SEEDS:
            for name in ['summary.json','final.pt','calibration_predictions.json','AES_spatial_review_predictions.json','GCD_development_review_predictions.json']:
                path=PRIOR/'runs'/f'{arm}_s{seed}'/name;inherited[str(path.relative_to(ROOT))]=sha(path)
    p={'schema':'independent-selection-repeats-v1','utc':datetime.now(timezone.utc).isoformat(),
       'authorization':'User requests coverage-label audit, key failure/pass mode audit, and >=3 independent subsets per policy crossed with3modelseeds.',
       'historical_exposure':'Prior deterministicC1/C2 and all development domains already inspected. No independent final-test claim. Prior subset excluded from repeated-strategy means.',
       'strategies':{'C1':'Perclass uniform sampling without replacement from nearestceil1.25*k candidates around fullclassmedoid',
                     'C2':'Perclass independent uniform random start; greedy farthest-first; uniformly random ties within1e-12'},
       'version_note':'Original policies were deterministic; these are explicitly randomized repeat-policy versions, not repeated reinitializations of one subset.',
       'selection_seeds':SELECTION_SEEDS,'model_seeds':list(MODEL_SEEDS),'subsets_per_policy':3,'fits_per_subset':3,
       'labels_for_quota':'FIT only;705failure/117pass per822subset; no calibration/review labels or scores in selection or metric',
       'independence':'Independent RNG streams for six selections conditional on sameFIT; overlapping memberships allowed and quantified. Three modelseeds crossed/shared; nine fits are not nine independent subset replicates.',
       'training':'UnchangedREG_CE4layerG3/N4,dropout.25,Adam.001wd.02,ordinarybalancedCE32+32,600updates,LR300/450gamma.3;fixedterminalcheckpoint,all18fitsretained,no search.',
       'new_fits':18,'effective_update_budget':10800,'physical_update_cap':11232,'recovery':'at most one resume/run;25stepatomiccheckpoint,<=24discardedupdates/run',
       'primary_estimand':'Mean seed-averaged metric per selection replicate; then equal mean over3 independent subsets; C2-C1 primary.',
       'uncertainty':'1000paired archived-evaluation-group resamples conditional on fixed18fits; report3subsetmeans/SD/range separately; additionally exploratory crossed bootstrap with subset draws independent acrossstrategies and shared modelseed draws, RNG=domainseed+100000, draw2x3subsetindices then3sharedseedindices per evaluation resample. Only3levels;no confirmatorypvalues or9independent-repeat claim.',
       'bootstrap_seeds':{'calibration':20261103301,'AES_spatial_review':20261103302,'GCD_development_review':20261103303},
       'evaluation':'Only finalcalpredictions during completion of each run. Seal all18cal thresholds afterallfits,then unified AES/GCDreview; no adaptation. Mode diagnostics never feed selection. DefaultLAST unchanged;newdesignscores0.',
       'selection_sources_sha256':{n:sha(ROOT/n) for n in sources},'data_sha256':{n:sha(DATA/n) for n in ['active_cohorts.json','samples.jsonl','nominal_g3_w0_graphs.npz','data_manifest.json']},
       'new_artifact_sha256':{n:sha(OUT/n) for n in ['subsets.json','selection_traces.json','fit_geometry.npz','coverage_contract.json','feature_dataflow_audit.json']},
       'inherited_sha256':inherited,'default_scope':'LAST'}
    p['fingerprint']=fp(p);write(OUT/'plan.json',p)
    snapshot=OUT/'protocol_sources';snapshot.mkdir(exist_ok=True)
    for source in sources:shutil.copy2(ROOT/source,snapshot/Path(source).name)
    event('subsets_coverage_contract_and_protocol_locked',{'fingerprint':p['fingerprint'],'new_optimizer_updates':0})
    print('SEALED independent selection experiment',p['fingerprint'],flush=True)
    print('Six subsets;3 independent RNG perpolicy x3 modelseeds;10800updates.',flush=True)

def locked():
    p=read(OUT/'plan.json');assert fp({k:v for k,v in p.items() if k!='fingerprint'})==p['fingerprint']
    for key,base in [('selection_sources_sha256',ROOT),('data_sha256',DATA),('new_artifact_sha256',OUT),('inherited_sha256',ROOT)]:
        for name,h in p[key].items():assert sha(base/name)==h,name
    previous.protect();return p

def preflight():
    import numpy as np
    import tools.run_aes_data_scale as base
    from tools.run_ilt_proxy_fpr_round2 import build_model
    from tools.evaluate_ilt_proxy_frozen_baseline import state_hash
    from tools.run_via_deterministic_round import strict_settings
    p=locked();strict_settings();bank=base.Bank();subsets=read(OUT/'subsets.json');rank_hashes={}
    for arm in ARMS:
        for seed in MODEL_SEEDS:
            draws=previous.draws_for(arm,seed,subsets,bank.labels)
            pools={v:[i for i in subsets[arm] if bank.labels[i]==v] for v in [0,1]};ranks={i:(v,j) for v,pool in pools.items() for j,i in enumerate(pool)}
            rank_hashes[arm,seed]=fp([[ranks[i] for i in batch] for batch in draws])
    for seed in MODEL_SEEDS:
        assert len({rank_hashes[a,seed] for a in ARMS})==1
        m=build_model(seed,'cpu');assert state_hash(m.state_dict())==read(previous.PRIOR/'runs'/f'SMALL_s{seed}'/'summary.json')['initial_state_sha256']
    write(OUT/'preflight.json',{'plan_fingerprint':p['fingerprint'],'all_six_subsets_share_class_rank_draws_per_model_seed':True,'initializations_match_original':True,'new_optimizer_updates':0})
    event('preflight_passed',{'new_optimizer_updates':0});print('PREFLIGHT PASS',flush=True)

def train():
    import tools.run_aes_data_scale as base
    from tools.run_via_deterministic_round import strict_settings
    p=locked();assert read(OUT/'preflight.json')['plan_fingerprint']==p['fingerprint'];strict_settings()
    assert read(OUT/'selection_verification.json')['status']=='selection_verified'
    assert read(OUT/'mode_coverage_audit.json')['plan_fingerprint']==p['fingerprint']
    subsets=read(OUT/'subsets.json');cohorts=read(DATA/'active_cohorts.json');bank=base.Bank()
    previous.OUT=OUT
    for arm in ARMS:
        for seed in MODEL_SEEDS:previous.train_one(arm,seed,bank,subsets,cohorts,p)
    summaries=[read(OUT/'runs'/f'{a}_s{s}'/'summary.json') for a in ARMS for s in MODEL_SEEDS]
    count=sum(r['optimizer_updates'] for r in summaries);upper=count+sum(r['discarded_updates_upper_bound'] for r in summaries)
    assert count==10800 and upper<=11232
    value={'new_fits':18,'independent_subsets':6,'effective_updates':count,'physical_upper_bound':upper,'default_scope':'LAST'}
    write(OUT/'training_accounting.json',value);event('all_fits_completed',value);locked();print('TRAINING COMPLETE',value,flush=True)

def evaluate():
    import numpy as np
    import torch
    import tools.run_aes_data_scale as base
    from tools.run_ilt_proxy_fpr_round2 import build_model
    from tools.run_via_deterministic_round import strict_settings
    p=locked();read(OUT/'training_accounting.json');strict_settings();cohorts=read(DATA/'active_cohorts.json')
    cuts={}
    for arm in ARMS:
        for seed in MODEL_SEEDS:
            key=f'{arm}_s{seed}';obj=read(OUT/'runs'/key/'calibration_predictions.json')
            cuts[key]={r:obj['metrics']['curve'][r]['threshold_margin'] for r in ['95','98']}
    sealed={'plan_fingerprint':p['fingerprint'],'thresholds95_98':cuts,'all18retained':True,'promotion':False}
    if (OUT/'calibration_locked.json').exists():assert read(OUT/'calibration_locked.json')==sealed
    else:write(OUT/'calibration_locked.json',sealed);event('calibration_locked',{'sha256':sha(OUT/'calibration_locked.json')})
    bank=base.Bank()
    for arm in ARMS:
        for seed in MODEL_SEEDS:
            key=f'{arm}_s{seed}';directory=OUT/'runs'/key;m=build_model(seed,'cuda')
            m.load_state_dict(torch.load(directory/'final.pt',map_location='cpu',weights_only=True)['state_dict'])
            for domain in ['AES_spatial_review','GCD_development_review']:
                path=directory/(domain+'_predictions.json')
                if path.exists():continue
                obj=previous.record(cohorts[domain],m,bank);y=np.array(obj['y']);s=np.array(obj['margin64'])
                obj['AES98_locked']={'threshold':cuts[key]['98'],'recall':float((s[y==1]>=cuts[key]['98']).mean()),'fpr':float((s[y==0]>=cuts[key]['98']).mean())}
                write(path,obj)
            del m;torch.cuda.empty_cache()
    event('review_complete',{'new_configs':18,'new_design_scores':0});locked();print('REVIEW COMPLETE',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','preflight','train','evaluate']);a=parser.parse_args()
    {'prepare':prepare,'preflight':preflight,'train':train,'evaluate':evaluate}[a.action]()
