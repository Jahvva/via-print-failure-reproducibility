"""Matched-budget SMALL/LARGE development experiment using sealed REG_CE code."""
import argparse
from datetime import datetime,timezone
import json
import math
import os
from pathlib import Path
import sys
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tools.prepare_via_ilt_proxy import read,write,sha,fp
from tools.prepare_aes_expansion import OUT as DATA,locked as data_locked
OUT=ROOT/'via_experiment/aes_data_scale_20261029'
ARMS=('SMALL','LARGE');SEEDS=(20261003,20261004,20261005);STEPS=(100,200,300,400,500,600)


def event(name,detail):
    path=OUT/'events.jsonl';rows=[json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    if any(r['name']==name for r in rows):return
    obj={'name':name,'utc':datetime.now(timezone.utc).isoformat(),'previous':rows[-1]['fingerprint'] if rows else None,'detail':detail}
    obj['fingerprint']=fp(obj)
    with path.open('a') as stream:stream.write(json.dumps(obj,separators=(',',':'))+'\n')


def prepare():
    from tools.run_ilt_proxy_fpr_round2 import locked as old_locked
    old=old_locked();data=data_locked();m=read(DATA/'data_manifest.json');v=read(DATA/'data_verification.json')
    assert v['status']=='verified' and v['data_manifest_sha256']==sha(DATA/'data_manifest.json') and m['training_support_gate']
    if (OUT/'plan.json').exists():raise ValueError('Alreadysealed;do not overwrite')
    OUT.mkdir(exist_ok=True)
    plan={'schema':'AES-spatial-matched-data-scale-v1','authorization':'User approved expanding existing data and lowering FPR;final validation replacement must not require author contact.',
      'data_plan_fingerprint':data['fingerprint'],'data_manifest_sha256':sha(DATA/'data_manifest.json'),'data_verification_sha256':sha(DATA/'data_verification.json'),
      'data_sha256':{n:sha(DATA/n) for n in ('active_cohorts.json','samples.jsonl','nominal_g3_w0_graphs.npz')},
      'task':'UnchangedtargetG3W0,nominalsuppliedILT15nm/topology endpoint. Freshrandommodels;noexistingcheckpointwarmstart.',
      'arms':'SMALL=fixed822prior-to-labeldrawfromspatialFIT;LARGE=allspatialFIT. Qualityquarantinecanonlyremoveids. Samecalibration/reviews acrossarms. GEOM_SMALL/GEOM_LARGE are matchingfixedC1balancedLR.',
      'model_optimizer':'Reuse sealed round2 build_model/train,REG_CE objective only:4layerG3/N4,dropout.25,Adam.001wd.02,300/450gamma.3,32positive+32negative batches. Bothsizes sameinitialstate andRNG seeds,sameupdatebudget. Equalcompute,not equalepochs.',
      'inner_selection':'3spatialfolds,onefixedseedperfold,size548vsallinnerFIT;6runsat600updates;candidate100..600 by100. ONE COMMONSTEP selected jointly acrossbothsizes bymean6foldarmFPR98,thenFPR95,-AP,earliest. Eligibleonlyifeveryfoldarm hard95>=.90,hard98>=.95. Noneeligible=>no neuralfinalfits.',
      'final_fit':'Bothsizes3fixedseedsatcommonstep,6runsmax. Calexcludedfromgradientsandstepselection. Nochoosingseed/ensemble. Reportbothsizes,allseeds.',
      'gate':'Calonly:EACHLARGEseed vsBOTHmatchedSMALLseed ANDGEOM_LARGE:FPR98strictlylower,FPR95/AP/hard95/hard98noworse,pairedspatialcomponentbootstrap95%CIupper<0. No gatechangeafterresults,noautomaticdefaultpromotion.',
      'uncertainty':'1000pairedspatialcomponentclusterbootstrapreplicatesonAEScalibration,resamplewholecomponentswithreplacement,recomputethresholdsinreplicate;skiponeclassreplicates. ConditionalonsingleAESdesign,notindependentdesignuncertainty.',
      'exposure':'AESpreviouslyuseddevelopmentincludingold1024. NewspatialreviewandGCDareDEVELOPMENTONLY;scoreonlyaftercaldecisionandcal95/98thresholdssealed. Noindependentfinaltestormodelscoresonibex/LithoSim.',
      'seeds':list(SEEDS),'checkpoint_candidates':list(STEPS),'max_optimizer_updates':7200,'default_scope':'LAST',
      'implementation_sha256':{n:sha(ROOT/n) for n in dict.fromkeys([*old['implementation_sha256'],'tools/run_aes_data_scale.py','tools/verify_aes_data_scale.py','tools/verify_aes_expansion.py'])}}
    plan['fingerprint']=fp(plan);write(OUT/'plan.json',plan);event('protocol_locked',{'plan_fingerprint':plan['fingerprint']})
    print('AES DATA SCALE LOCKED '+plan['fingerprint'],flush=True)


def locked():
    data_locked();p=read(OUT/'plan.json');assert fp({k:v for k,v in p.items() if k!='fingerprint'})==p['fingerprint']
    replacements={}
    if (OUT/'technical_amendment.json').exists():
        a=read(OUT/'technical_amendment.json');assert a['plan_fingerprint']==p['fingerprint'] and fp({k:v for k,v in a.items() if k!='fingerprint'})==a['fingerprint']
        for name,change in a['source_changes'].items():
            assert change['before']==p['implementation_sha256'][name] and sha(OUT/'protocol_sources'/Path(name).name)==change['before']
            replacements[name]=change['after']
    for name,h in p['implementation_sha256'].items():assert sha(ROOT/name)==replacements.get(name,h),name
    for name,h in p['data_sha256'].items():assert sha(DATA/name)==h,name
    assert sha(DATA/'data_manifest.json')==p['data_manifest_sha256'] and sha(DATA/'data_verification.json')==p['data_verification_sha256']
    return p


class Bank:
    def __init__(self):
        import numpy as np
        import torch
        from torch_geometric.data import Data
        self.rows={r['id']:r for r in map(json.loads,(DATA/'samples.jsonl').read_text().splitlines())}
        self.labels={i:r['nominal_label'] for i,r in self.rows.items()};self.graphs={}
        with np.load(DATA/'nominal_g3_w0_graphs.npz',allow_pickle=False) as archive:
            # NpzFile access decompresses a whole array: materialize each exactly once.
            a={key:archive[key] for key in archive.files}
            for k,i in enumerate(a['ids'].tolist()):
                n,m=map(int,a['node_ptr'][k:k+2]);e,f=map(int,a['edge_ptr'][k:k+2])
                self.graphs[i]=Data(x=torch.from_numpy(a['x'][n:m].copy()),edge_index=torch.from_numpy(a['edge_index'][:,e:f].copy()),edge_type=torch.from_numpy(a['edge_type'][e:f].copy()),edge_attr=torch.from_numpy(a['edge_attr'][e:f].copy()),y=torch.tensor([self.labels[i]],dtype=torch.long))
    def batch(self,ids,device):
        from torch_geometric.data import Batch
        return Batch.from_data_list([self.graphs[i] for i in ids]).to(device)


def record(ids,score,bank):
    from src.via.ilt_proxy_evaluation import metrics
    y=[bank.labels[i] for i in ids];hard=[bank.rows[i]['hard'] for i in ids]
    return {'ids':ids,'y':y,'hard_mask':hard,'margin64':list(map(float,score)),'metrics':metrics(y,score,hard)}


def geometry(arm,bank,split):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from tools.run_ilt_proxy_ce_baselines import descriptor_matrix
    d=OUT/'runs'/('GEOM_'+arm);d.mkdir(parents=True,exist_ok=True)
    if (d/'summary.json').exists():return
    ids=split['small_fit' if arm=='SMALL' else 'fit'];x,names=descriptor_matrix(ids,bank)
    center=x.mean(0);scale=x.std(0);active=scale>1e-12;scale=np.where(active,scale,1.)
    model=LogisticRegression(C=1.,class_weight='balanced',solver='lbfgs',max_iter=2000,random_state=0).fit(((x-center)/scale)[:,active],[bank.labels[i] for i in ids])
    assert int(model.n_iter_[0])<2000
    np.savez_compressed(d/'model.npz',center=center,scale=scale,active=active,coef=model.coef_,intercept=model.intercept_,names=np.array(names))
    for name,subset in (('fit',ids),('calibration',split['calibration'])):write(d/(name+'_predictions.json'),record(subset,geometric_predict(d,subset,bank),bank))
    write(d/'summary.json',{'key':'GEOM_'+arm,'family':'GEOM_LR','arm':arm,'optimizer_updates':0,'training_ids_sha256':fp(ids),'fit_only_standardization':True,'checkpoint_sha256':sha(d/'model.npz'),'iterations':int(model.n_iter_[0])})


def geometric_predict(directory,ids,bank):
    import numpy as np
    from tools.run_ilt_proxy_ce_baselines import descriptor_matrix
    x,names=descriptor_matrix(ids,bank)
    with np.load(directory/'model.npz',allow_pickle=False) as a:
        assert names==a['names'].tolist()
        return ((((x-a['center'])/a['scale'])[:,a['active']]@a['coef'].T)+a['intercept']).reshape(-1)


def select():
    candidates=[]
    for step in STEPS:
        values=[read(OUT/'inner'/f'{arm}_fold{f}'/f'validation_s{step}.json')['metrics'] for arm in ARMS for f in range(3)]
        candidates.append({'step':step,'eligible':all(m['curve']['95']['hard_recall']>=.9 and m['curve']['98']['hard_recall']>=.95 for m in values),
            'fpr98':sum(m['curve']['98']['fpr'] for m in values)/6,'fpr95':sum(m['curve']['95']['fpr'] for m in values)/6,'auprc':sum(m['auprc'] for m in values)/6})
    eligible=[r for r in candidates if r['eligible']];best=min(eligible,key=lambda r:(r['fpr98'],r['fpr95'],-r['auprc'],r['step'])) if eligible else None
    obj={'common_step':best['step'] if best else None,'candidates':candidates,'uses':'AESspatialFITinneronly,bothsizesjointly'}
    if (OUT/'inner_selection.json').exists():assert read(OUT/'inner_selection.json')==obj
    write(OUT/'inner_selection.json',obj);event('common_step_locked',{'sha256':sha(OUT/'inner_selection.json')});print('COMMON STEP '+str(obj['common_step']),flush=True)
    return obj['common_step']


def paired(base,candidate,bank):
    import numpy as np
    assert base['ids']==candidate['ids'] and base['y']==candidate['y']
    y=np.array(base['y']);a=np.array(base['margin64']);b=np.array(candidate['margin64']);groups={}
    for k,i in enumerate(base['ids']):groups.setdefault(bank.rows[i]['spatial_component'],[]).append(k)
    pools=list(groups.values());rng=np.random.default_rng(20261101);delta=[];skipped=0
    def fpr(indices,margin):
        yy=y[indices];ss=margin[indices];threshold=np.sort(ss[yy==1])[::-1][math.ceil(.98*int(yy.sum()))-1]
        return float((ss[yy==0]>=threshold).mean())
    for _ in range(1000):
        indices=np.concatenate([pools[j] for j in rng.integers(len(pools),size=len(pools))])
        if len(np.unique(y[indices]))<2:skipped+=1;continue
        delta.append(fpr(indices,b)-fpr(indices,a))
    ci=np.quantile(delta,[.025,.975]).tolist();aa=base['metrics'];bb=candidate['metrics']
    checks={'FPR98_lower':bb['curve']['98']['fpr']<aa['curve']['98']['fpr'],'FPR95_no_worse':bb['curve']['95']['fpr']<=aa['curve']['95']['fpr'],
        'AP_no_worse':bb['auprc']>=aa['auprc'],'hard95_no_worse':bb['curve']['95']['hard_recall']>=aa['curve']['95']['hard_recall'],
        'hard98_no_worse':bb['curve']['98']['hard_recall']>=aa['curve']['98']['hard_recall'],'paired_CI_upper_below0':ci[1]<0}
    return {'candidate_minus_reference_FPR98':bb['curve']['98']['fpr']-aa['curve']['98']['fpr'],'ci95':ci,'bootstrap_spatial_components':len(pools),'valid_replicates':len(delta),'skipped_replicates':skipped,'checks':checks,'passes':all(checks.values())}


def decide(keys,bank):
    comparison={};thresholds={}
    for key in keys:
        r=read(OUT/'runs'/key/'calibration_predictions.json');thresholds[key]={k:v['threshold_margin'] for k,v in r['metrics']['curve'].items()}
    for seed in SEEDS:
        key=f'LARGE_s{seed}'
        if key not in keys:continue
        candidate=read(OUT/'runs'/key/'calibration_predictions.json')
        comparison[key]={name:paired(read(OUT/'runs'/name/'calibration_predictions.json'),candidate,bank) for name in (f'SMALL_s{seed}','GEOM_LARGE')}
    obj={'promote_expanded_GNN':bool(comparison) and all(r['passes'] for c in comparison.values() for r in c.values()),'comparison':comparison,
        'thresholds95_98':thresholds,'uses':'AEScalibrationonly;developmentreviewsnotyetinferred','default_scope':'LAST','automatic_policy_change':False}
    obj['fingerprint']=fp(obj)
    if (OUT/'AES_decision.json').exists():assert read(OUT/'AES_decision.json')==obj
    write(OUT/'AES_decision.json',obj);event('calibration_decision_thresholds_locked',{'sha256':sha(OUT/'AES_decision.json')});return obj


def run():
    import numpy as np
    import torch
    import tools.run_ilt_proxy_fpr_round2 as engine
    from tools.run_ilt_proxy_ce_baselines import predict
    from tools.run_via_deterministic_round import strict_settings
    plan=locked();strict_settings();torch.set_num_threads(4);device='cuda:0';bank=Bank();split=read(DATA/'active_cohorts.json')
    split['hard_ids']={design:[i for i,r in bank.rows.items() if r['design']==design and r['hard']] for design in ('aes_via1','gcd_via1')}
    # Redirect only this process's output constant; the sealed source remains byte-identical.
    engine.OUT=OUT
    for arm in ARMS:
        for f in split['inner_folds']:engine.train(f'{arm}_fold{f["fold"]}','REG_CE',f['seed'],f['small_fit' if arm=='SMALL' else 'large_fit'],f['validation'],600,bank,split,device,True)
    step=select();keys=[]
    discarded_bound=read(OUT/'technical_amendment.json')['discarded_updates_upper_bound'] if (OUT/'technical_amendment.json').exists() else 0
    execute_final=step is not None and 3600+6*step+discarded_bound<=plan['max_optimizer_updates']
    for arm in ARMS:
        geometry(arm,bank,split);keys.append('GEOM_'+arm)
        if execute_final:
            for seed in SEEDS:
                key=f'{arm}_s{seed}';engine.train(key,'REG_CE',seed,split['small_fit' if arm=='SMALL' else 'fit'],split['calibration'],step,bank,split,device,False);keys.append(key)
    decision=decide(keys,bank)
    event('development_review_started',{'calibration_decision_sha256':sha(OUT/'AES_decision.json')})
    for key in keys:
        directory=OUT/'runs'/key
        model=None
        if not key.startswith('GEOM_'):
            model=engine.build_model(int(key.split('_s')[1]),device);model.load_state_dict(torch.load(directory/'final.pt',map_location='cpu',weights_only=True)['state_dict'])
        for name in ('AES_spatial_review','GCD_development_review'):
            ids=split[name];logits=None
            if model is None:score=geometric_predict(directory,ids,bank)
            else:logits,score=predict(model,ids,bank,device)
            r=record(ids,score,bank)
            if logits is not None:r['logits32']=logits.tolist()
            y=np.array(r['y']);s=np.array(r['margin64']);hard=np.array(r['hard_mask']);r['AES_calibration_locked_points']={}
            for k,t in decision['thresholds95_98'][key].items():
                selected=s>=t;r['AES_calibration_locked_points'][k]={'threshold_margin':t,'recall':float(selected[y==1].mean()),'fpr':float(selected[y==0].mean()),'hard_recall':float(selected[hard].mean())}
            write(directory/(name+'_predictions.json'),r)
        if model is not None:del model;torch.cuda.empty_cache()
    updates=3600+(6*step if execute_final else 0)
    result={'plan_fingerprint':plan['fingerprint'],'common_step':step,'keys':keys,'optimizer_updates':updates,'max_optimizer_updates':7200,
       'discarded_updates_upper_bound':discarded_bound,'total_physical_updates_upper_bound':updates+discarded_bound,'final_neural_fits_executed':execute_final,
       'expanded_GNN_passes_strict_cal_gate':decision['promote_expanded_GNN'],'default_scope':'LAST','new_independent_final_test_ready':False,'new_design_model_scores':0,
       'metrics':{key:{name:read(OUT/'runs'/key/(name+'_predictions.json'))['metrics'] for name in ('calibration','AES_spatial_review','GCD_development_review')} for key in keys}}
    write(OUT/'results.json',result);event('development_review_complete',{'results_sha256':sha(OUT/'results.json')});locked()
    for key in keys:
        print('AES DATA SCALE RESULT '+key+' '+str({name:{'FPR95':m['curve']['95']['fpr'],'FPR98':m['curve']['98']['fpr'],'AP':m['auprc']} for name,m in result['metrics'][key].items()}),flush=True)
    print('AES DATA SCALE COMPLETE '+str({k:v for k,v in result.items() if k!='metrics'}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','run'));args=parser.parse_args()
    prepare() if args.action=='prepare' else run()
