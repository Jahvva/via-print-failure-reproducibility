"""Isolated 14/16 nm endpoint fits; original 15 nm study is read-only.

Seal before fitting. Exactly 12 scratch fits; no inner search or promotion.
"""
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict
import argparse, csv, hashlib, json, math, os, sys, time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2];PROJECT=ROOT/'GNN_HSD_reproduction'
BASE=PROJECT/'via_experiment';DATA=BASE/'aes_expansion_20261029'
PRIOR=BASE/'aes_data_scale_refit_20261030'
AUDIT=OUT.parent/'label_validity'
ARCHIVE=BASE/'label_endpoint_sensitivity_20261104'
SEEDS=[20261003,20261004,20261005]
COHORTS=['calibration','AES_spatial_review','GCD_development_review']
sys.path.insert(0,str(PROJECT))

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fp(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def lines(p):return [json.loads(s) for s in Path(p).read_text(encoding='utf-8').splitlines()]
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def table(p,rows):
    with Path(p).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def seal():
    assert not (OUT/'plan.json').exists(),'Already sealed'
    rows=lines(AUDIT/'ab_inputs.jsonl');split=read(DATA/'active_cohorts.json')
    labels=[]
    for r in rows:
        m=r['metrics'];q=m['one_to_one_component_correspondence'];d=m['symmetric_boundary_Linf_max_nm']
        yy={tau:int(not(q and d is not None and d<=tau)) for tau in (14,15,16)}
        assert yy[15]==r['label']
        labels.append(dict(id=r['id'],y14=yy[14],y15=yy[15],y16=yy[16]))
    table(OUT/'labels.csv',labels)
    source_paths=[DATA/'samples.jsonl',DATA/'active_cohorts.json',DATA/'nominal_g3_w0_graphs.npz',
                  PRIOR/'plan.json',AUDIT/'ab_plan.json',AUDIT/'ab_inputs.jsonl',
                  PROJECT/'tools/run_aes_data_scale.py',PROJECT/'tools/run_ilt_proxy_fpr_round2.py',
                  PROJECT/'tools/run_ilt_proxy_ce_baselines.py',PROJECT/'src/via/ilt_proxy_ce.py',
                  PROJECT/'tools/run_via_deterministic_round.py',
                  OUT.parent/'original/via_robustness_20261102/paired_differences.csv']
    for arm in ('SMALL','LARGE'):
        for seed in SEEDS:
            d=PRIOR/'runs'/f'{arm}_s{seed}'
            source_paths += [d/'summary.json',d/'final.pt',*[d/(c+'_predictions.json') for c in COHORTS]]
    byid={r['id']:r for r in labels};support={}
    for tau in (14,15,16):
        support[str(tau)]={c:dict(passing=sum(byid[i][f'y{tau}']==0 for i in split[c]),
            failures=sum(byid[i][f'y{tau}']==1 for i in split[c])) for c in ['small_fit','fit',*COHORTS]}
        assert all(min(counts.values())>=20 for counts in support[str(tau)].values())
    seconds=[read(PRIOR/'runs'/f'{a}_s{s}'/'summary.json')['seconds'] for a in ('SMALL','LARGE') for s in SEEDS]
    p=dict(schema='fixed-update-endpoint-robustness-v1',utc=datetime.now(timezone.utc).isoformat(),
        timing='Post hoc after baseline development and label-count results; sealed before new endpoint model fitting. No confirmatory or independent-test claim.',
        endpoints_nm=[14,16],baseline_nm=15,baseline='Reuse all six archived 15nm fits and original labels/scores; never relabel their predictions as a new fit.',
        fits=12,optimizer_updates_each=600,total_optimizer_update_budget=7200,
        training='SameREG_CE fixedG3W0/N4 architecture/dropout.25;freshscratch per seed;Adam lr.001 wd.02;64draws32perclass with replacement;ordinarybatchmeanCE;no augmentation',
        sampling='Same ordered_draws function and seed, pools relabeled under each endpoint; same IDs/splits, not identical sampled IDs across endpoints; no presentation-matched claim.',
        scheduler=dict(milestones=[300,450],gamma=.3,order='optimizer.step then scheduler.step',first_lower_rate_updates=[301,451]),
        checkpoint='Final600 only; allseeds retained;noinnersearch/earlystopping/ensembles. Budget inherited from15nm study and not reselected under alternatives.',
        seeds=SEEDS,calibration='Per endpoint/model, thresholds95/98 from corresponding calibration labels only; seal all new-model thresholds before review inference.',
        metric='Primary FPR98 LARGE-minus-SMALL; per-seed and mean of three separately evaluated models; score uses float64 subtraction of float32 output logits.',
        bootstrap=dict(replicates=3000,units='AES260 archived spatialcomponents;GCD37 sourceindex16x16 blocks',
            seeds={'AES_spatial_review':2026110202,'GCD_development_review':2026110203},
            method='Paired whole-group draws shared across sizes/seeds/endpoints;recomputeeachmodelcurve threshold;average3metrics perarm;linear2.5/97.5percentiles;skiponeclassreplicates',
            conditional_on='Fixedthree fittedmodels perarm, fixedsubsetandlabelrule;no retraining/seedresampling or independentdesign uncertainty'),
        decision='Report all endpoints and seeds regardless direction/interval. Interval crossing zero is inconclusive. No endpoint/seed/policy promotion or default change.',
        ab_gate='Start only after complete hash/topology/label-identity-verified A/B audit; A/B outcome is not a model configuration selection criterion.',
        recovery='No automatic retry or warm start; final checkpoint saved once per fit. Interrupted fit requires explicit technical accounting before any extra updates.',
        resource_estimate=dict(historical_six_fit_seconds=seconds,estimated_12fit_seconds=2*sum(seconds)),
        support=support,labels_sha256=sha(OUT/'labels.csv'),script_sha256=sha(Path(__file__)),
        source_sha256={x.relative_to(ROOT).as_posix():sha(x) for x in source_paths},default_scope='LAST')
    p['fingerprint']=fp(p);write(OUT/'plan.json',p)
    print('ENDPOINT PROTOCOL SEALED',p['fingerprint'],'12 fits /7200 updates; estimate',round(2*sum(seconds)),'seconds',flush=True)

def locked():
    p=read(OUT/'plan.json');assert fp({k:v for k,v in p.items() if k!='fingerprint'})==p['fingerprint']
    assert sha(Path(__file__))==p['script_sha256'] and sha(OUT/'labels.csv')==p['labels_sha256']
    for path,h in p['source_sha256'].items():assert sha(ROOT/path)==h,path
    from tools.run_via_selection_repeats_20261103 import locked as protected
    protected()
    return p

def fpr98(y,s):
    import numpy as np
    return 100*float((s[y==0]>=np.sort(s[y==1])[::-1][math.ceil(.98*int(y.sum()))-1]).mean())

def run():
    import numpy as np, torch
    from tools.run_aes_data_scale import Bank
    from tools.run_ilt_proxy_fpr_round2 import build_model,objective
    from tools.run_ilt_proxy_ce_baselines import predict
    from tools.run_via_deterministic_round import strict_settings
    from tools.evaluate_ilt_proxy_frozen_baseline import state_hash
    from src.via.ilt_proxy_ce import ordered_draws,bn_counters
    p=locked();ab=read(AUDIT/'ab_results.json')
    assert ab['unique_windows']==4649 and ab['baseline_labels_exact'] and ab['baseline_nominal_hashes_and_topology_exact']
    for name,h in ab['files_sha256'].items():assert sha(AUDIT/name)==h
    strict_settings();assert torch.cuda.is_available()
    assert not (OUT/'results.json').exists(),'Study already finished'
    ARCHIVE.mkdir(exist_ok=True)
    assert not list(ARCHIVE.glob('*.pt')),'Existing checkpoints require recovery audit, not automatic refitting'
    print('GPU',torch.cuda.get_device_name(0),'; CPU threads',torch.get_num_threads(),flush=True)
    split=read(DATA/'active_cohorts.json');labels={r['id']:{int(k[1:]):int(v) for k,v in r.items() if k!='id'}
        for r in csv.DictReader((OUT/'labels.csv').open(encoding='utf-8'))}
    bank=Bank();metadata=[];preds={};models={};start=time.monotonic()
    # All calibration predictions and threshold serialization precede any review inference.
    thresholds={}
    for tau in p['endpoints_nm']:
        for i,yy in labels.items():bank.labels[i]=yy[tau];bank.graphs[i].y.fill_(yy[tau])
        for arm in ('SMALL','LARGE'):
            fit=split['small_fit' if arm=='SMALL' else 'fit'];assert not set(fit).intersection(split['calibration'])
            for seed in SEEDS:
                key=f'T{tau}_{arm}_s{seed}';tick=time.monotonic();model=build_model(seed,'cuda:0')
                initial=state_hash(model.state_dict())
                assert initial==read(PRIOR/'runs'/f'{arm}_s{seed}'/'summary.json')['initial_state_sha256']
                draws=ordered_draws(fit,bank.labels,seed,600,64)
                optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.02)
                scheduler=torch.optim.lr_scheduler.MultiStepLR(optimizer,milestones=[300,450],gamma=.3)
                torch.manual_seed(seed+20000);torch.cuda.manual_seed_all(seed+20000)
                changes=[];last_rate=None
                for step in range(600):
                    model.train();model.zero_grad(set_to_none=True)
                    rate=optimizer.param_groups[0]['lr']
                    if rate!=last_rate:changes.append([step+1,rate]);last_rate=rate
                    batch=bank.batch(draws[step],'cuda:0');z=model(batch)
                    loss,_,_=objective(z,batch.y.reshape(-1),'REG_CE');assert torch.isfinite(loss)
                    loss.backward();assert all(v.grad is None or torch.isfinite(v.grad).all() for v in model.parameters())
                    optimizer.step();scheduler.step()
                assert [v[0] for v in changes]==[1,301,451]
                counters=bn_counters(model);assert all(v==600 for v in counters.values())
                checkpoint=ARCHIVE/(key+'.pt')
                torch.save(dict(state_dict=model.state_dict(),step=600,seed=seed,tolerance_nm=tau,plan_fingerprint=p['fingerprint']),checkpoint)
                logits,score=predict(model,split['calibration'],bank,'cuda:0')
                yy=np.array([bank.labels[i] for i in split['calibration']])
                thresholds[key]={str(q):float(np.sort(score[yy==1])[::-1][math.ceil(q*int(yy.sum()))-1]) for q in (.95,.98)}
                preds[key]={'calibration':dict(ids=split['calibration'],y=yy.tolist(),margin64=score.tolist())}
                metadata.append(dict(key=key,tolerance_nm=tau,arm=arm,seed=seed,updates=600,
                    initial_state_sha256=initial,final_state_sha256=state_hash(model.state_dict()),
                    checkpoint_sha256=sha(checkpoint),checkpoint=checkpoint.relative_to(ROOT).as_posix(),
                    fit_ids_sha256=fp(fit),draws_sha256=fp(draws),lr_changes=changes,bn_counters=counters,
                    seconds=time.monotonic()-tick,loss_last=float(loss.detach())))
                models[key]=(tau,arm,seed)
                print('ENDPOINT FIT',key,'600updates',round(metadata[-1]['seconds'],2),'s',flush=True)
                del model;torch.cuda.empty_cache()
    write(OUT/'calibration_thresholds.json',dict(plan_fingerprint=p['fingerprint'],utc=datetime.now(timezone.utc).isoformat(),
        thresholds=thresholds,review_inference_started=False))
    calibration_hash=sha(OUT/'calibration_thresholds.json')
    for key,(tau,arm,seed) in models.items():
        for i,yy in labels.items():bank.labels[i]=yy[tau];bank.graphs[i].y.fill_(yy[tau])
        model=build_model(seed,'cuda:0');state=torch.load(ARCHIVE/(key+'.pt'),map_location='cpu',weights_only=True)
        assert state['plan_fingerprint']==p['fingerprint'];model.load_state_dict(state['state_dict'])
        for cohort in COHORTS[1:]:
            _,score=predict(model,split[cohort],bank,'cuda:0')
            preds[key][cohort]=dict(ids=split[cohort],y=[bank.labels[i] for i in split[cohort]],margin64=score.tolist())
        del model
    for arm in ('SMALL','LARGE'):
        for seed in SEEDS:
            key=f'T15_{arm}_s{seed}';preds[key]={c:read(PRIOR/'runs'/f'{arm}_s{seed}'/(c+'_predictions.json')) for c in COHORTS}
            for c in COHORTS:assert preds[key][c]['y']==[labels[i][15] for i in split[c]]
    predictions=[];seed_results=[]
    for key,cc in preds.items():
        tau=int(key.split('_')[0][1:]);arm=key.split('_')[1];seed=int(key.split('_s')[1])
        for c,r in cc.items():
            assert r['ids']==split[c]
            yy=np.array(r['y']);scores=np.array(r['margin64']);m=fpr98(yy,scores)
            th=thresholds[key]['0.98'] if tau!=15 else float(np.sort(np.array(preds[key]['calibration']['margin64'])[np.array(preds[key]['calibration']['y'])==1])[::-1][math.ceil(.98*sum(preds[key]['calibration']['y']))-1])
            selected=scores>=th
            seed_results.append(dict(tolerance_nm=tau,arm=arm,seed=seed,cohort=c,failures=int(yy.sum()),passing=int((yy==0).sum()),
                FPR98_pct=m,calibrated_threshold98=th,locked_recall_pct=100*float(selected[yy==1].mean()),locked_FPR_pct=100*float(selected[yy==0].mean())))
            for i,y,s in zip(r['ids'],r['y'],r['margin64']):predictions.append(dict(key=key,tolerance_nm=tau,arm=arm,seed=seed,cohort=c,id=i,y=y,margin64=s))
    table(OUT/'predictions.csv',predictions);table(OUT/'seed_metrics.csv',seed_results)
    allrows={r['id']:r for r in lines(DATA/'samples.jsonl')};comparisons=[];distributions={}
    for cohort in COHORTS[1:]:
        ids=split[cohort];groups=defaultdict(list)
        for j,i in enumerate(ids):groups[allrows[i]['spatial_component']].append(j)
        clusters=[np.array(v) for _,v in sorted(groups.items())]
        rng=np.random.default_rng(p['bootstrap']['seeds'][cohort]);boot={t:[] for t in (14,15,16)}
        arrays={t:(np.array([labels[i][t] for i in ids]),np.array([preds[f'T{t}_{a}_s{s}'][cohort]['margin64'] for a in ('SMALL','LARGE') for s in SEEDS])) for t in boot}
        for b in range(3000):
            take=np.concatenate([clusters[k] for k in rng.integers(len(clusters),size=len(clusters))])
            for tau,(yy,ss) in arrays.items():
                if len(np.unique(yy[take]))!=2:boot[tau].append(float('nan'));continue
                mm=np.array([fpr98(yy[take],s[take]) for s in ss]);boot[tau].append(float(mm[3:].mean()-mm[:3].mean()))
        for tau,(yy,ss) in arrays.items():
            mm=np.array([fpr98(yy,s) for s in ss]);delta=mm[3:]-mm[:3];draws=np.array(boot[tau]);valid=draws[np.isfinite(draws)]
            assert len(valid)>=2850;lo,hi=np.quantile(valid,[.025,.975],method='linear')
            comparisons.append(dict(tolerance_nm=tau,cohort=cohort,SMALL_FPR98_pct=float(mm[:3].mean()),LARGE_FPR98_pct=float(mm[3:].mean()),
                LARGE_minus_SMALL_pp=float(delta.mean()),ci95_low=float(lo),ci95_high=float(hi),
                seed03_delta_pp=float(delta[0]),seed04_delta_pp=float(delta[1]),seed05_delta_pp=float(delta[2]),
                evaluation_groups=len(clusters),valid_bootstrap_replicates=len(valid),skipped_bootstrap_replicates=3000-len(valid)))
            distributions[f'{cohort}_T{tau}']=draws
    baseline=list(csv.DictReader((OUT.parent/'original/via_robustness_20261102/paired_differences.csv').open(encoding='utf-8')))
    for r in comparisons:
        if r['tolerance_nm']==15:
            old=next(x for x in baseline if x['cohort']==r['cohort'] and x['comparison']=='LARGE_minus_SMALL' and x['metric']=='FPR98_pct')
            for a,b in [('LARGE_minus_SMALL_pp','estimate'),('ci95_low','ci95_low'),('ci95_high','ci95_high')]:assert abs(r[a]-float(old[b]))<1e-10
    table(OUT/'comparisons.csv',comparisons);np.savez_compressed(OUT/'bootstrap_differences.npz',**distributions)
    assert sha(OUT/'calibration_thresholds.json')==calibration_hash
    locked()
    write(OUT/'results.json',dict(plan_fingerprint=p['fingerprint'],completed_new_fits=len(metadata),optimizer_updates=sum(r['updates'] for r in metadata),
        fits=metadata,calibration_locked_before_review=True,calibration_sha256=calibration_hash,baseline_15nm_reproduced=True,
        software=dict(torch=torch.__version__,numpy=np.__version__,gpu=torch.cuda.get_device_name(0)),seconds=time.monotonic()-start,
        ab_results_sha256=sha(AUDIT/'ab_results.json'),default_scope='LAST',old_artifacts_unchanged=True,
        files_sha256={n:sha(OUT/n) for n in ('predictions.csv','seed_metrics.csv','comparisons.csv','bootstrap_differences.npz')}))
    for r in comparisons:print('ENDPOINT RESULT',json.dumps(r),flush=True)
    print('DONE:12fits,7200updates;allseeds/endpoints retained;LAST unchanged.',flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('action',choices=['seal','run']);args=a.parse_args()
    seal() if args.action=='seal' else run()
