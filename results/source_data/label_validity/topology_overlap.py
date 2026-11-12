"""Sealed, count-only P0-2A/B audit. Never edits archived labels or models."""
from pathlib import Path
from collections import Counter
import argparse, ast, csv, hashlib, json, sys, time
from datetime import datetime, timezone

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
PROJECT = ROOT / 'GNN_HSD_reproduction'
BASE = PROJECT / 'via_experiment'
OLD = BASE / 'ilt_proxy_dataset_20261029'
DATA = BASE / 'aes_expansion_20261029'
RAW = BASE / 'paired_data_audit_20261029/extracted'
COHORTS = ['fit', 'small_fit', 'calibration', 'AES_spatial_review', 'GCD_development_review']
FIELDS = ['missing_target_components','merged_printed_components','split_target_components','extra_printed_components']
VARIANTS = ['8_base','4_base'] + [f'8_{m}_{q:.2f}' for m in ('overlap','iou') for q in (.25,.5,.75)]

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def fp(obj): return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def lines(path): return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines()]
def write(path,obj): Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def table(path,rows):
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def seal():
    assert not (OUT/'ab_plan.json').exists(), 'Protocol already sealed'
    samples={r['id']:r for r in lines(DATA/'samples.jsonl')}
    originals={r['id']:r for r in lines(OLD/'samples.jsonl')}
    split=read(DATA/'active_cohorts.json');ids=sorted(set().union(*(set(split[c]) for c in COHORTS)))
    sources={}
    def source(p):
        sources[p.relative_to(ROOT).as_posix()]=sha(p)
    for p in [DATA/'samples.jsonl',DATA/'active_cohorts.json',OLD/'samples.jsonl',
              PROJECT/'tools/prepare_via_label_simulation.py',
              BASE/'independent_labels_20261028/upstream/kernel/kernels/focus.pt',
              BASE/'independent_labels_20261028/upstream/kernel/scales/focus.pt']:
        source(p)
    rows=[]
    for i in ids:
        r=samples[i]
        if i in originals:
            path=OLD/'label_cache'/(fp(i)+'.json');cache=read(path);m=cache['corners']['nominal']
            assets={k:{'path':(OLD/v['path']).relative_to(ROOT).as_posix(),'sha256':v['sha256']}
                    for k,v in originals[i]['artifacts'].items() if k in ('target','printed','pixelILT')}
            binary_sha=m['printed_sha256']
        else:
            path=DATA/'label_cache'/(fp(i)+'.json');cache=read(path);assert cache['quality_pass']
            m=cache['metrics'];binary_sha=cache['binary_print_sha256']
            assets={k:{'path':(RAW/i.split('/')[0]/k/(i.split('/')[1]+'.png')).relative_to(ROOT).as_posix(),
                       'sha256':r['source_asset_sha256'][k]} for k in ('target','printed','pixelILT')}
        source(path)
        rows.append(dict(id=i,cohorts=[c for c in COHORTS if i in split[c]],label=r['nominal_label'],
            records=r['records'],metrics=m,binary_sha256=binary_sha,assets=assets))
    assert len(rows)==4649
    with (OUT/'ab_inputs.jsonl').open('w',encoding='utf-8') as f:
        for r in rows:f.write(json.dumps(r,separators=(',',':'))+'\n')
    p=dict(schema='P0-2AB-fixed-print-count-audit-v1',utc=datetime.now(timezone.utc).isoformat(),
        timing='Post hoc study; existing development and 13--17nm label counts already exposed. Sealed before A/B image auditing.',
        tasks={'A':'4 versus8 foreground connectivity; boundary extraction and cached nominal distance unchanged',
               'B':'Original8-connected topology AND every original corresponding pair satisfies area support'},
        overlap_definition='intersection/min(target_area,print_area)',iou_definition='intersection/union',
        primary_overlap_cutoff=.5,cutoffs=[.25,.5,.75],
        rationale='A priori quartile grid for weak/majority/strong area agreement; .50 means at least half the smaller component (overlap) or union (IoU). No process-validation basis; retain all results without model-score selection.',
        no_pruning_repair='Never let removing weak overlap edges turn an original split/merge failure into a pass. B is a conjunction with original topology, not replacement by a pruned graph.',
        equality='Ratios >= cutoff pass. Integer comparison4*intersection >= numerator*denominator avoids floating ambiguity.',
        physical_scope='Digital-rule sensitivity only; no manufacturing calibration or physical continuity claim.',
        fixed_endpoint='Supplied fixedILT nominalSOCS24,15nm symmetricLinf,originalboundaryrule,original cohorts',
        binary_identity='Require exact packed nominal print hash. Reuse supplied printed PNG only when identical; otherwise replay frozen nominal simulator and require hash identity; abort if mismatched.',
        no_training=True,default_scope='LAST',variants=VARIANTS,
        inputs_sha256=sha(OUT/'ab_inputs.jsonl'),script_sha256=sha(Path(__file__)),sources_sha256=sources)
    p['fingerprint']=fp(p);write(OUT/'ab_plan.json',p)
    print('P0-2A/B PROTOCOL SEALED',p['fingerprint'],len(rows),'unique windows',flush=True)

def locked():
    p=read(OUT/'ab_plan.json');assert fp({k:v for k,v in p.items() if k!='fingerprint'})==p['fingerprint']
    assert sha(Path(__file__))==p['script_sha256'] and sha(OUT/'ab_inputs.jsonl')==p['inputs_sha256']
    for name,h in p['sources_sha256'].items():assert sha(ROOT/name)==h,name
    return p

def components(t,b,connectivity):
    import cv2, numpy as np
    nt,lt,st,_=cv2.connectedComponentsWithStats(t.astype(np.uint8),connectivity=connectivity)
    nb,lb,sb,_=cv2.connectedComponentsWithStats(b.astype(np.uint8),connectivity=connectivity)
    code,area=np.unique(lt[t & b].astype(np.int64)*nb+lb[t & b],return_counts=True)
    aa=code//nb;bb=code%nb
    da=np.bincount(aa,minlength=nt)[1:];db=np.bincount(bb,minlength=nb)[1:]
    q=bool((da==1).all() and (db==1).all())
    result=dict(target_components=nt-1,printed_components=nb-1,
        missing_target_components=int((da==0).sum()),merged_printed_components=int((db>1).sum()),
        split_target_components=int((da>1).sum()),extra_printed_components=int((db==0).sum()),topology_pass=q)
    if q and len(area):
        ta=st[aa,cv2.CC_STAT_AREA];pa=sb[bb,cv2.CC_STAT_AREA]
        denominators={'overlap':np.minimum(ta,pa),'iou':ta+pa-area}
        for name,denom in denominators.items():
            result['minimum_'+name]=float((area/denom).min())
            for n in (1,2,3): result[f'{name}_{n/4:.2f}']=bool((4*area>=n*denom).all())
    else:
        for name in ('overlap','iou'):
            result['minimum_'+name]=None
            for n in (1,2,3):result[f'{name}_{n/4:.2f}']=False
    return result

def run():
    import cv2, numpy as np
    p=locked();cv2.setNumThreads(2);rows=lines(OUT/'ab_inputs.jsonl')
    done=lines(OUT/'ab_per_window.jsonl') if (OUT/'ab_per_window.jsonl').exists() else []
    assert [r['id'] for r in done]==[r['id'] for r in rows[:len(done)]]
    replay=None;kernel=scales=None;start=last=time.monotonic()
    def image(asset):
        path=ROOT/asset['path'];assert sha(path)==asset['sha256'],str(path)
        a=cv2.imread(str(path),cv2.IMREAD_UNCHANGED);assert a is not None and a.dtype==np.uint8
        if a.ndim==3:
            assert np.array_equal(a[:,:,0],a[:,:,1]) and np.array_equal(a[:,:,0],a[:,:,2])
            if a.shape[2]==4:assert (a[:,:,3]==255).all()
            a=a[:,:,0]
        assert a.shape==(2048,2048) and np.isin(a,[0,255]).all()
        return a>=128
    with (OUT/'ab_per_window.jsonl').open('a',encoding='utf-8') as f:
        for r in rows[len(done):]:
            t=image(r['assets']['target']);b=image(r['assets']['printed']);replayed=False
            if hashlib.sha256(np.packbits(b).tobytes()).hexdigest()!=r['binary_sha256']:
                if replay is None:
                    import torch
                    torch.set_num_threads(4)
                    tree=ast.parse((PROJECT/'tools/prepare_via_label_simulation.py').read_text(encoding='utf-8'))
                    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='simulate')
                    namespace={};exec(compile(ast.Module(body=[node],type_ignores=[]),'<archived-simulator>','exec'),namespace)
                    replay=namespace['simulate'];folder=BASE/'independent_labels_20261028/upstream'
                    kernel=torch.load(folder/'kernel/kernels/focus.pt',map_location='cuda:0',weights_only=True).permute(2,0,1)
                    scales=torch.load(folder/'kernel/scales/focus.pt',map_location='cuda:0',weights_only=True)
                mask=image(r['assets']['pixelILT'])
                with torch.inference_mode(): b=replay(torch.as_tensor(mask.astype(np.float32),device='cuda:0'),kernel,scales,1.).cpu().numpy()>=.5
                assert hashlib.sha256(np.packbits(b).tobytes()).hexdigest()==r['binary_sha256'],'Nominal hash replay mismatch '+r['id']
                replayed=True
            reconstructed=np.zeros_like(t)
            for rec in r['records']:
                x,y,w,h=rec['bbox_px'];reconstructed[y:y+h,x:x+w]=True
            assert np.array_equal(t,reconstructed)
            # Cropping preserves foreground components: no wrap, dilation or erosion.
            yy,xx=np.nonzero(t|b);bounds=(slice(yy.min(),yy.max()+1),slice(xx.min(),xx.max()+1))
            c8=components(t[bounds],b[bounds],8);c4=components(t[bounds],b[bounds],4)
            for k in ['target_components','printed_components',*FIELDS]:assert c8[k]==r['metrics'][k],(r['id'],k)
            assert c8['topology_pass']==r['metrics']['one_to_one_component_correspondence']
            d=r['metrics']['symmetric_boundary_Linf_max_nm'];boundary_ok=d is not None and d<=15
            labels={'8_base':int(not(c8['topology_pass'] and boundary_ok)),
                    '4_base':int(not(c4['topology_pass'] and boundary_ok))}
            for name in VARIANTS[2:]:labels[name]=int(not(c8['topology_pass'] and boundary_ok and c8[name[2:]]))
            assert labels['8_base']==r['label']
            assert all(labels[n]>=labels['8_base'] for n in VARIANTS[2:])
            obj=dict(id=r['id'],cohorts=r['cohorts'],distance_nm=d,binary_sha256=r['binary_sha256'],
                     replayed=replayed,components8=c8,components4=c4,labels=labels)
            f.write(json.dumps(obj,separators=(',',':'))+'\n');f.flush();done.append(obj)
            if time.monotonic()-last>=25 or len(done)==len(rows):
                print(f'P0-2A/B {len(done)}/{len(rows)}; {time.monotonic()-start:.1f}s; replays {sum(x["replayed"] for x in done)}',flush=True);last=time.monotonic()
    result=[]
    for cohort in COHORTS:
        rr=[r for r in done if cohort in r['cohorts']]
        for variant in VARIANTS:
            target='components4' if variant=='4_base' else 'components8'
            out=dict(cohort=cohort,variant=variant,windows=len(rr),
                passing=sum(r['labels'][variant]==0 for r in rr),failures=sum(r['labels'][variant]==1 for r in rr),
                pass_to_failure=sum(r['labels']['8_base']==0 and r['labels'][variant]==1 for r in rr),
                failure_to_pass=sum(r['labels']['8_base']==1 and r['labels'][variant]==0 for r in rr),
                target_component_changes=sum(r[target]['target_components']!=r['components8']['target_components'] for r in rr),
                printed_component_changes=sum(r[target]['printed_components']!=r['components8']['printed_components'] for r in rr),
                topology_vector_changes=sum(any(r[target][k]!=r['components8'][k] for k in FIELDS) for r in rr),
                topology_pass_changes=sum(r[target]['topology_pass']!=r['components8']['topology_pass'] for r in rr),
                correspondence_support_rejections=sum(r['components8']['topology_pass'] and not r['components8'][variant[2:]] for r in rr) if variant not in VARIANTS[:2] else 0)
            out.update({k+'_total':sum(r[target][k] for r in rr) for k in FIELDS});result.append(out)
    table(OUT/'ab_counts.csv',result)
    locked()
    write(OUT/'ab_results.json',dict(plan_fingerprint=p['fingerprint'],unique_windows=len(done),
        baseline_nominal_hashes_and_topology_exact=True,baseline_labels_exact=True,
        simulator_replays=sum(r['replayed'] for r in done),seconds=time.monotonic()-start,
        software=dict(python=sys.version,opencv=cv2.__version__,numpy=np.__version__),
        files_sha256={n:sha(OUT/n) for n in ('ab_per_window.jsonl','ab_counts.csv')},
        manufacturing_calibration=False,training_runs=0,default_scope='LAST'))
    for r in result:print('AB RESULT',json.dumps(r),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('action',choices=['seal','run']);args=a.parse_args()
    seal() if args.action=='seal' else run()
