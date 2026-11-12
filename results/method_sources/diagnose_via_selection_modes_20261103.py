"""Post-selection FIT mode audit. Geometry coverage accepts coordinates, never labels."""
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tools.prepare_via_ilt_proxy import read,write,sha,fp
from tools.run_via_selection_repeats_20261103 import OUT,DATA,PRIOR,ARMS,locked,event

def distances(target,selected):
    # Rowwise computation avoids an N x K x D temporary and accepts no label/score array.
    return np.array([np.sqrt(np.min(np.sum((selected-row)**2,axis=1))) for row in target])

def summary(d,radii):
    return {'n':len(d),'mean_distance':float(d.mean()) if len(d) else None,
      'p95_distance':float(np.quantile(d,.95)) if len(d) else None,
      **{f'fraction_within_{k}':float((d<=v+1e-10).mean()) if len(d) else None for k,v in radii.items()}}

def motif(records):
    n=len(records);count='1' if n==1 else '2-4' if n<=4 else '5-8' if n<=8 else '9+'
    if n==1:return count+'|isolated'
    x=np.array([[r['center_x'],r['center_y']] for r in records]);w=np.array([[r['width'],r['height']] for r in records])
    delta=np.maximum(np.abs(x[:,None,:]-x[None,:,:])-(w[:,None,:]+w[None,:,:])/2,0)
    d=np.sqrt(np.sum(delta**2,axis=2));np.fill_diagonal(d,np.inf)
    return count+('|gap<=142nm' if d.min()<=142 else '|gap>142nm')

def csvwrite(name,rows):
    with (OUT/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def run():
    p=locked();assert not (OUT/'mode_coverage_audit.json').exists(),'Audit sealed; do not rewrite'
    subsets=read(OUT/'subsets.json');contract=read(OUT/'coverage_contract.json');radii=contract['radii']
    with np.load(OUT/'fit_geometry.npz') as a:ids=a['ids'].tolist();z=a['transformed'];raw=a['raw'];center=a['center'];scale=a['scale'];active=a['active']
    fit=set(ids);index={i:j for j,i in enumerate(ids)}
    # Discard all non-FIT metadata before inspecting a label or optical metric.
    rows={r['id']:r for r in map(json.loads,(DATA/'samples.jsonl').read_text().splitlines()) if r['id'] in fit}
    optical={};inputs={}
    regression=ROOT/'via_experiment/ilt_proxy_dataset_20261029/regression_targets.jsonl'
    inputs[str(regression.relative_to(ROOT))]=sha(regression)
    for r in map(json.loads,regression.read_text().splitlines()):
        if r['id'] in fit:optical[r['id']]=r['targets']['nominal']
    for i in ids:
        if i not in optical:
            path=DATA/'label_cache'/(fp(i)+'.json');r=read(path)
            assert r['id']==i and r['quality_pass'];optical[i]=r['metrics'];inputs[str(path.relative_to(ROOT))]=sha(path)
    modes={};tags={};motifs={}
    counts=['missing_target_components','merged_printed_components','split_target_components','extra_printed_components']
    for i in ids:
        r=optical[i];d=r.get('symmetric_boundary_Linf_max_nm');valid=r.get('boundary_distance_valid',d is not None)
        valid=bool(valid and d is not None and math.isfinite(d));topology=any(r.get(k,0)>0 for k in counts) or r.get('one_to_one_component_correspondence') is False
        failure=topology or not valid or d>15
        assert int(failure)==rows[i]['nominal_label'],i
        if topology or not valid:mode='topology_or_undefined_failure'
        elif d>18:mode='boundary_failure_gt18nm'
        elif d>15:mode='boundary_failure_15to18nm'
        elif d>=14:mode='passing_boundary_14to15nm'
        else:mode='passing_clear_lt14nm'
        modes[i]=mode;tags[i]=[k for k in counts if r.get(k,0)>0]+(['undefined_boundary'] if not valid else [])
        motifs[i]=motif(rows[i]['records'])
    coverage=[];mode_rows=[];motif_rows=[];cross_rows=[];overlap=[]
    all_modes=sorted(set(modes.values()));all_tags=sorted({t for a in tags.values() for t in a})
    for arm in ARMS:
        chosen=set(subsets[arm]);take=[index[i] for i in subsets[arm]];d=distances(z,z[take]);unselected=np.array([i not in chosen for i in ids])
        for scope,mask in [('all_FIT',np.ones(len(ids),bool)),('unselected_FIT',unselected)]:
            coverage.append({'arm':arm,'scope':scope,**summary(d[mask],radii)})
        groups=[('exclusive_mode',m,[i for i in ids if modes[i]==m]) for m in all_modes]
        groups += [('overlapping_topology_tag',t,[i for i in ids if t in tags[i]]) for t in all_tags]
        for kind,name,members in groups:
            ix=[index[i] for i in members];hits=len(chosen.intersection(members))
            mode_rows.append({'arm':arm,'kind':kind,'mode':name,'FIT_n':len(members),'selected_n':hits,'selected_fraction':hits/len(members),
                'supported_mode':len(members)>=10,'zero_representatives':hits==0,'thin_lt5':hits<5,**{k:v for k,v in summary(d[ix],radii).items() if k!='n'}})
        for name in sorted(set(motifs.values())):
            members=[i for i in ids if motifs[i]==name];hits=len(chosen.intersection(members))
            motif_rows.append({'arm':arm,'motif':name,'FIT_n':len(members),'selected_n':hits,'zero_representatives':hits==0,'thin_lt5':hits<5})
        for mode in all_modes:
            for name in sorted(set(motifs.values())):
                members=[i for i in ids if modes[i]==mode and motifs[i]==name]
                if members:
                    hits=len(chosen.intersection(members));cross_rows.append({'arm':arm,'mode':mode,'motif':name,'FIT_n':len(members),'selected_n':hits,'supported_ge10':len(members)>=10,'zero_representatives':hits==0,'thin_lt5':hits<5})
        for other in ARMS:
            if other<=arm:continue
            common=len(chosen.intersection(subsets[other]));overlap.append({'arm1':arm,'arm2':other,'intersection':common,'Jaccard':common/(1644-common),'fraction_shared':common/822})
    output={'plan_fingerprint':p['fingerprint'],'selection_was_already_sealed':True,'no_prediction_or_checkpoint_read':True,
      'validation_labels_used':False,'mode_label_scope':'FIT only, post-selection, no feedback','radii':radii,
      'FIT_mode_counts':dict(Counter(modes.values())),'FIT_motif_counts':dict(Counter(motifs.values())),
      'FIT_n':len(ids),'unique_descriptor_vectors_rounded10':len(np.unique(np.round(z,10),axis=0)),
      'clipped_active_entries_fraction':float((np.abs(((raw-center)/scale)[:,active])>5).mean()),
      'coverage':coverage,'missing_supported_cross_modes':[r for r in cross_rows if r['supported_ge10'] and r['zero_representatives']],
      'interpretation':'Summary-space coverage is not physical-process coverage. Optical taxonomy and count/gap motifs are observed FIT modes only; shared fixed design/mask, no complete failure-mechanism guarantee.',
      'diagnostic_thresholds':'Mode support>=10 and thin<5 are descriptive audit flags, not performance gates or subset-selection criteria.',
      'input_hashes':inputs}
    csvwrite('geometry_coverage.csv',coverage);csvwrite('FIT_mode_coverage.csv',mode_rows);csvwrite('FIT_motif_coverage.csv',motif_rows);csvwrite('FIT_mode_by_motif.csv',cross_rows);csvwrite('subset_overlap.csv',overlap)
    write(OUT/'mode_coverage_audit.json',output)
    event('post_selection_FIT_mode_audit_sealed',{'sha256':sha(OUT/'mode_coverage_audit.json'),'no_validation_labels':True,'no_new_model_scores':True})
    print('COVERAGE AUDIT: FIT-only geometry; no validation labels; coverage routine has no labels argument.',flush=True)
    print('FIT mode counts:',output['FIT_mode_counts'],flush=True)
    print('Missing supported mode x motif combinations:',len(output['missing_supported_cross_modes']),flush=True)
    for r in coverage:
        if r['scope']=='unselected_FIT':print(r,flush=True)

if __name__=='__main__':run()
