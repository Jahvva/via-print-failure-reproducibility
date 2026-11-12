"""Empirical operating points; validation thresholds and test curves stay separate."""
import math
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve, precision_recall_curve


def validate_predictions(y, score):
    y, score = np.asarray(y, dtype=int), np.asarray(score, dtype=float)
    if y.ndim!=1 or score.shape!=y.shape or not len(y): raise ValueError('Invalid prediction arrays')
    if not np.isin(y,[0,1]).all() or not np.isfinite(score).all(): raise ValueError('Nonbinary/nonfinite predictions')
    return y, score


def threshold_for_recall(y, score, target):
    y, score = validate_predictions(y, score)
    if not 0 < target <= 1: raise ValueError('Recall target must be in (0,1]')
    positives = np.sort(score[y==1])[::-1]
    if not len(positives): raise ValueError('Recall requires positive examples')
    return float(positives[math.ceil(target*len(positives))-1])


def confusion(y, score, threshold):
    y, score = validate_predictions(y, score); pred = score>=threshold
    tp=int(np.sum(pred & (y==1))); fp=int(np.sum(pred & (y==0)))
    fn=int(np.sum(~pred & (y==1))); tn=int(np.sum(~pred & (y==0)))
    return {'threshold':float(threshold),'tp':tp,'fp':fp,'fn':fn,'tn':tn,'fa':fp,
            'recall':tp/(tp+fn) if tp+fn else None,'fpr':fp/(fp+tn) if fp+tn else None,
            'precision':tp/(tp+fp) if tp+fp else 0.,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.}


def evaluate_scores(y, score, locked_thresholds=None, curves=True):
    y,score=validate_predictions(y,score); both=len(np.unique(y))==2
    result={'n':len(y),'hs':int(y.sum()),'nhs':int((y==0).sum()),
            'auroc':float(roc_auc_score(y,score)) if both else None,
            'auprc':float(average_precision_score(y,score)) if y.any() else None,
            'at_half':confusion(y,score,.5),'empirical_curve_points':{},'locked_validation_thresholds':{}}
    for target in (.95,.98):
        key=f'{target:.2f}'
        result['empirical_curve_points'][key]=confusion(y,score,threshold_for_recall(y,score,target)) if both else None
    for key, threshold in (locked_thresholds or {}).items():
        result['locked_validation_thresholds'][key]=confusion(y,score,threshold)
    if curves and both:
        fpr,tpr,t=roc_curve(y,score,drop_intermediate=False)
        precision,recall,pt=precision_recall_curve(y,score)
        result['roc']={'fpr':fpr.tolist(),'recall':tpr.tolist(),'threshold':[float(v) if np.isfinite(v) else None for v in t]}
        result['pr']={'precision':precision.tolist(),'recall':recall.tolist(),'threshold':pt.tolist()}
    return result


def paired_bootstrap(y, baseline, candidate, groups, target=.98, repetitions=1000, seed=20261003):
    y,baseline=validate_predictions(y,baseline); _,candidate=validate_predictions(y,candidate)
    groups=np.asarray(groups)
    if len(groups)!=len(y): raise ValueError('Group array length mismatch')
    keys,inverse=np.unique(groups,return_inverse=True)
    order=np.argsort(inverse); indices=np.split(order,np.flatnonzero(np.diff(inverse[order]))+1)
    rng=np.random.default_rng(seed); differences=[]; relative=[]
    for _ in range(repetitions):
        idx=np.concatenate([indices[k] for k in rng.integers(len(keys),size=len(keys))]); yy=y[idx]
        if len(np.unique(yy))!=2: continue
        f0=confusion(yy,baseline[idx],threshold_for_recall(yy,baseline[idx],target))['fpr']
        f1=confusion(yy,candidate[idx],threshold_for_recall(yy,candidate[idx],target))['fpr']
        differences.append(f1-f0)
        if f0>0: relative.append((f0-f1)/f0)
    if not differences: raise ValueError('No valid bootstrap replicates')
    return {'method':'paired_geometry_group_bootstrap','target_recall':target,'valid_replicates':len(differences),
            'candidate_minus_baseline_fpr_ci95':np.quantile(differences,[.025,.975]).tolist(),
            'relative_fpr_reduction_ci95':np.quantile(relative,[.025,.975]).tolist() if relative else None,
            'interpretation':'Empirical curve comparison, not deployment threshold or causal lithography proof.'}
