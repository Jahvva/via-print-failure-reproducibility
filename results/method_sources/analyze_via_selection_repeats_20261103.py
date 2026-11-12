"""Equal subset-weighted summaries and paired group / exploratory crossed bootstrap."""
import csv
import json
import math
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tools.prepare_via_ilt_proxy import read,write,sha
from tools.run_via_selection_repeats_20261103 import OUT,DATA,ARMS,MODEL_SEEDS,locked,event
DOMAINS=['calibration','AES_spatial_review','GCD_development_review'];METRICS=['FPR95','FPR98','AP']

def measure(y,s):
    positive=np.sort(s[y==1])[::-1]
    fprs=[100*float((s[y==0]>=positive[math.ceil(r*len(positive))-1]).mean()) for r in [.95,.98]]
    order=np.argsort(-s,kind='stable');yy=y[order];ss=s[order];ends=np.r_[np.flatnonzero(np.diff(ss)!=0),len(y)-1]
    tp=np.cumsum(yy)[ends];ap=float(np.sum(np.diff(np.r_[0.,tp/len(positive)])*tp/(ends+1)))
    return np.array(fprs+[ap])

def csvwrite(name,rows):
    with (OUT/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def analyze():
    p=locked();assert any(json.loads(s)['name']=='review_complete' for s in (OUT/'events.jsonl').read_text().splitlines())
    rows={r['id']:r for r in map(json.loads,(DATA/'samples.jsonl').read_text().splitlines())}
    full=[];subset_means=[];means=[];contrasts=[];points=[];distributions={};inputs={}
    cuts=read(OUT/'calibration_locked.json')['thresholds95_98']
    for domain in DOMAINS:
        files=[]
        for arm in ARMS:
            for seed in MODEL_SEEDS:
                path=OUT/'runs'/f'{arm}_s{seed}'/(domain+'_predictions.json');files.append(read(path));inputs[str(path.relative_to(ROOT))]=sha(path)
        ids=files[0]['ids'];y=np.array(files[0]['y']);scores=np.array([f['margin64'] for f in files])
        assert all(f['ids']==ids and f['y']==files[0]['y'] for f in files)
        original=np.array([measure(y,s) for s in scores]).reshape(2,3,3,3)
        for j,arm in enumerate(ARMS):
            policy=arm.split('_')[0];rep=int(arm[-1]);pi=j//3;ri=j%3
            for k,seed in enumerate(MODEL_SEEDS):
                f=files[3*j+k];m=f['metrics'];v=original[pi,ri,k]
                assert np.allclose(v,[100*m['curve']['95']['fpr'],100*m['curve']['98']['fpr'],m['auprc']],rtol=0,atol=1e-12)
                full.append({'domain':domain,'policy':policy,'subset':rep,'arm':arm,'model_seed':seed,'n':len(y),**dict(zip(METRICS,v.tolist())),
                    'hard_recall95':100*m['curve']['95']['hard_recall'],'hard_recall98':100*m['curve']['98']['hard_recall']})
                if domain!='calibration':
                    selected=scores[j*3+k]>=cuts[f'{arm}_s{seed}']['98'];hard=np.array(f['hard_mask'],bool)
                    points.append({'domain':domain,'arm':arm,'model_seed':seed,'AES98_threshold':cuts[f'{arm}_s{seed}']['98'],
                      'actual_recall':float(selected[y==1].mean()*100),'actual_FPR':float(selected[y==0].mean()*100),'actual_hard_recall':float(selected[hard].mean()*100)})
            subset_means.append({'domain':domain,'policy':policy,'subset':rep,'arm':arm,**dict(zip(METRICS,original[pi,ri].mean(0).tolist()))})
        groups={}
        for j,i in enumerate(ids):groups.setdefault(rows[i]['spatial_component'],[]).append(j)
        assert None not in groups
        pools=[np.array(groups[g],int) for g in sorted(groups)];rng=np.random.default_rng(p['bootstrap_seeds'][domain])
        crossed_rng=np.random.default_rng(p['bootstrap_seeds'][domain]+100000)
        draws=[];subset_indices=[];seed_indices=[];crossed=[]
        for _ in range(1000):
            take=np.concatenate([pools[j] for j in rng.integers(0,len(pools),len(pools))]);yy=y[take]
            # Draw these even if the evaluation resample is invalid, preserving the archived RNG definition.
            rs=crossed_rng.integers(0,3,(2,3));ss=crossed_rng.integers(0,3,3)
            if len(np.unique(yy))<2:continue
            value=np.array([measure(yy,s[take]) for s in scores]).reshape(2,3,3,3)
            draws.append(value);subset_indices.append(rs);seed_indices.append(ss)
            crossed.append(np.array([value[j][rs[j]][:,ss].mean((0,1)) for j in [0,1]]))
        draws=np.array(draws);crossed=np.array(crossed);assert len(draws)>=950
        distributions[domain]=draws;distributions[domain+'_subset_indices']=np.array(subset_indices);distributions[domain+'_seed_indices']=np.array(seed_indices)
        distributions[domain+'_crossed']=crossed
        for pi,policy in enumerate(['C1','C2']):
            sm=original[pi].mean(1);v=sm.mean(0);conditional=draws[:,pi].mean((1,2));ci=np.quantile(conditional,[.025,.975],axis=0)
            for k,metric in enumerate(METRICS):
                means.append({'domain':domain,'policy':policy,'metric':metric,'mean':float(v[k]),'subset_mean_sd_ddof1':float(sm[:,k].std(ddof=1)),
                  'subset_mean_min':float(sm[:,k].min()),'subset_mean_max':float(sm[:,k].max()),'subset_count':3,'seeds_per_subset':3,
                  'conditional_ci95_low':float(ci[0,k]),'conditional_ci95_high':float(ci[1,k])})
        fixed_delta=original[1].mean((0,1))-original[0].mean((0,1))
        for kind,boot in [('fixed_fits_group',draws[:,1].mean((1,2))-draws[:,0].mean((1,2))),('exploratory_crossed',crossed[:,1]-crossed[:,0])]:
            ci=np.quantile(boot,[.025,.975],axis=0)
            for k,metric in enumerate(METRICS):
                contrasts.append({'domain':domain,'candidate':'C2','reference':'C1','metric':metric,'mean_difference':float(fixed_delta[k]),
                  'interval_type':kind,'ci95_low':float(ci[0,k]),'ci95_high':float(ci[1,k]),'evaluation_groups':len(pools),'valid_bootstraps':len(draws)})
        print('ANALYZED',domain,'groups',len(pools),'valid',len(draws),flush=True)
    np.savez_compressed(OUT/'bootstrap_distributions.npz',**distributions)
    for name,data in [('all_metrics.csv',full),('subset_means.csv',subset_means),('policy_means.csv',means),('contrasts.csv',contrasts),('locked_operating_points.csv',points)]:csvwrite(name,data)
    results={'plan_fingerprint':p['fingerprint'],'means':means,'subset_means':subset_means,'contrasts':contrasts,'input_sha256':inputs,
      'training_accounting':read(OUT/'training_accounting.json'),'all18retained':True,'default_scope':'LAST','independent_final_validation':False,
      'uncertainty_scope':'Fixed-fit group intervals are conditional. Crossed intervals are exploratory with only3 independent selection replicates perpolicy and3 shared modelseeds; not9 independent subsets, no pvalue or confirmatory claim.'}
    write(OUT/'results.json',results);event('analysis_completed',{'sha256':sha(OUT/'results.json'),'all18retained':True})
    lines=['# C1/C2 独立选样重复实验','',
      '每种随机化选样策略3套独立子集，每套3个相同的初始化种子，共18个新拟合；每套822例、705失败/117正常、600步，全部终点保留。原确定性C1/C2作为历史参考，不混入新三重复均值。',
      'C1在类内几何medoid最近ceil(1.25*k)候选中无放回抽样；C2从类内独立随机起点做最远点抽样并随机处理并列。这是明确修订的随机化策略，不能冒称原确定性算法本来就有选样随机性。',
      '覆盖距离只接受FIT几何向量；标准化、分族权重、固定半径全由FIT确定，不使用验证标签。FIT标签只固定训练类别配额，选样后才读取FIT光学诊断检查模式。',
      '', '| 域 | 策略 | 三套子集的FPR98均值（各3种子） | 总均值 | 子集均值SD |','|---|---|---|---:|---:|']
    for domain in DOMAINS:
        for policy in ['C1','C2']:
            rr=[r for r in subset_means if r['domain']==domain and r['policy']==policy];m=next(r for r in means if r['domain']==domain and r['policy']==policy and r['metric']=='FPR98')
            lines.append(f"| {domain} | {policy} | "+', '.join(f"{r['FPR98']:.2f}%" for r in rr)+f" | {m['mean']:.2f}% | {m['subset_mean_sd_ddof1']:.2f}pp |")
    lines+=['','| 域 | C2-C1 ΔFPR98 | 条件组自举95%区间 | 探索性交叉自举95%区间 |','|---|---:|---|---|']
    for domain in DOMAINS:
        rr=[r for r in contrasts if r['domain']==domain and r['metric']=='FPR98'];a,b=rr
        lines.append(f"| {domain} | {a['mean_difference']:+.2f}pp | [{a['ci95_low']:+.2f}, {a['ci95_high']:+.2f}] | [{b['ci95_low']:+.2f}, {b['ci95_high']:+.2f}] |")
    audit=read(OUT/'mode_coverage_audit.json')
    lines+=['','## 模式覆盖与证据边界','',f"FIT模式计数：{audit['FIT_mode_counts']}。支持数>=10而无代表的模式×几何组合共{len(audit['missing_supported_cross_modes'])}个，详见FIT_mode_by_motif.csv。",
      '距离和固定半径覆盖只描述几何摘要空间；拓扑类别、边界距离带、矩形数×最近边间隙是已观察FIT诊断，不保证完整覆盖物理失效机制。相同摘要可对应不同真实布局；报告摘要碰撞和裁剪比例。',
      '独立性是条件于同一FIT池的独立随机选样；允许且报告成员重叠，不能解释为独立芯片。三个共享模型种子交叉保留，九个拟合不能作为九套独立选样。',
      '每域1000次配对归档组自举；条件区间固定18个模型。另以独立于各策略的子集重抽样和全局共享模型种子重抽样给出探索性交叉区间，仅3个层级，精度有限。AES/GCD均已暴露开发域。',
      '全部FPR95/AP、逐模型结果、锁定AES阈值后的实际召回/FPR保留；曲线FPR98不等同部署达到98%召回。默认LAST、原标签、旧权重、原始划分及外部候选不变。','']
    (OUT/'EXPERIMENT_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    for r in contrasts:
        if r['metric']=='FPR98':print(r,flush=True)

if __name__=='__main__':analyze()
