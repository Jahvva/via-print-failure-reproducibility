"""Frozen contrast analysis and Python figures for the coverage/exposure experiment."""
import argparse
from collections import Counter
from pathlib import Path
import csv
import json
import math
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tools.prepare_via_ilt_proxy import read,write,sha,fp
from tools.run_via_coverage_diversity_20261103 import OUT,DATA,PRIOR,SEEDS,NEW_ARMS,locked,event
ARMS=['A_SMALL','B_LARGE',*NEW_ARMS]
DOMAINS=['calibration','AES_spatial_review','GCD_development_review']
METRICS=['FPR95','FPR98','AP']
CONTRASTS=[('C2_DIVERSE','C1_COMPACT'),('E_LARGE','E_SMALL'),('C1_COMPACT','A_SMALL'),
           ('C2_DIVERSE','A_SMALL'),('B_LARGE','A_SMALL'),('E_LARGE','B_LARGE')]

def csvwrite(name,rows):
    with (OUT/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def seal():
    assert not (OUT/'analysis_plan.json').exists()
    assert not list((OUT/'runs').glob('*/AES_spatial_review_predictions.json'))
    p={'training_plan_fingerprint':read(OUT/'plan.json')['fingerprint'],
       'source_sha256':sha(Path(__file__)),'bootstrap_replicates':1000,
       'RNG_by_domain':dict(zip(DOMAINS,[2026110301,2026110302,2026110303])),
       'contrasts':[list(c) for c in CONTRASTS],'primary_contrasts':2,
       'pointwise_conditional_intervals':True,'before_new_review_inference':True,
       'seed_set_fixed':list(SEEDS),'no_method_seed_or_budget_selection':True}
    p['fingerprint']=fp(p);write(OUT/'analysis_plan.json',p)
    event('contrast_analysis_locked_before_review',{'fingerprint':p['fingerprint']})
    print('Contrast analysis locked before new development-review inference.')

def measure(y,s):
    ps=np.sort(s[y==1])[::-1];out=[]
    for r in [.95,.98]:out.append(100*float(np.mean(s[y==0]>=ps[math.ceil(r*len(ps))-1])))
    order=np.argsort(-s,kind='stable');yy=y[order];ss=s[order]
    ends=np.r_[np.flatnonzero(np.diff(ss)!=0),len(yy)-1];tp=np.cumsum(yy)[ends]
    out.append(float(np.sum(np.diff(np.r_[0.,tp/len(ps)])*tp/(ends+1))))
    return np.array(out)

def directory(arm,seed):
    if arm in ['A_SMALL','B_LARGE']:return PRIOR/'runs'/f'{"SMALL" if arm=="A_SMALL" else "LARGE"}_s{seed}'
    return OUT/'runs'/f'{arm}_s{seed}'

def analyze():
    locked();ap=read(OUT/'analysis_plan.json');assert sha(Path(__file__))==ap['source_sha256']
    assert fp({k:v for k,v in ap.items() if k!='fingerprint'})==ap['fingerprint']
    assert any(json.loads(s)['name']=='all_development_review_predictions_complete' for s in (OUT/'events.jsonl').read_text().splitlines())
    rows={r['id']:r for r in map(json.loads,(DATA/'samples.jsonl').read_text().splitlines())}
    full=[];means=[];contrasts=[];locked_points=[];distributions={}
    for domain in DOMAINS:
        files=[read(directory(a,s)/(domain+'_predictions.json')) for a in ARMS for s in SEEDS]
        ids=files[0]['ids'];y=np.array(files[0]['y']);scores=np.array([r['margin64'] for r in files])
        for f in files:assert f['ids']==ids and f['y']==files[0]['y']
        original=np.array([measure(y,s) for s in scores]).reshape(6,3,3)
        cuts=read(OUT/'calibration_locked.json')['thresholds95_98']
        for j,arm in enumerate(ARMS):
            for k,seed in enumerate(SEEDS):
                f=files[3*j+k];m=f['metrics'];v=original[j,k]
                assert np.allclose(v,[m['curve']['95']['fpr']*100,m['curve']['98']['fpr']*100,m['auprc']],rtol=0,atol=1e-12)
                full.append({'domain':domain,'arm':arm,'seed':seed,'n':len(y),'FPR95':v[0],'FPR98':v[1],'AP':v[2],
                             'hard_recall95':m['curve']['95']['hard_recall']*100,'hard_recall98':m['curve']['98']['hard_recall']*100})
                if domain!='calibration':
                    selected=scores[3*j+k]>=cuts[f'{arm}_s{seed}']['98']
                    locked_points.append({'domain':domain,'arm':arm,'seed':seed,'target_recall':98,
                       'actual_recall':float(selected[y==1].mean()*100),'actual_FPR':float(selected[y==0].mean()*100)})
        groups={}
        for j,i in enumerate(ids):groups.setdefault(rows[i]['spatial_component'],[]).append(j)
        pools=[np.array(groups[g],int) for g in sorted(groups)];rng=np.random.default_rng(ap['RNG_by_domain'][domain])
        draws=[]
        for _ in range(ap['bootstrap_replicates']):
            take=np.concatenate([pools[j] for j in rng.integers(0,len(pools),len(pools))]);yy=y[take]
            if len(np.unique(yy))<2:continue
            draws.append(np.array([measure(yy,s[take]) for s in scores]).reshape(6,3,3))
        draws=np.array(draws);assert len(draws)>=.95*ap['bootstrap_replicates'];distributions[domain]=draws
        for j,arm in enumerate(ARMS):
            point=original[j].mean(0);ci=np.quantile(draws[:,j].mean(1),[.025,.975],axis=0)
            means.append({'domain':domain,'arm':arm,**{metric:float(point[k]) for k,metric in enumerate(METRICS)}})
        for candidate,reference in CONTRASTS:
            a,b=ARMS.index(candidate),ARMS.index(reference);delta=original[a]-original[b]
            ci=np.quantile((draws[:,a]-draws[:,b]).mean(1),[.025,.975],axis=0)
            for k,metric in enumerate(METRICS):
                contrasts.append({'domain':domain,'candidate':candidate,'reference':reference,'metric':metric,
                     'mean_difference':float(delta[:,k].mean()),'ci95_low':float(ci[0,k]),'ci95_high':float(ci[1,k]),
                     'seed03_difference':float(delta[0,k]),'seed04_difference':float(delta[1,k]),'seed05_difference':float(delta[2,k]),
                     'bootstrap_units':len(pools),'valid_replicates':len(draws)})
        print('ANALYZED',domain,flush=True)
    csvwrite('all_metrics.csv',full);csvwrite('method_means.csv',means);csvwrite('contrasts.csv',contrasts);csvwrite('locked_operating_points.csv',locked_points)
    np.savez_compressed(OUT/'bootstrap_distributions.npz',**distributions)
    costs=[]
    for arm in ARMS:
        for seed in SEEDS:
            s=read(directory(arm,seed)/'summary.json');a=read(OUT/'sampling_audit.json')[arm][str(seed)]
            costs.append({'arm':arm,'seed':seed,'steps':s['optimizer_updates'],'seconds':s['seconds'],
                          'presentations':a['presentations'],'positive_mean_visits':a['classes']['1']['mean'],
                          'negative_mean_visits':a['classes']['0']['mean'],'inherited':arm in ['A_SMALL','B_LARGE']})
    csvwrite('compute_costs.csv',costs)
    obj={'arms':ARMS,'means':means,'contrasts':contrasts,'new_training_accounting':read(OUT/'training_accounting.json'),
         'default_scope':'LAST','independent_final_validation':False,
         'interpretation':'Operational geometric-subset policy and class-exposure/compute controls;no additive causal decomposition.'}
    write(OUT/'results.json',obj);report(obj,costs)
    print('SUMMARY COMPLETE',flush=True)

def report(results,costs):
    lines=['# 实验一：数量、几何覆盖与曝光对照','',
      '当前任务、标签、模型与旧默认 LAST 均保留。A/B 复用旧模型；C1/C2 和两组 E 各三个固定种子。',
      'C1/C2 均为 822 例（705失败/117通过），600步，相同类别位置采样序列；只按 FIT 几何摘要选择。',
      'E_SMALL/E_LARGE 每个失败样本恰好访问27次、通过样本164次，分别598/1905步，使用共同循环打乱采样和等权类别CE。',
      '曝光组按总进度的1/2、3/4降低学习率；不是直接续训旧600步模型。类别批组成和最后一批大小略有差异。',
      '','| 组 | AES空间 FPR95 | FPR98 | AP | GCD FPR95 | FPR98 | AP |',
      '|---|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        a=next(r for r in results['means'] if r['arm']==arm and r['domain']=='AES_spatial_review')
        b=next(r for r in results['means'] if r['arm']==arm and r['domain']=='GCD_development_review')
        lines.append(f"| {arm} | {a['FPR95']:.2f}% | {a['FPR98']:.2f}% | {a['AP']:.4f} | {b['FPR95']:.2f}% | {b['FPR98']:.2f}% | {b['AP']:.4f} |")
    lines+=['','## 预定主要比较','', '| 队列 | 比较 | ΔFPR98（百分点） | 条件95%区间 | 三种子差值 |','|---|---|---:|---|---|']
    for r in results['contrasts']:
        if r['metric']=='FPR98' and (r['candidate'],r['reference']) in CONTRASTS[:2]:
            lines.append(f"| {r['domain']} | {r['candidate']} − {r['reference']} | {r['mean_difference']:+.2f} | [{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}] | {r['seed03_difference']:+.2f}, {r['seed04_difference']:+.2f}, {r['seed05_difference']:+.2f} |")
    lines+=['','区间采用1000次配对归档组自举，三个训练种子固定，不包括训练/子集策略选择或独立芯片不确定性。AES复核260个组件，GCD37个源索引块；残余组间依赖仍可能存在。已暴露开发域不作为新独立测试。',
      '','## 计算成本','', '| 组 | 更新/种子 | 样本呈现/种子 | 三种子平均耗时（秒） |','|---|---:|---:|---:|']
    for arm in ARMS:
        rr=[r for r in costs if r['arm']==arm]
        lines.append(f"| {arm} | {rr[0]['steps']} | {rr[0]['presentations']} | {np.mean([r['seconds'] for r in rr]):.2f} |")
    lines+=['','耗时含检查点写入、受当前运行环境影响；旧A/B的计时实现与新循环不完全相同，因此呈现次数与更新步数是更明确的成本对照。E_LARGE相对E_SMALL的更新成本约3.19倍。',
      '','## 解释边界','',
      '1. C2−C1 检验固定数量、类别支持与采样曝光模式下的几何选样策略，不能把全部差异唯一归因于一个抽象“多样性”标量；几何组成/难度也随选样变化。',
      '2. E_LARGE−E_SMALL 在类别内精确匹配每个样本的呈现次数，代价是更高的优化步数和计算量，不能解释为同计算预算的收益。',
      '3. E组使用共同的新采样器，直接与原A/B比较同时改变采样策略；不能用这些差值拟合已证明的 Coverage Gain + Sampling Effect 等式。',
      '4. 每种几何策略仅一个确定性子集；三个初始化种子不代表重复选样实验。全部原始种子结果、锁定阈值工作点和次要对比均保留在CSV中。',
      '5. 原15nm标签敏感性问题及独立工艺验证缺口仍存在；本轮不自动提升默认模型。',
      '','源文件：plan.json、technical_amendment.json、analysis_plan.json、subsets.json、geometry_selection_audit.json、sampling_audit.json、compute_costs.csv、contrasts.csv、all_metrics.csv。训练前内存修正只影响审计实现及显式源码锁检查，不改选样或训练设置。','']
    (OUT/'EXPERIMENT_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')

def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family']='sans-serif';plt.rcParams['font.sans-serif']=['Arial','DejaVu Sans','Liberation Sans'];plt.rcParams['svg.fonttype']='none'
    plt.rcParams.update({'font.size':7,'axes.titlesize':8,'axes.labelsize':7,'xtick.labelsize':6.2,'ytick.labelsize':6.5,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'pdf.fonttype':42})
    r=read(OUT/'results.json');audit=read(OUT/'geometry_selection_audit.json')
    colors={'A_SMALL':'#777777','B_LARGE':'#202020','C1_COMPACT':'#7884B4','C2_DIVERSE':'#B85D7B','E_SMALL':'#73A5A7','E_LARGE':'#32666A'}
    fig,axs=plt.subplots(2,2,figsize=(183/25.4,119/25.4));fig.subplots_adjust(left=.095,right=.98,bottom=.13,top=.89,wspace=.35,hspace=.70)
    for ax,letter,title in zip(axs.flat,'abcd',['FIT geometry coverage','Primary fixed comparisons','AES spatial development','GCD development']):
        ax.set_title(title,loc='left',pad=8);ax.text(-.15,1.04,letter,transform=ax.transAxes,weight='bold',fontsize=9)
    ax=axs[0,0]
    for arm,shift in [('C1_COMPACT',-.13),('C2_DIVERSE',.13)]:
        vals=[next(x['pool_to_subset_mean'] for x in audit if x['arm']==arm and x['label']==label) for label in [0,1]]
        ax.bar(np.arange(2)+shift,vals,width=.23,color=colors[arm],label=arm.split('_',1)[0])
    ax.set_xticks([0,1],['Passing class','Failure class']);ax.set_ylabel('Mean FIT-to-subset distance');ax.legend(frameon=False,fontsize=6)
    ax=axs[0,1];ax.axvline(0,color='#777777',ls='--',lw=.8)
    yy=3;labels=[]
    for domain in ['AES_spatial_review','GCD_development_review']:
        for a,b in CONTRASTS[:2]:
            row=next(x for x in r['contrasts'] if x['domain']==domain and x['candidate']==a and x['reference']==b and x['metric']=='FPR98')
            color=colors[a];ax.plot([row['ci95_low'],row['ci95_high']],[yy,yy],color=color,lw=1.1);ax.plot(row['mean_difference'],yy,'o',ms=3,color=color)
            labels.append(('AES ' if domain.startswith('AES') else 'GCD ')+('C2−C1' if a.startswith('C2') else 'E-L−E-S'));yy-=1
    ax.set_yticks([3,2,1,0],labels);ax.set_ylim(-.5,3.5);ax.set_xlabel('ΔFPR98 (percentage points; 95% interval)')
    with (OUT/'all_metrics.csv').open() as f:metrics=list(csv.DictReader(f))
    for ax,domain in zip(axs[1],['AES_spatial_review','GCD_development_review']):
        for j,arm in enumerate(ARMS):
            v=[float(x['FPR98']) for x in metrics if x['domain']==domain and x['arm']==arm]
            ax.scatter(np.arange(3)*.04+j-.04,v,s=13,color=colors[arm],zorder=3)
            ax.plot(j,np.mean(v),marker='_',ms=9,mew=1.5,color=colors[arm])
        ax.set_xticks(range(6),['A','B','C1','C2','E-S','E-L']);ax.set_ylim(0,103);ax.set_ylabel('FPR at 98% recall (%)');ax.yaxis.grid(alpha=.15)
    fig.text(.5,.025,'A/B: original 600-step fits. C1/C2: 822 windows, 600 steps. E-S/E-L: exact class exposures, 598/1,905 steps. All three seeds retained.',ha='center',fontsize=6)
    figdir=OUT/'figures';figdir.mkdir(exist_ok=True)
    for ext in ['svg','pdf','png','tiff']:
        kw={'dpi':600 if ext=='tiff' else 220}
        if ext=='tiff':kw['pil_kwargs']={'compression':'tiff_lzw'}
        fig.savefig(figdir/('coverage_exposure_controls.'+ext),**kw)
    plt.close(fig)
    print('Python figures exported.',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['seal','analyze','plot']);a=parser.parse_args()
    {'seal':seal,'analyze':analyze,'plot':plot}[a.action]()
