"""Create the uncertainty supplement using the established Python figure workflow."""
from pathlib import Path
import csv
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams.update({'font.size':7,'axes.titlesize':8,'axes.labelsize':7,
                     'xtick.labelsize':6.5,'ytick.labelsize':6.5,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'axes.linewidth':.65,'pdf.fonttype':42})
out=Path(__file__).resolve().parent
with (out/'paired_differences.csv').open(encoding='utf-8') as f:rows=list(csv.DictReader(f))
for row in rows:
    for key in ['estimate','ci95_low','ci95_high']:row[key]=float(row[key])
order=[(c,r) for c in ['AES_spatial_review','GCD_development_review'] for r in ['LARGE_minus_SMALL','LARGE_minus_GEOM_LARGE']]
fig,axes=plt.subplots(1,3,figsize=(183/25.4,81/25.4),sharey=True)
fig.subplots_adjust(left=.20,right=.98,bottom=.25,top=.82,wspace=.27)
for ax,metric,letter,title in zip(axes,['FPR95_pct','FPR98_pct','AP'],'abc',['FPR95 difference','FPR98 difference','AP difference']):
    ax.set_title(title,loc='left',pad=12)
    ax.text(-.10,1.06,letter,transform=ax.transAxes,fontsize=9,weight='bold')
    ax.axvline(0,color='#606060',lw=.8,ls='--')
    for j,(cohort,comparison) in enumerate(order):
        row=next(r for r in rows if r['cohort']==cohort and r['comparison']==comparison and r['metric']==metric)
        y=3-j;color='#B85D7B' if comparison=='LARGE_minus_SMALL' else '#606060'
        ax.plot([row['ci95_low'],row['ci95_high']],[y,y],color=color,lw=1.2)
        ax.plot(row['estimate'],y,marker='o',ms=3.6,color=color)
    ax.axhspan(-.5,1.5,color='#F4F4F7',zorder=-2)
    ax.set_ylim(-.5,3.5)
    ax.set_xlabel('LARGE − reference\n'+('AP units' if metric=='AP' else 'percentage points'))
    ax.xaxis.grid(True,alpha=.15)
    ax.tick_params(length=2.5,width=.6)
axes[0].set_yticks([3,2,1,0],['AES vs SMALL','AES vs GEOM-L','GCD vs SMALL','GCD vs GEOM-L'])
fig.text(.5,.965,'Mean differences with conditional 95% bootstrap intervals',ha='center',fontsize=8)
fig.text(.5,.055,'3,000 paired group resamples; three neural seeds fixed. AES: 260 components / 922 windows. GCD: 37 index blocks / 363 windows.',ha='center',fontsize=6.2)
for ext in ['svg','pdf','tiff','png']:
    args={'dpi':600 if ext=='tiff' else 240}
    if ext=='tiff':args['pil_kwargs']={'compression':'tiff_lzw'}
    fig.savefig(out/('main_uncertainty.'+ext),**args)
plt.close(fig)
import pymupdf
with pymupdf.open(out/'main_uncertainty.pdf') as pdf:
    assert len(pdf[0].get_text())>100
    pdf[0].get_pixmap(matrix=pymupdf.Matrix(2,2)).save(out/'main_uncertainty_pdf_check.png')
(out/'figure_qa.json').write_text(json.dumps({'backend':'Python','width_mm':183,'height_mm':81,
 'exports':['svg','pdf','600dpi tiff','png'],'pdf_selectable_text':True,
 'post_hoc':True,'intervals':'pointwise percentile; fixed model fits and fixed three-seed set'},indent=2)+'\n',encoding='utf-8')
print('Exported uncertainty figure: SVG, PDF, 600 dpi TIFF, PNG.')
