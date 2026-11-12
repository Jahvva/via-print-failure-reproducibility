"""Redraw manuscript figures from archived source tables; no fitting or resampling.

Run with the existing Python figure environment. Fonts are specified for the
140-mm manuscript body width, rather than for a larger canvas later scaled down.
PDF/SVG retain text; PNG previews and 600-dpi LZW TIFFs share the same backend.
"""
from pathlib import Path
import csv
import json
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
import numpy as np
from PIL import Image
import pymupdf

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'source_data'
OUT = ROOT / 'figures'
ORIGINAL = DATA / 'original' / 'via_20261102'
ROBUST = DATA / 'original' / 'via_robustness_20261102'
SEEDS = [20261003, 20261004, 20261005]
DOMAINS = ['calibration', 'AES_spatial_review', 'GCD_development_review']
METHODS = ['GEOM_SMALL', 'GEOM_LARGE', 'SMALL', 'LARGE']
COLORS = {'GEOM_SMALL': '#A6A6A6', 'GEOM_LARGE': '#4D4D4D',
          'SMALL': '#2878B5', 'LARGE': '#C44E52',
          'C1': '#26877F', 'C2': '#8064A2', 'E_SMALL': '#8190A0', 'E_LARGE': '#354A60'}
MARKERS = {'GEOM_SMALL': 's', 'GEOM_LARGE': 'D', 'SMALL': 'o', 'LARGE': '^'}
SEED_MARKERS = ['o', 's', '^']
STYLES = ['-', (0, (6, 2.5)), (0, (1.2, 2.1))]
LABELS = {'GEOM_SMALL': 'GEOM-SMALL', 'GEOM_LARGE': 'GEOM-LARGE',
          'SMALL': 'G3-SMALL', 'LARGE': 'G3-LARGE'}
ARMS = [f'{policy}_r{i}' for policy in ['C1', 'C2'] for i in range(1, 4)]
ARM_LABELS = [arm.replace('_r', '-') for arm in ARMS]
POSITIONS = [0, 1, 2, 4, 5, 6]

# Figure contracts: all are quantitative grids; no new inferential statistics.
CONTRACTS = {
    'performance_seed_summary': 'All development metrics, matched seed trajectories and conditional calibration intervals jointly describe the fixed-budget pool-size comparison.',
    'performance_comparison': 'All seeds and deterministic fits describe development ranking at two recall targets and by AP.',
    'seed_robustness': 'Matched seed behavior and conditional calibration intervals must both be retained.',
    'threshold_transfer': 'A high-recall curve does not ensure that a transferred calibration threshold achieves 98% recall.',
    'main_uncertainty': 'Paired conditional intervals distinguish the AES and GCD evidence for two fixed comparisons.',
    'coverage_exposure_controls': 'Selection-distance audits and exact within-class sample presentations are distinct controls.',
    'geometry_mode_coverage': 'The diverse policy improves descriptor coverage and represents the defined observed FIT modes.',
    'selection_repeat_performance': 'All eighteen fixed fits remain necessary to judge repeated-policy high-recall behavior.',
}

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9,
    'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'legend.fontsize': 8.5,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .8,
    'lines.linewidth': 1.6, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'svg.fonttype': 'none', 'savefig.facecolor': 'white',
})

def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def number(row, key):
    return float(row[key])

def make(height, rows=1, cols=1, **kwargs):
    return plt.subplots(rows, cols, figsize=(140 / 25.4, height / 25.4), **kwargs)

def panel(ax, letter, title):
    ax.set_title(f'({letter}) {title}', loc='left', fontweight='bold', pad=11)
    ax.tick_params(width=.8, length=3)

def method_handles():
    return [Line2D([], [], color=COLORS[m], marker=MARKERS[m], ls='',
                   ms=6, label=LABELS[m]) for m in METHODS]

def seed_handles(lines=False):
    return [Line2D([], [], color='#555555', marker=None if lines else marker,
                   ls=style if lines else '', lw=1.8, ms=5.5,
                   label=f'Seed {str(seed)[-2:]}')
            for seed, marker, style in zip(SEEDS, SEED_MARKERS, STYLES)]

def save(fig, stem):
    assert stem in CONTRACTS
    fig.canvas.draw()
    canvas = fig.get_window_extent()
    renderer = fig.canvas.get_renderer()
    outside = []
    fonts = []
    drawn = list(fig.texts)
    for legend in fig.legends:
        drawn.extend(legend.get_texts())
    for ax in fig.axes:
        drawn.extend(child for child in ax.get_children() if isinstance(child, Text))
        drawn.extend([ax.xaxis.label, ax.yaxis.label])
        if ax.get_legend(): drawn.extend(ax.get_legend().get_texts())
        for axis, limits in [(ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())]:
            for tick in axis.get_major_ticks():
                if min(limits) <= tick.get_loc() <= max(limits): drawn.extend([tick.label1, tick.label2])
    for artist in drawn:
        if artist.get_visible() and artist.get_text():
            fonts.append(artist.get_fontsize())
            box = artist.get_window_extent(renderer)
            if box.width and box.height:
                if box.x0 < -1 or box.y0 < -1 or box.x1 > canvas.x1 + 1 or box.y1 > canvas.y1 + 1:
                    outside.append(artist.get_text())
    assert not outside, (stem, 'text outside canvas', outside)
    assert min(fonts) >= 8.5, (stem, min(fonts))
    for ext in ['pdf', 'svg', 'png', 'tiff']:
        options = {'dpi': 600 if ext == 'tiff' else 300}
        if ext == 'tiff':
            options['pil_kwargs'] = {'compression': 'tiff_lzw'}
        fig.savefig(OUT / f'{stem}.{ext}', **options)
    svg = ET.parse(OUT / f'{stem}.svg')
    assert len(svg.findall('.//{http://www.w3.org/2000/svg}text')) > 10
    with Image.open(OUT / f'{stem}.tiff') as raster:
        assert min(raster.info['dpi']) >= 599
    with pymupdf.open(OUT / f'{stem}.pdf') as doc:
        assert len(doc) == 1 and len(doc[0].get_text()) > 80
    print(f'{stem}: 140 x {fig.get_size_inches()[1]*25.4:.0f} mm; '
          f'minimum source font {min(fonts):g} pt; PDF/SVG/PNG/TIFF QA passed.', flush=True)
    plt.close(fig)

def development_performance():
    rows = read(ORIGINAL / 'source_metrics.csv')
    fig, axes = make(94, cols=3)
    fig.subplots_adjust(left=.115, right=.98, bottom=.235, top=.76, wspace=.62)
    for ax, metric, letter, title in zip(axes, ['FPR95_pct', 'FPR98_pct', 'AP'], 'abc',
                                        ['FPR95', 'FPR98', 'AP']):
        panel(ax, letter, title)
        for j, method in enumerate(METHODS):
            for c, cohort in enumerate(DOMAINS[1:]):
                values = [number(r, metric) for r in rows if r['method'] == method and r['cohort'] == cohort]
                assert len(values) == (3 if method in ['SMALL', 'LARGE'] else 1)
                x = c + (j - 1.5) * .19
                jitter = np.linspace(-.03, .03, len(values)) if len(values) > 1 else np.array([0.])
                ax.scatter(x + jitter, values, color=COLORS[method], marker=MARKERS[method],
                           s=35, edgecolor='white', linewidth=.65, zorder=3)
                if len(values) == 3:
                    ax.plot(x, np.mean(values), marker='_', ms=12, mew=2.2, color=COLORS[method], zorder=4)
        ax.set_xticks([0, 1], ['AES\nspatial', 'GCD'])
        ax.set_xlim(-.48, 1.48)
        ax.set_ylim((.82, 1.005) if metric == 'AP' else (0, 103))
        ax.set_ylabel('AP' if metric == 'AP' else 'FPR (%)')
        ax.yaxis.grid(True, alpha=.18, linewidth=.7)
        if metric == 'AP': ax.set_yticks([.85, .90, .95, 1.00])
    fig.legend(handles=method_handles(), loc='upper center', bbox_to_anchor=(.55, .995),
               ncol=2, columnspacing=1.7, labelspacing=.65, frameon=False)
    fig.text(.54, .055, 'Points: individual fits. Bars: three-seed means.', ha='center', fontsize=8.5)
    save(fig, 'performance_comparison')

def seed_consistency():
    rows = read(ORIGINAL / 'source_metrics.csv')
    lookup = {(r['method'], int(r['seed']) if r['seed'] else 0, r['cohort']): r for r in rows}
    intervals = read(ORIGINAL / 'source_bootstrap_intervals.csv')
    fig, (ax, forest) = make(112, cols=2, gridspec_kw={'width_ratios': [1, 1.02]})
    fig.subplots_adjust(left=.115, right=.98, bottom=.255, top=.78, wspace=.89)
    panel(ax, 'a', 'Matched seed pairs')
    for c, cohort in enumerate(DOMAINS):
        for j, seed in enumerate(SEEDS):
            values = [number(lookup[m, seed, cohort], 'FPR98_pct') for m in ['SMALL', 'LARGE']]
            x = np.array([c * 3, c * 3 + 1]) + (j - 1) * .09
            ax.plot(x, values, color='#666666', ls=STYLES[j], lw=1.7, zorder=1)
            for xx, yy, method in zip(x, values, ['SMALL', 'LARGE']):
                ax.scatter(xx, yy, color=COLORS[method], marker=MARKERS[method], s=39,
                           edgecolor='white', linewidth=.4, zorder=3)
        for x, label in [(c*3, 'S'), (c*3+1, 'L')]:
            ax.text(x, -.05, label, ha='center', va='top', transform=ax.get_xaxis_transform(), fontsize=8.5)
    ax.set_xticks([.5, 3.5, 6.5], ['AES\ncal.', 'AES\nspatial', 'GCD'])
    ax.tick_params(axis='x', pad=14, length=0)
    ax.set(xlim=(-.45, 7.45), ylim=(65, 96), ylabel='FPR98 (%)')
    ax.yaxis.grid(alpha=.18)
    panel(forest, 'b', 'Calibration intervals')
    forest.axvline(0, color='#666666', ls='--', lw=1.2)
    ordered = sorted(intervals, key=lambda r: (r['reference'].startswith('GEOM'), int(r['seed'])))
    for j, row in enumerate(ordered):
        y = 5-j
        color = COLORS['GEOM_LARGE'] if row['reference'].startswith('GEOM') else COLORS['LARGE']
        forest.plot([number(row, 'ci95_low_pp'), number(row, 'ci95_high_pp')], [y, y], color=color, lw=2.2)
        forest.plot(number(row, 'difference_FPR98_pp'), y, marker='o', color=color, ms=5.5)
    forest.set_yticks(range(6), [f"{r['seed'][-2:]} vs " + ('GEOM-L' if r['reference'].startswith('GEOM') else 'G3-S') for r in ordered[::-1]])
    forest.set(ylim=(-.6, 5.6), xlim=(-39, 13), xlabel='FPR98 difference (pp)')
    forest.set_xticks([-30, -15, 0])
    forest.xaxis.grid(alpha=.18)
    fig.legend(handles=seed_handles(lines=True), loc='upper center', bbox_to_anchor=(.53, .98), ncol=3, frameon=False,
               handlelength=3, columnspacing=1.2)
    fig.text(.53, .07, 'S/L: G3-SMALL / G3-LARGE. G3-S: matched SMALL.', ha='center', fontsize=8.5)
    save(fig, 'seed_robustness')

def performance_seed_summary():
    """Combine the original metric and seed panels without reducing label size."""
    rows = read(ORIGINAL / 'source_metrics.csv')
    lookup = {(r['method'], int(r['seed']) if r['seed'] else 0, r['cohort']): r for r in rows}
    intervals = read(ORIGINAL / 'source_bootstrap_intervals.csv')
    fig = plt.figure(figsize=(140 / 25.4, 155 / 25.4))
    upper = fig.add_gridspec(1, 3, left=.115, right=.98, bottom=.61, top=.83, wspace=.62)
    for i, (metric, letter, title) in enumerate(zip(['FPR95_pct', 'FPR98_pct', 'AP'], 'abc',
                                                  ['FPR95', 'FPR98', 'AP'])):
        ax = fig.add_subplot(upper[i])
        panel(ax, letter, title)
        for j, method in enumerate(METHODS):
            for c, cohort in enumerate(DOMAINS[1:]):
                values = [number(r, metric) for r in rows if r['method'] == method and r['cohort'] == cohort]
                assert len(values) == (3 if method in ['SMALL', 'LARGE'] else 1)
                x = c + (j - 1.5) * .19
                jitter = np.linspace(-.03, .03, len(values)) if len(values) > 1 else np.array([0.])
                ax.scatter(x + jitter, values, color=COLORS[method], marker=MARKERS[method],
                           s=35, edgecolor='white', linewidth=.65, zorder=3)
                if len(values) == 3:
                    ax.plot(x, np.mean(values), marker='_', ms=12, mew=2.2, color=COLORS[method], zorder=4)
        ax.set_xticks([0, 1], ['AES\nspatial', 'GCD'])
        ax.set_xlim(-.48, 1.48)
        ax.set_ylim((.82, 1.005) if metric == 'AP' else (0, 103))
        ax.set_ylabel('AP' if metric == 'AP' else 'FPR (%)')
        ax.yaxis.grid(True, alpha=.18, linewidth=.7)
        if metric == 'AP': ax.set_yticks([.85, .90, .95, 1.00])
    fig.legend(handles=method_handles(), loc='upper center', bbox_to_anchor=(.55, .995),
               ncol=2, columnspacing=1.7, labelspacing=.65, frameon=False)

    lower = fig.add_gridspec(1, 2, left=.115, right=.98, bottom=.16, top=.43,
                            wspace=.89, width_ratios=[1, 1.02])
    ax = fig.add_subplot(lower[0]); forest = fig.add_subplot(lower[1])
    panel(ax, 'd', 'Matched seed pairs')
    for c, cohort in enumerate(DOMAINS):
        for j, seed in enumerate(SEEDS):
            values = [number(lookup[m, seed, cohort], 'FPR98_pct') for m in ['SMALL', 'LARGE']]
            x = np.array([c * 3, c * 3 + 1]) + (j - 1) * .09
            ax.plot(x, values, color='#666666', ls=STYLES[j], lw=1.7, zorder=1)
            for xx, yy, method in zip(x, values, ['SMALL', 'LARGE']):
                ax.scatter(xx, yy, color=COLORS[method], marker=MARKERS[method], s=39,
                           edgecolor='white', linewidth=.4, zorder=3)
        for x, label in [(c*3, 'S'), (c*3+1, 'L')]:
            ax.text(x, -.05, label, ha='center', va='top', transform=ax.get_xaxis_transform(), fontsize=8.5)
    ax.set_xticks([.5, 3.5, 6.5], ['AES\ncal.', 'AES\nspatial', 'GCD'])
    ax.tick_params(axis='x', pad=14, length=0)
    ax.set(xlim=(-.45, 7.45), ylim=(65, 96), ylabel='FPR98 (%)')
    ax.yaxis.grid(alpha=.18)
    panel(forest, 'e', 'Calibration intervals')
    forest.axvline(0, color='#666666', ls='--', lw=1.2)
    ordered = sorted(intervals, key=lambda r: (r['reference'].startswith('GEOM'), int(r['seed'])))
    assert len(ordered) == 6
    for j, row in enumerate(ordered):
        y = 5-j
        color = COLORS['GEOM_LARGE'] if row['reference'].startswith('GEOM') else COLORS['LARGE']
        forest.plot([number(row, 'ci95_low_pp'), number(row, 'ci95_high_pp')], [y, y], color=color, lw=2.2)
        forest.plot(number(row, 'difference_FPR98_pp'), y, marker='o', color=color, ms=5.5)
    forest.set_yticks(range(6), [f"{r['seed'][-2:]} vs " + ('GEOM-L' if r['reference'].startswith('GEOM') else 'G3-S') for r in ordered[::-1]])
    forest.set(ylim=(-.6, 5.6), xlim=(-39, 13), xlabel='FPR98 difference (pp)')
    forest.set_xticks([-30, -15, 0]); forest.xaxis.grid(alpha=.18)
    fig.legend(handles=seed_handles(lines=True), loc='upper center', bbox_to_anchor=(.53, .55),
               ncol=3, frameon=False, handlelength=3, columnspacing=1.2)
    fig.text(.53, .025, 'S/L: G3-SMALL / G3-LARGE. G3-S: matched SMALL.', ha='center', fontsize=8.5)
    save(fig, 'performance_seed_summary')

def threshold_transfer():
    curves = read(ORIGINAL / 'source_gcd_roc_curves.csv')
    locked = read(ORIGINAL / 'source_locked_operating_points.csv')
    fig, (ax, points) = make(108, cols=2, gridspec_kw={'width_ratios': [1, 1.15]})
    fig.subplots_adjust(left=.115, right=.975, bottom=.18, top=.76, wspace=.48)
    panel(ax, 'a', 'GCD curves')
    panel(points, 'b', 'Transferred\noperating points')
    for method in ['SMALL', 'LARGE']:
        for seed, style in zip(SEEDS, STYLES):
            key = f'{method}_s{seed}'
            rows = [r for r in curves if r['configuration'] == key]
            ax.step([number(r,'FPR_pct') for r in rows], [number(r,'recall_pct') for r in rows],
                    where='post', color=COLORS[method], ls=style, lw=1.7, alpha=.92)
            row = next(r for r in locked if r['configuration'] == key)
            ax.scatter(number(row,'GCD_FPR_pct'), number(row,'GCD_recall_pct'), color=COLORS[method],
                       marker=MARKERS[method], s=46, edgecolor='white', linewidth=.6, zorder=5)
    for axis in [ax, points]:
        axis.axhline(98, color='#252525', ls=(0,(5,2)), lw=1.6, zorder=2)
        axis.set(xlabel='FPR (%)', ylabel='Achieved recall (%)')
        axis.yaxis.grid(alpha=.17)
    ax.set(xlim=(0,100), ylim=(90,100.4))
    ax.set_xticks([0,50,100])
    offsets = {'SMALL_s20261003': (-25,0), 'SMALL_s20261004':(-24,-10),
               'SMALL_s20261005':(10,-3), 'LARGE_s20261003':(-12,-23),
               'LARGE_s20261004':(6,6), 'LARGE_s20261005':(6,6),
               'GEOM_SMALL':(-34,6), 'GEOM_LARGE':(-36,-17)}
    for row in locked:
        method = row['method'];x=number(row,'GCD_FPR_pct');y=number(row,'GCD_recall_pct')
        points.scatter(x,y,color=COLORS[method],marker=MARKERS[method],s=64,
                       edgecolor='white',linewidth=.8,zorder=4)
        label = row['seed'][-2:] if row['seed'] else ('GEOM-S' if method=='GEOM_SMALL' else 'GEOM-L')
        points.annotate(label,(x,y),xytext=offsets[row['configuration']],textcoords='offset points',fontsize=8.5, arrowprops={'arrowstyle':'-', 'color':'#777777', 'lw':.5})
    points.set(xlim=(58,101),ylim=(95.4,99.55))
    points.set_xticks([60,70,80,90,100])
    points.text(59.5,98.1,'98% recall',va='bottom',fontsize=8.5,
                bbox={'facecolor':'white','edgecolor':'none','alpha':.9,'pad':1})
    fig.legend(handles=method_handles(),loc='upper center',bbox_to_anchor=(.55,.995),ncol=2,frameon=False,columnspacing=1.7)
    fig.text(.54,.055,'Seed 03: solid. Seed 04: dashed. Seed 05: dotted.',ha='center',fontsize=8.5)
    save(fig,'threshold_transfer')

def conditional_uncertainty():
    rows=read(ROBUST/'paired_differences.csv')
    order=[(c,r) for c in DOMAINS[1:] for r in ['LARGE_minus_SMALL','LARGE_minus_GEOM_LARGE']]
    fig,axes=make(90,cols=3,sharey=True)
    fig.subplots_adjust(left=.22,right=.94,bottom=.205,top=.82,wspace=.32)
    for ax,metric,letter,title in zip(axes,['FPR95_pct','FPR98_pct','AP'],'abc',['FPR95','FPR98','AP']):
        panel(ax,letter,title)
        ax.axvline(0,color='#666666',ls='--',lw=1.2)
        for j,(cohort,comparison) in enumerate(order):
            row=next(r for r in rows if r['cohort']==cohort and r['comparison']==comparison and r['metric']==metric)
            color=COLORS['LARGE'] if comparison=='LARGE_minus_SMALL' else COLORS['GEOM_LARGE']
            ax.plot([number(row,'ci95_low'),number(row,'ci95_high')],[3-j]*2,color=color,lw=2.3)
            ax.plot(number(row,'estimate'),3-j,marker='o',color=color,ms=6.2)
        ax.axhspan(-.5,1.5,color='#F2F4F6',zorder=-2)
        ax.set_ylim(-.5,3.5)
        ax.set_xlabel('Difference\n(AP units)' if metric=='AP' else 'Difference\n(pp)')
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
        ax.xaxis.grid(alpha=.18)
    axes[0].set_yticks([3,2,1,0],['AES spatial\nvs G3-SMALL','AES spatial\nvs GEOM-L','GCD\nvs G3-SMALL','GCD\nvs GEOM-L'],fontsize=9)
    fig.text(.5,.945,'G3-LARGE minus reference',ha='center',fontsize=10)
    save(fig,'main_uncertainty')

def controls():
    audit=json.loads((DATA/'controls/geometry_selection_audit.json').read_text(encoding='utf-8'))
    contrasts=read(DATA/'controls/contrasts.csv');metrics=read(DATA/'controls/all_metrics.csv')
    fig,axes=make(116,rows=2,cols=2)
    fig.subplots_adjust(left=.14,right=.975,bottom=.16,top=.91,wspace=.80,hspace=.48)
    for ax,letter,title in zip(axes.flat,'abcd',['Class-conditioned selection audit','Fixed contrasts','AES spatial review','GCD review']):panel(ax,letter,title)
    ax=axes[0,0]
    for arm,shift in [('C1_COMPACT',-.16),('C2_DIVERSE',.16)]:
        values=[next(r['pool_to_subset_mean'] for r in audit if r['arm']==arm and r['label']==c) for c in [0,1]]
        ax.bar(np.arange(2)+shift,values,width=.28,color=COLORS[arm[:2]],label=arm[:2])
    ax.set_xticks([0,1],['Pass','Failure']);ax.set_ylabel('Mean within-class\nnearest-selected distance')
    ax.set_ylim(0,1.8);ax.legend(frameon=False,ncol=2,handlelength=1,columnspacing=.9)
    ax=axes[0,1];ax.axvline(0,color='#666666',ls='--',lw=1.2)
    names=[]
    for j,(domain,a,b) in enumerate([(d,a,b) for d in DOMAINS[1:] for a,b in [('C2_DIVERSE','C1_COMPACT'),('E_LARGE','E_SMALL')]]):
        row=next(r for r in contrasts if r['domain']==domain and r['candidate']==a and r['reference']==b and r['metric']=='FPR98')
        color=COLORS['C2'] if a.startswith('C2') else COLORS['E_LARGE']
        ax.plot([number(row,'ci95_low'),number(row,'ci95_high')],[3-j]*2,lw=2.1,color=color)
        ax.plot(number(row,'mean_difference'),3-j,marker='o',ms=5.5,color=color)
        names.append(('AES' if domain.startswith('AES') else 'GCD')+'\n'+('C2−C1' if a.startswith('C2') else 'E-L−E-S'))
    ax.set_yticks([3,2,1,0],names);ax.set(ylim=(-.5,3.5),xlabel='FPR98 difference (pp)')
    ax.xaxis.set_major_locator(plt.MaxNLocator(3));ax.xaxis.grid(alpha=.15)
    arms=['A_SMALL','B_LARGE','C1_COMPACT','C2_DIVERSE','E_SMALL','E_LARGE']
    armcolors=[COLORS[k] for k in ['SMALL','LARGE','C1','C2','E_SMALL','E_LARGE']]
    for ax,domain in zip(axes[1],DOMAINS[1:]):
        for j,(arm,color) in enumerate(zip(arms,armcolors)):
            selected=sorted([r for r in metrics if r['domain']==domain and r['arm']==arm],
                            key=lambda r:int(r.get('seed',r.get('model_seed'))))
            values=[number(r,'FPR98') for r in selected]
            assert len(values)==3
            for shift,value,marker in zip([-.13,0,.13],values,SEED_MARKERS):ax.scatter(j+shift,value,s=32,color=color,marker=marker,edgecolor='white',linewidth=.4,zorder=3)
            ax.plot(j,np.mean(values),marker='_',ms=10,mew=2,color='#252525',zorder=4)
        ax.set_xticks(range(6),['A','B','C1','C2','E-S','E-L'],rotation=35,ha='right')
        ax.set(ylim=(0,103),ylabel='FPR98 (%)');ax.yaxis.grid(alpha=.15)
    fig.legend(handles=seed_handles(),loc='lower center',bbox_to_anchor=(.54,.005),ncol=3,frameon=False)
    save(fig,'coverage_exposure_controls')

def geometry_modes():
    coverage=read(DATA/'repeats/geometry_coverage.csv');modes=read(DATA/'repeats/FIT_mode_coverage.csv')
    fig=plt.figure(figsize=(140/25.4,157/25.4))
    ax=fig.add_axes([.16,.64,.79,.27]);heat=fig.add_axes([.37,.185,.56,.31])
    panel(ax,'a','FIT geometry coverage')
    for x,arm in zip(POSITIONS,ARMS):
        row=next(r for r in coverage if r['arm']==arm and r['scope']=='unselected_FIT')
        ax.scatter(x,number(row,'mean_distance'),color=COLORS[arm[:2]],marker='o' if arm.startswith('C1') else '^',s=62,zorder=3)
    ax.set_xticks(POSITIONS,ARM_LABELS);ax.set(ylim=(0,2.35),ylabel='Mean nearest-subset\ndistance (descriptor units)')
    ax.yaxis.grid(alpha=.18)
    mode_names=['passing_clear_lt14nm','passing_boundary_14to15nm','boundary_failure_15to18nm','boundary_failure_gt18nm','topology_or_undefined_failure']
    readable=['Pass <14 nm','Pass 14–15 nm','Fail >15–18 nm','Fail >18 nm','Topology / undefined']
    values=np.array([[int(next(r for r in modes if r['arm']==arm and r['mode']==m)['selected_n']) for arm in ARMS] for m in mode_names])
    population=np.array([int(next(r for r in modes if r['mode']==m)['FIT_n']) for m in mode_names])
    assert values.shape==(5,6) and np.all(values.sum(axis=0)==822)
    panel(heat,'b','Optical mode representation')
    image=heat.imshow(values/population[:,None],vmin=0,vmax=.5,cmap='Blues',aspect='auto')
    heat.set_yticks(range(5),[f'{name}\nFIT n = {n:,}' for name,n in zip(readable,population)],fontsize=8.5)
    heat.set_xticks(range(6),ARM_LABELS,rotation=35,ha='right');heat.tick_params(length=0)
    for row in range(5):
        for col in range(6):heat.text(col,row,str(values[row,col]),ha='center',va='center',fontsize=10,
                                     color='white' if values[row,col]/population[row]>.31 else '#202020')
    cax=fig.add_axes([.39,.068,.52,.017]);bar=fig.colorbar(image,cax=cax,orientation='horizontal',ticks=[0,.25,.5])
    bar.ax.set_xticklabels(['0%','25%','50%']);bar.set_label('Selected fraction of the full FIT mode',fontsize=8.5,labelpad=5)
    save(fig,'geometry_mode_coverage')

def repeat_performance():
    rows=read(DATA/'repeats/all_metrics.csv')
    fig,axes=make(103,cols=2,sharey=True)
    fig.subplots_adjust(left=.12,right=.975,bottom=.275,top=.78,wspace=.23)
    for ax,domain,letter,title in zip(axes,DOMAINS[1:],'ab',['AES spatial review','GCD review']):
        panel(ax,letter,title)
        for x,arm in zip(POSITIONS,ARMS):
            selected=sorted([r for r in rows if r['domain']==domain and r['arm']==arm],key=lambda r:int(r['model_seed']))
            assert [int(r['model_seed']) for r in selected]==SEEDS
            values=[number(r,'FPR98') for r in selected]
            assert len(values)==3
            for shift,value,marker in zip([-.15,0,.15],values,SEED_MARKERS):ax.scatter(x+shift,value,s=48,color=COLORS[arm[:2]],marker=marker,edgecolor='white',linewidth=.6,zorder=3)
            ax.plot(x,np.mean(values),marker='_',ms=13,mew=2.4,color='#202020',zorder=4)
        ax.set_xticks(POSITIONS,ARM_LABELS,rotation=45,ha='right',fontsize=9)
        ax.set(xlim=(-.6,6.6),ylim=(60,100),ylabel='FPR98 (%)');ax.yaxis.grid(alpha=.18)
        ax.axvline(3,color='#B0B0B0',lw=.8,ls=':')
    fig.legend(handles=seed_handles(),loc='upper center',bbox_to_anchor=(.55,.99),ncol=3,frameon=False,columnspacing=1.1)
    fig.text(.55,.07,'Black bars: three-seed subset means.',ha='center',fontsize=8.5)
    save(fig,'selection_repeat_performance')

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    for draw in [performance_seed_summary,threshold_transfer,conditional_uncertainty,
                 controls,geometry_modes,repeat_performance]:
        draw()
