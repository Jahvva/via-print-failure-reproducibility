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
    'peer_baselines_ablation': 'Peer paradigms, stepwise GNN ablations, paired conditional contrasts and GPU efficiency jointly situate the directional-proximity graph representation.',
    'physics_decomposed_results': 'A single tolerance-agnostic PD-GNN suite improves small-pool AP, dominates dedicated single-tolerance binary GNNs across 14-16 nm without retraining, and predicts physical contour distance monotonically.',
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

def peer_baselines_ablation():
    summary = read(DATA / 'external_baselines/method_summary.csv')
    seeds = read(DATA / 'external_baselines/seed_metrics.csv')
    contrasts = read(DATA / 'external_baselines/paired_contrasts_vs_g3_large.csv')
    eff = read(DATA / 'external_baselines/efficiency_complete.csv')

    order = [
        ('GEOM_LARGE', 'GEOM-LR', '#7F7F7F'),
        ('GEOM_GBDT', 'GEOM-GBDT', '#595959'),
        ('LAYOUT_CNN_BEST', 'Layout-CNN', '#D95F02'),
        ('POLYHSD_CE_BEST', 'PolyHSD-CE', '#7570B3'),
        ('POLYHSD_BS_BEST', 'PolyHSD-BS', '#6A51A3'),
        ('GCN_BEST', 'GCN', '#66A61E'),
        ('GATV2_BEST', 'GATv2', '#E6AB02'),
        ('RGCN_BEST', 'R-GCN', '#1B9E77'),
        ('ABL_12D_PROJ_BEST', 'Abl-12D', '#4393C3'),
        ('ABL_G3_GLOBAL_BEST', 'Abl-G3', '#2166AC'),
        ('G3_LARGE', 'G3-LARGE', COLORS['LARGE']),
    ]

    fig = plt.figure(figsize=(140 / 25.4, 152 / 25.4))
    top = fig.add_gridspec(1, 2, left=.205, right=.975, bottom=.555, top=.935, wspace=.18)
    ax_aes = fig.add_subplot(top[0])
    ax_gcd = fig.add_subplot(top[1], sharey=ax_aes)
    panel(ax_aes, 'a', 'AES spatial FPR98')
    panel(ax_gcd, 'b', 'GCD FPR98')

    y_pos = np.arange(len(order))[::-1]
    for ax, cohort in [(ax_aes, 'AES_spatial_review'), (ax_gcd, 'GCD_development_review')]:
        ax.axhspan(-.5, 2.5, color='#F2F4F6', zorder=-2)
        for idx, (m_key, _, color) in enumerate(order):
            y = y_pos[idx]
            mean_val = next(number(r, 'FPR98_pct') for r in summary if r['cohort'] == cohort and r['method'] == m_key)
            s_vals = [number(r, 'FPR98_pct') for r in seeds if r['cohort'] == cohort and r['method'] == m_key]
            shifts = np.linspace(-.14, .14, len(s_vals)) if len(s_vals) > 1 else [0.]
            for dy, sv in zip(shifts, s_vals):
                ax.scatter(sv, y + dy, s=22, color=color, alpha=.78, edgecolor='white', linewidth=.4, zorder=3)
            ax.plot([mean_val, mean_val], [y - .26, y + .26], color='#1F1F1F', lw=2.1, zorder=4)
        ax.set_xlim(54, 102)
        ax.set_xticks([60, 75, 90])
        ax.set_xlabel('FPR98 (%)')
        ax.xaxis.grid(True, alpha=.18)
    ax_aes.set_yticks(y_pos, [lbl for _, lbl, _ in order], fontsize=8.5)
    plt.setp(ax_gcd.get_yticklabels(), visible=False)

    bot = fig.add_gridspec(1, 2, left=.205, right=.975, bottom=.095, top=.415, wspace=.52)
    ax_ci = fig.add_subplot(bot[0])
    ax_eff = fig.add_subplot(bot[1])
    panel(ax_ci, 'c', 'AES paired ΔFPR98')
    ax_ci.axvline(0, color='#666666', ls='--', lw=1.1)
    ci_methods = [
        ('GEOM_LARGE', 'GEOM-LR'),
        ('GEOM_GBDT', 'GEOM-GBDT'),
        ('LAYOUT_CNN_BEST', 'Layout-CNN'),
        ('POLYHSD_CE_BEST', 'PolyHSD-CE'),
        ('POLYHSD_BS_BEST', 'PolyHSD-BS'),
        ('GCN_BEST', 'GCN'),
        ('GATV2_BEST', 'GATv2'),
        ('RGCN_BEST', 'R-GCN'),
    ]
    cy = np.arange(len(ci_methods))[::-1]
    for idx, (m_key, lbl) in enumerate(ci_methods):
        row = next(r for r in contrasts if r['cohort'] == 'AES_spatial_review'
                   and r['comparison'] == f'G3_LARGE_minus_{m_key}' and r['metric'] == 'FPR98_pct')
        col = COLORS['LARGE'] if row['excludes_zero'] == 'True' else '#6E7B8B'
        ax_ci.plot([number(row, 'ci95_low'), number(row, 'ci95_high')], [cy[idx]] * 2, color=col, lw=2.0)
        ax_ci.plot(number(row, 'estimate'), cy[idx], marker='o', ms=4.8, color=col)
    ax_ci.set_yticks(cy, [lbl for _, lbl in ci_methods], fontsize=8.5)
    ax_ci.set_xlim(-31, 9)
    ax_ci.set_xticks([-25, -10, 0])
    ax_ci.set_xlabel('G3-LARGE − peer (pp)')
    ax_ci.xaxis.grid(True, alpha=.18)

    panel(ax_eff, 'd', 'GPU memory & latency')
    eff_items = [
        ('LAYOUT_CNN', 'CNN', '#D95F02', (-8, -16)),
        ('POLYHSD_CE', 'PolyHSD', '#7570B3', (22, 26)),
        ('G3_LARGE', 'G3', COLORS['LARGE'], (-2, 34)),
        ('PD_GNN_2REL_LARGE', 'PD-GNN', '#0B7285', (28, 12)),
        ('RGCN', 'R-GCN', '#1B9E77', (30, 3)),
        ('GCN', 'GCN', '#66A61E', (28, -6)),
    ]
    for m_key, lbl, col, ofs in eff_items:
        r = next(x for x in eff if x['method'] == m_key)
        mb = number(r, 'cuda_peak_mb_mean')
        ms = number(r, 'aes_review_ms_per_window')
        ax_eff.scatter(mb, ms, s=44, color=col, edgecolor='white', linewidth=.6, zorder=4)
        ax_eff.annotate(lbl, (mb, ms), xytext=ofs, textcoords='offset points', fontsize=8.5,
                        arrowprops={'arrowstyle': '-', 'color': '#888888', 'lw': .55})
    ax_eff.set_xscale('log')
    ax_eff.set_xlim(45, 9500)
    ax_eff.set_ylim(-.15, 4.15)
    ax_eff.set_xticks([100, 1000, 5000], ['100', '1k', '5k'])
    ax_eff.set_xlabel('Peak VRAM (MB, log)')
    ax_eff.set_ylabel('Latency (ms/window)')
    ax_eff.grid(True, alpha=.18)
    save(fig, 'peer_baselines_ablation')

def physics_decomposed_results():
    mt = read(DATA / 'physics_decomposed/multitolerance_zero_retrain_vs_dedicated.csv')
    m15 = read(DATA / 'physics_decomposed/main_15nm_summary.csv')
    s15 = read(DATA / 'physics_decomposed/seed_metrics_15nm.csv')
    orig_s = read(ORIGINAL / 'source_metrics.csv')
    bins = read(DATA / 'physics_decomposed/boundary_distance_bins.csv')

    fig = plt.figure(figsize=(140 / 25.4, 152 / 25.4))
    top = fig.add_gridspec(1, 2, left=.13, right=.975, bottom=.575, top=.855, wspace=.28)
    ax_a = fig.add_subplot(top[0])
    ax_b = fig.add_subplot(top[1], sharey=ax_a)
    panel(ax_a, 'a', 'AES tolerance sweep')
    panel(ax_b, 'b', 'GCD tolerance sweep')

    series = [
        ('Dedicated_Binary_G3_SMALL', 'Bin G3-S (sep.)', COLORS['SMALL'], '--', 'o', [14, 15, 16]),
        ('Dedicated_Binary_G3_LARGE', 'Bin G3-L (sep.)', COLORS['LARGE'], '--', '^', [14, 15, 16]),
        ('PD_GNN_2REL_SMALL_BEST (Zero-Retrain)', 'PD-GNN-S (1 fit)', '#1D91C0', '-', 's', [14, 15, 16, 17]),
        ('PD_GNN_2REL_LARGE_BEST (Zero-Retrain)', 'PD-GNN-L (1 fit)', '#08589E', '-', 'D', [14, 15, 16, 17]),
    ]
    for ax, cohort in [(ax_a, 'AES_spatial_review'), (ax_b, 'GCD_development_review')]:
        for m_name, lbl, col, ls, mk, taus in series:
            ys = [next(number(r, 'FPR98_pct') for r in mt
                       if r['cohort'] == cohort and int(r['tolerance_nm']) == t and r['method'] == m_name)
                  for t in taus]
            ax.plot(taus, ys, color=col, ls=ls, marker=mk, ms=5.2, lw=1.7, label=lbl)
        ax.set_xticks([14, 15, 16, 17])
        ax.set_xlim(13.7, 17.3)
        ax.set_ylim(58, 95)
        ax.set_xlabel('Tolerance τ (nm)')
        ax.yaxis.grid(True, alpha=.18)
    ax_a.set_ylabel('FPR98 (%)')
    plt.setp(ax_b.get_yticklabels(), visible=False)
    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.54, .995),
               ncol=2, frameon=False, columnspacing=1.2, handlelength=2.3)

    bot = fig.add_gridspec(1, 2, left=.13, right=.975, bottom=.105, top=.435, wspace=.44)
    ax_c = fig.add_subplot(bot[0])
    ax_d = fig.add_subplot(bot[1])
    panel(ax_c, 'c', '822-pool AP (15 nm)')
    small_arms = [
        ('GEOM_SMALL', 'GEOM-S', '#8C8C8C', 's'),
        ('G3_SMALL', 'G3-S', COLORS['SMALL'], 'o'),
        ('PD_GNN_2REL_SMALL_BEST', 'PD-GNN-S', '#08589E', 'D'),
    ]
    for c_i, cohort in enumerate(['AES_spatial_review', 'GCD_development_review']):
        for j, (m_key, lbl, col, mk) in enumerate(small_arms):
            x = c_i + (j - 1) * .23
            if m_key == 'GEOM_SMALL':
                vals = [next(number(r, 'AP') for r in m15 if r['cohort'] == cohort and r['method'] == m_key)]
            elif m_key == 'G3_SMALL':
                vals = [number(r, 'AP') for r in orig_s if r['cohort'] == cohort and r['method'] == 'SMALL']
            else:
                vals = [number(r, 'AP') for r in s15 if r['cohort'] == cohort and r['method'] == m_key]
            shifts = np.linspace(-.04, .04, len(vals)) if len(vals) > 1 else [0.]
            ax_c.scatter(x + np.asarray(shifts), vals, color=col, marker=mk, s=34,
                         edgecolor='white', linewidth=.5, zorder=3, label=lbl if c_i == 0 else None)
            if len(vals) > 1:
                ax_c.plot(x, np.mean(vals), marker='_', ms=11, mew=2.1, color='#202020', zorder=4)
    ax_c.set_xticks([0, 1], ['AES\nspatial', 'GCD'])
    ax_c.set_xlim(-.48, 1.48)
    ax_c.set_ylim(.89, .995)
    ax_c.set_yticks([.90, .94, .98])
    ax_c.set_ylabel('AP')
    ax_c.yaxis.grid(True, alpha=.18)
    ax_c.legend(loc='lower right', frameon=False, handletextpad=.3, borderpad=.2)

    panel(ax_d, 'd', 'Optical contour error')
    ax_d.plot([14.3, 19.6], [14.3, 19.6], color='#777777', ls='--', lw=1.1, zorder=1)
    for cohort, col, mk, lbl in [
        ('AES_spatial_review', COLORS['LARGE'], 'o', 'AES (1.25 nm)'),
        ('GCD_development_review', '#08589E', 'D', 'GCD (1.14 nm)'),
    ]:
        sub = [r for r in bins if r['cohort'] == cohort]
        px = [number(r, 'pred_mean_nm') for r in sub]
        ty = [number(r, 'true_mean_nm') for r in sub]
        ax_d.plot(px, ty, color=col, marker=mk, ms=4.6, lw=1.6, label=lbl, zorder=3)
    ax_d.set_xlim(14.4, 19.5)
    ax_d.set_ylim(14.4, 19.6)
    ax_d.set_xticks([15, 17, 19])
    ax_d.set_yticks([15, 17, 19])
    ax_d.set_xlabel(r'Predicted $\hat{d}_{\infty}$ (nm)')
    ax_d.set_ylabel(r'Optical $d_{\infty}$ (nm)')
    ax_d.grid(True, alpha=.18)
    ax_d.legend(loc='lower right', frameon=False, handlelength=1.6, handletextpad=.4, borderpad=.2)
    save(fig, 'physics_decomposed_results')

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    for draw in [performance_seed_summary,threshold_transfer,conditional_uncertainty,
                 controls,geometry_modes,repeat_performance,
                 peer_baselines_ablation,physics_decomposed_results]:
        draw()
