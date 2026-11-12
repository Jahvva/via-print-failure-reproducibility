"""Reproduce manuscript figures from archived predictions without training models."""
from pathlib import Path
import csv
import hashlib
import json
import math
import platform
import sys
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['svg.fonttype'] = 'none'
import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
PROJECT = ROOT / 'GNN_HSD_reproduction'
STUDY = PROJECT / 'via_experiment' / 'aes_data_scale_refit_20261030'
DATA = PROJECT / 'via_experiment' / 'aes_expansion_20261029'
SEEDS = [20261003, 20261004, 20261005]
COHORTS = ['calibration', 'AES_spatial_review', 'GCD_development_review']
METHODS = ['GEOM_SMALL', 'GEOM_LARGE', 'SMALL', 'LARGE']
COLORS = {'GEOM_SMALL': '#B1B1B1', 'GEOM_LARGE': '#606060',
          'SMALL': '#7884B4', 'LARGE': '#B85D7B'}
MARKERS = {'GEOM_SMALL': 's', 'GEOM_LARGE': 'D', 'SMALL': 'o', 'LARGE': '^'}
LABELS = {'GEOM_SMALL': 'GEOM-SMALL', 'GEOM_LARGE': 'GEOM-LARGE',
          'SMALL': 'G3-SMALL', 'LARGE': 'G3-LARGE'}
COHORT_LABELS = ['AES calibration', 'AES spatial', 'GCD development']
SOURCES = {}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load(path):
    SOURCES[str(path.relative_to(ROOT)).replace('\\', '/')] = {
        'bytes': path.stat().st_size, 'sha256': sha(path)}
    return json.loads(path.read_text(encoding='utf-8'))

def save_json(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

def save_csv(name, rows):
    assert rows
    with (OUT / name).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def operating(y, scores, hard, threshold):
    pred = scores >= threshold
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    hn = int(np.sum(hard))
    return {'threshold_margin': float(threshold), 'tp': tp, 'fp': fp,
            'fn': int(np.sum(y == 1)) - tp, 'tn': int(np.sum(y == 0)) - fp,
            'recall': tp / int(np.sum(y == 1)), 'fpr': fp / int(np.sum(y == 0)),
            'hard_tp': int(np.sum(pred & hard)),
            'hard_recall': int(np.sum(pred & hard)) / hn if hn else None}

def ranking(y, scores):
    order = np.argsort(-scores, kind='stable')
    sorted_y, sorted_s = y[order], scores[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_s) != 0), len(y)-1]
    tp = np.cumsum(sorted_y)[ends]
    fp = (ends + 1) - tp
    recall = np.r_[0., tp / np.sum(y == 1)]
    fpr = np.r_[0., fp / np.sum(y == 0)]
    precision = tp / (ends + 1)
    ap = float(np.sum(np.diff(recall) * precision))
    auc = float(np.trapezoid(recall, fpr))
    return ap, auc, fpr, recall

summary = load(STUDY / 'current_summary.json')
decision = load(STUDY / 'AES_decision.json')
results = load(STUDY / 'results.json')
manifest = load(DATA / 'data_manifest.json')
cohorts = load(DATA / 'active_cohorts.json')
protection = load(PROJECT / 'via_experiment' / 'paired_data_audit_20261029' / 'protected_artifacts_before.json')
for rel, digest in protection.items():
    assert sha(PROJECT / rel) == digest, 'Protected artifact differs: ' + rel
assert results['default_scope'] == 'LAST'
assert decision['promote_expanded_GNN'] is False
assert set(cohorts['small_fit']).issubset(cohorts['fit'])
for i, a in enumerate(['fit'] + COHORTS):
    for b in (['fit'] + COHORTS)[i+1:]:
        assert not set(cohorts[a]) & set(cohorts[b]), (a, b)

rows, locked, curves, quality = [], [], [], []
predictions, cohort_reference = {}, {}
metric_checks = 0
for key in results['keys']:
    method = key.split('_s')[0]
    seed = int(key.split('_s')[1]) if '_s' in key else ''
    for cohort in COHORTS:
        obj = load(STUDY / 'runs' / key / (cohort + '_predictions.json'))
        ids = obj['ids']
        y = np.asarray(obj['y'], dtype=int)
        scores = np.asarray(obj['margin64'], dtype=float)
        hard = np.asarray(obj['hard_mask'], dtype=bool)
        assert len(ids) == len(y) == len(scores) == len(hard)
        assert len(ids) == len(set(ids))
        assert set(ids) == set(cohorts[cohort])
        assert set(np.unique(y)) == {0, 1}
        assert np.isfinite(scores).all()
        assert np.all(y[hard] == 1)
        mapping = {s: (int(label), bool(h)) for s, label, h in zip(ids, y, hard)}
        if cohort in cohort_reference:
            assert mapping == cohort_reference[cohort]
        else:
            cohort_reference[cohort] = mapping
        expected = manifest['counts'][cohort]
        assert int(np.sum(y == 0)) == expected['0']
        assert int(np.sum(y == 1)) == expected['1']
        ap, auc, fpr, recall = ranking(y, scores)
        assert abs(ap - obj['metrics']['auprc']) < 1e-12
        assert abs(auc - obj['metrics']['auroc']) < 1e-12
        metric_checks += 2
        row = {'configuration': key, 'method': method, 'seed': seed, 'cohort': cohort,
               'n': len(y), 'failures': int(np.sum(y == 1)), 'passes': int(np.sum(y == 0)),
               'failure_prevalence': float(y.mean()), 'AP': ap, 'AUROC': auc}
        for r in [95, 98]:
            threshold = np.sort(scores[y == 1])[::-1][math.ceil(r / 100 * np.sum(y == 1)) - 1]
            point = operating(y, scores, hard, threshold)
            archived = obj['metrics']['curve'][str(r)]
            for k, val in point.items():
                assert val is None or abs(val - archived[k]) < 1e-12, (key, cohort, r, k)
            metric_checks += len(point)
            row['FPR' + str(r) + '_pct'] = 100 * point['fpr']
            row['achieved_recall' + str(r) + '_pct'] = 100 * point['recall']
        rows.append(row)
        predictions[key, cohort] = (y, scores, hard)
        quality.append({'configuration': key, 'cohort': cohort, 'n': len(y),
                        'duplicate_ids': 0, 'nonfinite_scores': 0,
                        'unique_margins': int(np.unique(scores).size),
                        'ties': len(scores) - int(np.unique(scores).size),
                        'minimum_margin': float(scores.min()), 'maximum_margin': float(scores.max())})
        if cohort == 'GCD_development_review':
            for f, t in zip(fpr, recall):
                curves.append({'configuration': key, 'method': method, 'seed': seed,
                               'FPR_pct': 100 * float(f), 'recall_pct': 100 * float(t)})
            threshold = decision['thresholds95_98'][key]['98']
            point = operating(y, scores, hard, threshold)
            archived_points = obj['metrics']['source_locked_operating_points']
            if '98' in archived_points:
                for k, val in point.items():
                    assert val is None or abs(val - archived_points['98'][k]) < 1e-12
            locked.append({'configuration': key, 'method': method, 'seed': seed,
                           'calibration_target_recall_pct': 98, 'threshold_margin': threshold,
                           'GCD_recall_pct': 100 * point['recall'],
                           'GCD_FPR_pct': 100 * point['fpr'],
                           'GCD_hard_recall_pct': 100 * point['hard_recall'],
                           'tp': point['tp'], 'fp': point['fp'], 'fn': point['fn'], 'tn': point['tn']})

means = []
for method in METHODS:
    for cohort in COHORTS:
        subset = [r for r in rows if r['method'] == method and r['cohort'] == cohort]
        assert len(subset) == (3 if method in ['SMALL', 'LARGE'] else 1)
        row = {'method': method, 'cohort': cohort, 'n_fits': len(subset)}
        for key, src in [('FPR95_pct', 'fpr95'), ('FPR98_pct', 'fpr98'), ('AP', 'AP')]:
            mean = float(np.mean([r[key] for r in subset]))
            assert abs(mean - summary['method_means'][method][cohort][src] * (100 if key.endswith('_pct') else 1)) < 1e-10
            row[key] = mean
            metric_checks += 1
        means.append(row)

lookup = {(r['method'], r['seed'], r['cohort']): r for r in rows}
deltas = []
for cohort in COHORTS:
    for seed in SEEDS:
        a, b = lookup['SMALL', seed, cohort], lookup['LARGE', seed, cohort]
        deltas.append({'cohort': cohort, 'seed': seed,
                       'SMALL_FPR98_pct': a['FPR98_pct'], 'LARGE_FPR98_pct': b['FPR98_pct'],
                       'LARGE_minus_SMALL_pp': b['FPR98_pct'] - a['FPR98_pct']})

intervals = []
for candidate, comparisons in decision['comparison'].items():
    for reference, item in comparisons.items():
        intervals.append({'candidate': candidate, 'reference': reference,
                          'seed': int(candidate.split('_s')[1]),
                          'difference_FPR98_pp': 100 * item['candidate_minus_reference_FPR98'],
                          'ci95_low_pp': 100 * item['ci95'][0], 'ci95_high_pp': 100 * item['ci95'][1],
                          'bootstrap_spatial_components': item['bootstrap_spatial_components'],
                          'valid_replicates': item['valid_replicates'], 'full_gate_pass': item['passes']})

save_csv('source_metrics.csv', rows)
save_csv('source_method_means.csv', means)
save_csv('source_seed_differences.csv', deltas)
save_csv('source_bootstrap_intervals.csv', intervals)
save_csv('source_locked_operating_points.csv', locked)
save_csv('source_gcd_roc_curves.csv', curves)
save_csv('prediction_quality.csv', quality)
save_json('source_manifest.json', SOURCES)

plt.rcParams.update({'font.size': 7, 'axes.titlesize': 8, 'axes.labelsize': 7,
                     'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': 0.65, 'lines.linewidth': 1.0,
                     'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.facecolor': 'white'})
export_checks = []

def panel(ax, letter, title):
    ax.set_title(title, loc='left', pad=10)
    ax.text(-0.16, 1.05, letter, transform=ax.transAxes, fontsize=9, weight='bold')
    ax.tick_params(width=0.6, length=2.5)

def export(fig, stem):
    fig.canvas.draw()
    canvas = fig.get_window_extent()
    outside = []
    from matplotlib.text import Text
    for text in fig.findobj(match=Text):
        if text.get_visible() and text.get_text() and text.get_clip_on() is False:
            box = text.get_window_extent(fig.canvas.get_renderer())
            if box.width and box.height and not (box.x0 >= -1 and box.y0 >= -1 and box.x1 <= canvas.x1+1 and box.y1 <= canvas.y1+1):
                outside.append(text.get_text())
    assert not outside, (stem, outside)
    for ext in ['svg', 'pdf', 'tiff', 'png']:
        kwargs = {'dpi': 600 if ext == 'tiff' else 220}
        if ext == 'tiff':
            kwargs['pil_kwargs'] = {'compression': 'tiff_lzw'}
        fig.savefig(OUT / (stem + '.' + ext), **kwargs)
    svg = ET.parse(OUT / (stem + '.svg'))
    text_count = len(svg.findall('.//{http://www.w3.org/2000/svg}text'))
    assert text_count > 10
    with Image.open(OUT / (stem + '.tiff')) as im:
        assert min(im.info['dpi']) >= 599
    export_checks.append({'figure': stem, 'width_mm': float(fig.get_size_inches()[0]*25.4),
                          'height_mm': float(fig.get_size_inches()[1]*25.4),
                          'editable_svg_text_elements': text_count, 'outside_text': outside,
                          'exports': ['svg', 'pdf', 'tiff', 'png']})
    plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(183/25.4, 82/25.4))
fig.subplots_adjust(left=.065, right=.985, bottom=.26, top=.74, wspace=.36)
for ax, metric, letter, title in zip(axes, ['FPR95_pct', 'FPR98_pct', 'AP'], 'abc',
                                    ['FPR at 95% recall', 'FPR at 98% recall', 'Average precision']):
    panel(ax, letter, title)
    for j, method in enumerate(METHODS):
        for c, cohort in enumerate(COHORTS[1:]):
            subset = [r[metric] for r in rows if r['method'] == method and r['cohort'] == cohort]
            x = c + (j-1.5)*.19
            jit = np.linspace(-.025, .025, len(subset)) if len(subset) > 1 else [0]
            ax.scatter(x + np.asarray(jit), subset, color=COLORS[method], marker=MARKERS[method],
                       s=15, linewidth=.5, edgecolor='white', zorder=3)
            if len(subset) == 3:
                ax.plot(x, np.mean(subset), marker='_', ms=10, mew=1.5, color=COLORS[method], zorder=4)
    ax.set_xticks([0, 1], ['AES spatial\nn = 922', 'GCD development\nn = 363'])
    ax.set_xlim(-.48, 1.48)
    ax.set_ylim((0.82, 1.005) if metric == 'AP' else (0, 103))
    ax.set_ylabel('AP' if metric == 'AP' else 'False-positive rate (%)')
    ax.yaxis.grid(True, alpha=.16, linewidth=.6)
handles = [plt.Line2D([], [], color=COLORS[m], marker=MARKERS[m], ls='', ms=4, label=LABELS[m]) for m in METHODS]
fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.52,.99), ncol=4, columnspacing=1.4, frameon=False)
fig.text(.5,.04,'Points: all neural seeds or one geometric fit. Short lines: means of three neural seeds.', ha='center', fontsize=6.5)
export(fig, 'performance_comparison')

fig, (ax, forest) = plt.subplots(1, 2, figsize=(183/25.4, 92/25.4), gridspec_kw={'width_ratios':[1, 1.18]})
fig.subplots_adjust(left=.075, right=.98, bottom=.27, top=.82, wspace=.60)
panel(ax, 'a', 'All matched seed pairs')
styles = ['-', '--', ':']
for c, cohort in enumerate(COHORTS):
    for j, seed in enumerate(SEEDS):
        a, b = lookup['SMALL', seed, cohort]['FPR98_pct'], lookup['LARGE', seed, cohort]['FPR98_pct']
        xx = np.array([c*3, c*3+1]) + (j-1)*.075
        ax.plot(xx, [a,b], color='#7B7B7B', ls=styles[j], lw=.8, zorder=1)
        ax.scatter(xx[0], a, color=COLORS['SMALL'], marker='o', s=17, zorder=2)
        ax.scatter(xx[1], b, color=COLORS['LARGE'], marker='^', s=19, zorder=2)
    ax.text(c*3, -.075, 'S', ha='center', fontsize=6, transform=ax.get_xaxis_transform())
    ax.text(c*3+1, -.075, 'L', ha='center', fontsize=6, transform=ax.get_xaxis_transform())
ax.set_xticks([.5,3.5,6.5], ['AES\ncalibration', 'AES\nspatial', 'GCD\ndevelopment'])
ax.tick_params(axis='x', pad=17, length=0)
ax.set_ylim(65,96)
ax.set_xlim(-.4,7.5)
ax.set_ylabel('FPR at 98% recall (%)')
ax.yaxis.grid(True, alpha=.16)
panel(forest, 'b', 'AES calibration: paired intervals')
forest.axvline(0, color='#7B7B7B', ls='--', lw=.8)
ordered = sorted(intervals, key=lambda d: (d['reference'].startswith('GEOM'), d['seed']))
for j, row in enumerate(ordered):
    yy = 5-j
    color = COLORS['LARGE'] if 'SMALL' in row['reference'] else COLORS['GEOM_LARGE']
    forest.plot([row['ci95_low_pp'], row['ci95_high_pp']], [yy,yy], color=color, lw=1.1)
    forest.plot(row['difference_FPR98_pp'], yy, marker='o', color=color, ms=3.5)
forest.set_yticks(range(6), [f"{str(r['seed'])[-2:]} vs {'GEOM-L' if 'GEOM' in r['reference'] else 'SMALL'}" for r in ordered[::-1]])
forest.set_ylim(-.6,5.6)
forest.set_xlim(-39,13)
forest.set_xlabel('LARGE − reference FPR98\n(percentage points; 95% interval)')
forest.xaxis.grid(True, alpha=.16)
fig.legend(handles=[plt.Line2D([],[],color='#777777',ls=st,label='Seed '+str(s)[-2:]) for s,st in zip(SEEDS,styles)],
           ncol=3, loc='upper center', bbox_to_anchor=(.5,.995), frameon=False)
fig.text(.5,.035,'S/L: SMALL/LARGE. Intervals: 1,000 paired spatial-component bootstraps; 227 AES components.', ha='center', fontsize=6.2)
export(fig, 'seed_robustness')

fig, (ax, pts) = plt.subplots(1, 2, figsize=(183/25.4, 90/25.4))
fig.subplots_adjust(left=.075, right=.975, bottom=.21, top=.79, wspace=.34)
panel(ax, 'a', 'GCD high-recall curves')
panel(pts, 'b', 'Locked AES 98% thresholds on GCD')
for method in ['SMALL','LARGE']:
    for seed, style in zip(SEEDS, styles):
        key = f'{method}_s{seed}'
        y, s, _ = predictions[key, 'GCD_development_review']
        _, _, x, t = ranking(y, s)
        ax.step(x*100, t*100, where='post', color=COLORS[method], ls=style, alpha=.85, lw=1)
        p = next(p for p in locked if p['configuration'] == key)
        ax.scatter(p['GCD_FPR_pct'], p['GCD_recall_pct'], color=COLORS[method], marker=MARKERS[method],
                   s=23, edgecolor='white', linewidth=.5, zorder=5)
for axis in [ax, pts]:
    axis.axhline(98, color='#555555', ls='--', lw=.8)
    axis.set_ylabel('Achieved recall (%)')
    axis.set_xlabel('False-positive rate (%)')
    axis.yaxis.grid(True, alpha=.16)
ax.set_ylim(90,100.4)
ax.set_xlim(0,100)
for p in locked:
    method = p['method']
    pts.scatter(p['GCD_FPR_pct'], p['GCD_recall_pct'], color=COLORS[method], marker=MARKERS[method],
                s=29, edgecolor='white', linewidth=.5, zorder=4)
    label = str(p['seed'])[-2:] if p['seed'] else ('GEOM-S' if method == 'GEOM_SMALL' else 'GEOM-L')
    offset = (4, 4) if method in ['SMALL','LARGE'] else (3,-10)
    pts.annotate(label, (p['GCD_FPR_pct'], p['GCD_recall_pct']), xytext=offset, textcoords='offset points', fontsize=6)
pts.set_xlim(58,100)
pts.set_ylim(95.4,99.5)
fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.53,.99), ncol=4, frameon=False)
fig.text(.5,.035,'Curves: all graph seeds (03 solid, 04 dashed, 05 dotted). Dashed horizontal line: 98% recall.', ha='center', fontsize=6.3)
export(fig, 'threshold_transfer')

save_json('figure_qa.json', {'backend': 'Python', 'matplotlib': matplotlib.__version__,
                           'numpy': np.__version__, 'python': sys.version, 'platform': platform.platform(),
                           'figures': export_checks})
save_json('analysis_verification.json', {
    'prediction_files_checked': len(quality), 'serialized_prediction_records': sum(q['n'] for q in quality),
    'distinct_evaluation_windows': sum(len(v) for v in cohort_reference.values()),
    'duplicate_ids_within_files': 0, 'nonfinite_scores': 0,
    'labels_consistent_across_models': True, 'cohort_id_sets_match_manifest': True,
    'fit_calibration_review_id_sets_disjoint': True,
    'small_fit_is_subset_of_large_fit': True, 'metric_field_checks': metric_checks,
    'archived_method_means_reproduced': True, 'all_neural_seeds_retained': True,
    'strict_gate_pass': False, 'new_training_updates': 0, 'protected_artifacts_verified': len(protection),
    'independent_final_validation_ready': False, 'default_scope': 'LAST'})
versions = ['matplotlib==' + matplotlib.__version__, 'numpy==' + np.__version__]
import PIL
versions.append('pillow==' + PIL.__version__)
(OUT / 'requirements-figures.txt').write_text('\n'.join(versions) + '\n', encoding='utf-8')
print('PASS:', len(quality), 'archived prediction files;', sum(q['n'] for q in quality), 'records;', metric_checks, 'metric-field checks.')
for cohort in COHORTS:
    a = next(r for r in means if r['method']=='SMALL' and r['cohort']==cohort)
    b = next(r for r in means if r['method']=='LARGE' and r['cohort']==cohort)
    print(cohort + ': mean FPR98 %.2f%% -> %.2f%% (%+.2f pp)' % (a['FPR98_pct'], b['FPR98_pct'], b['FPR98_pct']-a['FPR98_pct']))
print('Strict calibration gate: FAIL; default LAST retained; new training updates: 0.')
print('Exported three figures as editable SVG/PDF, 600 dpi TIFF, and PNG previews.')
