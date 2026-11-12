"""Small frozen-backbone readouts and explicit hard-hotspot recall safeguards."""
import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import average_precision_score
from .deterministic_gnn import reduce_max, reduce_mean
from .metrics import threshold_for_recall, validate_predictions

ARMS = ('G', 'N4', 'E4')
RULES = {'G': 'original max+mean, plus 64 zero control channels',
         'N4': 'original max+mean, plus channelwise mean of top4 final-node responses',
         'E4': 'original max+mean, plus channelwise mean of top4 absolute differences across existing undirected G3 neighbor edges'}


def top_mean(values, k=4):
    if values.ndim != 2 or k < 1:
        raise ValueError('Expected a feature matrix and positive k')
    if not len(values):
        return values.new_zeros(values.shape[1])
    return values.topk(min(k, len(values)), dim=0, sorted=True).values.mean(0)


def readout_features(nodes, edge_index, batch):
    """No learned scoring, extra message passing, or graph changes."""
    global_features = torch.cat((reduce_max(nodes, batch), reduce_mean(nodes, batch)), 1)
    source, target = edge_index
    if torch.any(batch[source] != batch[target]):
        raise ValueError('Cross-window edge in local readout')
    undirected = source < target  # excludes loops and the reverse duplicate
    edge_group = batch[source[undirected]]
    differences = (nodes[source[undirected]]-nodes[target[undirected]]).abs()
    node_rows, edge_rows = [], []
    for i in range(len(global_features)):
        node_rows.append(top_mean(nodes[batch == i]))
        edge_rows.append(top_mean(differences[edge_group == i]))
    return global_features, {'N4': torch.stack(node_rows), 'E4': torch.stack(edge_rows)}


def branch_scale(global_train, local_train):
    """One label-free train-only RMS scale, matching the max-branch magnitude."""
    a, b = np.asarray(global_train, float), np.asarray(local_train, float)
    if a.ndim != 2 or b.shape != (len(a), a.shape[1]//2) or not len(a):
        raise ValueError('Invalid training feature population')
    numerator, denominator = np.sqrt(np.mean(a[:, :b.shape[1]]**2)), np.sqrt(np.mean(b*b))
    value = numerator/denominator if denominator > 1e-12 else 1.
    if not np.isfinite(value) or value <= 0:
        raise ValueError('Invalid train-only branch normalization')
    return float(np.float32(value))


class ReadoutHead(nn.Module):
    """Preserve the original global GEMM; added channels start with zero weight."""
    def __init__(self, original_fc):
        super().__init__()
        self.fc = copy.deepcopy(original_fc)
        rows, columns = self.fc[0].weight.shape
        self.local_weight = nn.Parameter(torch.zeros(rows, columns//2))

    def forward(self, global_features, local_features):
        hidden = self.fc[0](global_features)+F.linear(local_features, self.local_weight)
        return self.fc[3](self.fc[2](self.fc[1](hidden)))


class LocalReadoutDetector(nn.Module):
    """Deploy the trained head on the exact frozen G3 encoder."""
    def __init__(self, backbone, head, arm, scale=1.):
        super().__init__()
        if arm not in ARMS:
            raise ValueError('Unknown local readout')
        self.encoder = backbone.encoder
        self.encoder.requires_grad_(False)
        self.head = head
        self.arm = arm
        self.register_buffer('local_scale', torch.tensor(scale, dtype=torch.float32))
        self.encoder.eval()

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()  # never update any encoder BatchNorm buffer
        return self

    def forward(self, x, edge_index, edge_type, edge_attr, batch, add_loops=False):
        if add_loops:
            raise ValueError('Use the unchanged audited G3 loops')
        self.encoder.eval()
        with torch.no_grad():
            for layer in self.encoder:
                x, edge_attr = layer(x, edge_index, edge_type, edge_attr)
            global_features, local = readout_features(x, edge_index, batch)
            extra = torch.zeros_like(local['N4']) if self.arm == 'G' else local[self.arm]*self.local_scale
        return self.head(global_features, extra)


def operating_point(y, score, hard_mask):
    y, score = validate_predictions(y, score); hard = np.asarray(hard_mask, bool)
    if hard.shape != y.shape or not hard.any() or np.any(y[hard] != 1) or not np.any(y == 0):
        raise ValueError('Hard cohort must be nonempty labeled hotspots in a two-class population')
    result = {'auprc': float(average_precision_score(y, score)), 'hard_n': int(hard.sum()), 'thresholds': {}, 'hard_tp': {}}
    for target in (.95, .98):
        key = str(int(target*100)); threshold = threshold_for_recall(y, score, target)
        selected = score >= threshold
        result['thresholds'][key] = threshold
        result['fpr'+key] = float(selected[y == 0].mean())
        result['recall'+key] = float(selected[y == 1].mean())
        result['hard_tp'][key] = int(selected[hard].sum())
        result['hard_recall'+key] = float(selected[hard].mean())
    # This operating point charges the FPR cost of protecting the hard cohort.
    threshold = min(result['thresholds']['98'], threshold_for_recall(y[hard], score[hard], .95))
    selected = score >= threshold
    result['constrained98_hard95'] = {'threshold': threshold, 'fpr': float(selected[y == 0].mean()),
        'recall': float(selected[y == 1].mean()), 'hard_recall': float(selected[hard].mean())}
    return result


def guarded_key(point, reference, loss):
    """Fixed validation guard, never a validation-dependent gradient or sample weight."""
    if point['hard_n'] != reference['hard_n']:
        raise ValueError('Hard cohort changed')
    if any(point['hard_tp'][key] < reference['hard_tp'][key] for key in ('95', '98')):
        return None
    return point['fpr98'], -point['auprc'], float(loss)


def metric_vector(point):
    return {**{k: point[k] for k in ('fpr95', 'fpr98', 'auprc', 'hard_recall95', 'hard_recall98')},
            'constrained_fpr98_hard95': point['constrained98_hard95']['fpr']}


def paired_intervals(y, baseline, candidate, hard, groups, repetitions=1000, seed=20261003):
    y = np.asarray(y); a, b, hard, groups = (np.asarray(v) for v in (baseline, candidate, hard, groups))
    if any(v.shape != y.shape for v in (a, b, hard, groups)) or repetitions < 1:
        raise ValueError('Invalid paired bootstrap population')
    _, inverse = np.unique(groups, return_inverse=True)
    order = np.argsort(inverse); blocks = np.split(order, np.flatnonzero(np.diff(inverse[order]))+1)
    rng = np.random.default_rng(seed); draws = []
    for _ in range(repetitions):
        picked = np.concatenate([blocks[k] for k in rng.integers(len(blocks), size=len(blocks))])
        yy, hh = y[picked], hard[picked]
        if len(np.unique(yy)) != 2 or not hh.any():
            continue
        first = metric_vector(operating_point(yy, a[picked], hh))
        second = metric_vector(operating_point(yy, b[picked], hh))
        draws.append({k: second[k]-first[k] for k in first})
    if not draws:
        raise ValueError('No valid paired bootstrap replicate')
    return {'method': 'paired_exact_D4_group_bootstrap_recomputed_recall_thresholds', 'valid_replicates': len(draws),
            'candidate_minus_control_ci95': {k: np.quantile([r[k] for r in draws], [.025, .975]).tolist() for k in draws[0]},
            'interpretation': 'Conditional repeated-validation comparison; excludes training, checkpoint-selection, and cohort-selection uncertainty; no multiplicity adjustment.'}
