"""Label-free, D4-invariant summaries for descriptive error-neighborhood review."""
import numpy as np
from .local_topology import geometry


def descriptor(records, graph, window_nm):
    a, delta, gaps, distance, center_squared = geometry(records)
    n = len(a); size = np.sqrt(a[:, 2]*a[:, 3]); out = {}
    def summary(name, values):
        v = np.asarray(values, dtype=float).reshape(-1)
        if not len(v):
            v = np.zeros(1)
        for label, value in zip(('min', 'p10', 'median', 'p90', 'max'), np.quantile(v, [0, .1, .5, .9, 1])):
            out[f'{name}_{label}'] = float(value)
        out[name+'_mean'] = float(v.mean()); out[name+'_sd'] = float(v.std())
    low = a[:, :2]-a[:, 2:]/2; high = a[:, :2]+a[:, 2:]/2
    span = high.max(0)-low.min(0); centered = (a[:, :2]-a[:, :2].mean(0))/window_nm
    eigen = np.linalg.eigvalsh(centered.T@centered/n)
    out.update(log1p_nodes=float(np.log1p(n)), via_count=float(n), occupancy=float(np.prod(a[:, 2:], 1).sum()/window_nm**2),
               bounding_box_fraction=float(np.prod(span)/window_nm**2), bounding_aspect=float(span.min()/span.max()),
               center_cov_small=float(eigen[0]), center_cov_large=float(eigen[1]),
               centroid_radius=float(np.linalg.norm(a[:, :2].mean(0)/window_nm-.5)),
               clipped_fraction=float(np.mean([r.get('boundary_clipped', False) for r in records])))
    summary('equivalent_size', size/window_nm)
    summary('rectangle_aspect', a[:, 2:].max(1)/a[:, 2:].min(1))
    margin = np.minimum(low, window_nm-high).min(1)/window_nm
    summary('boundary_margin', margin)
    if n > 1:
        nearest = distance.min(1); scale = np.sqrt(size[:, None]*size[None, :])
        summary('nearest_gap_window', nearest/window_nm)
        summary('nearest_gap_size', (distance/scale).min(1))
        summary('pair_center_distance', np.sqrt(center_squared[np.triu_indices(n, 1)])/window_nm)
        ties = np.isclose(distance, nearest[:, None], rtol=0, atol=1e-8)
        diagonal = (gaps[:, :, 0] > 0) & (gaps[:, :, 1] > 0)
        adjacency = np.zeros((n, n), bool); s, t = graph.edge_index.numpy(); adjacency[s, t] = True
        out['nearest_diagonal_fraction'] = float((ties & diagonal).sum()/ties.sum())
        out['nearest_edge_coverage'] = float((ties & adjacency).sum()/ties.sum())
    else:
        for name in ('nearest_gap_window', 'nearest_gap_size', 'pair_center_distance'):
            summary(name, [0])
        out['nearest_diagonal_fraction'] = 0.; out['nearest_edge_coverage'] = 0.
    s, t = graph.edge_index.numpy(); degree = np.bincount(s[s != t], minlength=n)
    summary('g3_degree', degree); out['isolated_fraction'] = float(np.mean(degree == 0))
    context = graph.x[:, 4:].numpy()
    summary('node_context', context); summary('node_max_context', context.max(1))
    out['node_context_nonzero_fraction'] = float(np.mean(context > 0))
    if not np.isfinite(list(out.values())).all():
        raise ValueError('Nonfinite geometry descriptor')
    return out


def training_scaler(train):
    train = np.asarray(train, dtype=float)
    if train.ndim != 2 or not len(train) or not np.isfinite(train).all():
        raise ValueError('Invalid training descriptors')
    center = np.median(train, axis=0); sd = train.std(0)
    iqr = np.quantile(train, .75, axis=0)-np.quantile(train, .25, axis=0)
    active = sd > 1e-12; scale = np.where(iqr > 1e-12, iqr, np.where(active, sd, 1.))
    if not active.any():
        raise ValueError('All geometry summaries are constant')
    return center, scale, active


def raw_d4_chamfer(first, second, window_nm):
    """Symmetric rectangle-coordinate Chamfer + count penalty; diagnostic only."""
    def array(rows):
        return np.asarray([[r[k] for k in ('center_x', 'center_y', 'width', 'height')] for r in rows])/window_nm
    a, initial = array(first), array(second); best = float('inf')
    for reflected in (False, True):
        b = initial.copy()
        if reflected:
            b[:, 0] = 1-b[:, 0]
        for _ in range(4):
            d = np.sqrt(np.sum((a[:, None, :]-b[None, :, :])**2, axis=2))
            value = .5*(d.min(1).mean()+d.min(0).mean())+abs(len(a)-len(b))/max(len(a), len(b))
            best = min(best, float(value))
            b = np.column_stack((b[:, 1], 1-b[:, 0], b[:, 3], b[:, 2]))
    return best
