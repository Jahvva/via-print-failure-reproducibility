"""Label-independent local Via adjacency controls; no change to the GNN backbone."""
import numpy as np
import torch

METHODS = ('S1', 'S2', 'S3')
RULES = {
    'S1': 'A union two nearest rectangle-boundary neighbors per Via',
    'S2': 'A union nearest projection-overlap neighbor in each of left/right/up/down',
    'S3': 'A union center Gabriel edges with a closed empty diameter disk',
}


def geometry(records):
    a = np.asarray([[r[k] for k in ('center_x', 'center_y', 'width', 'height')]
                    for r in records], dtype=np.float64).reshape(-1, 4)
    if not len(a) or not np.isfinite(a).all() or np.any(a[:, 2:] <= 0):
        raise ValueError('Nonempty, finite, positive Via rectangles required')
    delta = a[None, :, :2]-a[:, None, :2]
    gaps = np.maximum(0., np.abs(delta)-(a[None, :, 2:]+a[:, None, 2:])/2)
    distance = np.hypot(gaps[:, :, 0], gaps[:, :, 1])
    np.fill_diagonal(distance, np.inf)
    centers_squared = np.sum(delta*delta, axis=2)
    if np.any(centers_squared[np.triu_indices(len(a), 1)] == 0):
        raise ValueError('Duplicate Via centers are not supported')
    return a, delta, gaps, distance, centers_squared


def adjacency(records, method):
    if method not in METHODS:
        raise ValueError('Unknown local topology')
    a, delta, gaps, distance, squared = geometry(records)
    n = len(a); adj = np.zeros((n, n), dtype=bool)
    if method == 'S3':
        # k is in the closed diameter disk iff |i-k|^2+|j-k|^2 <= |i-j|^2.
        # Infinite diagonal terms exclude the two endpoints from witness tests.
        witness = squared.copy(); np.fill_diagonal(witness, np.inf)
        adj = (witness[:, None, :]+witness[None, :, :] > squared[:, :, None]+1e-8).all(axis=2)
    else:
        for i in range(n):
            # Geometric tie breaks do not depend on input/extraction order or labels.
            order = np.lexsort((a[:, 3], a[:, 2], a[:, 1], a[:, 0], distance[i]))
            if method == 'S1':
                adj[i, order[:min(2, n-1)]] = True
            else:
                eligible = ((delta[i, :, 0] < 0) & (gaps[i, :, 1] == 0),
                            (delta[i, :, 0] > 0) & (gaps[i, :, 1] == 0),
                            (delta[i, :, 1] < 0) & (gaps[i, :, 0] == 0),
                            (delta[i, :, 1] > 0) & (gaps[i, :, 0] == 0))
                for mask in eligible:
                    choices = order[mask[order]]
                    if len(choices): adj[i, choices[0]] = True
    adj |= adj.T; np.fill_diagonal(adj, False)
    return adj, distance


def input_from_base(base, records, method, window_nm):
    """Keep A's exact node encoding, units, relation types, and self-loop convention."""
    adj, distances = adjacency(records, method)
    previous = base.edge_index.numpy()
    adj[previous[0], previous[1]] = True
    np.fill_diagonal(adj, False)
    i, j = np.where(np.triu(adj, 1))
    pairs = [(int(s), int(t)) for u, v in zip(i, j) for s, t in ((u, v), (v, u))]
    n = len(records); neighbor_count = len(pairs)
    pairs.extend((k, k) for k in range(n))
    out = base.clone()
    out.edge_index = torch.tensor(pairs, dtype=torch.long).t().contiguous()
    out.edge_type = torch.tensor([1]*neighbor_count+[0]*n, dtype=torch.long)
    attrs = [[float(distances[s, t])/window_nm] for s, t in pairs[:neighbor_count]]+[[0.]]*n
    out.edge_attr = torch.tensor(attrs, dtype=torch.float32)
    out.topology_rule = RULES[method]
    return out
