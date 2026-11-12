"""Joint fourth-layer/readout tuning with an immutable three-layer G3 prefix."""
import copy
import torch
from torch import nn
from torch_geometric.utils import to_dense_batch
from .deterministic_gnn import reduce_max, reduce_mean
from .local_readout import ARMS, ReadoutHead


def grouped_top_mean(values, groups, count, k=4):
    """Vectorized equivalent of per-window top-k means; differentiable in values."""
    if values.ndim != 2 or groups.ndim != 1 or len(values) != len(groups) or k < 1 or count < 1:
        raise ValueError('Invalid grouped top-k population')
    if not len(values):
        return values.new_zeros(count, values.shape[1])+values.sum()*0
    # Graph nodes and graph-concatenated undirected edges are already grouped.
    dense, mask = to_dense_batch(values, groups, fill_value=-float('inf'), batch_size=count)
    selected = dense.topk(min(k, dense.shape[1]), dim=1, sorted=True).values
    numerator = torch.where(torch.isfinite(selected), selected, torch.zeros_like(selected)).sum(1)
    denominator = mask.sum(1).clamp(min=1, max=k).to(values.dtype)[:, None]
    return numerator/denominator


def joint_features(nodes, edge_index, batch, arm):
    if arm not in ARMS:
        raise ValueError('Unknown local readout')
    g = torch.cat((reduce_max(nodes, batch), reduce_mean(nodes, batch)), 1)
    if arm == 'G':
        local = nodes.new_zeros(len(g), nodes.shape[1])
    elif arm == 'N4':
        local = grouped_top_mean(nodes, batch, len(g))
    else:
        source, target = edge_index
        mask = source < target
        local = grouped_top_mean((nodes[source[mask]]-nodes[target[mask]]).abs(), batch[source[mask]], len(g))
    return g, local


class LastLayerReadoutDetector(nn.Module):
    """Same four GNN layers and G3 graph; only layer4 and head are trainable."""
    def __init__(self, backbone, arm, scale=1.):
        super().__init__()
        if arm not in ARMS or len(backbone.encoder) != 4:
            raise ValueError('Expected the original four-layer G3 encoder')
        self.prefix = nn.ModuleList(copy.deepcopy(list(backbone.encoder[:3]))).requires_grad_(False)
        self.last = copy.deepcopy(backbone.encoder[3]).requires_grad_(True)
        self.head = ReadoutHead(backbone.fc).requires_grad_(True)
        self.arm = arm
        self.register_buffer('local_scale', torch.tensor(scale, dtype=torch.float32))
        self.prefix.eval()

    def train(self, mode=True):
        super().train(mode)
        self.prefix.eval()
        return self

    def prefix_forward(self, x, edge_index, edge_type, edge_attr):
        self.prefix.eval()
        with torch.no_grad():
            for layer in self.prefix:
                x, edge_attr = layer(x, edge_index, edge_type, edge_attr)
        return x.detach(), edge_attr.detach()

    def from_prefix(self, x, edge_index, edge_type, edge_attr, batch):
        x, _ = self.last(x, edge_index, edge_type, edge_attr)
        g, local = joint_features(x, edge_index, batch, self.arm)
        return self.head(g, local*self.local_scale)

    def forward(self, x, edge_index, edge_type, edge_attr, batch, add_loops=False):
        if add_loops:
            raise ValueError('Use the unchanged audited G3 loops')
        x, edge_attr = self.prefix_forward(x, edge_index, edge_type, edge_attr)
        return self.from_prefix(x, edge_index, edge_type, edge_attr, batch)


class PrefixInputs:
    """In-memory cache only; cache tensors are concatenated into new batches."""
    def __init__(self, memory):
        self.memory = memory

    def batch(self, ids, device):
        from torch_geometric.data import Batch
        if not ids or any(idx not in self.memory for idx in ids):
            raise ValueError('Unprepared/test prefix input rejected')
        batch = Batch.from_data_list([self.memory[idx] for idx in ids]).to(device)
        return batch, batch.y.view(-1)
