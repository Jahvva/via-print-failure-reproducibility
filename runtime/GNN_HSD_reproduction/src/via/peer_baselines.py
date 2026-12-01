"""Deterministic peer baseline architectures and stepwise ablations for Via screening.

All graph operators use sorted segmented reductions (`deterministic_gnn.py`) so
strict CUDA deterministic training (`torch.use_deterministic_algorithms(True)`)
executes with bitwise reproducibility and zero scatter_add nondeterminism.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .deterministic_gnn import (
    DeterministicViaLayoutGNN,
    grouped_softmax,
    reduce_max,
    reduce_mean,
    reduce_sum,
    segments,
)
from .ilt_proxy_ce import ProxyHead, ScratchG3
from .last_layer_readout import joint_features


class GlobalRegularizedHead(nn.Module):
    """128 -> 64 BN ReLU -> Dropout(0.25) -> 2, matching global max+mean readout."""

    def __init__(self, seed: int, in_dim: int = 128, dropout: float = 0.25):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 10000)
            self.linear = nn.Linear(in_dim, 64)
            self.bn = nn.BatchNorm1d(64)
            self.output = nn.Linear(64, 2)
            nn.init.xavier_uniform_(self.linear.weight)
            nn.init.zeros_(self.linear.bias)
            nn.init.xavier_uniform_(self.output.weight)
            nn.init.zeros_(self.output.bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = torch.relu(self.bn(self.linear(features)))
        return self.output(self.dropout(hidden))


class JointRegularizedHead(nn.Module):
    """192 -> 64 BN ReLU -> Dropout(0.25) -> 2, matching RegularizedG3 exactly."""

    def __init__(self, seed: int, dropout: float = 0.25):
        super().__init__()
        self.base = ProxyHead(seed)
        self.dropout = nn.Dropout(dropout)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = torch.relu(self.base.bn(self.base.linear(features)))
        return self.base.output(self.dropout(hidden))


class OfficialPolyHSDModel(nn.Module):
    """Wang et al. (DATE 2025) 4-layer relation-aware GNN with Global Max+Mean readout.

    Used for:
      - `POLYHSD_CE` / `POLYHSD_BS`: in_channels=4, edge_channels=1 (142nm proj graph)
      - `ABL_12D_PROJ`: in_channels=12, edge_channels=3 (142nm proj graph + 8-dir node)
      - `ABL_G3_GLOBAL`: in_channels=12, edge_channels=3 (G3 graph, no N4 local readout)
    """

    def __init__(self, seed: int, in_channels: int = 4, edge_channels: int = 1):
        super().__init__()
        torch.manual_seed(seed)
        backbone = DeterministicViaLayoutGNN(in_channels, edge_channels, 2, 64, 2, 1)
        self.encoder = backbone.encoder
        self.head = GlobalRegularizedHead(seed, in_dim=128, dropout=0.25)

    def forward(self, batch) -> torch.Tensor:
        x, edge_attr = batch.x, batch.edge_attr
        for layer in self.encoder:
            x, edge_attr = layer(x, batch.edge_index, batch.edge_type, edge_attr)
        pooled = torch.cat((reduce_max(x, batch.batch), reduce_mean(x, batch.batch)), dim=1)
        return self.head(pooled)


class DeterministicGCNLayer(nn.Module):
    """Exact Kipf & Welling (ICLR 2017) symmetric normalized graph convolution + residual."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.2):
        super().__init__()
        self.lin = nn.Linear(in_channels, out_channels, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_channels))
        self.bn = nn.BatchNorm1d(out_channels)
        self.res = nn.Identity() if in_channels == out_channels else nn.Linear(in_channels, out_channels)
        self.dropout = dropout
        nn.init.xavier_uniform_(self.lin.weight)
        if isinstance(self.res, nn.Linear):
            nn.init.xavier_uniform_(self.res.weight)
            nn.init.zeros_(self.res.bias)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        num_nodes = x.size(0)
        src, dst = edge_index[0], edge_index[1]
        plan = segments(dst, size=num_nodes)
        ones = x.new_ones(src.size(0))
        deg = reduce_sum(ones, dst, size=num_nodes, plan=plan).clamp_min(1.0)
        deg_inv_sqrt = deg.pow(-0.5)
        norm = deg_inv_sqrt[src] * deg_inv_sqrt[dst]
        h = self.lin(x)
        agg = reduce_sum(h[src] * norm.unsqueeze(-1), dst, size=num_nodes, plan=plan) + self.bias
        out = F.dropout(F.relu(self.bn(agg)), p=self.dropout, training=self.training)
        return out + self.res(x)


class DeterministicGCNModel(nn.Module):
    """4-layer Spectral GCN baseline with matched width (64) and Global+N4 readout."""

    def __init__(self, seed: int, in_channels: int = 12, hidden: int = 64):
        super().__init__()
        torch.manual_seed(seed)
        self.layers = nn.ModuleList(
            [DeterministicGCNLayer(in_channels if i == 0 else hidden, hidden) for i in range(4)]
        )
        self.head = JointRegularizedHead(seed, dropout=0.25)

    def forward(self, batch) -> torch.Tensor:
        x = batch.x
        for layer in self.layers:
            x = layer(x, batch.edge_index)
        g, loc = joint_features(x, batch.edge_index, batch.batch, "N4")
        return self.head(torch.cat((g, loc), dim=1))


class DeterministicGATv2Layer(nn.Module):
    """Exact Brody et al. (ICLR 2022) multi-head edge-aware dynamic graph attention + residual."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 64,
        heads: int = 4,
        edge_dim: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        assert out_channels % heads == 0
        self.heads = heads
        self.head_dim = out_channels // heads
        self.lin_src = nn.Linear(in_channels, out_channels, bias=False)
        self.lin_dst = nn.Linear(in_channels, out_channels, bias=False)
        self.lin_edge = nn.Linear(edge_dim, out_channels, bias=False)
        self.att = nn.Parameter(torch.empty(1, heads, self.head_dim))
        self.bn = nn.BatchNorm1d(out_channels)
        self.res = nn.Identity() if in_channels == out_channels else nn.Linear(in_channels, out_channels)
        self.dropout = dropout
        nn.init.xavier_uniform_(self.lin_src.weight)
        nn.init.xavier_uniform_(self.lin_dst.weight)
        nn.init.xavier_uniform_(self.lin_edge.weight)
        nn.init.xavier_uniform_(self.att)
        if isinstance(self.res, nn.Linear):
            nn.init.xavier_uniform_(self.res.weight)
            nn.init.zeros_(self.res.bias)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        num_nodes = x.size(0)
        h, c = self.heads, self.head_dim
        src, dst = edge_index[0], edge_index[1]
        x_s = self.lin_src(x).view(-1, h, c)
        x_d = self.lin_dst(x).view(-1, h, c)
        e = self.lin_edge(edge_attr).view(-1, h, c)
        scores = (F.leaky_relu(x_s[src] + x_d[dst] + e, negative_slope=0.2) * self.att).sum(dim=-1)
        alpha = grouped_softmax(scores, dst, size=num_nodes)
        msg = (x_s[src] * alpha.unsqueeze(-1)).reshape(-1, h * c)
        agg = reduce_sum(msg, dst, size=num_nodes)
        out = F.dropout(F.relu(self.bn(agg)), p=self.dropout, training=self.training)
        return out + self.res(x)


class DeterministicGATv2Model(nn.Module):
    """4-layer Edge-Featured GATv2 baseline with matched width (64) and Global+N4 readout."""

    def __init__(self, seed: int, in_channels: int = 12, edge_dim: int = 3, hidden: int = 64, heads: int = 4):
        super().__init__()
        torch.manual_seed(seed)
        self.layers = nn.ModuleList(
            [
                DeterministicGATv2Layer(in_channels if i == 0 else hidden, hidden, heads=heads, edge_dim=edge_dim)
                for i in range(4)
            ]
        )
        self.head = JointRegularizedHead(seed, dropout=0.25)

    def forward(self, batch) -> torch.Tensor:
        x = batch.x
        for layer in self.layers:
            x = layer(x, batch.edge_index, batch.edge_attr)
        g, loc = joint_features(x, batch.edge_index, batch.batch, "N4")
        return self.head(torch.cat((g, loc), dim=1))


class DeterministicRGCNLayer(nn.Module):
    """Exact Schlichtkrull et al. (ESWC 2018) Relational Graph Convolution + residual."""

    def __init__(self, in_channels: int, out_channels: int = 64, num_relations: int = 2, dropout: float = 0.2):
        super().__init__()
        self.num_relations = num_relations
        self.lin_root = nn.Linear(in_channels, out_channels)
        self.lin_rel = nn.ModuleList([nn.Linear(in_channels, out_channels, bias=False) for _ in range(num_relations)])
        self.bn = nn.BatchNorm1d(out_channels)
        self.res = nn.Identity() if in_channels == out_channels else nn.Linear(in_channels, out_channels)
        self.dropout = dropout
        nn.init.xavier_uniform_(self.lin_root.weight)
        nn.init.zeros_(self.lin_root.bias)
        for rel in self.lin_rel:
            nn.init.xavier_uniform_(rel.weight)
        if isinstance(self.res, nn.Linear):
            nn.init.xavier_uniform_(self.res.weight)
            nn.init.zeros_(self.res.bias)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor:
        num_nodes = x.size(0)
        src, dst = edge_index[0], edge_index[1]
        agg = self.lin_root(x)
        for r in range(self.num_relations):
            mask = edge_type == r
            if mask.any():
                msg = self.lin_rel[r](x[src[mask]])
                agg = agg + reduce_mean(msg, dst[mask], size=num_nodes)
        out = F.dropout(F.relu(self.bn(agg)), p=self.dropout, training=self.training)
        return out + self.res(x)


class DeterministicRGCNModel(nn.Module):
    """4-layer R-GCN baseline with matched width (64) and Global+N4 readout."""

    def __init__(self, seed: int, in_channels: int = 12, num_relations: int = 2, hidden: int = 64):
        super().__init__()
        torch.manual_seed(seed)
        self.layers = nn.ModuleList(
            [
                DeterministicRGCNLayer(in_channels if i == 0 else hidden, hidden, num_relations=num_relations)
                for i in range(4)
            ]
        )
        self.head = JointRegularizedHead(seed, dropout=0.25)

    def forward(self, batch) -> torch.Tensor:
        x = batch.x
        for layer in self.layers:
            x = layer(x, batch.edge_index, batch.edge_type)
        g, loc = joint_features(x, batch.edge_index, batch.batch, "N4")
        return self.head(torch.cat((g, loc), dim=1))


class ConvNorm(nn.Sequential):
    def __init__(self, incoming: int, outgoing: int, kernel: int = 1, stride: int = 1, groups: int = 1, activation: bool = True):
        parts: list[nn.Module] = [
            nn.Conv2d(incoming, outgoing, kernel, stride, kernel // 2, groups=groups, bias=False),
            nn.GroupNorm(4, outgoing),
        ]
        if activation:
            parts.append(nn.SiLU())
        super().__init__(*parts)


class SpatialBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.body = nn.Sequential(
            ConvNorm(channels, channels * 2),
            ConvNorm(channels * 2, channels * 2, 5, groups=channels * 2),
            ConvNorm(channels * 2, channels, activation=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.body(x))


class LayoutFoldCNNModel(nn.Module):
    """Lossless 16x space-to-depth native-resolution layout CNN (2048x2048 -> 256x128x128)."""

    def __init__(self, seed: int, dropout: float = 0.25):
        super().__init__()
        torch.manual_seed(seed)
        widths = (16, 32, 48, 64)
        parts: list[nn.Module] = [ConvNorm(256, widths[0])]
        for i, width in enumerate(widths):
            if i:
                prev = widths[i - 1]
                parts.extend([ConvNorm(prev, prev, 3, 2, groups=prev), ConvNorm(prev, width)])
            parts.extend([SpatialBlock(width), SpatialBlock(width)])
        self.features = nn.Sequential(*parts)
        self.head = nn.Sequential(
            nn.Linear(widths[-1] * 7, 64),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2),
        )

    def forward(self, images_u8: torch.Tensor) -> torch.Tensor:
        device_type = images_u8.device.type
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=images_u8.is_cuda):
            folded = F.pixel_unshuffle(images_u8.float(), 16)
            feat = self.features(folded)
        with torch.autocast(device_type=device_type, enabled=False):
            feat = feat.float()
            b, c, h, w = feat.shape
            flat = feat.flatten(2)
            pyramid = feat.reshape(b, c, 2, h // 2, 2, w // 2).mean((3, 5)).flatten(1)
            pooled = torch.cat(
                (flat.mean(2), flat.amax(2), flat.topk(4, dim=2, sorted=True).values.mean(2), pyramid),
                dim=1,
            )
            return self.head(pooled)


def render_native_batch(records_list: list[list[dict]], size: int = 2048) -> torch.Tensor:
    """Lossless native binary target image batch [B, 1, 2048, 2048] uint8 from bbox_px."""
    out = np.zeros((len(records_list), 1, size, size), dtype=np.uint8)
    for idx, records in enumerate(records_list):
        for r in records:
            x, y, w, h = r["bbox_px"]
            out[idx, 0, y : y + h, x : x + w] = 1
    return torch.from_numpy(out)


def loss_objective(logits: torch.Tensor, labels: torch.Tensor, biased_alpha: float = 0.0) -> torch.Tensor:
    """Standard CE when biased_alpha==0; TCAD 2019 / DATE 2025 Biased CE when biased_alpha>0."""
    if biased_alpha <= 0.0:
        return F.cross_entropy(logits, labels)
    one_hot = F.one_hot(labels, 2).to(logits.dtype)
    neg_soft = logits.new_tensor([[1.0 - biased_alpha, biased_alpha]])
    targets = torch.where((labels == 0).unsqueeze(1), neg_soft, one_hot)
    return F.cross_entropy(logits, targets)


MODEL_SPECS = {
    "POLYHSD_CE": {"cache": "proj_4d_e1", "biased_alpha": 0.0, "kind": "graph"},
    "POLYHSD_BS": {"cache": "proj_4d_e1", "biased_alpha": 0.2, "kind": "graph"},
    "GCN": {"cache": "g3_w0", "biased_alpha": 0.0, "kind": "graph"},
    "GATV2": {"cache": "g3_w0", "biased_alpha": 0.0, "kind": "graph"},
    "RGCN": {"cache": "g3_w0", "biased_alpha": 0.0, "kind": "graph"},
    "LAYOUT_CNN": {"cache": None, "biased_alpha": 0.0, "kind": "cnn"},
    "ABL_12D_PROJ": {"cache": "proj_12d_w0", "biased_alpha": 0.0, "kind": "graph"},
    "ABL_G3_GLOBAL": {"cache": "g3_w0", "biased_alpha": 0.0, "kind": "graph"},
}


def build_peer_model(arm: str, seed: int, device: torch.device | str) -> nn.Module:
    if arm in ("POLYHSD_CE", "POLYHSD_BS"):
        model: nn.Module = OfficialPolyHSDModel(seed, in_channels=4, edge_channels=1)
    elif arm == "ABL_12D_PROJ":
        model = OfficialPolyHSDModel(seed, in_channels=12, edge_channels=3)
    elif arm == "ABL_G3_GLOBAL":
        model = OfficialPolyHSDModel(seed, in_channels=12, edge_channels=3)
    elif arm == "GCN":
        model = DeterministicGCNModel(seed, in_channels=12, hidden=64)
    elif arm == "GATV2":
        model = DeterministicGATv2Model(seed, in_channels=12, edge_dim=3, hidden=64, heads=4)
    elif arm == "RGCN":
        model = DeterministicRGCNModel(seed, in_channels=12, num_relations=2, hidden=64)
    elif arm == "LAYOUT_CNN":
        model = LayoutFoldCNNModel(seed, dropout=0.25)
    else:
        raise ValueError(f"Unknown peer baseline arm: {arm}")
    return model.to(device)
