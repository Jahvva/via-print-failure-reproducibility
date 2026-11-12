from typing import Optional, Tuple, Union

import torch
from torch import Tensor
import torch.nn.functional as F
from torch.nn import Sequential as Seq, ReLU, Dropout, Parameter, LeakyReLU
from torch_geometric.nn import MessagePassing, Linear
from torch_geometric.nn import global_max_pool as gmp, global_mean_pool as gap, SAGPooling
from torch_geometric.nn import GCNConv, GATv2Conv, GATConv
from torch_geometric.utils import add_self_loops, softmax
from torch_geometric.nn.inits import glorot, zeros
import torch.nn as nn

class GNNEncoderLayer(MessagePassing):
    def __init__(self, in_channels, edge_channels, out_channels, num_relations, heads=1):
        super().__init__(node_dim=0, aggr='mean')   # Message passing on dimension 0

        self.out_channels = out_channels
        self.heads = heads
        self.negative_slope = 0.2
        self.dropout = 0.0
        self.num_relations = num_relations

        self.fusions = nn.ModuleList(Seq(
            Linear(heads * 2 * out_channels, heads * out_channels),
            nn.BatchNorm1d(heads * out_channels),
            ReLU(),
            Dropout(p=0.2),
            Linear(heads * out_channels, heads * out_channels),
            nn.BatchNorm1d(heads * out_channels)
        ) for _ in range(num_relations))

        self.lin_src = Seq(
            Linear(in_channels, heads * out_channels),
            nn.BatchNorm1d(heads * out_channels),
            ReLU()
        )

        self.lin_edge = nn.ModuleList(Seq(
            Linear(2 * heads * out_channels + edge_channels, heads * out_channels),
            nn.BatchNorm1d(heads * out_channels),
            ReLU()
        ) for _ in range(num_relations))


        # The learnable parameters to compute attention coefficients:
        self.att = Parameter(torch.empty(1, heads, out_channels))


    def forward(self, x: Tensor, edge_index: Tensor, edge_type: Tensor, edge_attr: Tensor):
        r"""
        Args:
            x (shape:[N, in_cahnnels]): node feature
            edge_type (shape:[E]): the type of edge(r0 or r1)
            edge_attr (shape:[E, edge_channels]): edge feature
            edge_index (shape:[2, E]): the connectivity between nodes
        """
        H, C = self.heads, self.out_channels

        x_src = self.lin_src(x).view(-1, H, C)
        x_dst = x_src
        edge_attr, alpha = self.edge_updater(edge_index, x=(x_src, x_dst), edge_attr=edge_attr, edge_type=edge_type)

        h = torch.zeros_like(x_src).view(-1, H*C)
        for r in range(self.num_relations):
            mask = edge_type == r
            if mask.any() == False:
                continue
            else:
            #     # propagating messages:message, aggr, update
                out = self.propagate(edge_index[:, mask], x=(x_src, x_dst), edge_attr=edge_attr[mask], alpha=alpha[mask], r=r)
                out = out.view(-1, H * C)
            h = h + out

        x_src = x_src.view(-1, H * C)
        x_dst = x_dst.view(-1, H * C)

        x = h + x_src

        return x, edge_attr.view(-1, H * C)


    def message(self, x_j: Tensor, edge_attr: Tensor, alpha: Tensor, r):
        r"""Constructs messages to node i
        Args:
            x_j (shape: [E, in_channels]): neighboring nodes(source nodes of edges)
            x_i (shape: [E, in_channels]): target nodes of edges
            edge_attr (shape: [E, edge_channels]): edge feature
            index (shape: [E]): edge_index[1]
            r (shape: 1): edge type

        Returns:
            shape: [E, out_channels]: neighbor vectors of relation r
        """
        H = self.heads
        C = self.out_channels
        x_j = x_j.view(-1, H * C)
        edge_attr = edge_attr.view(-1, H * C)
        return  (self.fusions[r](torch.cat([x_j, edge_attr], dim=1)).view(-1, H, C))\
            * alpha.unsqueeze(-1)

    def edge_update(self, x_j: Tensor, x_i: Tensor, edge_attr: Tensor, edge_type, index: Tensor):
        x_j = x_j.view(-1, self.heads * self.out_channels)
        x_i = x_i.view(-1, self.heads * self.out_channels)
        edge_attr_new = torch.zeros(edge_attr.size(0), self.heads * self.out_channels).to(edge_attr.device)
        for r in range(self.num_relations):
            mask = (edge_type == r).nonzero(as_tuple=True)[0]
            edge_attr_new.scatter_(0, mask.unsqueeze(1).expand(-1, edge_attr_new.size(1)),
                        self.lin_edge[r](torch.cat([x_j[mask], x_i[mask], edge_attr[mask]], dim=1)))
        x = edge_attr_new.view(-1, self.heads, self.out_channels)
        x = F.leaky_relu(x, self.negative_slope)
        alpha = (x * (self.att.to(x.device))).sum(dim=-1)
        alpha = softmax(alpha, index)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        return x, alpha


class LayoutGNN(torch.nn.Module):
    def __init__(self, in_channels, edge_channels, hidden_channels, out_channels, num_relations, heads=1):
        super().__init__()

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.ratio = 1
        self.encoder = torch.nn.ModuleList([
            GNNEncoderLayer(in_channels, edge_channels, hidden_channels//heads, num_relations, heads),
            GNNEncoderLayer(hidden_channels, hidden_channels, hidden_channels//heads, num_relations, heads),
            GNNEncoderLayer(hidden_channels, hidden_channels, hidden_channels//heads, num_relations, heads),
            GNNEncoderLayer(hidden_channels, hidden_channels, hidden_channels//heads, num_relations, heads),
        ])


        self.fc = Seq(
            Linear(hidden_channels*2, hidden_channels//self.ratio),
            nn.BatchNorm1d(hidden_channels//self.ratio),
            ReLU(),
            Linear(hidden_channels//self.ratio, out_channels),
        )

    def forward(self, x: Tensor, edge_index: Tensor, edge_type: Tensor, edge_attr: Tensor,
                batch):
        weight = x[:, -1]
        weight = softmax(weight, batch)
        x[:, -1] = weight
        x = x[:, : -1]

        edge_type_attr = torch.cat([edge_type.unsqueeze(1), edge_attr], dim=1)
        edge_index, edge_type_attr = add_self_loops(edge_index, edge_type_attr, 0, x.size(0))
        edge_type = edge_type_attr[:, 0]
        edge_attr = edge_type_attr[:, 1:]
        # edge_attr = edge_type_attr

        x, edge_attr = self.encoder[0](x, edge_index, edge_type, edge_attr)
        x, edge_attr = self.encoder[1](x, edge_index, edge_type, edge_attr)
        x, edge_attr = self.encoder[2](x, edge_index, edge_type, edge_attr)
        x, edge_attr = self.encoder[3](x, edge_index, edge_type, edge_attr)

        # Readout
        max = gmp(x, batch)   # shape:[batch_size, hidden_channels]
        mean = gap(x, batch)
        x = torch.cat([max, mean], dim=1)
        x = self.fc(x)
        embedding = F.normalize(x, p=2, dim=1)

        return x, embedding