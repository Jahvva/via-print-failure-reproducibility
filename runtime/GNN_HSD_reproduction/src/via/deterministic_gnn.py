"""Same G3 network mathematics with sorted, segmented GPU reductions.

No new parameters, relations, features, or pooling rules. Older sealed runners
continue to use ViaLayoutGNN. This adapter requires strict deterministic mode
in its training runner and the existing float32 implementation.
"""
import torch
from torch.nn import functional as F
from torch_geometric.utils import add_self_loops

from .layout_gnn import ViaLayoutGNN, GNNEncoderLayer


def segments(index, size=None):
    if index.ndim != 1 or index.dtype != torch.long:
        raise ValueError('Expected one-dimensional long group indices')
    host = index.detach().cpu()
    if len(host) and int(host.min()) < 0:
        raise ValueError('Negative group index')
    minimum_size = int(host.max())+1 if len(host) else 0
    size = minimum_size if size is None else int(size)
    if size < minimum_size or size < 0:
        raise ValueError('Group size does not cover indices')
    # Integer metadata only; no learned value is moved to the CPU.
    lengths = torch.bincount(host, minlength=size).to(index.device)
    order = torch.argsort(index, stable=True)
    return order, lengths


def reduce_sum(src, index, size=None, plan=None):
    if len(src) != len(index):
        raise ValueError('Values and indices differ in length')
    order, lengths = segments(index, size) if plan is None else plan
    if not len(src):
        return src.new_zeros((len(lengths), *src.shape[1:]))+src.sum()*0
    return torch.segment_reduce(src[order], 'sum', lengths=lengths, axis=0)


def reduce_mean(src, index, size=None):
    plan = segments(index, size)
    total = reduce_sum(src, index, plan=plan)
    denominator = plan[1].clamp_min(1).to(src.dtype).view(-1, *([1]*(src.ndim-1)))
    return total/denominator


class _SegmentMax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, src, lengths):
        maximum = torch.segment_reduce(src, 'max', lengths=lengths, axis=0)
        groups = torch.repeat_interleave(torch.arange(len(lengths), device=src.device), lengths,
                                         output_size=len(src))
        mask = src == maximum[groups]
        ties = torch.segment_reduce(mask.to(src.dtype), 'sum', lengths=lengths, axis=0)
        ctx.save_for_backward(mask, ties, groups)
        valid = lengths.view(-1, *([1]*(src.ndim-1))) > 0
        return torch.where(valid, maximum, torch.zeros_like(maximum))

    @staticmethod
    def backward(ctx, grad_output):
        mask, ties, groups = ctx.saved_tensors
        # Explicitly split both positive AND negative tied-max gradients.
        # PyTorch 2.0.1's native segment-max backward divides positive gradients
        # only. Calling it directly would silently change the GNN's gradients.
        return mask.to(grad_output.dtype)*grad_output[groups]/ties[groups].clamp_min(1), None


def reduce_max(src, index, size=None, plan=None):
    if len(src) != len(index):
        raise ValueError('Values and indices differ in length')
    order, lengths = segments(index, size) if plan is None else plan
    if not len(src):
        return src.new_zeros((len(lengths), *src.shape[1:]))+src.sum()*0
    return _SegmentMax.apply(src[order], lengths)


def grouped_softmax(src, index, size=None):
    plan = segments(index, size)
    maximum = reduce_max(src.detach(), index, plan=plan)
    exponential = (src-maximum[index]).exp()
    denominator = reduce_sum(exponential, index, plan=plan)
    return exponential/(denominator[index]+1e-16)


class DeterministicEncoderLayer(GNNEncoderLayer):
    def aggregate(self, inputs, index, ptr=None, dim_size=None):
        if ptr is not None:
            raise ValueError('This adapter expects explicit dense edge indices')
        return reduce_mean(inputs, index, dim_size)

    def edge_update(self, x_j, x_i, edge_attr, edge_type, index):
        x_j = x_j.view(-1, self.heads*self.out_channels)
        x_i = x_i.view(-1, self.heads*self.out_channels)
        edge_attr_new = torch.zeros(edge_attr.size(0), self.heads*self.out_channels,
                                    device=edge_attr.device)
        for r in range(self.num_relations):
            mask = (edge_type == r).nonzero(as_tuple=True)[0]
            edge_attr_new.scatter_(0, mask.unsqueeze(1).expand(-1, edge_attr_new.size(1)),
                                  self.lin_edge[r](torch.cat([x_j[mask], x_i[mask], edge_attr[mask]], dim=1)))
        x = F.leaky_relu(edge_attr_new.view(-1, self.heads, self.out_channels), self.negative_slope)
        alpha = grouped_softmax((x*self.att).sum(dim=-1), index)
        return x, F.dropout(alpha, p=self.dropout, training=self.training)


class DeterministicViaLayoutGNN(ViaLayoutGNN):
    def __init__(self, in_channels, edge_channels, num_relations, hidden_channels=64, out_channels=2, heads=1):
        super().__init__(in_channels, edge_channels, num_relations, hidden_channels, out_channels, heads)
        # Preserve the exact parent initializer AND its RNG consumption.
        generator = torch.get_rng_state()
        replaced = []
        for layer in self.encoder:
            replacement = DeterministicEncoderLayer(layer.lin_src[0].in_channels,
                                                    layer.lin_edge[0][0].in_channels-2*hidden_channels,
                                                    layer.out_channels, num_relations, heads)
            replacement.load_state_dict(layer.state_dict(), strict=True)
            replaced.append(replacement)
        self.encoder = torch.nn.ModuleList(replaced)
        torch.set_rng_state(generator)

    def forward(self, x, edge_index, edge_type, edge_attr, batch, add_loops=True):
        if add_loops:
            attributes = torch.cat([edge_type[:, None].to(edge_attr.dtype), edge_attr], 1)
            edge_index, attributes = add_self_loops(edge_index, attributes, fill_value=0, num_nodes=x.size(0))
            edge_type, edge_attr = attributes[:, 0].long(), attributes[:, 1:]
        for layer in self.encoder:
            x, edge_attr = layer(x, edge_index, edge_type, edge_attr)
        return self.fc(torch.cat([reduce_max(x, batch), reduce_mean(x, batch)], 1))
