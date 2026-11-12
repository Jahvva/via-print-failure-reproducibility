"""Task-matched ordinary-CE baselines,isolated from historical LAST models."""
import numpy as np
import torch
from torch import nn

from .deterministic_gnn import DeterministicViaLayoutGNN
from .last_layer_readout import joint_features


class ProxyHead(nn.Module):
    """192 ->64 BN ReLU ->2;capacity matches global+N4 linear readout."""
    def __init__(self,seed):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed+10000)
            self.linear=nn.Linear(192,64)
            self.bn=nn.BatchNorm1d(64)
            self.output=nn.Linear(64,2)
            nn.init.xavier_uniform_(self.linear.weight);nn.init.zeros_(self.linear.bias)
            nn.init.xavier_uniform_(self.output.weight);nn.init.zeros_(self.output.bias)

    def forward(self,features):
        return self.output(torch.relu(self.bn(self.linear(features))))


class ScratchG3(nn.Module):
    def __init__(self,seed):
        super().__init__()
        torch.manual_seed(seed)
        original=DeterministicViaLayoutGNN(12,3,2,64,2,1)
        self.encoder=original.encoder
        self.head=ProxyHead(seed)

    def features(self,batch):
        x,attributes=batch.x,batch.edge_attr
        for layer in self.encoder:
            x,attributes=layer(x,batch.edge_index,batch.edge_type,attributes)
        global_x,local_x=joint_features(x,batch.edge_index,batch.batch,'N4')
        return torch.cat((global_x,local_x),1)

    def forward(self,batch):
        return self.head(self.features(batch))


def ordered_draws(fit_ids,labels,seed,steps=1000,batch_size=64):
    """Same dedicated draws for head-only and scratch;no model RNG coupling."""
    if batch_size%2 or set(labels[i] for i in fit_ids)!={0,1}:
        raise ValueError('Balanced draws require both classes and even batch size')
    pools=[[i for i in fit_ids if labels[i]==value] for value in (0,1)]
    rng=np.random.default_rng(seed)
    output=[]
    for _ in range(steps):
        chosen=np.concatenate([rng.choice(pool,batch_size//2,replace=True) for pool in pools])
        output.append(chosen[rng.permutation(batch_size)].tolist())
    return output


def trainable_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def bn_counters(model):
    return {k:int(v) for k,v in model.state_dict().items() if k.endswith('num_batches_tracked')}
