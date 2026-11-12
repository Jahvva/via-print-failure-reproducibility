"""Schema-aware LayoutGNN adapter. Official GNN_HSD/src/model.py is untouched."""
import sys
from pathlib import Path
import torch
from torch import nn
from torch_geometric.nn import global_max_pool,global_mean_pool,Linear
from torch_geometric.utils import add_self_loops
_official=Path(__file__).resolve().parents[2].parent/'GNN_HSD'/'src'
if str(_official) not in sys.path:sys.path.insert(0,str(_official))
from model import GNNEncoderLayer
class ViaLayoutGNN(nn.Module):
    def __init__(self,in_channels,edge_channels,num_relations,hidden_channels=64,out_channels=2,heads=1):
        super().__init__();self.in_channels=in_channels;self.edge_channels=edge_channels;self.num_relations=num_relations;self.hidden_channels=hidden_channels
        self.encoder=nn.ModuleList([GNNEncoderLayer(in_channels,edge_channels,hidden_channels//heads,num_relations,heads),GNNEncoderLayer(hidden_channels,hidden_channels,hidden_channels//heads,num_relations,heads),GNNEncoderLayer(hidden_channels,hidden_channels,hidden_channels//heads,num_relations,heads),GNNEncoderLayer(hidden_channels,hidden_channels,hidden_channels//heads,num_relations,heads)])
        self.fc=nn.Sequential(Linear(hidden_channels*2,hidden_channels),nn.BatchNorm1d(hidden_channels),nn.ReLU(),Linear(hidden_channels,out_channels))
        for layer in self.encoder: torch.nn.init.xavier_uniform_(layer.att)
    def forward(self,x,edge_index,edge_type,edge_attr,batch,add_loops=True):
        if add_loops:
            et=torch.cat([edge_type[:,None].to(edge_attr.dtype),edge_attr],1);edge_index,et=add_self_loops(edge_index,et,fill_value=0,num_nodes=x.size(0));edge_type=et[:,0].long();edge_attr=et[:,1:]
        for layer in self.encoder:x,edge_attr=layer(x,edge_index,edge_type,edge_attr)
        z=torch.cat([global_max_pool(x,batch),global_mean_pool(x,batch)],1);return self.fc(z)

