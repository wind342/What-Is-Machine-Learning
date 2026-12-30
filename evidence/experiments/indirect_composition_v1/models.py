"""Position is implicit in the 17-symbol array. No lookup helper is exposed."""
from pathlib import Path
import sys
import hashlib
import torch
from torch import nn

SOURCE = Path(__file__).resolve().parents[1]/"ode1_reach2_v1"/"reach2.py"
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()=="3b5069b56aa346d3cba30763b1b5b69c0cd1dc1fa4017c7d33b428b717e71d84"
sys.path.insert(0,str(SOURCE.parent))
from reach2 import TiedSubwordMultiscalePH


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("codes",torch.eye(8))
        self.layers = nn.Sequential(nn.Linear(136,230),nn.GELU(),nn.Linear(230,230),
                                    nn.GELU(),nn.Linear(230,230),nn.GELU(),nn.Linear(230,8))

    def forward(self,x):
        return self.layers(self.codes[x].flatten(1))


class Reach(nn.Module):
    def __init__(self,seed):
        super().__init__()
        self.base = TiedSubwordMultiscalePH(vocab_size=8,width=96,levels=12,seed=seed)

    def forward(self,x):
        return self.base(x)[:,-1]


class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Embedding(8,80)
        self.pos = nn.Parameter(torch.randn(1,17,80))
        self.blocks = nn.ModuleList(nn.TransformerEncoderLayer(80,4,264,dropout=0.,
                        activation="gelu",batch_first=True,norm_first=True) for _ in range(2))
        self.read = nn.Sequential(nn.LayerNorm(80),nn.Linear(80,8))

    def forward(self,x):
        h = self.token(x)+self.pos
        for block in self.blocks:
            h = block(h)
        return self.read(h[:,-1])


def build(name,seed=101):
    torch.manual_seed(seed)
    return {"mlp":MLP,"reach":lambda:Reach(seed),"transformer":Transformer}[name]()
