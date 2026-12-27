"""Single or joint ASRL-Bind. One unpadded graph per forward call."""
from dataclasses import dataclass
import math
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class ModelConfig:
    input_dim: int = 1280
    hidden: int = 128
    layers: int = 2
    heads: int = 4
    ffn: int = 512
    spatial: int = 64
    centers: int = 16
    max_center: float = 20.
    cutoff: float = 15.
    classifier: int = 256
    noise: float = .1
    dropout: float = .1
    head_dropout: float = .5
    query_block: int = 128
    checkpoint_from: int = 512

    def __post_init__(self):
        if (self.heads < 1 or self.hidden % self.heads or self.query_block < 1
                or self.layers < 1 or self.centers < 2 or self.max_center <= 0):
            raise ValueError("Invalid ASRL architecture")


class GraphLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        h, f, a, s = cfg.hidden, cfg.ffn, cfg.heads, cfg.spatial
        self.qkv = nn.Linear(h, 3*h)
        self.proj = nn.Linear(h, h)
        self.edge = nn.Linear(1, a, bias=False)
        self.rbf = nn.Linear(cfg.centers, a, bias=False)
        self.register_buffer("centers", torch.linspace(0, cfg.max_center, cfg.centers))
        self.sigma = cfg.max_center/(cfg.centers-1)
        self.spatial = nn.Sequential(nn.Linear(1,s), nn.ReLU(), nn.Linear(s,s),
                                     nn.ReLU(), nn.Linear(s,a))
        self.n1, self.n2 = nn.LayerNorm(h), nn.LayerNorm(h)
        self.ff = nn.Sequential(nn.Linear(h,f), nn.ReLU(), nn.Dropout(cfg.dropout),
                                nn.Linear(f,h))

    def attention(self, q, k, v, distance, contact):
        # Each query block keeps all keys, including self and non-contact pairs.
        d = distance.unsqueeze(-1)
        phi = torch.exp(-.5*((d-self.centers)/self.sigma).square())
        bias = self.edge(contact.unsqueeze(-1)) + self.rbf(phi) + self.spatial(d)
        scores = (q @ k.transpose(-1,-2))/math.sqrt(q.size(-1))
        weights = (scores + bias.permute(2,0,1)).softmax(-1)
        return F.dropout(weights,self.cfg.dropout,self.training) @ v

    def forward(self, x, distance, contact):
        cfg = self.cfg
        q,k,v = self.qkv(x).reshape(len(x),3,cfg.heads,-1).permute(1,2,0,3).unbind(0)
        parts = []
        recompute = self.training and torch.is_grad_enabled() and len(x)>=cfg.checkpoint_from
        for start in range(0,len(x),cfg.query_block):
            sl = slice(start,start+cfg.query_block)
            args = q[:,sl], k, v, distance[sl], contact[sl]
            if recompute:
                part = checkpoint(self.attention,*args,use_reentrant=False,preserve_rng_state=True)
            else:
                part = self.attention(*args)
            parts.append(part)
        output = torch.cat(parts,dim=1).transpose(0,1).reshape_as(x)
        x = self.n1(x+self.proj(output))
        return self.n2(x+self.ff(x))


class ASRLBind(nn.Module):
    def __init__(self, cfg=ModelConfig()):
        super().__init__()
        self.cfg = cfg
        self.input = nn.Linear(cfg.input_dim,cfg.hidden)
        self.layers = nn.ModuleList(GraphLayer(cfg) for _ in range(cfg.layers))
        self.head = nn.Sequential(nn.Linear(cfg.hidden,cfg.classifier), nn.ReLU(),
                                  nn.Dropout(cfg.head_dropout), nn.Linear(cfg.classifier,2))

    def encode(self, graph):
        device = self.input.weight.device
        x = graph["x"].detach().to(device=device,dtype=torch.float32)
        pos = graph["pos"].detach().to(device=device,dtype=torch.float32)
        index = graph["edge_index"]
        weight = graph["edge_weight"]
        if (graph["cutoff"] != self.cfg.cutoff or not len(x)
                or x.shape != (len(x),self.cfg.input_dim) or pos.shape != (len(x),3)
                or index.shape != (2,weight.numel()) or index.dtype != torch.long
                or weight.ndim != 1):
            raise ValueError("Graph incompatible with ASRL-Bind")
        distance = torch.cdist(pos,pos,compute_mode="donot_use_mm_for_euclid_dist")
        contact = torch.zeros_like(distance)
        src,dst = index.to(device)
        contact[src,dst] = weight.to(device=device,dtype=distance.dtype)
        x = self.input(x)
        if self.training:
            x = x + self.cfg.noise*torch.randn_like(x)
        for layer in self.layers:
            x = layer(x,distance,contact)
        return x

    def forward(self, graph):
        return self.head(self.encode(graph))

    @torch.no_grad()
    def predict_proba(self, graph):
        if self.training:
            raise RuntimeError("Call model.eval() before prediction")
        return self(graph).softmax(-1)[:,1]


def loss_sum(logits, y):
    """Sum over residues. Divide by total residues of logical batch before backward."""
    ce = F.cross_entropy(logits.float(), y.to(logits.device), reduction="none")
    weights = 1 + 9*y.to(logits.device)
    return ((.7*(-torch.expm1(-ce)).square()+.3*weights)*ce).sum()



class JointASRLBind(ASRLBind):
    """Shared projection and graph layers, independent residue classifiers."""
    def __init__(self, tasks, cfg=ModelConfig()):
        super().__init__(cfg)
        if len(set(tasks))!=len(tasks) or len(tasks)<2:
            raise ValueError("Joint model needs distinct ligands")
        self.heads = nn.ModuleDict({tasks[0]:self.head})
        del self.head
        for task in tasks[1:]:
            self.heads[task] = nn.Sequential(nn.Linear(cfg.hidden,cfg.classifier),
                nn.ReLU(),nn.Dropout(cfg.head_dropout),nn.Linear(cfg.classifier,2))

    def forward(self, graph):
        return self.heads[graph["ligand"]](self.encode(graph))


def make_model(config):
    cfg = ModelConfig(**config["model"])
    tasks = config.get("ligands",[config["ligand"]])
    return ASRLBind(cfg) if len(tasks)==1 else JointASRLBind(tasks,cfg)
