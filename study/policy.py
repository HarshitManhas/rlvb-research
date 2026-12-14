"""A permutation-equivariant Transformer over the four candidate tokens."""
import torch
from torch import nn
from .tasks import SETS


class Policy(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.embed = nn.Linear(8, width)
        self.layer = nn.TransformerEncoderLayer(width, 4, 2*width, dropout=0.,
                                                activation="gelu", batch_first=True)
        self.candidate = nn.Linear(width, 2)
        self.probe = nn.Linear(width, 4)
        self.link = nn.Parameter(torch.tensor([.5, .2]))
        self.register_buffer("sets", torch.tensor(SETS, dtype=torch.float32))

    def forward(self, x):
        hidden = self.layer(self.embed(x))
        include, answer = self.candidate(hidden).unbind(-1)
        line = (include @ self.sets.T).log_softmax(-1)
        queries = self.probe(hidden.mean(1))
        used = x[:,0,4:] != 0
        queries = queries.masked_fill(used, -1e8)
        # Conditional policy can use membership and the size of its own statement.
        answers = (answer[:,None] + self.link[0]*self.sets
                   - self.link[1]*(self.sets.sum(1,keepdim=True)-1))
        moves = torch.cat([queries[:,None].expand(-1,15,-1), answers], dim=2)
        return (line[:,:,None] + moves.log_softmax(-1)).flatten(1)
