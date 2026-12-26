"""Public H2 card tokens and action-conditioned multi-head attention."""
import torch
from torch import nn
from torch.nn import functional as F


class CardAttention(nn.Module):
    def __init__(self, entity_width, hidden):
        super().__init__()
        width = 32
        self.register_buffer("zones", torch.tensor([0]*9 + [1]*5 + [2]*5 + [3]*5 + [4]*5),
                             persistent=False)
        self.zone = nn.Embedding(5, width)
        self.input = nn.Linear(entity_width, width)
        # Always present, even when every hand and board slot is empty.
        self.summary = nn.Parameter(torch.zeros(1, 1, width))
        self.encoder = nn.TransformerEncoderLayer(width, 4, 64, dropout=0.,
                                                  activation="gelu", batch_first=True)
        self.delta = nn.Linear(width, entity_width, bias=False)
        self.kv = nn.Linear(width, 2 * width)
        self.query = nn.Linear(218, width)
        self.output = nn.Linear(width, hidden, bias=False)
        # Attach to an existing shared encoder without perturbing either head.
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.output.weight)

    def forward(self, entities, empty):
        x = self.input(entities) + self.zone(self.zones)
        x = torch.cat((self.summary.expand(len(x), -1, -1), x), 1)
        padding = F.pad(empty, (1, 0), value=False)
        encoded = self.encoder(x, src_key_padding_mask=padding)
        pooled = (entities + self.delta(encoded[:, 1:])).relu()
        kv = self.kv(encoded).reshape(len(x), x.size(1), 2, 4, 8)
        return pooled, (kv, padding)

    def cross(self, actions, memory, groups):
        kv, padding = memory
        # Transform keys/values only once per position. groups maps a legal
        # action (or a retained singleton in hierarchical mode) to its position.
        if groups is not None:
            kv = kv.index_select(0, groups)
            padding = padding.index_select(0, groups)
        key, value = kv.permute(2, 0, 3, 1, 4).unbind(0)
        q = self.query(actions).reshape(-1, 4, 1, 8)
        context = F.scaled_dot_product_attention(q, key, value, ~padding[:, None, None, :])
        return self.output(context.flatten(1))
