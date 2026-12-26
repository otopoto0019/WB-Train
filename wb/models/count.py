"""P(k | state, fusion source) and P(subset | k, source) on legal H2 rows."""
import torch
from torch import nn


def compact_hierarchy(model):
    # The original compact DP marginalizes all k in one partition. Count models
    # expand the stored singleton rows and normalize separately at each k.
    return getattr(model, "hierarchical", False) and not hasattr(model, "fusion_count")


def attach_count(model):
    if getattr(model, "input_width", None) != 1288 or model.card_embedding.embedding_dim != 8:
        raise ValueError("融合枚数の学習には8次元埋め込み付きH2が必要です")
    model.hierarchical = True
    model.fusion_count = CountHead()


class CountHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.state = nn.Linear(1140, 32)
        self.source = nn.Linear(8 + 8 + 3 + 1, 32, bias=False)
        self.output = nn.Linear(32, 8)
        # Conservative prior for an untrained head, with all legal counts trainable.
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        with torch.no_grad():
            self.output.bias[0] = 1.

    def forward(self, contexts, embedding, singles, owners, counts, source, k, subset):
        # Each legal singleton repeats the same source. Aggregate per hand position
        # (two sources with the same card ID can have different legal materials).
        fields = torch.cat((embedding(singles[:, 108].long()), singles[:, 28:36],
                            singles[:, 109:112]), 1)
        features = fields.new_zeros(len(counts), 19).index_add(0, owners, fields)
        features = features / counts.clamp_min(1)[:, None]
        features = torch.cat((features, counts[:, None].float() / 8), 1)
        hidden = self.state(contexts)[:, None, :] + self.source(features).reshape(-1, 9, 32)
        logits = self.output(hidden.relu()).float().reshape(-1, 8)
        illegal = torch.arange(8, device=counts.device) >= counts.clamp_min(1)[:, None]
        log_k = logits.masked_fill(illegal, -torch.inf).log_softmax(1)

        bucket = source * 8 + k - 1
        peak = subset.new_full((len(counts) * 8,), -torch.inf)
        peak.scatter_reduce_(0, bucket, subset.detach(), reduce="amax")
        shifted = subset - peak[bucket]
        mass = torch.zeros_like(peak).scatter_add_(0, bucket, shifted.exp())
        return log_k[source, k - 1] + shifted - mass[bucket].log()
