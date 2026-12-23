import os
import torch
import torch.nn.functional as F

def split_logits(model, contexts, moves, sizes, groups=None):
    """既存の第1層の重みを列方向に分割する。バイアスは1回、ReLUは加算後。"""
    if getattr(model, "hierarchical", False):
        if groups is None:
            groups = torch.repeat_interleave(torch.arange(len(sizes), device=moves.device),
                                             torch.as_tensor(sizes, device=moves.device),
                                             output_size=len(moves))
        return model.hierarchical_scores(moves, groups, len(sizes), lambda keep:
            _project(model, contexts, moves[keep], sizes, groups[keep]))
    return _project(model, contexts, moves, sizes, groups)


def _project(model, contexts, moves, sizes, groups):
    n = contexts.shape[1]
    actions = moves
    reuse = (os.getenv("WB_SHARE_FUSION") == "1" and hasattr(model, "card_embedding")
             and n == 1140 and moves.size(1) == 148 and len(moves) >= 128
             and not moves.requires_grad and model.card_embedding.embedding_dim == 8)
    if hasattr(model, "card_embedding") and not reuse:
        slots = moves[:, -40:].reshape(-1, 10, 4)
        emb = model.card_embedding(slots[:, :, 0].long())
        details = torch.cat((emb, slots[:, :, 1:]), dim=2).flatten(1)
        actions = torch.cat((moves[:, :-40], details), dim=1)
    first = model.net[0]
    common = context_projection(contexts, first.weight[:, :n], first.bias)
    weight = first.weight[:, n:]
    individual = fusion_projection(model, moves, weight) if reuse else F.linear(actions, weight)
    if groups is None:
        repeats = torch.as_tensor(sizes, device=moves.device, dtype=torch.long)
        shared = torch.repeat_interleave(common, repeats, dim=0, output_size=moves.shape[0])
    else:
        shared = common.index_select(0, groups)
    x = shared + individual
    for i in range(1, len(model.net)):
        x = model.net[i](x)
    return x.flatten()



def fusion_projection(model, moves, weight):
    """Share each distinct material projection per slot. H2 inputs are constants."""
    fuse = moves[:, 5] == 1
    normal = moves[~fuse]
    fused = moves[fuse]
    slots = normal[:, 108:].reshape(-1, 10, 4)
    details = torch.cat((model.card_embedding(slots[:, :, 0].long()), slots[:, :, 1:]), 2)
    result = moves.new_empty((len(moves), len(weight)))
    result[~fuse] = F.linear(torch.cat((normal[:, :108], details.flatten(1)), 1), weight).to(result.dtype)
    projected = F.linear(fused[:, :28], weight[:, :28])
    for j in range(10):
        a, b, w = 28 + j*8, 108 + j*4, 108 + j*11
        raw = torch.cat((fused[:, a:a+8], fused[:, b:b+4]), 1)
        keys, inverse = torch.unique(raw, dim=0, return_inverse=True)
        values = torch.cat((keys[:, :8], model.card_embedding(keys[:, 8].long()), keys[:, 9:]), 1)
        weights = torch.cat((weight[:, a:a+8], weight[:, w:w+11]), 1)
        projected = projected + F.linear(values, weights)[inverse]
    result[fuse] = projected.to(result.dtype)
    return result


def context_projection(contexts, weight, bias):
    """H2 packs 625 counts immediately before the four 25-wide recent plays."""
    if (contexts.shape[1] != 1140 or contexts.device.type != "cpu"
            or contexts.requires_grad or os.getenv("WB_SPARSE_HISTORY") != "1"):
        return F.linear(contexts, weight, bias)
    history = contexts[:, 415:1040]
    row, col = history.nonzero(as_tuple=True)
    out = F.linear(contexts[:, :415], weight[:, :415], bias)
    out = out + F.linear(contexts[:, 1040:], weight[:, 1040:])
    # Keep even the empty history connected to the same parameter.
    values = weight.T.index_select(0, col + 415) * history[row, col, None]
    return out.index_add(0, row, values)
