import os
import torch
import torch.nn.functional as F
from wb.models.cards import encode


def input_spec(model):
    if hasattr(model, "card_embedding"):
        return model.input_width, True
    return model.net[0].in_features, False


def scores(model, contexts, moves, sizes):
    if hasattr(model, "card_embedding"):
        return split_logits(model, contexts, moves, sizes)
    repeats = torch.as_tensor(sizes, device=contexts.device)
    common = torch.repeat_interleave(contexts, repeats, 0, output_size=len(moves))
    return model(torch.cat((common, moves), dim=1))


def split_logits(model, contexts, moves, sizes, groups=None, *, features=None):
    """既存の第1層の重みを列方向に分割する。バイアスは1回、ReLUは加算後。"""
    if getattr(model, "hierarchical", False):
        if groups is None:
            groups = torch.repeat_interleave(torch.arange(len(sizes), device=moves.device),
                                             torch.as_tensor(sizes, device=moves.device),
                                             output_size=len(moves))
        return model.hierarchical_scores(moves, groups, len(sizes), lambda keep:
            _project(model, contexts, moves[keep], sizes, groups[keep], features=features), contexts)
    return _project(model, contexts, moves, sizes, groups, features=features)


def _project(model, contexts, moves, sizes, groups, layouts=None, *, features=None):
    n = contexts.shape[1]
    actions = moves
    if features is None:
        features = encode(model, contexts)
    if hasattr(model, "card_embedding"):
        slots = moves[:, -40:].reshape(-1, 10, 4)
        ids = slots[:, :, 0].long()
        emb = model.card_embedding(ids) if features is None else F.embedding(ids, features[0], padding_idx=0)
        details = torch.cat((emb, slots[:, :, 1:]), dim=2).flatten(1)
        actions = torch.cat((moves[:, :-40], details), dim=1)
    first = model.net[0]
    common = context_projection(contexts, first.weight[:, :n], first.bias)
    if features is not None and features[1] is not None:
        common = common + model.cards.policy(features[1])
    weight = first.weight[:, n:]
    individual = F.linear(actions, weight)
    if features is not None and model.cards.mode == "transformer":
        if layouts is not None:
            raise ValueError("Attention requires full action features")
        if groups is None:
            groups = torch.repeat_interleave(torch.arange(len(sizes), device=moves.device),
                                             torch.as_tensor(sizes, device=moves.device),
                                             output_size=len(moves))
        individual = individual + model.cards.attention.cross(actions, features[2], groups)
    if layouts is not None:
        individual = fusion_projection(actions, individual, weight, sizes, layouts)
    if groups is None:
        repeats = torch.as_tensor(sizes, device=moves.device, dtype=torch.long)
        shared = torch.repeat_interleave(common, repeats, dim=0, output_size=individual.shape[0])
    else:
        shared = common.index_select(0, groups)
    x = shared + individual
    for i in range(1, len(model.net)):
        x = model.net[i](x)
    return x.flatten()



def fusion_projection(actions, singles, weight, sizes, layouts):
    """Reuse singleton projections and add each subsequent material in its slot."""
    from wb.features.h2.fusion import projection_plan
    stored = [size - sum((1 << n)-1-n for n in layout)
              for size, layout in zip(sizes, layouts)]
    base, materials, lookup, dest = [
        torch.as_tensor(a, device=actions.device) for a in projection_plan(stored, layouts)]
    out = singles.index_select(0, base)
    if not lookup.numel():
        return out
    rows = actions.index_select(0, materials)
    # Each singleton has empty slot 2. Subtract its padding, including
    # embedding[0], so nonzero padding weights also remain valid.
    delta = torch.cat([rows[:, start+width:start+2*width] - rows[:, start+2*width:start+3*width]
                       for start, width in ((10,2), (28,8), (108,11))], 1)
    h = weight.size(0)
    columns = torch.cat([weight[:, start+2*width:start+9*width].reshape(h, 7, width)
                         for start, width in ((10,2), (28,8), (108,11))], 2)
    projected = F.linear(delta, columns.transpose(0,1).reshape(7*h, -1)).reshape(-1, h)
    return out.index_add(0, dest, projected.index_select(0, lookup))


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
