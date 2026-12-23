import torch
import torch.nn.functional as F

def split_logits(model, contexts, moves, sizes):
    """既存の第1層の重みを列方向に分割する。バイアスは1回、ReLUは加算後。"""
    n = contexts.shape[1]
    actions = moves
    if hasattr(model, "card_embedding"):
        slots = moves[:, -40:].reshape(-1, 10, 4)
        emb = model.card_embedding(slots[:, :, 0].long())
        details = torch.cat((emb, slots[:, :, 1:]), dim=2).flatten(1)
        actions = torch.cat((moves[:, :-40], details), dim=1)
    first = model.net[0]
    common = F.linear(contexts, first.weight[:, :n], first.bias)
    individual = F.linear(actions, first.weight[:, n:])
    repeats = torch.as_tensor(sizes, device=moves.device, dtype=torch.long)
    shared = torch.repeat_interleave(common, repeats, dim=0, output_size=moves.shape[0])
    x = shared + individual
    for i in range(1, len(model.net)):
        x = model.net[i](x)
    return x.flatten()


