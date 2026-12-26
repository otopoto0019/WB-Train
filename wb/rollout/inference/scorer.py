from functools import lru_cache

import numpy as np
import torch


@lru_cache(1024)
def _repeat_index(sizes):
    # Index only, independent of the model/weights. Bound memory for rare large runs.
    return torch.from_numpy(np.repeat(np.arange(len(sizes), dtype=np.int64), sizes))


def _mlp(contexts: torch.Tensor, actions: torch.Tensor, groups: torch.Tensor,
         common_weight: torch.Tensor, action_weight: torch.Tensor, bias: torch.Tensor,
         tail: list[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
    # No captured parameters. The worker always sees the latest shared weights.
    common = torch.nn.functional.linear(contexts, common_weight, bias)
    individual = torch.nn.functional.linear(actions, action_weight)
    if contexts.size(0) > 1:
        common = torch.index_select(common, 0, groups)
    x = individual.add_(common)
    for weight, offset in tail:
        x = torch.nn.functional.linear(torch.relu_(x), weight, offset)
    return x.flatten()


@lru_cache(1)
def _compiled_mlp():
    return torch.jit.script(_mlp)


def make_scorer(model, *, pack_weights=False):
    """Packed first-layer weights require a refresh at each job boundary."""
    from torch.nn import functional as F
    if hasattr(model, "cards"):
        from wb.models.projection import split_logits, _project

        def score_cards(contexts, moves, sizes, singleton=False):
            if singleton:
                return _project(model, contexts, moves, sizes, None)
            return split_logits(model, contexts, moves, sizes)

        return score_cards
    layers = tuple(model.net)
    if not all(isinstance(m, torch.nn.Linear if i%2==0 else torch.nn.ReLU)
               for i,m in enumerate(layers)) or len(layers)%2!=1:
        return None
    weights = [(m.weight,m.bias) for m in layers[::2]]
    embedding = model.card_embedding.weight
    w,b = weights[0]
    tail = weights[1:]

    # The parent synchronizes these shared parameters in place between jobs.
    # Slice views and the NumPy embedding table track those same storage blocks.
    fast = (w.device.type == "cpu" and w.dtype == torch.float32
            and getattr(model,"input_width",None)==1288 and embedding.size(1)==8)
    if fast:
        common_weight, action_weight = w[:,:1140], w[:,1140:]
        table = embedding.detach().numpy()
        scratch = torch.empty((256, 218), dtype=torch.float32, device="cpu")
        target = scratch.numpy()

    import os
    from wb.models.projection import context_projection
    from wb.environment.native_env import lib
    prepare = getattr(lib, "wb_prepare", None)
    if fast:
        if not embedding.is_contiguous() or os.getenv("WB_NATIVE_PREPARE", "1") != "1":
            prepare = None
        table_ptr, target_ptr = embedding.data_ptr(), scratch.data_ptr()
        capacity = scratch.numel()
    compiled = (_compiled_mlp() if fast and os.getenv("WB_SCRIPT_MLP", "1") == "1"
                and os.getenv("WB_SPARSE_HISTORY") != "1" else None)
    empty = torch.empty(0, dtype=torch.long)
    hierarchical = getattr(model, "hierarchical", False)

    def score(contexts, moves, sizes, singleton=False):
        nonlocal scratch, target, target_ptr, capacity
        if hierarchical and not singleton and moves[:, 5].any():
            from wb.models.projection import split_logits
            return split_logits(model, contexts, moves, sizes)
        n = contexts.shape[1]
        count = moves.size(0)
        # Keep the full live group together even when fusion makes the
        # candidate count jump. Bound retained scratch to ~6.8 MiB per model.
        batched = fast and n == 1140 and count <= 8192 and not torch.is_grad_enabled()
        if batched:
            if count * 218 > capacity:
                scratch = torch.empty((1 << (count-1).bit_length(), 218),
                                      dtype=torch.float32, device="cpu")
                target = scratch.numpy()
                target_ptr, capacity = scratch.data_ptr(), scratch.numel()
            # Worker-local scratch only; never store these buffers in replay.
            if (prepare and moves.is_contiguous() and moves.dtype == torch.float32
                    and moves.device.type == "cpu" and moves.shape[1] == 148):
                if not prepare(moves.data_ptr(), moves.numel(), table_ptr, len(table),
                               target_ptr, capacity):
                    raise ValueError(lib.wb_error().decode())
            else:
                raw = moves.numpy()
                target[:count,:108] = raw[:,:108]
                slots = raw[:,108:].reshape(count,10,4)
                detail = target[:count,108:].reshape(count,10,11)
                detail[:,:,8:] = slots[:,:,1:]
                ids = slots[:,:,0].astype(np.intp)
                detail[:,:,:8] = table.take(ids, axis=0)
            if compiled is not None:
                groups = empty if len(sizes) == 1 else _repeat_index(tuple(sizes))
                return compiled(contexts, scratch[:count], groups, common_weight, action_weight, b, tail)
            common = context_projection(contexts,common_weight,b)
            individual = F.linear(scratch[:count],action_weight)
        else:
            slots = moves[:,-40:].reshape(-1,10,4)
            vectors = torch.embedding(embedding, slots[:,:,0].long(), 0)
            details = torch.cat((vectors,slots[:,:,1:]),dim=2).flatten(1)
            actions = torch.cat((moves[:,:-40],details),dim=1)
            common = context_projection(contexts,w[:,:n],b)
            individual = F.linear(actions,w[:,n:])
        if len(sizes)==1:
            x = common + individual
        elif batched:
            index = _repeat_index(tuple(sizes))
            x = torch.index_select(common, 0, index).add_(individual)
        else:
            repeats = torch.as_tensor(sizes,dtype=torch.long)
            x = torch.repeat_interleave(common,repeats,dim=0,output_size=count) + individual
        for weight,bias in tail:
            x = F.linear(torch.relu_(x),weight,bias)
        return x.flatten()
    if fast and pack_weights:
        # Separate dense matrices avoid the original 1358-column stride.
        common_weight = torch.empty_like(w[:, :1140], memory_format=torch.contiguous_format)
        action_weight = torch.empty_like(w[:, 1140:], memory_format=torch.contiguous_format)

        @torch.no_grad()
        def refresh():
            common_weight.copy_(w[:, :1140])
            action_weight.copy_(w[:, 1140:])
        score.refresh = refresh
        refresh()
    return score
