"""Pack training input and copy to the selected device."""
import os
from threading import local

import numpy as np
import torch

from wb.rollout.replay import CompactRow
from wb.training.cuda.staging import StagingPool, transfer
from wb.training.cuda.sparse import compact_payload, restore_features

_staging = local()


def pack_training(host, cut, dim, rows, targets):
    data = host.numpy()
    np.concatenate([r.context for r in rows], out=data[:cut])
    count = sum(len(r.moves) for r in rows)
    end = cut + count * dim
    np.concatenate([r.moves for r in rows], out=data[cut:end].reshape(count, dim))
    if targets is not None:
        sizes, choices, rewards = targets
        n = len(rows)
        start = end + end % 2
        data[start:start+4*n].view(np.int64).reshape(2, n)[:] = sizes, choices
        data[start+4*n:] = rewards
    return end


def unpack_targets(batch, end, n):
    start = end + end % 2
    lengths, choices = batch[start:start+4*n].view(torch.long).view(2, n).unbind()
    return lengths, choices, batch[start+4*n:]


def expanded(rows, compact):
    if not compact and any(r.layout for r in rows):
        from wb.features.h2.fusion import expand
        return [CompactRow(r.context, expand(r.moves, r.layout)) for r in rows]
    return rows


def prepare(rows, compact, targets, pool=None, *, pin=True):
    """CPU-only packing. Queued buffers use PyTorch's pinned allocator."""
    rows = expanded(rows, compact)
    n, m = len(rows), sum(len(r.moves) for r in rows)
    width, dim = rows[0].context.size, rows[0].moves.shape[1]
    cut = n * width
    total = cut + m*dim
    if targets is not None:
        total += total % 2 + 5*n
    if pool is None:
        host = torch.empty(total, dtype=torch.float32, device="cpu", pin_memory=pin)
        copied = None
    else:
        host, copied = pool.acquire(total)
    end = pack_training(host, cut, dim, rows, targets)
    if os.getenv("WB_SPARSE_TRANSFER", "0") == "1":
        host = compact_payload(host, end, targets is not None)
    return host, copied, n, m, width, dim, cut, end


def tensors(rows, device, compact=False, targets=None, prepared=None):
    if torch.device(device).type == "cuda":
        if torch.device(device).index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if getattr(_staging, "device", None) != torch.device(device):
            _staging.pool = StagingPool()
            _staging.stream = (torch.cuda.Stream(device=device)
                               if os.getenv("WB_COPY_STREAM", "1") == "1" else None)
            _staging.device = torch.device(device)
        if prepared is None:
            prepared = prepare(rows, compact, targets, _staging.pool)
        host, copied, n, m, width, dim, cut, end = prepared
        if copied is None:
            copied = torch.cuda.Event()
        batch = transfer(host, device, copied, _staging.stream)
        features, tail = restore_features(batch, end, n, targets is not None)
        result = features[:cut].view(n, width), features[cut:].view(m, dim)
        if targets is not None:
            return (*result, *unpack_targets(batch, tail, n))
        return result
    rows = expanded(rows, compact)
    contexts = torch.from_numpy(np.stack([r.context for r in rows])).to(device, non_blocking=True)
    moves = torch.from_numpy(np.concatenate([r.moves for r in rows])).to(device, non_blocking=True)
    return contexts, moves
