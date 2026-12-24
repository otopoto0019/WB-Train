import numpy as np
import torch

def compact_payload(host, end, has_targets):
    """Store nonzero feature bit patterns and int32 positions in the same slot."""
    if end > 2**31 - 1:
        return host
    from wb.environment.native_env import lib
    if (host.device.type != "cpu" or host.dtype != torch.float32 or host.ndim != 1
            or not host.is_contiguous() or not 0 <= end <= host.numel()):
        raise ValueError("invalid sparse staging buffer")
    bits = host.numpy().view(np.uint32)
    # Lookup on bits preserves negative zero.
    if hasattr(lib, "wb_sparse"):
        payload = lib.wb_sparse(host.data_ptr(), end)
        if payload == end:
            return host
        count = payload // 2
    else:
        count = np.count_nonzero(bits[:end])
        if 2 * count >= end:
            return host
        positions = np.flatnonzero(bits[:end])
        bits[:count] = bits[positions]
        bits[count:2*count] = positions
    tail = bits[end + end % 2:] if has_targets else bits[:0]
    stop = 2 * count + tail.size
    bits[2*count:stop] = tail
    return host[:stop]


def restore_features(batch, end, n, has_targets):
    """Return the dense feature vector and the start of the aligned metadata."""
    payload = batch.numel() - (5*n if has_targets else 0)
    if payload >= end:
        return batch[:end], end
    count = payload // 2
    positions = batch[count:payload].view(torch.int32).long()
    return batch.new_zeros(end).scatter_(0, positions, batch[:count]), payload
