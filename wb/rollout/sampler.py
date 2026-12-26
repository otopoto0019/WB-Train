"""Shared CPU-only utilities for synchronous rollout jobs."""
import math
import os
from functools import lru_cache

import numpy as np
import torch
from torch.distributions import Categorical
from torch.nn.utils.rnn import pad_sequence


def sampler_mode():
    value = os.getenv("WB_CPU_SAMPLE", "compatible")
    if value not in ("compatible", "compact", "reference", "native"):
        raise ValueError("WB_CPU_SAMPLE must be compatible, compact, native or reference")
    return value


def greedy(logits, sizes):
    if len(sizes) == 1:
        return [int(logits.argmax())]
    return _maxima(logits.numpy(), sizes)


def _maxima(flat, sizes):
    start = 0
    result = []
    for n in sizes:
        result.append(int(flat[start:start+n].argmax()))
        start += n
    return result


def reference(logits, sizes):
    if min(sizes) == max(sizes):
        matrix = logits.reshape(len(sizes), sizes[0])
    else:
        matrix = pad_sequence(logits.split(sizes), batch_first=True, padding_value=-math.inf)
    return Categorical(logits=matrix, validate_args=False)


@lru_cache(1)
def _native_sampler():
    import ctypes as ct

    from wb.environment.native_env import lib
    if not hasattr(lib, "wb_sample"):
        raise RuntimeError("WB_CPU_SAMPLE=native requires rebuilding wb_sim")
    fn = lib.wb_sample
    fn.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t,
                   ct.POINTER(ct.c_int), ct.c_size_t, ct.c_size_t, ct.POINTER(ct.c_int)]
    return fn


def _sample_native(logits, sizes):
    import ctypes as ct
    if logits.device.type != "cpu" or logits.dtype != torch.float32:
        raise ValueError("native sampler requires CPU float32 logits")
    scores = logits.contiguous()
    n, stride = len(sizes), max(sizes)
    noise = scores.new_empty(n * stride).exponential_()
    lengths = (ct.c_int * n)(*sizes)
    choices = (ct.c_int * n)()
    if not _native_sampler()(scores.data_ptr(), scores.numel(), noise.data_ptr(), noise.numel(),
                             lengths, n, stride, choices):
        raise ValueError("invalid sizes or non-finite policy logits")
    return list(choices)


def sample(logits, sizes, mode):
    """Exponential race on valid logits. No distribution, softmax or padded scores.

    In compatible mode only the random draws retain v4's rectangular layout.
    Compact consumes one draw per legal action. Scores never enter replay.
    """
    if mode == "native":
        return _sample_native(logits, sizes)
    if mode == "reference":
        return reference(logits, sizes).sample().tolist()
    width = max(sizes)
    rectangular = mode == "compatible" and len(logits) != width*len(sizes)
    count = width*len(sizes) if rectangular else len(logits)
    # torch.multinomial for a single sample uses an exponential race on CPU.
    noise = logits.new_empty(count).exponential_().numpy()
    raw = logits.numpy()
    peak = np.abs(raw).max()
    if not math.isfinite(peak):
        raise ValueError("non-finite policy logits")
    if not rectangular and peak < 1e4:
        np.log(noise, out=noise)
        np.subtract(raw, noise, out=noise)
        if len(logits) == width*len(sizes):
            return noise.reshape(len(sizes), -1).argmax(1).tolist()
        return _maxima(noise, sizes)
    result = []
    pos = draw = 0
    for n in sizes:
        scores = raw[pos:pos+n]
        e = noise[draw:draw+n]
        np.log(e, out=e)
        # Center before adding noise even when a model returns large tied logits.
        if peak >= 1e4:
            scores = scores.astype(np.float64)
            scores -= scores.max()
            result.append(int((scores - e).argmax()))
        else:
            np.subtract(scores, e, out=e)
            result.append(int(e.argmax()))
        pos += n
        draw += width if rectangular else n
    return result


def behavior_logp(logits, sizes, choices, layouts=None):
    """Record the sampled legal action's joint probability under the acting policy."""
    if layouts and any(layouts):
        from wb.models.fusion import CompactDistribution
        from wb.rollout.replay import CompactRow
        # The compact distribution needs only the lengths and layout, not H2 inputs.
        rows = []
        for size, layout in zip(sizes, layouts):
            row = CompactRow(None, range(size))
            row.layout = layout
            rows.append(row)
        return CompactDistribution(logits, rows, choices).logp.tolist()
    from wb.training.loss import flat_log_probs
    indices = torch.as_tensor(choices, device=logits.device)
    return flat_log_probs(logits, sizes, indices).tolist()
