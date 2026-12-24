"""Shared CPU-only utilities for synchronous rollout jobs."""
from concurrent.futures import as_completed
from functools import lru_cache
from itertools import zip_longest
from pathlib import Path
import math
import os

import numpy as np
import torch
from torch.distributions import Categorical
from torch.nn.utils.rnn import pad_sequence

import compact_rows
from catalog import deck


def job_count(args, count):
    requested = getattr(args, "rollout_jobs", 0)
    if requested < 0:
        raise ValueError("--rollout-jobs must be nonnegative")
    # One worker still needs two jobs to return any games before batch end.
    if not requested and args.workers == 1 and getattr(args, "device", None) == "cuda":
        if int(os.getenv("WB_OVERLAP", "1")) == 1:
            requested = 2
    return min(count, max(args.workers, requested))


def _history(batches, start, matches):
    """Interleave rounds by job and retain only actions taken by the learner."""
    history = []
    for group in zip_longest(*batches):
        for part in group:
            if part is None:
                continue
            decisions, packed, choices = part
            rows = compact_rows.views(packed, [d[2] for d in decisions])
            for row, decision, choice in zip(rows, decisions, choices):
                number, seat = decision[:2]
                if len(decision) > 3:
                    row.layout = decision[3]
                index = number - start
                if matches is not None:
                    opponent, learner = matches[index]
                    if opponent >= 0 and seat != learner:
                        raise RuntimeError("固定側の行動が学習履歴に混入しました")
                history.append((row, index, seat, choice))
    return history


def collect_jobs(pool, fn, start, count, args, logging, matches=None, *, pipeline=None):
    """Send completed jobs to backward immediately, or return ordered history."""
    n = job_count(args, count)
    buffer = getattr(pool, "transfer", None)
    if buffer is not None and len(buffer) < n:
        raise ValueError("every pending job needs its own transfer slot")
    jobs = []
    for i in range(n):
        lo, hi = count*i//n, count*(i+1)//n
        sub = start + hi if matches is None else matches[lo:hi]
        # More distinct opponents mean more separate forwards per step.
        groups = 0 if matches is None else len({opp for opp, _ in sub if opp >= 0})
        jobs.append((hi-lo, groups, i, start+lo, sub))
    jobs.sort(key=lambda job: (-job[0], -job[1]))
    pending = {pool.submit(fn, first, sub, args, logging, i): i
               for _, _, i, first, sub in jobs}
    batches, results = [None]*n, {}
    for job in as_completed(pending):
        slot = pending[job]
        rounds, finished = compact_rows.receive(job.result(), buffer, slot)
        if pipeline is None:
            batches[slot] = rounds
        else:
            # Each job owns its transfer slot until the batch update. The next
            # collect_jobs call cannot overwrite a view during backward.
            history = _history([rounds], start, matches)
            pipeline.consume(history, [(number-start, reward) for number, reward, _, _ in finished])
        for number, reward, log, stats in finished:
            results[number] = reward, log, stats
    return (_history(batches, start, matches) if pipeline is None else []), results


@lru_cache(16)
def _read_deck(path, stamp, size, inode):
    return tuple(deck(path, False))


def decks(p1, p2):
    # One filesystem check per distinct file and job, no mutable shared decks.
    def get(path):
        path = Path(path).absolute()
        st = path.stat()
        return _read_deck(path, st.st_mtime_ns, st.st_size, st.st_ino)
    left = get(p1)
    return left, left if p1 == p2 else get(p2)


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
    from native_env import lib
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
