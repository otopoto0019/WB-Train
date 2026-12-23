"""Shared CPU-only utilities for synchronous rollout jobs."""
from concurrent.futures import as_completed
from functools import lru_cache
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
    return min(count, max(args.workers, requested))


def collect_jobs(pool, fn, start, count, args, logging, matches=None):
    """Launch larger/more heterogeneous groups first. Serialize in logical order."""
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
        batches[slot] = rounds
        for number, reward, log, stats in finished:
            results[number] = reward, log, stats
    return batches, results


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
    if value not in ("compatible", "compact", "reference"):
        raise ValueError("WB_CPU_SAMPLE must be compatible, compact or reference")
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


def sample(logits, sizes, mode):
    """Exponential race on valid logits. No distribution, softmax or padded scores.

    In compatible mode only the random draws retain v4's rectangular layout.
    Compact consumes one draw per legal action. Scores never enter replay.
    """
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
