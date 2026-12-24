"""Exact mean-score subset policy without enumerating subsets."""
import math
import numpy as np
import torch


def unrank(n, rank):
    k = 1
    while k <= n and rank >= math.comb(n, k):
        rank -= math.comb(n, k)
        k += 1
    if k > n or rank < 0:
        raise ValueError("invalid subset rank")
    picked = []
    for i in range(n):
        block = math.comb(n-i-1, k-1)
        if rank < block:
            picked.append(i)
            k -= 1
            if not k:
                break
        else:
            rank -= block
    return picked


def rank(n, picked):
    k = len(picked)
    index = sum(math.comb(n, j) for j in range(1, k))
    prev = -1
    for i in picked:
        index += sum(math.comb(n-j-1, k-1) for j in range(prev+1, i))
        prev, k = i, k-1
    return index


def sample_source(x, greedy):
    # For fixed subset size k, weights factorize as product exp(x_i/k).
    n = len(x)
    if n == 1:
        return 0, 0.
    x = x.astype(np.float64)
    x -= x.max()
    k = np.arange(1, n+1)
    z = np.full((n+1, n, n+1), -np.inf)
    z[:, :, 0] = 0.
    for i in range(n):
        z[i+1, :, 1:] = np.logaddexp(z[i, :, 1:], z[i, :, :-1] + (x[i]/k)[:, None])
    masses = z[n, k-1, k]
    if greedy:
        # The maximum subset mean is attained by the first best singleton.
        return int(x.argmax()), -np.logaddexp.reduce(masses)
    draws = torch.rand(n+1, dtype=torch.float64).numpy()
    j = int(np.searchsorted(np.cumsum(np.exp(masses)), draws[0]*np.exp(masses).sum()))
    j = min(j, n-1)
    left, picked = j+1, []
    for i in range(n, 0, -1):
        p = math.exp(z[i-1, j, left-1] + x[i-1]/(j+1) - z[i, j, left])
        if i == left or draws[i] < p:
            picked.append(i-1)
            left -= 1
            if not left:
                break
    return rank(n, picked[::-1]), 0.


def select(logits, sizes, layouts, greedy=False):
    from wb.rollout.sampler import sample, sampler_mode, greedy as argmax
    top, targets, lengths = [], [], []
    pos = 0
    for size, layout in zip(sizes, layouts):
        x = logits[pos:pos+size].numpy()
        pos += size
        start = len(top)
        top.append(x[0])
        targets.append((0, None))
        offset = logical = 1
        for n in layout:
            values = x[offset:offset+n]
            sub, extra = sample_source(values, True) if greedy else (0, 0.)
            top.append(values.mean() - math.log(len(layout)) + extra)
            targets.append((logical+sub, None if greedy else values))
            logical += (1 << n)-1
            offset += n
        top.extend(x[offset:])
        targets.extend((logical+j, None) for j in range(size-offset))
        lengths.append(len(top)-start)
    flat = torch.tensor(top, dtype=torch.float32)
    indices = argmax(flat, lengths) if greedy else sample(flat, lengths, sampler_mode())
    output = []
    pos = 0
    for index, length in zip(indices, lengths):
        first, values = targets[pos+index]
        output.append(first if values is None else first+sample_source(values, False)[0])
        pos += length
    return output


def partition(x):
    """Batched log partition and entropy, tracking expected score alongside log mass."""
    n = x.shape[1]
    x = x - x.detach().amax(1, keepdim=True)
    k = torch.arange(1, n+1, device=x.device)
    z = x.new_full((len(x), n, n+1), -1e30)
    z[:, :, 0] = 0
    mean = torch.zeros_like(z)
    for value in x.unbind(1):
        term = (value[:, None] / k).unsqueeze(-1)
        include = z[:, :, :-1] + term
        exclude = z[:, :, 1:]
        mass = torch.logaddexp(include, exclude)
        p = (include-mass).exp()
        avg = p*(mean[:, :, :-1]+term) + (1-p)*mean[:, :, 1:]
        mean = torch.cat((mean[:, :, :1], avg), 2)
        z = torch.cat((z[:, :, :1], mass), 2)
    parts = z[:, k-1, k]
    logz = parts.logsumexp(1)
    entropy = logz - (parts.softmax(1)*mean[:, k-1, k]).sum(1)
    return logz, entropy, x


class CompactDistribution:
    def __init__(self, logits, rows, choices):
        self.sizes = [len(r) for r in rows]
        owners, normal, sources, selected = [], [], {}, []
        pos = 0
        for i, (row, choice) in enumerate(zip(rows, choices)):
            start = len(owners)
            normal.append(pos)
            owners.append(i)
            logical = offset = 1
            pick = start
            for n in row.layout:
                hit = logical <= choice < logical+(1 << n)-1
                if hit:
                    pick = len(owners)
                subset = unrank(n, choice-logical) if hit else []
                sources.setdefault(n, []).append((len(owners), pos+offset, len(row.layout), subset))
                normal.append(pos+offset)
                owners.append(i)
                offset += n
                logical += (1 << n)-1
            if choice >= logical:
                pick = len(owners)+choice-logical
            selected.append(pick)
            normal.extend(range(pos+offset, pos+len(row.moves)))
            owners.extend([i]*(len(row.moves)-offset))
            pos += len(row.moves)
        def idx(data):
            return torch.as_tensor(data, device=logits.device, dtype=torch.long)
        owner, pick = idx(owners), idx(selected)
        top = logits[idx(normal)]
        correction = torch.zeros_like(top)
        extra = torch.zeros_like(top)
        for n, records in sources.items():
            targets, offsets, counts, subsets = zip(*records)
            t = idx(targets)
            x = logits[idx(offsets)[:, None]+torch.arange(n, device=logits.device)]
            top[t] = x.mean(1)-idx(counts).float().log()
            logz, entropy, centered = partition(x)
            weights = x.new_tensor([[float(j in s)/max(1,len(s)) for j in range(n)] for s in subsets])
            correction[t] = (weights*centered).sum(1)-logz
            extra[t] = entropy
        peak = logits.new_full((len(rows),), -torch.inf)
        peak.scatter_reduce_(0, owner, top.detach(), reduce="amax")
        shift = top-peak[owner]
        total = logits.new_zeros(len(rows)).scatter_add_(0, owner, shift.exp())
        lp = shift-total.log()[owner]
        self.logp = (lp+correction)[pick]
        self.entropy = logits.new_zeros(len(rows)).scatter_add_(0, owner, lp.exp()*(extra-lp))

    def log_prob(self, choices):
        return self.logp

    def log_prob_and_entropy(self, choices):
        return self.logp, self.entropy, self.entropy/self.entropy.new_tensor(self.sizes).clamp_min(2).log()
