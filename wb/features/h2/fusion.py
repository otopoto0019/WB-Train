"""H2 singleton rows are ordered by source and hand position."""
from functools import lru_cache
from itertools import combinations
import numpy as np


@lru_cache(8)
def subsets(n):
    return tuple(np.array(list(combinations(range(n), k))).T
                 for k in range(1, n+1))


@lru_cache(8)
def slot_lookup(n):
    # Zero denotes padding. Index one selects the first singleton.
    indices = np.zeros(((1 << n)-1, n), dtype=np.intp)
    start = 0
    for block in subsets(n):
        end = start + block.shape[1]
        indices[start:end, :len(block)] = block.T + 1
        start = end
    return indices


def expand_batch(parts, layouts, sizes):
    """Expand directly into one contiguous CPU inference matrix."""
    result = np.empty((sum(sizes), 148), np.float32)
    start = 0
    for (_, moves), layout, size in zip(parts, layouts, sizes):
        block = result[start:start+size]
        if layout:
            expand(moves.numpy(), layout, block)
        else:
            block[:] = moves.numpy()
        start += size
    return result


def expand(moves, layout, result=None):
    if not layout:
        return moves
    if result is None:
        result = np.empty((len(moves) + sum((1 << n)-1-n for n in layout), 148), np.float32)
    result.fill(0)
    result[0] = moves[0]
    src = dst = 1
    for n in layout:
        singles = moves[src:src+n]
        indices = slot_lookup(n)
        block = result[dst:dst+len(indices)]
        block[:, :12] = singles[0, :12]
        block[:, 28:36] = singles[0, 28:36]
        block[:, 108:112] = singles[0, 108:112]
        for start, width in ((10, 2), (28, 8), (108, 4)):
            values = np.zeros((n+1, width), dtype=moves.dtype)
            values[1:] = singles[:, start+width:start+2*width]
            block[:, start+width:start+(n+1)*width] = values[indices].reshape(len(block), -1)
        dst += len(indices)
        src += n
    result[dst:] = moves[src:]
    return result


@lru_cache(8)
def projection_indices(n):
    """First material supplies the base row. Remaining slots use cached deltas."""
    anchors, offsets, targets = [], [], []
    start = 0
    for indices in subsets(n):
        anchors.extend(indices[0])
        for j, values in enumerate(indices[1:]):
            offsets.extend(values*7+j)
            targets.extend(range(start, start+len(values)))
        start += len(indices[0])
    return tuple(np.asarray(v, dtype=np.int64) for v in (anchors, offsets, targets))


def projection_plan(sizes, layouts):
    base, materials, lookup, dest = [], [], [], []
    src = 0
    for size, layout in zip(sizes, layouts):
        end = src+size
        base.append(src)
        src += 1
        for n in layout:
            anchors, offsets, targets = projection_indices(n)
            lookup.extend(offsets+7*len(materials))
            dest.extend(targets+len(base))
            materials.extend(range(src, src+n))
            base.extend(anchors+src)
            src += n
        base.extend(range(src,end))
        src = end
    return [np.asarray(x, dtype=np.int64) for x in (base, materials, lookup, dest)]
