"""H2 singleton rows are ordered by source and hand position."""
from functools import lru_cache
from itertools import combinations
import numpy as np


@lru_cache(8)
def subsets(n):
    return tuple(np.array(list(combinations(range(n), k))).T
                 for k in range(1, n+1))


def expand(moves, layout):
    if not layout:
        return moves
    result = np.zeros((len(moves) + sum((1 << n)-1-n for n in layout), 148), np.float32)
    result[0] = moves[0]
    src = dst = 1
    for n in layout:
        singles = moves[src:src+n]
        for indices in subsets(n):
            count = indices.shape[1]
            block = result[dst:dst+count]
            block[:, :12] = singles[0, :12]
            block[:, 28:36] = singles[0, 28:36]
            block[:, 108:112] = singles[0, 108:112]
            for j, index in enumerate(indices, 1):
                for start, width in ((10, 2), (28, 8), (108, 4)):
                    col = start+j*width
                    block[:, col:col+width] = singles[index, start+width:start+2*width]
            dst += count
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
