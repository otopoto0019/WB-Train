"""局面と候補を分けて転送し、第1層の局面計算を共有する。"""
import os
import zlib
from threading import local
import numpy as np
import torch


class CompactRow:
    __slots__ = ("context", "moves", "layout")

    def __init__(self, context, moves):
        self.layout = ()
        self.context = context
        self.moves = moves

    def __len__(self):
        return len(self.moves) + sum((1 << n)-1-n for n in self.layout)


def views(packed, sizes):
    offset = 0
    for context, size in zip(packed.contexts, sizes):
        yield CompactRow(context, packed.moves[offset:offset + size])
        offset += size
    if offset != len(packed.moves) or len(sizes) != len(packed.contexts):
        raise ValueError("局面数または候補数が一致しません")


_staging = local()


class StagingPool:
    """Two growable host slots per training thread. Never overwrite an active DMA."""
    def __init__(self):
        self.slots = [None, None]
        self.index = 0

    def acquire(self, size):
        index = self.index
        self.index ^= 1
        slot = self.slots[index]
        if slot is None or slot[0].numel() < size or not slot[1].query():
            # PyTorch's pinned allocator defers reuse of discarded in-flight
            # storage. Round capacities to amortize varying candidate counts.
            capacity = (size + 65535) // 65536 * 65536
            slot = (torch.empty(capacity, dtype=torch.float32, pin_memory=True),
                    torch.cuda.Event())
            self.slots[index] = slot
        return slot[0][:size], slot[1]


def transfer(host, device, copied, stream):
    compute = torch.cuda.current_stream(device)
    if stream is None:
        batch = host.to(device, non_blocking=True)
        copied.record(compute)
    else:
        # The next chunk can transfer while the previous backward runs.
        with torch.cuda.stream(stream):
            batch = host.to(device, non_blocking=True)
            copied.record(stream)
        compute.wait_event(copied)
        batch.record_stream(compute)
    return batch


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
        from fusion_rows import expand
        return [CompactRow(r.context, expand(r.moves, r.layout)) for r in rows]
    return rows


def compact_payload(host, end, has_targets):
    """Store nonzero feature bit patterns and int32 positions in the same slot."""
    if end > 2**31 - 1:
        return host
    from native_env import lib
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


def allocate(workers):
    """対局ジョブごとに独立した転送領域を確保する。0指定で通常のIPCに戻す。"""
    import os
    size = int(os.getenv("WB_CPU_SHARED_MIB", "32"))
    if size < 0:
        raise ValueError("WB_CPU_SHARED_MIB は0以上にしてください")
    if not size:
        return None
    # 小さい /dev/shm の環境ではマッピング時の容量不足を回避。
    if os.path.isdir("/dev/shm"):
        import shutil
        if shutil.disk_usage("/dev/shm").free < (workers * size + 16) * 2**20:
            if "WB_CPU_SHARED_MIB" not in os.environ and shutil.disk_usage("/dev/shm").free >= (workers * 16 + 16) * 2**20:
                size = 16
            else:
                return None
    try:
        return torch.empty((workers, size * 2**18), dtype=torch.float32).share_memory_()
    except (RuntimeError, OSError):
        return None


def send(result, buffer, slot):
    """1ジョブが1スロットを占有。容量を超えたラウンドは通常どおり返す。"""
    if buffer is None or slot is None:
        return result
    rounds, finished = result
    dst = buffer[slot].numpy()
    pos = 0
    for i, (decisions, packed, choices) in enumerate(rounds):
        c, m = packed
        end = pos + c.size + m.size
        if end > len(dst):
            break
        dst[pos:pos+c.size] = c.reshape(-1)
        dst[pos+c.size:end] = m.reshape(-1)
        rounds[i] = decisions, (pos, c.shape, m.shape), choices
        pos = end
    return rounds, finished


def receive(result, buffer, slot):
    # 次のcollectを呼ぶ前に全チャンクの処理が完了する同期学習専用。
    if buffer is None:
        return result
    from rollout_workers import PackedRows
    rounds, finished = result
    src = buffer[slot].numpy()
    for i, (decisions, packed, choices) in enumerate(rounds):
        if isinstance(packed, PackedRows):
            break
        pos, cs, ms, *compressed = packed
        mid = pos + cs[0] * cs[1]
        if compressed:
            raw = src[mid:].view(np.uint8)[:compressed[0]]
            moves = np.frombuffer(zlib.decompress(raw), dtype=np.float32).reshape(ms)
        else:
            moves = src[mid:mid + ms[0]*ms[1]].reshape(ms)
        rows = PackedRows(src[pos:mid].reshape(cs), moves)
        rounds[i] = decisions, rows, choices
    return rounds, finished


class RoundWriter:
    """Batch outputs directly into their final shared slot, then send offsets."""
    def __init__(self, buffer, slot):
        self.dst = buffer[slot] if buffer is not None and slot is not None else None
        self.pos = 0
        self.compress = os.getenv("WB_COMPRESS_FUSION", "0") == "1"

    def reserve_h2(self, n, rows):
        """Reserve a replay slice before encoding. Fall back to pack on overflow."""
        pos = self.pos
        mid = pos + n*1140
        end = mid + rows*148
        if self.dst is None or self.compress or end > self.dst.numel():
            return None
        self.pos = end
        cs, ms = (n, 1140), (rows, 148)
        return self.dst[pos:mid].view(cs), self.dst[mid:end].view(ms), (pos, cs, ms)

    def pack(self, parts, sizes):
        from rollout_workers import PackedRows
        c, m = parts[0]
        cs, ms = (len(parts), c.numel()), (sum(sizes), m.size(1))
        pos = self.pos
        mid = pos + cs[0]*cs[1]
        end = mid + ms[0]*ms[1]
        # Compress repeated H2 slot bytes before writing the transfer slot.
        # Automatically try this when the dense round would exhaust the slot.
        if (self.dst is not None and ms[1] == 148 and ms[0] >= 64
                and (self.compress or end > self.dst.numel())
                and any(torch.any(x[:, 5] == 1) for _, x in parts)):
            moves = torch.cat([x for _, x in parts])
            data = zlib.compress(moves.numpy(), level=1)
            stop = mid + (len(data)+3)//4
            if stop < end and stop <= self.dst.numel():
                contexts = self.dst[pos:mid].view(cs)
                torch.stack([x for x, _ in parts], out=contexts)
                self.dst[mid:stop].numpy().view(np.uint8)[:len(data)] = np.frombuffer(data, np.uint8)
                self.pos = stop
                return contexts, moves, (pos, cs, ms, len(data))
        if self.dst is not None and end <= self.dst.numel():
            contexts = self.dst[pos:mid].view(cs)
            moves = self.dst[mid:end].view(ms)
            self.pos = end
            if len(parts) == 1:
                contexts[0].copy_(c)
                moves.copy_(m)
            else:
                torch.stack([p[0] for p in parts], out=contexts)
                torch.cat([p[1] for p in parts], out=moves)
            return contexts, moves, (pos, cs, ms)
        # receive() expects the non-shared suffix to be contiguous.
        self.dst = None
        if len(parts) == 1:
            contexts, moves = c.unsqueeze(0), m
        else:
            contexts = torch.stack([p[0] for p in parts])
            moves = torch.cat([p[1] for p in parts])
        return contexts, moves, PackedRows(contexts.numpy(), moves.numpy())
