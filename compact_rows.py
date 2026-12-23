"""局面共通のデータを候補数倍にするのは、学習チャンクの処理時だけ。"""
import numpy as np
import torch


class CompactRow:
    __slots__ = ("context", "moves")

    def __init__(self, context, moves):
        self.context = context
        self.moves = moves

    def __len__(self):
        return len(self.moves)


def views(packed, sizes):
    offset = 0
    for context, size in zip(packed.contexts, sizes):
        yield CompactRow(context, packed.moves[offset:offset + size])
        offset += size
    if offset != len(packed.moves) or len(sizes) != len(packed.contexts):
        raise ValueError("局面数または候補数が一致しません")


def assemble(rows, sizes, device):
    # 前回と同じ候補順・同じfloat32の行列を作る。重みの分割や計算順変更は行わない。
    contexts = torch.from_numpy(np.stack([r.context for r in rows])).to(device, non_blocking=True)
    moves = torch.from_numpy(np.concatenate([r.moves for r in rows])).to(device, non_blocking=True)
    index = torch.from_numpy(np.repeat(np.arange(len(rows), dtype=np.int64), sizes)).to(device, non_blocking=True)
    width = contexts.shape[1]
    matrix = contexts.new_empty((len(moves), width + moves.shape[1]))
    torch.index_select(contexts, 0, index, out=matrix[:, :width])
    matrix[:, width:].copy_(moves)
    return matrix, contexts


def allocate(workers):
    """対局ジョブごとに独立した転送領域を確保する。0指定で通常のIPCに戻す。"""
    import os
    size = int(os.getenv("WB_CPU_SHARED_MIB", "16"))
    if size < 0:
        raise ValueError("WB_CPU_SHARED_MIB は0以上にしてください")
    if not size:
        return None
    # 小さい /dev/shm の環境ではマッピング時の容量不足を回避。
    if os.path.isdir("/dev/shm"):
        import shutil
        if shutil.disk_usage("/dev/shm").free < (workers * size + 16) * 2**20:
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
        pos, cs, ms = packed
        mid = pos + cs[0] * cs[1]
        end = mid + ms[0] * ms[1]
        rows = PackedRows(src[pos:mid].reshape(cs), src[mid:end].reshape(ms))
        rounds[i] = decisions, rows, choices
    return rounds, finished


class RoundWriter:
    """Batch outputs directly into their final shared slot, then send offsets."""
    def __init__(self, buffer, slot):
        self.dst = buffer[slot] if buffer is not None and slot is not None else None
        self.pos = 0

    def pack(self, parts, sizes):
        from rollout_workers import PackedRows
        c, m = parts[0]
        cs, ms = (len(parts), c.numel()), (sum(sizes), m.size(1))
        pos = self.pos
        mid = pos + cs[0]*cs[1]
        end = mid + ms[0]*ms[1]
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
