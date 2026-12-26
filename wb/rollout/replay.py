"""局面と候補を分けて転送し、第1層の局面計算を共有する。"""
from wb.rollout.shared_memory import RoundWriter, allocate, send, receive


class CompactRow:
    __slots__ = ("context", "moves", "layout", "logp")

    def __init__(self, context, moves):
        self.layout = ()
        self.logp = None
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
