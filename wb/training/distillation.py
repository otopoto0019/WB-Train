"""Verified own-turn wins, kept separate from rollout actions and returns."""
import random

import torch

from wb.environment.python_env import VOCAB
from wb.features.schema import compatible, schema
from wb.models.cards import slots
from wb.models.projection import split_logits

FORMAT = "wb-lethal-h2-v1"


def pack(rows, metadata):
    if not rows:
        raise ValueError("検証済みのリーサルがありません。局数か探索予算を増やしてください")
    contexts, moves, positives = zip(*rows)
    return dict(format=FORMAT, schema=schema()["sha256"], metadata=metadata,
                contexts=torch.stack(contexts), moves=torch.cat(moves),
                sizes=[len(m) for m in moves], positive=torch.cat(positives))


def winning_set_loss(logits, positive, sizes):
    """Mean negative log probability of taking any verified winning action."""
    wins = logits.masked_fill(~positive, -torch.inf)
    return torch.stack([x.logsumexp(0) - y.logsumexp(0)
                        for x, y in zip(logits.split(sizes), wins.split(sizes))]).mean()


class Teacher:
    def __init__(self, path):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data.get("format") != FORMAT or not compatible(data.get("schema")):
            raise ValueError("リーサル教師データの形式または入力スキーマが異なります")
        sizes = data["sizes"]
        if not sizes or any(type(n) is not int or n < 2 for n in sizes):
            raise ValueError("教師データの合法手数が不正です")
        self.contexts = data["contexts"]
        moves, positive = data["moves"], data["positive"]
        if (self.contexts.shape != (len(sizes), 1140) or moves.shape != (sum(sizes), 148)
                or positive.shape != (sum(sizes),) or positive.dtype != torch.bool
                or any(t.dtype != torch.float32 or not t.isfinite().all() for t in (self.contexts, moves))):
            raise ValueError("教師データのH2入力が不正です")
        ids = moves[:, -40::4]
        context_ids, _ = slots(self.contexts)
        if (not torch.equal(ids, ids.round()) or ids.min() < 0 or ids.max() > len(VOCAB)
                or context_ids.min() < 0 or context_ids.max() > len(VOCAB)):
            raise ValueError("教師データのカードIDが不正です")
        self.moves = moves.split(sizes)
        self.positive = positive.split(sizes)
        if not all(p.any() for p in self.positive):
            raise ValueError("正解手がない教師局面があります")

    def loss(self, model, device, batch, seed, update):
        # A separate stream indexed by optimizer update also reproduces resumed runs.
        rng = random.Random(f"lethal:{seed}:{update}")
        indices = rng.sample(range(len(self.moves)), min(batch, len(self.moves)))
        sizes = [len(self.moves[i]) for i in indices]
        contexts = self.contexts[indices].to(device)
        moves = torch.cat([self.moves[i] for i in indices]).to(device)
        positive = torch.cat([self.positive[i] for i in indices]).to(device)
        logits = split_logits(model, contexts, moves, sizes)
        return winning_set_loss(logits.float(), positive, sizes)
