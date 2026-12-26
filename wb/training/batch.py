"""Chunk selection, model scoring and gradient accumulation."""
import math
import os
from contextlib import nullcontext

import torch
from torch.distributions import Categorical
from torch.nn.utils.rnn import pad_sequence

from wb.models.cards import encode, value_scores
from wb.models.count import compact_hierarchy
from wb.models.projection import split_logits
from wb.training.cuda import transfer as compact_rows
from wb.training.loss import FlatPolicyLoss, TrainingScores, group_metadata


def distribution(model, rows, device):
    sizes = [len(row) for row in rows]
    if isinstance(rows[0], compact_rows.CompactRow):
        logits = split_logits(model, *compact_rows.tensors(rows, device), sizes)
    else:
        if getattr(model, "hierarchical", False):
            logits = torch.cat([model(row.to(device)) for row in rows])
        else:
            logits = model(torch.cat(rows).to(device))
    if torch.is_grad_enabled():
        return TrainingScores(logits, sizes)
    padded = pad_sequence(logits.split(sizes), batch_first=True, padding_value=-math.inf)
    return Categorical(logits=padded, validate_args=False)


def _chunks(history, limit, max_rows):
    """局面内の全合法手を一緒に処理する。単独で上限を超える局面はそのまま。"""
    for offset in range(0, len(history), limit):
        part = history[offset:offset + limit]
        if not max_rows:
            yield part
            continue
        first = total = 0
        for i, decision in enumerate(part):
            size = len(decision[0])
            if i > first and total + size > max_rows:
                yield part[first:i]
                first = i
                total = 0
            total += size
        yield part[first:]


def training_precision(device):
    if torch.device(device).type == "cuda" and os.getenv("WB_PRECISION") == "bf16":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def _prepare_flat(decisions, rewards):
    rows, games, seats, choices = zip(*decisions)
    targets = ([len(r) for r in rows], choices, [rewards[i][s] for i, s in zip(games, seats)])
    return compact_rows.prepare(rows, False, targets)


def _backward_chunk(model, device, decisions, final_rewards, count,
                    entropy_enabled, used_entropy_coef, batch_entropy_sum, prepared=None):
    # チャンク単位で一時テンソルの参照を手放す。勾配はバッチ全体で累積する。
    entropy_count = 0
    rows, games, seats, choices = zip(*decisions)
    contexts = features = None
    reward_values = [final_rewards[i][s] for i, s in zip(games, seats)]
    packed_targets = False
    if isinstance(rows[0], compact_rows.CompactRow):
        sizes = [len(r) for r in rows]
        compact = compact_hierarchy(model) and any(r.layout for r in rows)
        share = (not getattr(model, "hierarchical", False) and os.getenv("WB_SHARE_FUSION") == "1"
                 and any(r.layout for r in rows) and model.card_embedding.embedding_dim == 8
                     and not hasattr(getattr(model, "cards", None), "attention"))
        packed_targets = torch.device(device).type == "cuda"
        if packed_targets:
            contexts, moves, lengths, choices_tensor, rewards = compact_rows.tensors(
                rows, device, compact or share, (sizes, choices, reward_values), prepared)
        else:
            contexts, moves = compact_rows.tensors(rows, device, compact=compact or share)
            lengths = sizes
        with training_precision(device):
            features = encode(model, contexts)
        if compact:
            from wb.models.fusion import CompactDistribution
            from wb.models.projection import _project
            with training_precision(device):
                logits = _project(model, contexts, moves, [len(r.moves) for r in rows], None, features=features)
            dist = CompactDistribution(logits.float(), rows, choices)
        else:
            metadata = group_metadata(moves, lengths, sum(sizes))
            with training_precision(device):
                if share:
                    from wb.models.projection import _project
                    logits = _project(model, contexts, moves, sizes, metadata[2],
                                      [r.layout for r in rows], features=features).float()
                else:
                    logits = split_logits(model, contexts, moves, sizes, groups=metadata[2], features=features).float()
            dist = TrainingScores(logits, sizes, metadata)
    else:
        dist = distribution(model, rows, device)
    if not packed_targets:
        rewards = torch.tensor(reward_values, device=device, dtype=torch.float32)
        choices_tensor = torch.tensor(choices, device=device, dtype=torch.long)
    advantage = rewards
    loss = 0
    # 価値関数ありの場合
    if hasattr(model, "value_net"):
        if contexts is None:
            contexts = torch.stack([r[0, :model.context_width] for r in rows])
        elif contexts.shape[1] != model.context_width:
            raise ValueError("価値モデルと局面の入力幅が異なります")
        with training_precision(device):
            values = value_scores(model, contexts.to(device), features).flatten().float()
        # 方策損失から価値関数への逆伝播を防ぐ。
        advantage = rewards - values.detach()
        # 価値関数の損失
        loss = 0.5 * (
            values - rewards
        ).square().sum()
    if (isinstance(dist, TrainingScores) and dist.metadata is not None
            and dist.scores.is_cuda and os.getenv("WB_FLAT_LOSS", "1") == "1"):
        policy, normalized = FlatPolicyLoss.apply(
            dist.scores, *dist.metadata, choices_tensor, advantage,
            used_entropy_coef if entropy_enabled else 0.)
        loss = loss + policy
        if entropy_enabled:
            batch_entropy_sum += normalized
            entropy_count = sum(size > 1 for size in dist.sizes)
    elif entropy_enabled:
        (
            log_probs,
            entropy,
            normalized_entropy,
        ) = dist.log_prob_and_entropy(
            choices_tensor
        )
        # 方策損失
        policy_loss = -(
            log_probs * advantage
        ).sum()
        # エントロピー正則化項
        # エントロピーが大きいほど損失が小さくなる。
        entropy_loss = -(
            used_entropy_coef
            * normalized_entropy.sum()
        )
        loss = (
            loss
            + policy_loss
            + entropy_loss
        )
        # 統計計測用。
        # 計算グラフを保持しないようにdetachする。
        batch_entropy_sum += (
            normalized_entropy.detach().sum()
        )
        entropy_count = sum(size > 1 for size in dist.sizes)
    # エントロピー正則化なし
    else:
        log_probs = dist.log_prob(
            choices_tensor
        )
        loss = loss - (
            log_probs * advantage
        ).sum()
    # チャンク間で勾配を累積する。
    # 従来どおりバッチ内の対局数で正規化する。
    (loss / count).backward()
    return entropy_count, sum(dist.sizes)
