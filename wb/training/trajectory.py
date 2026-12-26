"""Frozen same-seat targets and opt-in multi-epoch policy updates."""
import json

import numpy as np
import torch

from wb.monitoring.value import ValueErrors
from wb.models.cards import encode, value_scores
from wb.models.projection import split_logits
from wb.training.batch import _chunks
from wb.training.cuda.transfer import tensors
from wb.training.loss import flat_log_probs_and_entropy


def lambda_returns(history, final_rewards, values, lam):
    """Undiscounted GAE with terminal rewards, grouped across interleaved games."""
    targets = [0.] * len(history)
    following = {}
    for i in reversed(range(len(history))):
        _, game, seat, _ = history[i]
        key = game, seat
        j = following.get(key)
        if j is None:
            targets[i] = final_rewards[game][seat]
        else:
            targets[i] = (1 - lam) * values[j] + lam * targets[j]
        following[key] = i
    return targets


def value_errors(history, final_rewards, predictions):
    """Pre-update errors against final reward, per learner decision."""
    errors = ValueErrors()
    for (row, game, seat, _), prediction in zip(history, predictions):
        errors.add(row.context, prediction, final_rewards[game][seat])
    return errors.report()


def clipped_surrogate(logp, old, advantage, clip):
    delta = logp - old
    ratio = delta.exp()
    limited = ratio.clamp(1 - clip, 1 + clip)
    loss = -torch.minimum(ratio * advantage, limited * advantage)
    with torch.no_grad():
        kl = (ratio - 1 - delta).sum()
        clipped = ((ratio - 1).abs() > clip).sum()
    return loss, kl, clipped


class Trajectory:
    """Materialize only scalar targets. Repack features by chunk on each pass."""
    @torch.no_grad()
    def __init__(self, args, model, history, rewards, max_rows):
        self.args, self.history = args, history
        self.device = next(model.parameters()).device
        self.max_rows = max_rows
        values = []
        for chunk in _chunks(history, args.train_chunk, max_rows):
            contexts = np.stack([row.context for row, *_ in chunk])
            x = torch.from_numpy(contexts).to(self.device)
            values.append(value_scores(model, x).flatten())
        predictions = torch.cat(values)
        frozen = predictions.cpu().tolist()
        self.metrics = dict(algorithm=args.algorithm, decisions=len(history), epochs=[])
        if args.value_metrics:
            self.metrics["value_errors"] = value_errors(history, rewards, frozen)
        if args.algorithm == "reinforce":
            return
        targets = lambda_returns(history, rewards, frozen, args.gae_lambda)
        self.targets = predictions.new_tensor(targets)
        self.advantage = self.targets - predictions
        self.old = None
        if args.algorithm == "ppo":
            self.old = predictions.new_tensor([row.logp for row, *_ in history])

    def backward(self, model, count, beta, entropy_sum):
        start = peak_rows = 0
        stats = torch.zeros(2, device=self.device)
        for chunk in _chunks(self.history, self.args.train_chunk, self.max_rows):
            rows, _, _, choices = zip(*chunk)
            sizes = [len(r) for r in rows]
            peak_rows = max(peak_rows, sum(sizes))
            stop = start + len(rows)
            contexts, moves = tensors(rows, self.device)
            features = encode(model, contexts)
            logits = split_logits(model, contexts, moves, sizes, features=features)
            logp, _, normalized = flat_log_probs_and_entropy(
                logits, sizes, torch.as_tensor(choices, device=self.device))
            values = value_scores(model, contexts, features).flatten()
            advantage = self.advantage[start:stop]
            if self.old is None:
                policy = -logp * advantage
            else:
                policy, kl, clipped = clipped_surrogate(
                    logp, self.old[start:stop], advantage, self.args.ppo_clip)
                stats += torch.stack([kl, clipped])
            value = .5 * (values - self.targets[start:stop]).square()
            loss = (policy + value - beta * normalized).sum() / count
            loss.backward()
            if entropy_sum is not None:
                entropy_sum += normalized.detach().sum()
            start = stop
        if self.old is not None:
            kl, fraction = (stats / start).tolist()
            self.metrics["epochs"].append(dict(approx_kl=kl, clip_fraction=fraction))
        return start, peak_rows

    def write(self, games, updates, seconds):
        self.metrics.update(games=games, updates=updates, seconds=seconds)
        with (self.args.run_dir / "metrics.jsonl").open("a", encoding="utf8") as stream:
            stream.write(json.dumps(self.metrics, allow_nan=False) + "\n")
