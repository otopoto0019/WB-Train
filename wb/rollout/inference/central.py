"""Batch all active games by policy in the training process."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from itertools import islice
import math
from multiprocessing import get_context
import os

import numpy as np
import torch

import wb.rollout.replay as compact_rows
from wb.rollout import sampler
import wb.training.trainer as gpu
import wb.rollout.worker as rw
from wb.models.projection import split_logits


def enabled():
    mode = os.getenv("WB_INFERENCE", "worker")
    if mode not in ("central", "worker"):
        raise ValueError("WB_INFERENCE must be central or worker")
    return mode == "central"


def layout(model):
    if hasattr(model, "card_embedding"):
        return (model.input_width, True, True) if getattr(model, "hierarchical", False) else (model.input_width, True)
    return model.net[0].in_features, False


def predict(model, packed, sizes):
    device = next(model.parameters()).device
    contexts = torch.from_numpy(packed.contexts).to(device)
    moves = torch.from_numpy(packed.moves).to(device)
    if hasattr(model, "card_embedding"):
        return split_logits(model, contexts, moves, sizes).cpu()
    repeats = torch.as_tensor(sizes, device=device)
    common = torch.repeat_interleave(contexts, repeats, 0, output_size=len(moves))
    return model(torch.cat((common, moves), dim=1)).flatten().cpu()


def decide(groups, policies, args, start, history, summary):
    commands = defaultdict(dict)
    mode = sampler.sampler_mode()
    for key in sorted(groups):
        parts = groups[key]
        meta = [(worker, *decision) for worker, decisions, _ in parts for decision in decisions]
        sizes = [m[3] for m in meta]
        layouts = [m[4] if len(m)>4 else () for m in meta]
        meta = [m[:4] for m in meta]
        packed = rw.PackedRows(*(np.concatenate(arrays) for arrays in zip(*(p[2] for p in parts))))
        if any(layouts):
            from wb.models.projection import _project
            from wb.models.fusion import select
            model = policies[key]
            device = next(model.parameters()).device
            c, m = (torch.from_numpy(a).to(device) for a in packed)
            logits = _project(model, c, m, sizes, None).cpu()
            choices = select(logits, sizes, layouts, key and args.opponent_action == "argmax")
        else:
            logits = predict(policies[key], packed, sizes)
        if not any(layouts) and key and args.opponent_action == "argmax":
            choices = sampler.greedy(logits, sizes)
        elif not any(layouts):
            choices = sampler.sample(logits, sizes, mode)
        for (worker, number, seat, _), choice in zip(meta, choices):
            commands[worker][number] = choice
        if key:
            continue
        for row, (_, number, seat, _), choice, layout in zip(compact_rows.views(packed, sizes), meta, choices, layouts):
            row.layout = layout
            history.append((row, number-start, seat, choice))
        if summary is not None:
            for size, h in zip(sizes, sampler.reference(logits, sizes).entropy().tolist()):
                summary.entropy_total += h
                summary.normalized_entropy_total += h / math.log(size)
                summary.entropy_count += 1
    return commands


@torch.no_grad()
def collect(args, model, start, count, pools, stream, summary, *, pipeline=None):
    workers, policies, plan, results = pools
    if policies[0] is not model:
        policies[0].load_state_dict(model.state_dict())
    matches = list(islice(plan, count)) if plan is not None else [(-1, -1)] * count
    specs = [layout(m) for m in policies]
    n = min(count, len(workers))
    pending = {}
    for w in range(n):
        lo, hi = count*w//n, count*(w+1)//n
        pending[w] = workers[w].submit(rw.begin_mixed, start+lo, matches[lo:hi],
                                       args, specs, stream is not None)
    history, finished = [], {}
    while pending:
        groups = defaultdict(list)
        completed = []
        for w, future in sorted(pending.items()):
            partial, ended = future.result()
            for number, reward, log, stats in ended:
                finished[number] = reward, log, stats
                completed.append((number-start, reward))
            for key, (decisions, packed) in partial.items():
                groups[key].append((w, decisions, packed))
        commands = decide(groups, policies, args, start, history, summary if stream is not None else None)
        pending = {w: workers[w].submit(rw.advance_mixed, choices)
                   for w, choices in commands.items()}
        if pipeline is not None:
            # Dispatch the next CPU round before scheduling completed games.
            pipeline.consume(history, completed)
    rewards = []
    for i, (opp, learner) in enumerate(matches):
        reward, log, stats = finished[start+i]
        rewards.append(reward)
        if results is not None:
            results[opp, learner, "games"] += 1
            if opp >= 0:
                results[opp, learner, "wins"] += int(reward[learner] > 0)
        if stream is not None:
            stream.write(log)
            gpu.merge_stats(summary, stats)
    return history, rewards


def train(args, model, optimizer, summary, stream, clip_stats, policies, plan=None, results=None):
    n = min(args.workers, args.batch_size, args.games)
    print(f"中央推論 {next(policies[0].parameters()).device} / 対局 {n}並列 / 学習 {args.device}")
    with ExitStack() as stack:
        # A game must stay in the same process until it finishes.
        workers = [stack.enter_context(ProcessPoolExecutor(
            1, mp_context=get_context("spawn"), initializer=torch.set_num_threads, initargs=(1,)
        )) for _ in range(n)]
        gpu._train(args, model, optimizer, summary, stream, clip_stats,
                   (workers, policies, plan, results), rollout=collect)
