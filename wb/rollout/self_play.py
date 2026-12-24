"""対局の推論・抽選はCPUワーカー、終局後の学習は既存のGPU処理を使う。"""
import wb.rollout.inference.central as central
import argparse
import copy
import math
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context, freeze_support

import torch
import wb.rollout.replay as compact_rows
import wb.rollout.collector as cr
from wb.rollout import sampler
from wb.rollout.inference.scorer import make_scorer
import wb.training.trainer as gpu
import wb.rollout.worker as rw
import wb.training.cli as train_policy


def init_worker(policy, transfer=None):
    global _transfer, cpu_policy, _scorer
    _transfer = transfer
    torch.set_num_threads(1)
    cpu_policy = policy.eval()
    if getattr(policy, "hierarchical", False):
        import wb.rollout.opponent_pool as opponent_pool
        opponent_pool.init_worker([policy], transfer)
    _scorer = make_scorer(policy) if hasattr(policy,"card_embedding") else None


@torch.no_grad()
def play(first, stop, args, logging, slot=None):
    if getattr(cpu_policy, "hierarchical", False) and not logging:
        import wb.rollout.opponent_pool as opponent_pool
        return opponent_pool.play(first, [(-1, -1)]*(stop-first), args, False, slot)
    torch.manual_seed(args.seed + first)
    emb = hasattr(cpu_policy, "card_embedding")
    if emb and _scorer is None:
        from wb.models.projection import split_logits
    width = cpu_policy.input_width if emb else cpu_policy.net[0].in_features
    state = rw.begin_batch(first, stop, args, width, emb, logging)
    rounds, finished = [], []
    mode = sampler.sampler_mode()

    while True:
        decisions, packed, ended = state
        finished.extend(ended)
        if not decisions:
            return compact_rows.send((rounds, finished), _transfer, slot)

        sizes = [d[2] for d in decisions]
        if emb:
            ctx = torch.from_numpy(packed.contexts)
            rows = torch.from_numpy(packed.moves)
            logits = (_scorer(ctx,rows,sizes) if _scorer is not None
                      else split_logits(cpu_policy,ctx,rows,sizes))
            choices = sampler.sample(logits, sizes, mode)
            if logging:
                dist = sampler.reference(logits, sizes)
        else:
            rows = packed.unpack(sizes)
            dist = gpu.distribution(cpu_policy, rows, torch.device("cpu"))
            choices = dist.sample().tolist()
        if logging:
            for (number, _, size), h in zip(decisions, dist.entropy().tolist()):
                env = rw.games[number][0]
                env.entropy_total += h
                env.normalized_entropy_total += h / math.log(size)
                env.entropy_count += 1

        rounds.append((decisions, packed, choices))
        moves = {d[0]: k for d, k in zip(decisions, choices)}
        state = rw.advance(moves)


@torch.no_grad()
def collect(args, model, start, count, pools, stream, summary, *, pipeline=None):
    pool, policy = pools
    # 前バッチは全ワーカーが完了済み。共有重みを次の対局前にだけ更新する。
    policy.net.load_state_dict(model.net.state_dict())
    if hasattr(policy, "card_embedding"):
        policy.card_embedding.load_state_dict(model.card_embedding.state_dict())

    history, results = cr.collect_jobs(
        pool, play, start, count, args, stream is not None, pipeline=pipeline,
    )
    rewards = []
    for number in range(start, start + count):
        reward, log, stats = results[number]
        rewards.append(reward)
        if stream is not None:
            stream.write(log)
            gpu.merge_stats(summary, stats)
    return history, rewards


def train(args, model, optimizer, summary, stream, clip_stats):
    policy = copy.deepcopy(model).cpu()
    if central.enabled():
        torch.set_num_threads(1)
        return central.train(args, model, optimizer, summary, stream, clip_stats, [policy.eval()])
    if hasattr(policy, "value_net"):
        del policy.value_net
    policy.requires_grad_(False).eval().share_memory()
    workers = min(args.workers, args.batch_size, args.games)
    print(f"推論・抽選 CPU {workers}並列 / 学習 {next(model.parameters()).device}")
    transfer = compact_rows.allocate(cr.job_count(args, min(args.batch_size, args.games)))
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"),
                             initializer=init_worker, initargs=(policy, transfer)) as pool:
        pool.transfer = transfer
        gpu._train(args, model, optimizer, summary, stream, clip_stats, (pool, policy), rollout=collect)


def main():
    freeze_support()
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--device")
    parser.add_argument("-h", "--help", action="store_true")
    options, _ = parser.parse_known_args()
    if not options.help and options.device != "cuda":
        parser.error("GPUで学習するため --device cuda を指定してください。")
    gpu.train_gpu = train
    train_policy.main()
