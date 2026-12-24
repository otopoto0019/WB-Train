"""混合自己対戦。対局ごとに対戦相手を固定し、学習側の選択だけを返す。"""
import native_env
import central_inference as central
import copy
import math
import os
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from io import StringIO
from itertools import islice
from multiprocessing import get_context

import torch
import compact_rows
import cpu_rollout as cr
import cpu_features
import feature_backend

import compare
import gpu_train as gpu
import train_policy as tp
from native_env import Environment as ShadowverseEnv, TrainingLog as LoggedEnv, rollout_class, advance_group
from rollout_workers import TOTALS, PAIRS
from split_logits import split_logits


def prepare(args, parser):
    args.self_rate = 0.5 if args.self_rate is None else args.self_rate
    args.opponent_action = args.opponent_action or "argmax"
    if not 0 <= args.self_rate <= 1:
        parser.error("--self-rate は0～1です")
    if args.profile:
        parser.error("混合自己対戦は --profile に未対応です")
    paths = [p.resolve() for p in args.opponents]
    if len(set(paths)) != len(paths):
        parser.error("固定モデルの重複指定があります")
    for p in paths:
        if not p.is_file():
            parser.error(f"固定モデルがありません {p}")
    for p in (args.output, args.before, args.log):
        if p and (p.resolve() in paths or p.exists()):
            parser.error(f"保存先には未使用のファイル名を指定してください {p}")


def schedule(games, count, rate, seed):
    """(固定相手の番号, 学習側の席)。自己対戦は(-1,-1)。バッチ境界でリセットしない。"""
    rng = random.Random(seed)
    seats = [rng.randrange(2) for _ in range(count)]
    order = []
    # 最大256局ずつシャッフル。累積自己対戦数を丸めて総数を保つ。
    for start in range(0, games, 256):
        end = min(start + 256, games)
        own = round(end * rate) - round(start * rate)
        batch = [(-1, -1)] * own
        for _ in range(end - start - own):
            if not order:
                order = list(range(count))
                rng.shuffle(order)
            index = order.pop()
            batch.append((index, seats[index]))
            seats[index] ^= 1
        rng.shuffle(batch)
        yield from batch


def init_worker(policies, transfer=None):
    global _transfer, models, _scorers, _direct, _profile
    _profile = None
    directory = os.getenv("WB_WORKER_PROFILE")
    if directory:
        import cProfile
        from multiprocessing.util import Finalize
        from pathlib import Path
        path = Path(directory)
        path.mkdir(exist_ok=True, parents=True)
        from native_env import profile_native
        profile_native(path)
        _profile = cProfile.Profile()
        Finalize(None, _profile.dump_stats, args=(str(path / f"worker-{os.getpid()}.prof"),),
                 exitpriority=10)
    _transfer = transfer
    torch.set_num_threads(1)
    models = policies
    _direct = all(getattr(m,'input_width',None)==1288 and hasattr(m,'card_embedding')
                  for m in policies)
    pack = os.getenv("WB_PACK_WEIGHTS", "0") == "1"
    _scorers = [cpu_features.make_scorer(m, pack_weights=pack) if hasattr(m,"card_embedding") else None
                for m in models]


def encode(t, model):
    embedding = hasattr(model, "card_embedding")
    width = model.input_width if embedding else model.net[0].in_features
    if embedding and width == 1288:
        if feature_backend.direct(t):
            return feature_backend.parts(t)
        return cpu_features.parts(t)
    return tp.input_parts(t, width=width, raw_ids=embedding)


def scores(model, contexts, moves, sizes):
    if hasattr(model, "card_embedding"):
        return split_logits(model, contexts, moves, sizes)
    repeated = torch.repeat_interleave(contexts, torch.tensor(sizes), 0,
                                       output_size=moves.size(0))
    return model(torch.cat((repeated, moves), dim=1))


@torch.inference_mode()
def play(first, assignments, args, logging, slot=None):
    if _profile is not None:
        return _profile.runcall(_play, first, assignments, args, logging, slot)
    return _play(first, assignments, args, logging, slot)


def _play(first, assignments, args, logging, slot):
    torch.manual_seed(args.seed + first)
    # Shared tensors change across processes without version-counter updates.
    if hasattr(_scorers[0], "refresh"):
        _scorers[0].refresh()
    active, finished, rounds = {}, [], []
    writer = compact_rows.RoundWriter(_transfer, slot)
    decks = cr.decks(args.p1, args.p2)
    mode = cr.sampler_mode()
    threshold = 2 if any(getattr(m, "hierarchical", False) for m in models) else 64
    def start_game(number, match):
        opp, learner = match
        if logging:
            seats = ["学習モデル", "学習モデル"]
            if opp >= 0:
                seats[1 - learner] = args.opponents[opp].name
            env = LoggedEnv(args.p1, args.p2, StringIO(), tuple(seats), _decks=decks)
            env.game_number = number
        else:
            env = rollout_class(_direct)(args.p1, args.p2, _decks=decks)
        if _direct and not logging:
            if hasattr(env, "enable_forced_steps"):
                env.enable_forced_steps()
                env.defer_features = os.getenv("WB_DIRECT_ROWS", "1") == "1"
            env.compact_threshold = threshold
        env._worker_owns_state = True
        active[number] = [env, env.reset(args.seed + number), opp, learner]

    limit = int(os.getenv("WB_ACTIVE_GAMES", "0"))
    if limit < 0:
        raise ValueError("WB_ACTIVE_GAMES must be nonnegative")
    limit = limit or len(assignments)
    next_game = 0
    # Only refill from this job: no opponent mix or policy update crosses
    # the synchronous training boundary. A slot is free after terminal output.
    while active or next_game < len(assignments):
        while len(active) < limit and next_game < len(assignments):
            start_game(first + next_game, assignments[next_game])
            next_game += 1
        groups = defaultdict(list)
        completed = len(finished)
        for number, game in active.items():
            env, t, opp, learner = game
            while not t.done and len(t.actions) == 1:
                t = env.step(0)
            if t.done:
                log = stats = None
                if logging:
                    log = env.stream.getvalue()
                    stats = ({k: getattr(env, k) for k in TOTALS + PAIRS}, dict(env.pp_stats))
                finished.append((number, t.rewards, log, stats))
                continue
            game[1] = t
            # モデル0は更新対象。モデル1以降の局面は履歴に残さない。
            key = 0 if opp < 0 or learner == t.player else opp + 1
            groups[key].append(number)

        for i in range(completed, len(finished)):
            del active[finished[i][0]]
        for key, numbers in groups.items():
            model = models[key]
            states = [active[n][1] for n in numbers]
            sizes = [len(t.actions) for t in states]
            layouts = [getattr(t.observation, "layout", ()) for t in states]
            has_layout = any(layouts)
            if isinstance(states[0].observation, native_env.PendingFeatures):
                stored = [t.observation.count for t in states]
                shared = writer.reserve_h2(len(states), sum(stored)) if key == 0 else None
                if shared is not None:
                    contexts, moves, packed = shared
                else:
                    contexts = torch.empty((len(states), 1140), dtype=torch.float32)
                    moves = torch.empty((sum(stored), 148), dtype=torch.float32)
                native_env.write_group(states, contexts, moves)
                if has_layout or (key == 0 and shared is None):
                    parts = list(zip(contexts, moves.split(stored)))
                if key == 0 and shared is None:
                    contexts, moves, packed = writer.pack(parts, stored)
            else:
                parts = [encode(t, model) for t in states]
                stored = [len(m) for _, m in parts] if has_layout else sizes
                if key == 0:
                    contexts, moves, packed = writer.pack(parts, stored)
                elif len(parts) == 1:
                    c, moves = parts[0]
                    contexts = c.unsqueeze(0)
                else:
                    contexts = torch.stack([v[0] for v in parts])
                    moves = torch.cat([v[1] for v in parts])
            compact = has_layout and getattr(model, "hierarchical", False)
            share = (has_layout and not compact and os.getenv("WB_SHARE_FUSION") == "1"
                     and model.card_embedding.embedding_dim == 8)
            if has_layout and not compact and not share:
                from fusion_rows import expand_batch
                moves = torch.from_numpy(expand_batch(parts, layouts, sizes))
            scorer = _scorers[key]
            if compact:
                from split_logits import _project
                from fusion_policy import select
                logits = (scorer(contexts, moves, stored, singleton=True) if scorer is not None
                          else _project(model, contexts, moves, stored, None))
                choices = select(logits, stored, layouts, key and args.opponent_action == "argmax")
            else:
                if share:
                    from split_logits import _project
                    logits = _project(model, contexts, moves, sizes, None, layouts)
                else:
                    logits = (scorer(contexts,moves,sizes) if scorer is not None
                              else scores(model, contexts, moves, sizes))
                if key and args.opponent_action == "argmax":
                    choices = cr.greedy(logits, sizes)
                else:
                    choices = cr.sample(logits, sizes, mode)
            if key == 0:
                decisions = [(n, t.player, size, layout) for n, t, size, layout
                             in zip(numbers, states, stored, layouts)]
                rounds.append((decisions, packed, choices))
                if logging:
                    dist = cr.reference(logits, sizes)
                    for n, size, h in zip(numbers, sizes, dist.entropy().tolist()):
                        env = active[n][0]
                        env.entropy_total += h
                        env.normalized_entropy_total += h / math.log(size)
                        env.entropy_count += 1
            advance_group(active, numbers, choices)
    return rounds, finished


def group_matches(matches, jobs):
    """Balance fixed seats per job and keep the same opponent/seat together."""
    fixed = sorted(pair for pair in matches if pair[0] >= 0)
    total = len(matches)
    result = []
    for i in range(jobs):
        start, stop = total*i//jobs, total*(i+1)//jobs
        group = fixed[len(fixed)*start//total:len(fixed)*stop//total]
        result.extend(group)
        result.extend([(-1, -1)] * (stop-start-len(group)))
    return result


@torch.no_grad()
def collect(args, model, start, count, pools, stream, summary, *, pipeline=None):
    pool, policy, plan, results = pools
    # 前のバッチがすべて終了した時点で、学習側の共有メモリだけを同期。
    policy.net.load_state_dict(model.net.state_dict())
    if hasattr(policy, "card_embedding"):
        policy.card_embedding.load_state_dict(model.card_embedding.state_dict())
    matches = list(islice(plan, count))
    if os.getenv("WB_GROUP_MATCHES", "1") == "1":
        matches = group_matches(matches, cr.job_count(args, count))
    history, finished = cr.collect_jobs(
        pool, play, start, count, args, stream is not None, matches, pipeline=pipeline,
    )
    rewards = []
    for i, (opp, learner) in enumerate(matches):
        reward, log, stats = finished[start+i]
        rewards.append(reward)
        results[opp, learner, "games"] += 1
        if opp >= 0:
            results[opp, learner, "wins"] += int(reward[learner] > 0)
        if stream is not None:
            stream.write(log)
            gpu.merge_stats(summary, stats)
    return history, rewards


def train(args, model, optimizer, summary, stream, clip_stats):
    torch.set_num_threads(1)
    centralized = central.enabled()
    policy = model if centralized else copy.deepcopy(model).cpu()
    if not centralized and hasattr(policy, "value_net"):
        del policy.value_net
    policies = [policy] + [compare.load_model(path) for path in args.opponents]
    probe = ShadowverseEnv(args.p1, args.p2).reset(args.seed)
    for m in policies:
        if m is not model:
            m.requires_grad_(False).eval()
            if centralized:
                m.to(args.device)
            else:
                m.share_memory()
        with torch.no_grad():
            m(tp.policy_inputs(probe, m).to(next(m.parameters()).device))
    workers = min(args.workers, args.batch_size, args.games)
    print(f"自己対戦 {args.self_rate:.1%} / 固定 {len(args.opponents)}モデル ({args.opponent_action})")
    plan = schedule(args.games, len(args.opponents), args.self_rate, args.seed)
    results = Counter()
    if centralized:
        central.train(args, model, optimizer, summary, stream, clip_stats, policies, plan, results)
    else:
        jobs = cr.job_count(args, min(args.batch_size, args.games))
        print(f"CPU対戦 {jobs}ジョブ/バッチ（最大） / 抽選 {cr.sampler_mode()}")
        transfer = compact_rows.allocate(jobs)
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn"),
                                 initializer=init_worker, initargs=(policies, transfer)) as pool:
            pool.transfer = transfer
            gpu._train(args, model, optimizer, summary, stream, clip_stats,
                       (pool, policy, plan, results), rollout=collect)
    report = [f"自己対戦 {results[-1, -1, 'games']}局（両席を学習）"]
    for i, path in enumerate(args.opponents):
        report.append(f"対 {path.name} 学習側の勝数／対局数 " + " ".join(
            f"{name} {results[i,s,'wins']}/{results[i,s,'games']}"
            for s, name in enumerate(("先攻", "後攻"))))
    print(*report, sep="\n")
    if stream:
        summary.write_summary()
        print("エントロピー集計は学習側のみ。", *report, sep="\n", file=stream)
