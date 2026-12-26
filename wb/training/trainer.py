"""複数局の採点をまとめ、終局後に小分けで勾配を計算する。"""
import math
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from io import StringIO
from multiprocessing import get_context
from time import perf_counter

import torch

import wb.rollout.replay as compact_rows
import wb.rollout.collector as cr
import wb.rollout.worker as rollout_workers
from wb.common.settings import _setting
from wb.models.projection import input_spec
from wb.environment.native_env import Environment as ShadowverseEnv
from wb.environment.native_env import TrainingLog as LoggedEnv
from wb.features.encoder import input_parts
from wb.monitoring.memory import _Monitor
from wb.training.batch import _backward_chunk, _chunks, distribution
from wb.monitoring.play_log import game_log, merge_stats
from wb.training.pipeline import _BatchBackward
from wb.training.gradient import policy_parameters


def train_gpu(args, model, optimizer, summary, stream, clip_stats):
    with ExitStack() as stack:
        pools = []
        if args.workers > 1 or _overlap_enabled(args, model):
            for _ in range(min(args.workers, args.batch_size, args.games)):
                pool = ProcessPoolExecutor(1, mp_context=get_context("spawn"),
                                           initializer=torch.set_num_threads, initargs=(1,))
                pools.append(stack.enter_context(pool))
        _train(args, model, optimizer, summary, stream, clip_stats, pools)


def parallel_rollout(args, model, start, count, pools, stream, summary, *, pipeline=None):
    workers = min(count, len(pools))
    width, embedding = input_spec(model)
    device = next(model.parameters()).device
    pending = {}
    for w in range(workers):
        first = start + count * w // workers
        stop = start + count * (w + 1) // workers
        pending[w] = pools[w].submit(rollout_workers.begin_batch, first, stop,
                                     args, width, embedding, bool(stream))
    history, results = [], {}
    while pending:
        rows, metadata, ended = [], [], []
        for w, future in pending.items():
            decisions, matrix, finished = future.result()
            for number, rewards, log, stats in finished:
                results[number] = (rewards, log, stats)
                ended.append((number - start, rewards))
            if decisions:
                rows.extend(compact_rows.views(matrix, [d[2] for d in decisions]))
                metadata.extend((w, number, seat) for number, seat, size in decisions)
        pending = {}
        if rows:
            dist = distribution(model, rows, device)
            choices = dist.sample().tolist()
            if stream:
                for h, row in zip(dist.entropy().tolist(), rows):
                    summary.add_entropy(h, len(row))
            commands = {}
            for row, (w, number, seat), choice in zip(rows, metadata, choices):
                history.append((row, number - start, seat, choice))
                commands.setdefault(w, {})[number] = choice
            pending = {w: pools[w].submit(rollout_workers.advance, moves)
                       for w, moves in commands.items()}
        if pipeline is not None:
            pipeline.consume(history, ended)
    rewards = cr.finish_games(results, start, count, stream, summary)
    return history, rewards


def _overlap_enabled(args, model):
    mode = _setting("WB_OVERLAP", 1)
    if mode not in (0, 1):
        raise ValueError("WB_OVERLAP は 0 または 1 を指定してください")
    return bool(mode and next(model.parameters()).is_cuda and min(args.games, args.batch_size) > 1)


def _needs_history(args):
    return getattr(args, "algorithm", "reinforce") != "reinforce" or getattr(args, "value_metrics", False)


def _train(args, model, optimizer, summary, stream, clip_stats, pools, *, rollout=None):
    with ExitStack() as stack:
        executor = backward_stream = prep = None
        if _needs_history(args):
            print("全対局の収集後に価値予測と学習を実行します")
        elif pools and _overlap_enabled(args, model):
            backward_stream = torch.cuda.Stream(device=next(model.parameters()).device)
            stack.callback(backward_stream.synchronize)
            if _setting("WB_PREFETCH", 0):
                prep = stack.enter_context(ThreadPoolExecutor(1, thread_name_prefix="batch-pack"))
            executor = stack.enter_context(ThreadPoolExecutor(1, thread_name_prefix="batch-backward"))
            print("同一バッチ内で CPU 対局と GPU 逆伝播を並行実行")
        checkpoint = None
        if getattr(args, "run_dir", None) is not None:
            from wb.training.state import TrainingState
            _, _, plan, results = pools
            checkpoint = TrainingState(args, model, optimizer, plan, results)
            args.resumed_games = checkpoint.games
        capture = None
        updates = _setting("WB_CUDA_PROFILE", 0)
        if updates:
            from wb.monitoring.cuda_profile import Capture
            capture = Capture(next(model.parameters()).device, args.output,
                              _setting("WB_CUDA_WARMUP", 2), updates,
                              math.ceil((args.games - getattr(args, "resumed_games", 0)) / args.batch_size),
                              getattr(args, "run_dir", None))
            stack.callback(capture.close)
        _train_loop(args, model, optimizer, summary, stream, clip_stats, pools,
                    rollout, executor, backward_stream, capture, prep, checkpoint)


def _train_loop(args, model, optimizer, summary, stream, clip_stats, pools,
                rollout, executor, backward_stream, capture, prep=None, checkpoint=None):
    if rollout is None:
        rollout = parallel_rollout
    device = next(model.parameters()).device
    max_rows = _setting("WB_MAX_ROWS", 0)
    vram = _Monitor(args, device)
    if vram.interval or max_rows:
        print(f"VRAM 計測間隔={vram.interval}更新, 学習候補行上限={max_rows or 'なし'}, "
              f"定期診断={vram.probe}局, 中間保存={vram.save}局, 追加の解放閾値={vram.trim or 'なし'} MiB")
    offset = checkpoint.games if checkpoint else 0
    updates = checkpoint.updates if checkpoint else 0
    search_teacher = None
    if getattr(args, "search_data", None) and args.search_coef:
        from wb.training.distillation import Teacher
        search_teacher = Teacher(args.search_data, search=True)
        print(f"探索教師={len(search_teacher.moves)}局面 係数={args.search_coef}")
    teacher = None
    if getattr(args, "lethal_data", None) and args.lethal_coef:
        from wb.training.distillation import Teacher
        teacher = Teacher(args.lethal_data)
        print(f"リーサル教師={len(teacher.moves)}局面 係数={args.lethal_coef}")
    vram.games = offset
    started = perf_counter()

    # エントロピー正則化の初期設定
    entropy_coef = checkpoint.beta if checkpoint else args.entropy_coef
    target_entropy = args.target_entropy
    entropy_lr = args.entropy_lr
    entropy_min = args.entropy_min
    entropy_max = args.entropy_max

    adaptive_entropy = target_entropy is not None

    if not math.isfinite(entropy_coef) or entropy_coef < 0:
        raise ValueError("entropy-coef must be finite and >= 0")

    if adaptive_entropy:
        if not 0.0 <= target_entropy <= 1.0:
            raise ValueError("target-entropy must be between 0 and 1")

        if not math.isfinite(entropy_lr) or entropy_lr <= 0:
            raise ValueError("entropy-lr must be finite and > 0")

        if not 0 < entropy_min <= entropy_coef <= entropy_max < math.inf:
            raise ValueError(
                "entropy-min <= entropy-coef <= entropy-max "
                "and all coefficients must be positive and finite"
            )
    entropy_enabled = entropy_coef > 0.0


    for local_step, start in enumerate(range(offset, args.games, args.batch_size)):
        if capture:
            capture.begin(local_step)
        begin = perf_counter()
        count = min(args.batch_size, args.games - start)
        optimizer.zero_grad(set_to_none=True)
        batch_entropy_sum = torch.zeros((), device=device)
        used_entropy_coef = entropy_coef
        pipeline = None
        if pools:
            if executor is not None and count > 1:
                pipeline = _BatchBackward(executor, backward_stream, model, count, args.train_chunk,
                                          max_rows, used_entropy_coef, batch_entropy_sum, prep)
            region = capture.region("WB rollout") if capture else nullcontext()
            with torch.no_grad(), region:
                history, final_rewards = rollout(args, model, start, count, pools, stream, summary,
                                                 pipeline=pipeline)
        else:
            width, emb = input_spec(model)
            envs = []
            states = []
            history = []
            for i in range(count):
                if stream:
                    env = LoggedEnv(args.p1, args.p2, StringIO())
                    env.game_number = start + i
                else:
                    env = ShadowverseEnv(args.p1, args.p2)
                envs.append(env)
                states.append(env.reset(args.seed + start + i))

            with torch.no_grad():
                while True:
                    ids, rows = [], []
                    for i, env in enumerate(envs):
                        state = states[i]
                        while not state.done and len(state.actions) == 1:
                            state = env.step(0)
                        states[i] = state
                        if not state.done:
                            ids.append(i)
                            ctx, moves = input_parts(state, width=width, raw_ids=emb)
                            rows.append(compact_rows.CompactRow(ctx.numpy(), moves.numpy()))
                    if not ids:
                        break
                    dist = distribution(model, rows, device)
                    choices = dist.sample().tolist()
                    entropy = dist.entropy().tolist() if stream else None
                    for j, (i, row, choice) in enumerate(zip(ids, rows, choices)):
                        history.append((row, i, states[i].player, choice))
                        if stream:
                            envs[i].add_entropy(entropy[j], len(row))
                        states[i] = envs[i].step(choice)
                    del dist

            final_rewards = [state.rewards for state in states]
        mean_entropy = None
        trajectory = None
        algorithm = getattr(args, "algorithm", "reinforce")
        if history and _needs_history(args):
            from wb.training.trajectory import Trajectory
            trajectory = Trajectory(args, model, history, final_rewards, max_rows)
        lethal_loss = search_loss = None
        epochs = args.ppo_epochs if algorithm == "ppo" else 1
        for epoch in range(epochs):
            if epoch:
                optimizer.zero_grad(set_to_none=True)
            if pipeline is not None:
                if history:
                    raise RuntimeError("未処理の学習履歴があります")
                with capture.region("WB backward join") if capture else nullcontext():
                    batch_entropy_count, peak_rows = pipeline.finish()
                vram.rows = max(vram.rows, peak_rows)
                has_decisions = bool(pipeline.tasks)
            elif trajectory is not None and algorithm != "reinforce":
                # Update the entropy controller once using the initial policy.
                batch_entropy_count, peak_rows = trajectory.backward(
                    model, count, used_entropy_coef, batch_entropy_sum if not epoch else None)
                vram.rows = max(vram.rows, peak_rows)
                has_decisions = True
            else:
                batch_entropy_count = 0
                for decisions in _chunks(history, args.train_chunk, max_rows):
                    num_entropy, num_rows = _backward_chunk(
                        model, device, decisions, final_rewards, count,
                        entropy_enabled, used_entropy_coef, batch_entropy_sum,
                    )
                    batch_entropy_count += num_entropy
                    vram.rows = max(vram.rows, num_rows)
                has_decisions = bool(history)
            if not has_decisions:
                break
            if search_teacher is not None:
                search_loss = search_teacher.loss(model, device, args.search_batch, args.seed, updates)
                (args.search_coef * search_loss).backward()
            if teacher is not None:
                lethal_loss = teacher.loss(model, device, args.lethal_batch, args.seed, updates)
                (args.lethal_coef * lethal_loss).backward()
            if clip_stats:
                clip_stats.record(model)
            # 方策の勾配クリッピング
            torch.nn.utils.clip_grad_norm_(
                policy_parameters(model),
                max_norm=args.policy_clip,
                error_if_nonfinite=True,
            )
            # 価値関数の勾配クリッピング
            if hasattr(model, "value_net"):
                torch.nn.utils.clip_grad_norm_(
                    model.value_net.parameters(),
                    max_norm=args.value_clip,
                    error_if_nonfinite=True,
                )
            optimizer.step()
            updates += 1
        if trajectory is not None:
            trajectory.write(start + count, updates, perf_counter() - begin)
        # バッチ全体の平均正規化エントロピー
        if entropy_enabled and batch_entropy_count > 0:
            mean_entropy = (
                batch_entropy_sum.item()
                / batch_entropy_count
            )
            # エントロピー係数の自動調整
            if adaptive_entropy:
                error = target_entropy - mean_entropy
                # 対数空間で係数を更新する。
                log_coef = (
                    math.log(entropy_coef)
                    + entropy_lr * error
                )
                # 係数を指定範囲内に制限する。
                log_coef = max(
                    math.log(entropy_min),
                    min(
                        math.log(entropy_max),
                        log_coef,
                    ),
                )
                entropy_coef = math.exp(log_coef)

        if stream:
            for env in ([] if pools else envs):
                log, stats = game_log(env)
                stream.write(log)
                merge_stats(summary, stats)
            for _ in range(count):
                summary.record_episode_time((perf_counter() - begin) / count)
            stream.flush()
        #print(f"{start + count}/{args.games} 局、{(start + count)/(perf_counter()-started):.2f} 局/秒", flush=True)

        if capture:
            capture.finish(local_step, count)
        if checkpoint is not None:
            checkpoint.advance(start + count, entropy_coef, updates, start + count == args.games)
        speed = (
                (start + count - offset)
                / (perf_counter() - started)
        )
        message = (
            f"{start + count}/{args.games} 局、"
            f"{speed:.2f} 局/秒"
        )
        if pipeline is not None:
            message += f" | 先行逆伝播={pipeline.early_games}/{count}局"
        if trajectory is not None and trajectory.metrics["epochs"]:
            last = trajectory.metrics["epochs"][-1]
            message += f" | PPO KL={last['approx_kl']:.5f} clip={last['clip_fraction']:.2%}"
        if search_loss is not None:
            message += f" | search_weighted_nll={search_loss.item():.4f}"
        if lethal_loss is not None:
            message += f" | lethal_nll={lethal_loss.item():.4f}"
        if mean_entropy is not None:
            message += (
                f" | H_norm={mean_entropy:.4f}"
                f" | beta={used_entropy_coef:.6f}"
            )
            if adaptive_entropy:
                message += (
                    f" | target={target_entropy:.3f}"
                    f" | next_beta={entropy_coef:.6f}"
                )
        message += vram.report(updates, start, start + count,
                               start + count == args.games, model)
        print(message, flush=True)
