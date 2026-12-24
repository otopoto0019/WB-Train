from concurrent.futures import ProcessPoolExecutor
from io import StringIO
from multiprocessing import get_context
from time import perf_counter

import torch
from wb.training.gradient import clip_model_gradients

from wb.environment.native_env import Environment as ShadowverseEnv, TrainingLog as LoggedEnv
from wb.training.episode import play_episode, episode_steps
import cProfile
from pathlib import Path


# ログの平均を正しく計算するため、各局の合計値と件数を親で合算する。
TOTALS = (
    "completed", "turn_total", "entropy_total",
    "normalized_entropy_total", "entropy_count",
)
PAIRS = ("hp_total", "rights_used", "rights_available")


def init_worker(model, buffer, p1, p2, logging):
    """子プロセスの起動時に1回だけ実行する。"""
    global policy, gradients, decks, plain_env

    # 8プロセスがそれぞれ多数のCPUスレッドを作ることを防ぐ。
    torch.set_num_threads(1)
    policy = model
    gradients = buffer
    decks = (p1, p2)

    # ログを取らない場合、環境を毎局作り直さず reset() して使う。
    plain_env = None if logging else ShadowverseEnv(p1, p2)


def one_game(task):
    """1局の実時間を測り、指定された局だけ関数別の明細も保存する。"""
    number, seed, measure, profile_path = task

    if not measure:
        # 通常学習ではプロファイラを起動しない。
        return _one_game((number, seed)), None

    started = perf_counter()

    if profile_path is None:
        result = _one_game((number, seed))
    else:
        # 子プロセスの中で起動するので、対戦・モデル・逆伝播まで測れる。
        profiler = cProfile.Profile()
        result = profiler.runcall(_one_game, (number, seed))
        profiler.dump_stats(profile_path)

    return result, perf_counter() - started



def _one_game(task):
    """子プロセスで1局を実行し、その局の勾配を共有メモリに書く。"""
    number, seed = task

    # ゲーム内の乱数に加え、モデルの行動サンプリングも局ごとに決める。
    torch.manual_seed(seed)

    env = plain_env
    if env is None:
        # 各局は自分専用の文字列にログを書く。ファイルへの書き込みは親が行う。
        env = LoggedEnv(*decks, StringIO())
        env.game_number = number - 1

    winner, loss = play_episode(env, policy, seed)

    # 同じバッチ内では、各局が必ず別の行に書く。
    row = gradients[(number - 1) % len(gradients)]
    row.zero_()

    if loss is not None:
        # 子では optimizer.step() を呼ばない。
        # 現在のモデルに対する、この1局分の勾配だけを求める。
        parts = torch.autograd.grad(loss, tuple(policy.parameters()))
        row.copy_(torch.cat([g.reshape(-1) for g in parts]))

    log = ""
    stats = None
    if plain_env is None:
        log = env.stream.getvalue()

        # 集計機能付きの LoggedEnv では、未使用PPやエントロピーも引き継ぐ。
        if hasattr(env, "pp_stats"):
            values = {key: getattr(env, key) for key in TOTALS + PAIRS}
            stats = (values, dict(env.pp_stats))

    return winner, loss is not None, log, stats


def batched_games(task):
    """独立した局を進め、全局の合法手を一度の forward で採点する。"""
    slot, first, seeds = task
    torch.manual_seed(seeds[0])
    envs = []
    active = {}
    scores = {}
    results = [None] * len(seeds)
    losses = []
    for index, seed in enumerate(seeds):
        if plain_env is None:
            env = LoggedEnv(*decks, StringIO())
            env.game_number = first + index - 1
        else:
            env = ShadowverseEnv(*decks)
        envs.append(env)
        # entropyを引数に追加予定
        active[index] = episode_steps(env, policy, seed)

    while active:
        rows = {}
        for index, episode in list(active.items()):
            try:
                rows[index] = episode.send(scores.pop(index, None))
            except StopIteration as finished:
                winner, loss = finished.value
                if loss is not None:
                    losses.append(loss)
                results[index] = winner
                del active[index]
        if rows:
            if getattr(policy, "hierarchical", False):
                flat = torch.cat([policy(row) for row in rows.values()])
            else:
                flat = policy(torch.cat(list(rows.values())))
            scores = dict(zip(rows, flat.split([len(r) for r in rows.values()])))

    row = gradients[slot]
    row.zero_()
    if losses:
        parts = torch.autograd.grad(torch.stack(losses).sum(), tuple(policy.parameters()))
        row.copy_(torch.cat([g.reshape(-1) for g in parts]))
    output = []
    for env, winner in zip(envs, results):
        if plain_env is None:
            stats = ({k: getattr(env, k) for k in TOTALS + PAIRS}, dict(env.pp_stats))
            output.append((winner, env.stream.getvalue(), stats))
        else:
            output.append((winner, "", None))
    return output, bool(losses)


def timed_batch(task):
    args, measure, path = task
    started = perf_counter()
    if path:
        profiler = cProfile.Profile()
        result = profiler.runcall(batched_games, args)
        profiler.dump_stats(path)
    else:
        result = batched_games(args)
    return result, perf_counter() - started if measure else None


def merge_stats(env, stats):
    """1局分のログ集計を、親が持つ全対局の集計に加える。"""
    values, pp = stats

    for key in TOTALS:
        setattr(env, key, getattr(env, key) + values[key])

    for key in PAIRS:
        for i, value in enumerate(values[key]):
            getattr(env, key)[i] += value

    for key, (total, count) in pp.items():
        env.pp_stats[key][0] += total
        env.pp_stats[key][1] += count


def train_parallel(args, model, optimizer, env, stream, clip_stats=None):
    group = getattr(args, "batch_size", 1)
    workers = min(args.workers, (args.games + group - 1) // group)
    capacity = workers * group

    # CPU上のモデルを全プロセスで共有する。
    # 子が対戦している間、親は重みを書き換えない。
    model.share_memory()
    params = tuple(model.parameters())
    sizes = [p.numel() for p in params]

    # 1行が1局分の勾配。次のバッチでも同じメモリを再利用する。
    buffer = model.net[0].weight.new_zeros(workers, sum(sizes))
    buffer.share_memory_()

    started = perf_counter()

    measure = getattr(args, "profile", False)
    profile_dir = None
    measured_batches = 0
    batch_seconds = 0.0
    worker_seconds = 0.0
    slowest_seconds = 0.0
    update_seconds = 0.0

    if measure:
        from tempfile import mkdtemp

        # 実行ごとに別フォルダーを作り、前回の測定と混ざらないようにする。
        profile_dir = Path(mkdtemp(prefix="sv-profile-", dir=".")).resolve()
        print(f"プロファイル保存先: {profile_dir}", flush=True)

    # Windowsでも使える spawn を指定。プロセスは学習終了まで再利用する。
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=get_context("spawn"),
        initializer=init_worker,
        initargs=(model, buffer, args.p1, args.p2, stream is not None),
    ) as pool:
        for start in range(0, args.games, capacity):
            # 例: 全10局・8並列なら、8局と2局に分ける。
            count = min(capacity, args.games - start)
            """tasks = [
                (i + 1, args.seed + i)
                for i in range(start, start + count)
            ]"""
            # 最初の2バッチは起動・初回処理の影響があるので集計外。
            # 続く2バッチだけ関数別に測定し、その後は軽い時計計測だけ行う。
            batch_no = start // capacity
            detailed = measure and batch_no in (2, 3)
            tasks = []

            for slot, i in enumerate(range(start, start + count, group)):
                path = str(profile_dir / f"game-{i + 1}.prof") if detailed else None
                if group == 1:
                    tasks.append((i + 1, args.seed + i, measure, path))
                else:
                    stop = min(i + group, start + count)
                    seeds = range(args.seed + i, args.seed + stop)
                    tasks.append(((slot, i + 1, seeds), measure, path))

            durations = []
            batch_start = perf_counter()
            has_gradient = False
            number = start
            worker_fn = one_game if group == 1 else timed_batch
            for result, seconds in pool.map(worker_fn, tasks):
                if seconds is not None:
                    durations.append(seconds)
                if group == 1:
                    winner, valid, log, stats = result
                    games = [(winner, log, stats)]
                else:
                    games, valid = result
                has_gradient |= valid
                for winner, log, stats in games:
                    number += 1
                    if stream is not None:
                        stream.write(log)
                        if stats is not None:
                            merge_stats(env, stats)
                    print(f"{number}/{args.games} 局目 勝者=P{winner + 1}")

            update_start = perf_counter()
            # ここに来た時点で、このバッチの全局が終了している。
            if has_gradient:
                optimizer.zero_grad(set_to_none=True)

                # 最終バッチが端数なら、実際に行った局数だけで平均する。
                mean_gradient = buffer[:len(tasks)].sum(0) / count
                for p, g in zip(params, mean_gradient.split(sizes)):
                    p.grad = g.view_as(p)

                """torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()"""
                """# この時点で各 p.grad には、6局分を平均した勾配が入っている。
                # 子プロセス内で測ったノルムの平均とは値が異なる。
                if clip_stats is not None:
                    clip_stats.record(model)

                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()"""
                # 統計はクリップ前に記録する
                if clip_stats is not None:
                    clip_stats.record(model)

                # 方策（Embeddingを含む）と価値は別々にクリップする。
                clip_model_gradients(model, max_norm=1.0)

                optimizer.step()

            if stream is not None:
                stream.flush()
                if hasattr(env, "record_episode_time"):
                    # 並列時は「バッチの実経過時間 ÷ 局数」を記録する。
                    seconds_per_game = (perf_counter() - batch_start) / count
                    for _ in range(count):
                        env.record_episode_time(seconds_per_game)

            # 詳細プロファイルを取った局は計測負荷が高いので、
            # 速度・待ち時間の集計には使わない。端数バッチも除く。
            if measure and batch_no >= 4 and count == capacity:
                now = perf_counter()
                measured_batches += 1
                batch_seconds += now - batch_start
                worker_seconds += sum(durations)
                slowest_seconds += max(durations)
                update_seconds += now - update_start

    elapsed = perf_counter() - started
    print(f"学習全体 {elapsed:.1f}秒、{args.games / elapsed:.2f} 局/秒")

    if measure and measured_batches:
        games = measured_batches * capacity
        utilization = worker_seconds / (workers * batch_seconds)

        print("\n--- 起動・詳細計測を除いた並列学習 ---")
        print(f"計測対象: {games}局 / {measured_batches}バッチ")
        print(f"定常速度: {games / batch_seconds:.2f} 局/秒")
        print(f"子での平均1局: {1000 * worker_seconds / games:.1f} ms")
        print(f"バッチ内の最遅ワーカー平均: "
              f"{1000 * slowest_seconds / measured_batches:.1f} ms")
        print(f"子が対局処理中だった時間の割合: {utilization:.1%}")
        print(f"親の更新・末尾ログ処理: {update_seconds / batch_seconds:.1%}")
