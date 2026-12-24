"""複数局の採点をまとめ、終局後に小分けで勾配を計算する。"""
import csv
import gc
import time
import math
import os
from threading import BoundedSemaphore
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from io import StringIO
from itertools import accumulate
from multiprocessing import get_context
from time import perf_counter

import torch
import compact_rows
from torch.distributions import Categorical
from torch.nn.utils.rnn import pad_sequence

import rollout_workers
from parallel_train import TOTALS, PAIRS, merge_stats
from native_env import Environment as ShadowverseEnv, TrainingLog as LoggedEnv
from train_policy import input_parts
from split_logits import split_logits


def group_metadata(scores, sizes, count=None):
    lengths = torch.as_tensor(sizes, device=scores.device, dtype=torch.long)
    offsets = lengths.cumsum(0) - lengths
    groups = torch.repeat_interleave(torch.arange(len(sizes), device=scores.device),
                                     lengths, output_size=scores.shape[0] if count is None else count)
    return offsets, lengths, groups


def flat_log_probs(scores, sizes, choices, metadata=None):
    # 各局面の候補を連続して並べてある。選択手の番号は局面内で0始まり。
    offsets, lengths, groups = metadata or group_metadata(scores, sizes)
    maxima = scores.new_full((len(sizes),), -float("inf"))
    maxima.scatter_reduce_(0, groups, scores.detach(), reduce="amax")
    shifted = scores - maxima[groups]
    sums = scores.new_zeros(len(sizes)).scatter_add_(0, groups, shifted.exp())
    return shifted[offsets + choices] - sums.log()


def flat_log_probs_and_entropy(scores, sizes, choices, metadata=None):
    """
    パディングなしで以下を同時に計算する。

    log_probs:
        選択した行動の対数確率

    entropy:
        各局面のエントロピー

    normalized_entropy:
        各局面の正規化エントロピー
    """

    offsets, lengths, groups = metadata or group_metadata(scores, sizes)
    maxima = scores.new_full(
        (len(sizes),),
        -float("inf"),
    )

    maxima.scatter_reduce_(
        0,
        groups,
        scores.detach(),
        reduce="amax",
    )

    shifted = scores - maxima[groups]

    exp_scores = shifted.exp()

    # 局面ごとに exp(score) の総和を求める。
    sums = scores.new_zeros(len(sizes)).scatter_add_(
        0,
        groups,
        exp_scores,
    )

    log_sums = sums.log()

    # 全合法手の対数確率
    all_log_probs = shifted - log_sums[groups]

    # 全合法手の選択確率
    probs = exp_scores / sums[groups]

    # 実際に選択された行動の対数確率
    log_probs = all_log_probs[offsets + choices]

    # H = -Σ p log(p)
    entropy = scores.new_zeros(len(sizes)).scatter_add_(
        0,
        groups,
        -(probs * all_log_probs),
    )

    # H_norm = H / log(N)
    # 合法手が1種類の場合はエントロピーを0とする。
    max_entropy = lengths.clamp_min(2).to(
        dtype=scores.dtype
    ).log()

    normalized_entropy = entropy / max_entropy

    return log_probs, entropy, normalized_entropy


class FlatPolicyLoss(torch.autograd.Function):
    """First-order learner loss. Advantages are detached training targets."""
    @staticmethod
    def forward(ctx, scores, offsets, lengths, groups, choices, advantage, coef):
        maxima = scores.new_full(lengths.shape, -float("inf"))
        maxima.scatter_reduce_(0, groups, scores, reduce="amax")
        shifted = scores - maxima[groups]
        weights = shifted.exp()
        sums = scores.new_zeros(lengths.shape).scatter_add_(0, groups, weights)
        probs = weights / sums[groups]
        selected = offsets + choices
        logs = sums.log()
        loss = ((logs - shifted[selected]) * advantage).sum()
        normalized = scores.new_zeros(())
        if coef:
            logp = shifted - logs[groups]
            entropy = scores.new_zeros(lengths.shape).scatter_add_(0, groups, -probs * logp)
            scale = lengths.clamp_min(2).to(scores.dtype).log()
            normalized = (entropy / scale).sum()
            loss = loss - coef * normalized
            # d(-H)/dz = p * (log p + H). Combine with policy gradient.
            factor = torch.addcmul(advantage[groups], logp + entropy[groups], (coef / scale)[groups])
        else:
            factor = advantage[groups]
        grad = (probs * factor).scatter_add_(0, selected, -advantage)
        ctx.save_for_backward(grad)
        ctx.mark_non_differentiable(normalized)
        return loss, normalized

    @staticmethod
    def backward(ctx, upstream, unused):
        return upstream * ctx.saved_tensors[0], None, None, None, None, None, None


class TrainingScores:
    """
    パディングなしで方策勾配と
    エントロピー正則化を計算する。
    """

    def __init__(self, scores, sizes, metadata=None):
        self.metadata = metadata
        self.scores = scores
        self.sizes = sizes

    def log_prob(self, choices):
        # 従来の高速計算
        return flat_log_probs(
            self.scores,
            self.sizes,
            choices, self.metadata,
        )

    def log_prob_and_entropy(self, choices):
        # エントロピー正則化を使用する場合
        return flat_log_probs_and_entropy(
            self.scores,
            self.sizes,
            choices, self.metadata,
        )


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
    embedding = hasattr(model, "card_embedding")
    width = model.input_width if embedding else model.net[0].in_features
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
                    summary.entropy_total += h
                    summary.normalized_entropy_total += h / math.log(len(row))
                    summary.entropy_count += 1
            commands = {}
            for row, (w, number, seat), choice in zip(rows, metadata, choices):
                history.append((row, number - start, seat, choice))
                commands.setdefault(w, {})[number] = choice
            pending = {w: pools[w].submit(rollout_workers.advance, moves)
                       for w, moves in commands.items()}
        if pipeline is not None:
            pipeline.consume(history, ended)
    rewards = []
    for number in range(start, start + count):
        reward, log, stats = results[number]
        rewards.append(reward)
        if stream:
            stream.write(log)
            merge_stats(summary, stats)
    return history, rewards


def _setting(key, default):
    value = int(os.environ.get(key, str(default)))
    if value < 0:
        raise ValueError(f"{key} は0以上で指定してください")
    return value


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


class _Monitor:
    """バッチ終了後の同じ位置で測定し、CPU上の数値だけを書き出す。"""
    def __init__(self, args, device):
        from pathlib import Path
        from tempfile import mkdtemp

        self.device = device
        self.cuda = device.type == "cuda"
        self.interval = _setting("WB_VRAM_EVERY", 4)
        self.trim = _setting("WB_TRIM_MIB", 1536)
        self.probe = _setting("WB_PROBE_GAMES", 8192)
        self.save = _setting("WB_SAVE_GAMES", 100000)
        self.rows = self.retries = self.games = 0
        self.directory = None
        self.csv = None
        if hasattr(args, "output") and (self.interval or self.save):
            path = Path(args.output)
            path.parent.mkdir(exist_ok=True, parents=True)
            self.directory = Path(mkdtemp(prefix=path.stem + "_run_", dir=path.parent))
            self.csv = self.directory / "memory.csv"
            print(f"計測・中間保存先 {self.directory}   PID={os.getpid()}", flush=True)
        if self.interval and self.cuda:
            torch.cuda.reset_peak_memory_stats(device)
            self.retries = torch.cuda.memory_stats(device).get("num_alloc_retries", 0)
        self.at = perf_counter()

    @staticmethod
    def crossed(prev, games, interval):
        return interval > 0 and games // interval > prev // interval

    def checkpoint(self, model, games):
        # 既存の --load / compare.py と同じ形式。書きかけのファイルは公開しない。
        from train_policy import save_policy
        width = model.input_width if hasattr(model, "card_embedding") else model.net[0].in_features
        dest = self.directory / f"weights_{games:08d}.pt"
        temp = dest.with_suffix(".part")
        try:
            save_policy(model, width, temp)
            os.replace(temp, dest)
        except (OSError, RuntimeError) as exc:
            print(f"警告: 中間保存に失敗 {dest} {exc}", flush=True)
        else:
            print(f"中間保存 {dest}", flush=True)

    def report(self, step, prev, games, last, model):
        if self.directory and self.crossed(prev, games, self.save) and not last:
            self.checkpoint(model, games)
        probe = self.cuda and self.crossed(prev, games, self.probe)
        if not self.interval or (step != 1 and step % self.interval and not probe and not last):
            return ""
        now = perf_counter()
        speed = (games - self.games) / max(1e-9, now - self.at)
        self.at, self.games = now, games
        data = dict(time_local=time.strftime("%Y-%m-%d %H:%M:%S"), pid=os.getpid(),
                    games=games, updates=step, recent_games_s=round(speed, 3),
                    max_rows=self.rows)
        msg = f" | 直近={speed:.2f} 局/秒"
        self.rows = 0
        if self.cuda:
            dev = self.device
            mib = 1024 ** 2
            stats = torch.cuda.memory_stats(dev)
            live = torch.cuda.memory_allocated(dev) / mib
            reserved = torch.cuda.memory_reserved(dev) / mib
            peak = torch.cuda.max_memory_allocated(dev) / mib
            split = stats.get("inactive_split_bytes.all.current", 0) / mib
            retries = stats.get("num_alloc_retries", 0)
            data.update(allocated_MiB=round(live, 3), reserved_MiB=round(reserved, 3),
                        peak_MiB=round(peak, 3), split_MiB=round(split, 3),
                        live_blocks=stats.get("allocation.all.current", ""),
                        retries=retries-self.retries, after_gc_MiB="", after_trim_MiB="")
            msg += (f" | VRAM pid={os.getpid()} games={games} MiB allocated={live:.3f}"
                    f" reserved={reserved:.1f} peak={peak:.1f} split={split:.1f}"
                    f" retries={retries-self.retries} max_rows={data['max_rows']}")
            if probe:
                gc.collect()
                data["after_gc_MiB"] = round(torch.cuda.memory_allocated(dev) / mib, 3)
                msg += f" after_gc={data['after_gc_MiB']}"
            if probe or (self.trim and reserved - live >= self.trim):
                with torch.cuda.device(dev):
                    torch.cuda.empty_cache()
                data["after_trim_MiB"] = round(torch.cuda.memory_reserved(dev) / mib, 3)
                msg += f" after_trim={data['after_trim_MiB']}"
            torch.cuda.reset_peak_memory_stats(dev)
            self.retries = retries
        if self.csv is not None:
            try:
                with self.csv.open("a", encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(data))
                    if f.tell() == 0:
                        writer.writeheader()
                    writer.writerow(data)
            except OSError as exc:
                print(f"警告: CSV書き込み失敗 {self.csv} {exc}", flush=True)
        return msg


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
    contexts = None
    reward_values = [final_rewards[i][s] for i, s in zip(games, seats)]
    packed_targets = False
    if isinstance(rows[0], compact_rows.CompactRow):
        sizes = [len(r) for r in rows]
        compact = getattr(model, "hierarchical", False) and any(r.layout for r in rows)
        share = (not compact and os.getenv("WB_SHARE_FUSION") == "1"
                 and any(r.layout for r in rows) and model.card_embedding.embedding_dim == 8)
        packed_targets = torch.device(device).type == "cuda"
        if packed_targets:
            contexts, moves, lengths, choices_tensor, rewards = compact_rows.tensors(
                rows, device, compact or share, (sizes, choices, reward_values), prepared)
        else:
            contexts, moves = compact_rows.tensors(rows, device, compact=compact or share)
            lengths = sizes
        if compact:
            from split_logits import _project
            from fusion_policy import CompactDistribution
            with training_precision(device):
                logits = _project(model, contexts, moves, [len(r.moves) for r in rows], None)
            dist = CompactDistribution(logits.float(), rows, choices)
        else:
            metadata = group_metadata(moves, lengths, sum(sizes))
            with training_precision(device):
                if share:
                    from split_logits import _project
                    logits = _project(model, contexts, moves, sizes, metadata[2],
                                      [r.layout for r in rows]).float()
                else:
                    logits = split_logits(model, contexts, moves, sizes, groups=metadata[2]).float()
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
            values = model.value_net(contexts.to(device)).flatten().float()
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


def _overlap_enabled(args, model):
    mode = _setting("WB_OVERLAP", 1)
    if mode not in (0, 1):
        raise ValueError("WB_OVERLAP は 0 または 1 を指定してください")
    return bool(mode and next(model.parameters()).is_cuda and min(args.games, args.batch_size) > 1)


class _BatchBackward:
    """One writer for gradients. Only complete games cross the thread boundary."""

    def __init__(self, executor, cuda_stream, model, count, limit, max_rows, coef, entropy_sum, prep=None):
        self.prep = prep
        self.slots = BoundedSemaphore(2)
        self.executor = executor
        self.stream = cuda_stream
        self.model = model
        self.count = count
        self.limit = limit
        self.max_rows = max_rows
        self.coef = coef
        self.entropy_sum = entropy_sum
        self.games = {i: [] for i in range(count)}
        self.tasks = []
        self.early_games = 0
        if self.stream is not None:
            # The preceding optimizer step and this batch's zero scalar must be visible.
            self.stream.wait_stream(torch.cuda.current_stream(entropy_sum.device))

    def consume(self, history, ended):
        """Move this round's learner decisions into per-game buffers."""
        for decision in history:
            self.games[decision[1]].append(decision)
        history.clear()
        ready, rewards = [], {}
        for index, reward in ended:
            decisions = self.games.pop(index)
            if not decisions:
                continue
            ready.extend(decisions)
            rewards[index] = reward
        if not ready:
            return
        if self.games:
            self.early_games += len(rewards)
        if (self.prep is None or not isinstance(ready[0][0], compact_rows.CompactRow)
                or getattr(self.model, "hierarchical", False) or os.getenv("WB_SHARE_FUSION") == "1"):
            self.tasks.append(self.executor.submit(self._backward, ready, rewards))
            return
        for chunk in _chunks(ready, self.limit, self.max_rows):
            # Never block rollout collection or queue unbounded pinned storage.
            if self.slots.acquire(blocking=False):
                pending = self.prep.submit(_prepare_flat, chunk, rewards)
                self.tasks.append(self.executor.submit(self._consume_prepared, chunk, rewards, pending))
            else:
                self.tasks.append(self.executor.submit(self._backward, chunk, rewards))

    @torch.enable_grad()
    def _consume_prepared(self, chunk, rewards, pending):
        try:
            with torch.cuda.stream(self.stream):
                return _backward_chunk(self.model, self.entropy_sum.device, chunk, rewards,
                                       self.count, self.coef > 0, self.coef, self.entropy_sum,
                                       pending.result())
        finally:
            self.slots.release()

    @torch.enable_grad()
    def _backward(self, ready, rewards):
        entropy_count = peak_rows = 0
        with torch.cuda.stream(self.stream):
            for chunk in _chunks(ready, self.limit, self.max_rows):
                n, rows = _backward_chunk(
                    self.model, self.entropy_sum.device, chunk, rewards, self.count,
                    self.coef > 0, self.coef, self.entropy_sum,
                )
                entropy_count += n
                peak_rows = max(peak_rows, rows)
        return entropy_count, peak_rows

    def finish(self):
        if self.games:
            raise RuntimeError("終局していない対局があります")
        results = [task.result() for task in self.tasks]
        if self.stream is not None:
            # Clip and update on the caller stream. Keep side-stream gradient
            # storage alive until that stream is finished using it.
            caller = torch.cuda.current_stream(self.entropy_sum.device)
            caller.wait_stream(self.stream)
            for param in self.model.parameters():
                if param.grad is not None:
                    param.grad.record_stream(caller)
        return sum(n for n, _ in results), max((rows for _, rows in results), default=0)


def _train(args, model, optimizer, summary, stream, clip_stats, pools, *, rollout=None):
    with ExitStack() as stack:
        executor = backward_stream = prep = None
        if pools and _overlap_enabled(args, model):
            backward_stream = torch.cuda.Stream(device=next(model.parameters()).device)
            stack.callback(backward_stream.synchronize)
            if _setting("WB_PREFETCH", 0):
                prep = stack.enter_context(ThreadPoolExecutor(1, thread_name_prefix="batch-pack"))
            executor = stack.enter_context(ThreadPoolExecutor(1, thread_name_prefix="batch-backward"))
            print("同一バッチ内で CPU 対局と GPU 逆伝播を並行実行")
        capture = None
        updates = _setting("WB_CUDA_PROFILE", 0)
        if updates:
            from cuda_profile import Capture
            capture = Capture(next(model.parameters()).device, args.output,
                              _setting("WB_CUDA_WARMUP", 2), updates,
                              math.ceil(args.games/args.batch_size))
            stack.callback(capture.close)
        _train_loop(args, model, optimizer, summary, stream, clip_stats, pools,
                    rollout, executor, backward_stream, capture, prep)


def _train_loop(args, model, optimizer, summary, stream, clip_stats, pools,
                rollout, executor, backward_stream, capture, prep=None):
    if rollout is None:
        rollout = parallel_rollout
    device = next(model.parameters()).device
    max_rows = _setting("WB_MAX_ROWS", 0)
    vram = _Monitor(args, device)
    if vram.interval or max_rows:
        print(f"VRAM 計測間隔={vram.interval}更新, 学習候補行上限={max_rows or 'なし'}, "
              f"定期診断={vram.probe}局, 中間保存={vram.save}局, 追加の解放閾値={vram.trim or 'なし'} MiB")
    started = perf_counter()

    # エントロピー正則化の初期設定
    entropy_coef = args.entropy_coef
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

    for start in range(0, args.games, args.batch_size):
        if capture:
            capture.begin(start // args.batch_size)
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
                            emb = hasattr(model, "card_embedding")
                            width = model.input_width if emb else model.net[0].in_features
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
                            envs[i].entropy_total += entropy[j]
                            envs[i].normalized_entropy_total += entropy[j] / math.log(len(row))
                            envs[i].entropy_count += 1
                        states[i] = envs[i].step(choice)
                    del dist

            final_rewards = [state.rewards for state in states]
        mean_entropy = None
        if pipeline is not None:
            if history:
                raise RuntimeError("未処理の学習履歴があります")
            with capture.region("WB backward join") if capture else nullcontext():
                batch_entropy_count, peak_rows = pipeline.finish()
            vram.rows = max(vram.rows, peak_rows)
            has_decisions = bool(pipeline.tasks)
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
        if has_decisions:
            if clip_stats:
                clip_stats.record(model)
            # 方策ネットワークのパラメータ
            policy_params = list(
                model.net.parameters()
            )
            # Card Embeddingもクリッピング対象に含める
            if hasattr(model, "card_embedding"):
                policy_params.extend(
                    model.card_embedding.parameters()
                )
            # 重複したパラメータを除外
            policy_params = list({id(p): p for p in policy_params}.values())
            # 方策の勾配クリッピング
            torch.nn.utils.clip_grad_norm_(
                policy_params,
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
                stream.write(env.stream.getvalue())
                stats = {k: getattr(env, k) for k in TOTALS + PAIRS}
                merge_stats(summary, (stats, dict(env.pp_stats)))
            for _ in range(count):
                summary.record_episode_time((perf_counter() - begin) / count)
            stream.flush()
        #print(f"{start + count}/{args.games} 局、{(start + count)/(perf_counter()-started):.2f} 局/秒", flush=True)

        if capture:
            capture.finish(start // args.batch_size, count)
        speed = (
                (start + count)
                / (perf_counter() - started)
        )
        message = (
            f"{start + count}/{args.games} 局、"
            f"{speed:.2f} 局/秒"
        )
        if pipeline is not None:
            message += f" | 先行逆伝播={pipeline.early_games}/{count}局"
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
        message += vram.report(start // args.batch_size + 1, start, start + count,
                               start + count == args.games, model)
        print(message, flush=True)
