"""Shared CPU-only utilities for synchronous rollout jobs."""
import os
from concurrent.futures import as_completed
from functools import lru_cache
from itertools import zip_longest

import wb.rollout.replay as compact_rows
from wb.game.catalog import deck
from wb.monitoring.play_log import merge_stats


def job_count(args, count):
    requested = getattr(args, "rollout_jobs", 0)
    if requested < 0:
        raise ValueError("--rollout-jobs must be nonnegative")
    # One worker still needs two jobs to return any games before batch end.
    if not requested and args.workers == 1 and getattr(args, "device", None) == "cuda":
        if int(os.getenv("WB_OVERLAP", "1")) == 1:
            requested = 2
    return min(count, max(args.workers, requested))


def _history(batches, start, matches):
    """Interleave rounds by job and retain only actions taken by the learner."""
    history = []
    for group in zip_longest(*batches):
        for part in group:
            if part is None:
                continue
            decisions, packed, choices = part
            rows = compact_rows.views(packed, [d[2] for d in decisions])
            for row, decision, choice in zip(rows, decisions, choices):
                number, seat = decision[:2]
                if len(decision) > 3:
                    row.layout = decision[3]
                if len(decision) > 4:
                    row.logp = decision[4]
                index = number - start
                if matches is not None:
                    opponent, learner = matches[index]
                    if opponent >= 0 and seat != learner:
                        raise RuntimeError("固定側の行動が学習履歴に混入しました")
                history.append((row, index, seat, choice))
    return history


def collect_jobs(pool, fn, start, count, args, logging, matches=None, *, pipeline=None):
    """Send completed jobs to backward immediately, or return ordered history."""
    n = job_count(args, count)
    buffer = getattr(pool, "transfer", None)
    if buffer is not None and len(buffer) < n:
        raise ValueError("every pending job needs its own transfer slot")
    jobs = []
    for i in range(n):
        lo, hi = count*i//n, count*(i+1)//n
        sub = start + hi if matches is None else matches[lo:hi]
        # More distinct opponents mean more separate forwards per step.
        groups = 0 if matches is None else len({opp for opp, _ in sub if opp >= 0})
        jobs.append((hi-lo, groups, i, start+lo, sub))
    jobs.sort(key=lambda job: (-job[0], -job[1]))
    pending = {pool.submit(fn, first, sub, args, logging, i): i
               for _, _, i, first, sub in jobs}
    batches, results = [None]*n, {}
    for job in as_completed(pending):
        slot = pending[job]
        rounds, finished = compact_rows.receive(job.result(), buffer, slot)
        if pipeline is None:
            batches[slot] = rounds
        else:
            # Each job owns its transfer slot until the batch update. The next
            # collect_jobs call cannot overwrite a view during backward.
            history = _history([rounds], start, matches)
            pipeline.consume(history, [(number-start, reward) for number, reward, _, _ in finished])
        for number, reward, log, stats in finished:
            results[number] = reward, log, stats
    return (_history(batches, start, matches) if pipeline is None else []), results


@lru_cache(16)
def _read_deck(path, stamp, size, inode):
    return tuple(deck(path, False))


def decks(p1, p2):
    # One filesystem check per distinct file and job, no mutable shared decks.
    def get(path):
        from wb.paths import deck_path
        path = deck_path(path).absolute()
        st = path.stat()
        return _read_deck(path, st.st_mtime_ns, st.st_size, st.st_ino)
    left = get(p1)
    return left, left if p1 == p2 else get(p2)


def sync_policy(policy, model):
    """全ジョブ終了後、対局に必要な重みだけを次のバッチに同期する。"""
    policy.net.load_state_dict(model.net.state_dict())
    if hasattr(policy, "fusion_count"):
        policy.fusion_count.load_state_dict(model.fusion_count.state_dict())
    if hasattr(policy, "cards"):
        policy.cards.load_state_dict(model.cards.state_dict())
    if hasattr(policy, "card_embedding"):
        policy.card_embedding.load_state_dict(model.card_embedding.state_dict())


def finish_games(finished, start, count, stream, summary, matches=None, results=None):
    """完了順にかかわらず、局番号順で報酬と対戦ログを返す。"""
    rewards = []
    for i in range(count):
        reward, log, stats = finished[start + i]
        rewards.append(reward)
        if results is not None:
            opp, learner = matches[i]
            results[opp, learner, "games"] += 1
            if opp >= 0:
                results[opp, learner, "wins"] += int(reward[learner] > 0)
        if stream is not None:
            stream.write(log)
            merge_stats(summary, stats)
    return rewards
