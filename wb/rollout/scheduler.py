"""Assign opponents and balance seats without altering job boundaries."""
import random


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
