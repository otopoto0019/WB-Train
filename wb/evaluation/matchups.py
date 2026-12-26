"""Seat-balanced comparisons. A whole deal is one independent unit."""
from itertools import groupby

import numpy as np


def by_deck(outcomes, names):
    result = []
    for index, path in enumerate(names):
        for seat in (0, 1):
            games = [g for g in outcomes if g["after_deck"] == index and g["after_seat"] == seat]
            wins = sum(g["winner"] == seat for g in games)
            result.append(dict(deck=str(path), deck_index=index, seat=seat, games=len(games),
                               wins=wins, win_rate=wins / len(games)))
    return result


def paired_interval(outcomes, samples=2000):
    """Resample complete seeds, retaining all seat and deck assignments."""
    groups = []
    for _, matches in groupby(outcomes, key=lambda g: g["seed"]):
        groups.append(np.mean([g["winner"] == g["after_seat"] for g in matches]))
    if len(groups) < 2:
        return None
    rates = np.asarray(groups)
    rng = np.random.default_rng(0)
    # Limit temporary storage even for large repeated evaluations.
    step = max(1, 500_000 // len(groups))
    estimates = np.concatenate([
        rng.choice(rates, size=(min(step, samples - start), len(groups))).mean(axis=1)
        for start in range(0, samples, step)])
    return np.quantile(estimates, [.025, .975]).tolist()
