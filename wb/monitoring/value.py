"""Per-decision value errors from the acting seat's perspective."""
from collections import defaultdict
from math import expm1

from wb.environment.python_env import RESOURCES

TURN_COLUMN = 2 + RESOURCES.index("turn")


class ValueErrors:
    def __init__(self):
        self.groups = defaultdict(lambda: [0, 0., 0.])

    def add(self, context, prediction, reward):
        turn = round(expm1(float(context[TURN_COLUMN])))
        band = "mulligan" if context[1] else "1-3" if turn <= 3 else "4-6" if turn <= 6 else "7+"
        error = prediction - reward
        group = self.groups[band]
        group[0] += 1
        group[1] += error ** 2
        group[2] += abs(error)

    def report(self):
        return {band: dict(count=n, mse=squared / n, mae=absolute / n)
                for band, (n, squared, absolute) in self.groups.items()}
