"""Assign opponents and balance seats without altering job boundaries."""
import random


def pfsp_probabilities(results, count, uniform):
    """Mix uniform exploration with squared, Laplace-smoothed loss rates."""
    weights = []
    for i in range(count):
        games = sum(results[i, seat, "games"] for seat in (0, 1))
        wins = sum(results[i, seat, "wins"] for seat in (0, 1))
        weights.append(((games - wins + 1) / (games + 2)) ** 2)
    total = sum(weights)
    return [uniform / count + (1 - uniform) * w / total for w in weights]


class MatchSchedule:
    """Keep the unconsumed shuffled block, seat rotation and local RNG across restarts."""
    def __init__(self, games, count, rate, seed, *, results=None, uniform=.2):
        self.results, self.uniform = results, uniform
        self.games, self.count, self.rate = games, count, rate
        self.rng = random.Random(seed)
        self.seats = [self.rng.randrange(2) for _ in range(count)]
        self.order = []
        self.pending = []
        self.position = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self.position >= self.games:
            raise StopIteration
        if not self.pending:
            start = self.position
            end = min(start + 256, self.games)
            own = round(end * self.rate) - round(start * self.rate)
            batch = [(-1, -1)] * own
            for _ in range(end - start - own):
                if self.results is not None:
                    # Draw at consumption time so a new batch sees the latest results.
                    batch.append(None)
                    continue
                if not self.order:
                    self.order = list(range(self.count))
                    self.rng.shuffle(self.order)
                index = self.order.pop()
                batch.append((index, self.seats[index]))
                self.seats[index] ^= 1
            self.rng.shuffle(batch)
            self.pending = batch[::-1]
        self.position += 1
        pair = self.pending.pop()
        if pair is None:
            i, = self.rng.choices(range(self.count), weights=self.probabilities())
            pair = (i, self.seats[i])
            self.seats[i] ^= 1
        return pair

    def probabilities(self):
        if self.results is None:
            return [1 / self.count] * self.count
        return pfsp_probabilities(self.results, self.count, self.uniform)

    def state_dict(self):
        return dict(position=self.position, rng=self.rng.getstate(), seats=self.seats.copy(),
                    order=self.order.copy(), pending=self.pending.copy())

    def load_state_dict(self, state):
        self.position = state["position"]
        self.rng.setstate(state["rng"])
        self.seats = state["seats"].copy()
        self.order = state["order"].copy()
        self.pending = state["pending"].copy()


def schedule(games, count, rate, seed, *, results=None, uniform=.2):
    return MatchSchedule(games, count, rate, seed, results=results, uniform=uniform)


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
