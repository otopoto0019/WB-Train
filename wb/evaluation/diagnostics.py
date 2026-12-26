"""Observe greedy decisions without replacing them with a search result."""
from collections import Counter
from math import ceil

from wb.environment.python_env import ShadowverseEnv
from wb.evaluation.lethal import search


class Diagnostics:
    def __init__(self, args):
        self.args = args
        self.counts = {side: Counter() for side in ("before", "after")}
        self.times = {side: [] for side in self.counts}
        self.misses = []
        self.opportunity = None
        self.replay = ShadowverseEnv(args.deck, args.deck) if args.measure_lethal else None

    def begin(self, seed, decks=None, first_deck=None):
        self.first_deck = first_deck
        if self.replay is not None and decks is not None:
            self.replay._decks = decks
        self.seed = seed
        self.history = []
        self.game_misses = []
        self.opening = True

    def observe(self, game, state, side, choice, scores):
        actions = state.actions
        opening = self.opening and not state.observation["mulligan"]
        if opening:
            self.opening = False
        if len(actions) < 2:
            return
        c = self.counts[side]
        c["decisions"] += 1
        c["candidates"] += len(actions)
        indices = [i for i, a in enumerate(actions) if a[0] == "fuse"]
        if indices:
            c["fusion_candidates"] += len(indices)
            c["fusion_available"] += 1
            c["fusion_mass"] += scores.softmax(0)[indices].sum().item()
            c["opening_available"] += int(opening)
            if actions[choice][0] == "fuse":
                c["opening_fused"] += int(opening)
                c["fused"] += 1
                c["materials"] += len(actions[choice]) - 2
                c["multi"] += int(len(actions[choice]) > 3)

        if (not self.replay or self.opportunity or state.observation["mulligan"]
                or state.observation["opponent"]["hp"] > self.args.lethal_hp):
            return
        result = search(game, nodes=self.args.lethal_nodes, depth=self.args.lethal_depth,
                        ms=self.args.lethal_ms)
        self.times[side].append(result.ms)
        c[result.status] += 1
        c["skipped"] += result.skipped
        if result.line:
            # Reproduce from the initial deal, never from the masked search clone.
            replay = self.replay.reset(self.seed)
            for action in (*self.history, *result.line):
                replay = self.replay.step(replay.actions.index(action))
            if not replay.done or replay.winner != state.player:
                raise RuntimeError("リーサル手順の再現に失敗しました")
            self.opportunity = dict(side=side, seed=self.seed, seat=state.player,
                                    turn=state.observation["self"]["turn"], step=len(self.history),
                                    chosen=actions[choice], path=result.line)
            if self.first_deck is not None:
                self.opportunity["first_deck"] = self.first_deck

    def advance(self, action, state):
        if self.replay is None:
            return
        self.history.append(action)
        current = self.opportunity
        if current and (state.done or state.player != current["seat"]):
            if state.winner != current["seat"]:
                self.counts[current["side"]]["missed"] += 1
                self.game_misses.append(current)
            self.opportunity = None
        if state.done:
            lost = set()
            for miss in self.game_misses:
                self.misses.append(dict(miss, winner=state.winner))
                if miss["seat"] != state.winner:
                    lost.add(miss["side"])
            for side in lost:
                self.counts[side]["miss_then_lost_games"] += 1

    def report(self, side):
        c = self.counts[side]
        def ratio(key, total):
            return c[key] / c[total] if c[total] else None

        fusion = {k: c[k] for k in ("decisions", "candidates", "fusion_candidates",
                                    "fusion_available", "fused", "materials", "multi",
                                    "opening_available", "opening_fused")}
        fusion.update(selection_rate=ratio("fused", "fusion_available"),
                      mean_probability=ratio("fusion_mass", "fusion_available"),
                      multi_rate=ratio("multi", "fused"))
        print(f"{side} 融合={c['fused']}/{c['fusion_available']} 複数枚={c['multi']} "
              f"素材計={c['materials']}枚")
        out = dict(fusion=fusion)
        if self.replay is not None:
            values = sorted(self.times[side])
            lethal = {k: c[k] for k in ("found", "missed", "miss_then_lost_games",
                                       "time", "nodes", "depth", "not_found", "skipped")}
            rate = ratio("missed", "found")
            lethal.update(searches=len(values), miss_rate=rate,
                          p95_ms=values[ceil(.95 * len(values))-1] if values else None)
            display = "該当なし" if rate is None else f"{rate:.2%}"
            print(f"{side} リーサル見逃し={c['missed']}/{c['found']} ({display}) "
                  f"見逃し後の敗北={c['miss_then_lost_games']}局 探索={len(values)}回")
            out["lethal"] = lethal
        return out
