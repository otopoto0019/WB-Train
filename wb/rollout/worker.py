"""CPUワーカーで対局を進め、局面共通の特徴量を1局面につき1回だけ送る。"""

from io import StringIO
from typing import NamedTuple

import wb.rollout.collector as cpu_rollout
import wb.features.h2.cpu as cpu_features
import wb.features.backend as feature_backend
import numpy as np
import torch

from wb.training.parallel import PAIRS, TOTALS
from wb.environment.native_env import TrainingLog as LoggedEnv, rollout_class

# profile_gpu.py は rollout_workers.inputs の処理時間を計測する。
from wb.features.encoder import input_parts


def inputs(state, width=None, raw_ids=False):
    if raw_ids and width == 1288:
        if feature_backend.direct(state):
            return feature_backend.parts(state)
        return cpu_features.parts(state)
    return input_parts(state, width=width, raw_ids=raw_ids)


class PackedRows(NamedTuple):
    contexts: np.ndarray  # [選択が必要な局面数, 共通特徴量の幅]
    moves: np.ndarray     # [全局面の合法手の合計数, 手ごとの特徴量の幅]

    @property
    def nbytes(self):
        return self.contexts.nbytes + self.moves.nbytes

    def unpack(self, sizes):
        """親側で各局面を従来の [合法手数, 入力幅] に戻す。"""
        contexts = torch.from_numpy(self.contexts)
        chunks = torch.from_numpy(self.moves).split(sizes)

        return [
            torch.cat((context.expand(len(chunk), -1), chunk), dim=1)
            for context, chunk in zip(contexts, chunks)
        ]


def begin_batch(start, stop, args, width, embedding, logging):
    groups, finished = begin_mixed(start, [(-1, -1)] * (stop-start), args,
                                   [(width, embedding)], logging)
    return (*groups.get(0, ([], None)), finished)


def begin_mixed(start, matches, args, specs, logging):
    global games, layouts, assignments
    games = {}
    layouts = specs
    assignments = dict(enumerate(matches, start))
    direct = all(spec[:2] == (1288, True) for spec in specs)
    decks = cpu_rollout.decks(args.p1, args.p2)
    for number, (opp, learner) in assignments.items():
        if logging:
            seats = ["学習モデル", "学習モデル"]
            if opp >= 0:
                seats[1-learner] = args.opponents[opp].name
            env = LoggedEnv(args.p1, args.p2, StringIO(), tuple(seats), _decks=decks)
            env.game_number = number
        else:
            cls = rollout_class(direct)
            env = cls(args.p1, args.p2, _decks=decks)

        if direct and not logging:
            env.compact_seats = tuple(seat for seat in range(2)
                                      if specs[0 if opp < 0 or learner == seat else opp+1][2:])
        env._worker_owns_state = True
        games[number] = (env, env.reset(args.seed + number))

    return advance_mixed({})


def advance(choices):
    groups, finished = advance_mixed(choices)
    return (*groups.get(0, ([], None)), finished)


def advance_mixed(choices):
    groups = {}
    finished = []

    for number, (env, state) in list(games.items()):
        if number in choices:
            state = env.step(choices[number])

        while not state.done and len(state.actions) == 1:
            state = env.step(0)

        if state.done:
            log = None
            stats = None
            if isinstance(env, LoggedEnv):
                log = env.stream.getvalue()
                totals = {key: getattr(env, key) for key in TOTALS + PAIRS}
                stats = (totals, dict(env.pp_stats))

            finished.append((number, state.rewards, log, stats))
            del games[number]
            continue

        games[number] = (env, state)
        opp, learner = assignments[number]
        key = 0 if opp < 0 or learner == state.player else opp+1
        context, moves = inputs(state, *layouts[key][:2])
        decisions, contexts, matrices = groups.setdefault(key, ([], [], []))
        layout = getattr(state.observation, "layout", ())
        decision = (number, state.player, len(moves))
        decisions.append((*decision, layout) if layout else decision)
        contexts.append(context)
        matrices.append(moves)

    return {key: (decisions, PackedRows(torch.stack(contexts).numpy(), torch.cat(matrices).numpy()))
            for key, (decisions, contexts, matrices) in groups.items()}, finished
