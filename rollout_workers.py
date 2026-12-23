"""CPUワーカーで対局を進め、局面共通の特徴量を1局面につき1回だけ送る。"""

from io import StringIO
from typing import NamedTuple

import cpu_rollout
import cpu_features
import worker_h2
import feature_backend
import numpy as np
import torch

from parallel_train import PAIRS, TOTALS
from play_log import LoggedEnv
from rl_api import ShadowverseEnv

# profile_gpu.py は rollout_workers.inputs の処理時間を計測する。
from train_policy import input_parts


def inputs(state, width=None, raw_ids=False):
    if raw_ids and width == 1288:
        if isinstance(state.observation,worker_h2.LiveView):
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
    global games, input_width, raw_ids

    input_width = width
    raw_ids = embedding
    games = {}

    decks = cpu_rollout.decks(args.p1, args.p2)
    for number in range(start, stop):
        if logging:
            env = LoggedEnv(args.p1, args.p2, StringIO(), _decks=decks)
            env.game_number = number
        else:
            cls = worker_h2.WorkerEnv if embedding and width == 1288 else ShadowverseEnv
            env = cls(args.p1, args.p2, _decks=decks)

        env._worker_owns_state = True
        games[number] = (env, env.reset(args.seed + number))

    return advance({})


def advance(choices):
    decisions = []
    contexts = []
    matrices = []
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
        context, moves = inputs(state, width=input_width, raw_ids=raw_ids)

        decisions.append((number, state.player, len(moves)))
        contexts.append(context)
        matrices.append(moves)

    packed = None
    if matrices:
        packed = PackedRows(
            contexts=torch.stack(contexts).numpy(),
            moves=torch.cat(matrices).numpy(),
        )

    return decisions, packed, finished