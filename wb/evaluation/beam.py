"""Deterministic, player-visible search. Every scored result ends the turn or game."""
from dataclasses import dataclass
from time import perf_counter

import torch

from wb.environment.python_env import ShadowverseEnv
from wb.environment.transition import Transition
from wb.evaluation.lethal import Hidden, Unknown, fork
from wb.features.encoder import input_parts
from wb.models.cards import value_scores
from wb.models.projection import input_spec, scores


@dataclass(frozen=True)
class Plan:
    line: tuple
    score: float
    baseline: float | None
    won: bool
    nodes: int
    skipped: int
    ms: float


def _options(actions, logp, branch):
    # Always consider passing and a face attack alongside the policy shortlist.
    indices = sorted(range(len(actions)), key=logp.__getitem__, reverse=True)
    face = next((i for i in indices if actions[i][0] == "attack" and actions[i][2] == -1), None)
    order = [indices[0], face, actions.index(("end",)), *indices[:branch]]
    return [i for i in dict.fromkeys(order) if i is not None]


def advance(game, action):
    # Ignore only expiration of hidden cost modifiers at the leaf. Any actual
    # effect that reads a deck, an opposing hand or RNG still raises Unknown.
    if action[0] == "end":
        game.end_private_cleanup = lambda zone: not isinstance(zone, Hidden)
    game._apply_legal(action, start_next=False)


def _inputs(view, game, end, spec):
    seat = game.active
    observation = view._observe(seat, game.players[seat], game.players[1-seat])
    actions = (("end",),) if end else tuple(game.moves())
    state = Transition(seat, observation, actions, (0, 0), False, None)
    return actions, input_parts(state, *spec)


@torch.inference_mode()
def plan_turn(env, state, model, logits, *, width=3, branch=3, depth=6, nodes=48,
              prior=.04, margin=.02):
    """Search masked forks only. Compare complete lines against the greedy first move."""
    if min(width, branch, depth, nodes) < 1 or not 0 <= prior <= 1 or not 0 <= margin <= 2:
        raise ValueError("invalid beam limits")
    if state.done or state.observation["mulligan"]:
        raise ValueError("beam search requires a live turn")
    start = perf_counter()
    seat = state.player
    view = ShadowverseEnv(_decks=((), ()))
    view._mulligan = None
    view._previous_plays = env._previous_plays
    spec = input_spec(model)
    base = state.actions[logits.argmax().item()]
    budget = skipped = 0
    leaves = {}

    def finish(line=(), score=0., baseline=None, won=False):
        return Plan(line, score, baseline, won, budget, skipped, (perf_counter()-start)*1000)

    # A path carries its unnormalized log prior separately from the value estimate.
    frontier = [(fork(env._game), (), 0., state.actions, logits)]
    for step in range(depth + 1):
        pending = []
        for game, path, log_prior, actions, raw in frontier:
            lp = raw.float().log_softmax(0).tolist()
            options = _options(actions, lp, branch) if step < depth else [actions.index(("end",))]
            for i in options:
                if budget >= nodes:
                    break
                budget += 1
                action = actions[i]
                end = action[0] == "end"
                line = path + (action,)
                child = fork(game)
                try:
                    advance(child, action)
                    if child.winner == seat:
                        return finish(line, 1., won=True)
                    if child.winner is not None:
                        leaves.setdefault(line[0], (-1., line))
                        continue
                    moves, (ctx, rows) = _inputs(view, child, end, spec)
                except Unknown:
                    skipped += 1
                    continue
                pending.append((child, line, log_prior + lp[i], end, moves, ctx, rows))
        if not pending:
            break
        values = value_scores(model, torch.stack([item[5] for item in pending])).flatten().tolist()
        live = []
        for item, value in zip(pending, values):
            child, line, prob, end, moves, ctx, rows = item
            rank = value + prior * prob
            if end:
                if line[0] not in leaves or rank > leaves[line[0]][0]:
                    leaves[line[0]] = (rank, line)
            else:
                live.append((rank, item))
        if not live or budget >= nodes:
            break
        live.sort(key=lambda x: x[0], reverse=True)
        beam = [item for _, item in live[:width]]
        sizes = [len(item[6]) for item in beam]
        predicted = scores(model, torch.stack([item[5] for item in beam]),
                           torch.cat([item[6] for item in beam]), sizes).split(sizes)
        frontier = [(g, line, prob, moves, raw)
                    for (g, line, prob, _, moves, _, _), raw in zip(beam, predicted)]

    # An unknown draw on the preferred branch must not bias the model toward passing.
    if base not in leaves:
        return finish()
    baseline = leaves[base][0]
    score, line = max(leaves.values(), key=lambda x: x[0])
    if score <= baseline + margin:
        return finish(baseline=baseline)
    return finish(line, score, baseline)
