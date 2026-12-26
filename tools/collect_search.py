"""Build offline search targets on greedy self-play positions."""
import argparse
from collections import Counter
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wb.environment.native_env import NativeEnv, lib
from wb.environment.python_env import ShadowverseEnv
from wb.evaluation.beam import plan_turn
from wb.features.encoder import input_parts
from wb.models.checkpoint import load_model
from wb.models.projection import input_spec, split_logits
from wb.paths import DECKS, OPPONENTS
from wb.training.distillation import pack, SEARCH_FORMAT


def verify(env, seed, prefix, root, line, won):
    """Replay the actual game. An estimated leaf certifies legality only."""
    state = env.reset(seed)
    for action in prefix:
        state = env.step(state.actions.index(action))
    if state.player != root.player or state.actions != root.actions:
        raise ValueError(f"探索開始局面の手番または合法手が異なります seed={seed}")
    if not line or (not won and line[-1] != ("end",)):
        raise ValueError("未完了の探索手順です")
    for i, action in enumerate(line):
        if (state.done or state.player != root.player
                or (action[0] == "end" and i != len(line)-1)):
            raise ValueError(f"自ターン内に再生できません seed={seed}")
        state = env.step(state.actions.index(action))
    if won and (not state.done or state.winner != root.player):
        raise ValueError(f"勝利手順を再現できません seed={seed}")


@torch.inference_mode()
def collect(args, model):
    env = ShadowverseEnv(args.deck, args.deck)
    checks = [ShadowverseEnv(args.deck, args.deck)]
    if lib:
        checks.append(NativeEnv(args.deck, args.deck))
    stats = Counter()
    rows, proofs = [], []
    for seed in range(args.seed, args.seed + args.games):
        state = env.reset(seed)
        prefix, won_turns = [], set()
        while not state.done:
            choice = 0
            if len(state.actions) > 1:
                ctx, moves = input_parts(state, 1288, True)
                logits = split_logits(model, ctx[None], moves, [len(moves)])
                choice = int(logits.argmax())
                obs = state.observation
                turn = (state.player, obs["self"]["turn"])
                if not obs["mulligan"] and turn[1] >= args.turn and turn not in won_turns:
                    plan = plan_turn(env, state, model, logits, nodes=args.nodes, margin=args.margin)
                    stats["searches"] += 1
                    stats["skipped_branches"] += plan.skipped
                    if plan.won:
                        won_turns.add(turn)
                    improved = (plan.line and plan.baseline is not None
                                and plan.score > plan.baseline + args.margin
                                and plan.line[-1] == ("end",) and plan.line[0] != state.actions[choice])
                    if plan.won or (not args.wins_only and improved):
                        for other in checks:
                            verify(other, seed, prefix, state, plan.line, plan.won)
                        target = state.actions.index(plan.line[0])
                        mask = torch.arange(len(moves)) == target
                        rows.append((ctx, moves, mask))
                        stats["proven" if plan.won else "estimated"] += 1
                        stats["changed"] += int(choice != target)
                        proofs.append(dict(seed=seed, prefix=tuple(prefix), line=plan.line,
                                           seat=state.player, greedy=choice, target=target,
                                           won=plan.won, baseline=plan.baseline, score=plan.score))
            # Search never alters the trajectory or supplies a fictitious game reward.
            prefix.append(state.actions[choice])
            state = env.step(choice)
    metadata = dict(seed=args.seed, games=args.games, turn=args.turn, nodes=args.nodes,
                    margin=args.margin, wins_only=args.wins_only, stats=dict(stats), proofs=proofs,
                    native_verified=bool(lib), model_sha256=model.audit_file_sha256, deck=str(args.deck))
    return pack(rows, metadata, kind=SEARCH_FORMAT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=OPPONENTS / "policy1000000_I_G_3l.pt")
    parser.add_argument("--deck", type=Path, default=DECKS / "w_zikkentai.json")
    parser.add_argument("--games", type=int, default=16)
    parser.add_argument("--seed", type=int, default=30_000_000)
    parser.add_argument("--turn", type=int, default=5)
    parser.add_argument("--nodes", type=int, default=48)
    parser.add_argument("--margin", type=float, default=.02)
    parser.add_argument("--wins-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.games, args.turn, args.nodes) < 1 or args.seed < 0 or not 0 <= args.margin <= 2:
        parser.error("収集範囲または探索予算が不正です")
    if args.seed < 10_000_100 and args.seed + args.games > 10_000_000:
        parser.error("回帰評価用 seed は学習に使用できません")
    torch.set_num_threads(1)
    model = load_model(args.model, with_value=True)
    if input_spec(model) != (1288, True):
        parser.error("カード埋め込み付きH2モデルを指定してください")
    data = collect(args, model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        torch.save(data, stream)
    meta = data["metadata"]
    print(f"探索教師 {len(data['sizes'])}局面 C++再生={meta['native_verified']} {meta['stats']}")


if __name__ == "__main__":
    main()
