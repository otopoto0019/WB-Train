"""Collect replay-verified positive actions from greedy self-play, offline."""
import argparse
from collections import Counter
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wb.environment.native_env import NativeEnv, lib
from wb.environment.python_env import ShadowverseEnv
from wb.evaluation.lethal import search
from wb.features.encoder import input_parts
from wb.models.checkpoint import load_model
from wb.models.projection import input_spec, split_logits
from wb.paths import DECKS, OPPONENTS
from wb.training.distillation import pack


def replay(env, seed, prefix, line, seat):
    state = env.reset(seed)
    for action in prefix:
        state = env.step(state.actions.index(action))
    steps = []
    for action in line:
        if state.done or state.player != seat or action[0] == "end":
            raise ValueError(f"手番内に再生できない手順です seed={seed}")
        index = state.actions.index(action)
        steps.append((state, index))
        state = env.step(index)
    if not state.done or state.winner != seat:
        raise ValueError(f"再生した手順が勝利しません seed={seed}")
    return steps


def verified_rows(envs, seed, prefix, lines, seat):
    # Combine all proven continuations at each shared prefix into one target.
    entries = {}
    for line in lines:
        steps = replay(envs[0], seed, prefix, line, seat)
        for other in envs[1:]:
            check = replay(other, seed, prefix, line, seat)
            if any(a.actions != b.actions for (a, _), (b, _) in zip(steps, check)):
                raise ValueError(f"Python/C++ の合法手が異なります seed={seed}")
        for i, (state, index) in enumerate(steps):
            if len(state.actions) <= 1:
                continue
            key = line[:i]
            if key not in entries:
                ctx, moves = input_parts(state, 1288, True)
                entries[key] = (ctx, moves, torch.zeros(len(moves), dtype=torch.bool))
            entries[key][2][index] = True
    return list(entries.values())


@torch.no_grad()
def collect(args, model):
    env = ShadowverseEnv(args.deck, args.deck)
    checks = [ShadowverseEnv(args.deck, args.deck)]
    if lib:
        checks.append(NativeEnv(args.deck, args.deck))
    rows, proofs = [], []
    stats = Counter()
    for seed in range(args.seed, args.seed + args.games):
        state = env.reset(seed)
        prefix, found = [], set()
        while not state.done:
            obs = state.observation
            turn = (state.player, obs["self"]["turn"])
            if (not obs["mulligan"] and turn not in found and obs["opponent"]["hp"] <= args.hp
                    and 1 < len(state.actions) <= args.max_actions):
                lines = []
                for action in state.actions:
                    if action[0] == "end":
                        continue
                    result = search(env._game, first_action=action, nodes=args.nodes,
                                    depth=args.depth, ms=0)
                    stats[result.status] += 1
                    if result.line:
                        lines.append(result.line)
                if lines:
                    rows.extend(verified_rows(checks, seed, prefix, lines, state.player))
                    proofs.append(dict(seed=seed, prefix=tuple(prefix), lines=lines, seat=state.player))
                    found.add(turn)
            choice = 0
            if len(state.actions) > 1:
                ctx, moves = input_parts(state, 1288, True)
                choice = split_logits(model, ctx[None], moves, [len(moves)]).argmax().item()
            prefix.append(state.actions[choice])
            state = env.step(choice)
    meta = dict(seed=args.seed, games=args.games, hp=args.hp, depth=args.depth, nodes=args.nodes,
                max_actions=args.max_actions, model_sha256=model.audit_file_sha256,
                deck=str(args.deck), native_verified=bool(lib), searches=dict(stats), proofs=proofs)
    return pack(rows, meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=OPPONENTS / "policy1000000_I_G_3l.pt")
    parser.add_argument("--deck", type=Path, default=DECKS / "w_zikkentai.json")
    parser.add_argument("--games", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20_000_000)
    parser.add_argument("--hp", type=int, default=10)
    parser.add_argument("--depth", type=int, default=10)
    parser.add_argument("--nodes", type=int, default=12, help="各初手に割り当てるノード数")
    parser.add_argument("--max-actions", type=int, default=24)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("新しい出力ファイルを指定してください")
    if (min(args.games, args.hp, args.nodes) < 1 or not 1 <= args.depth <= 64
            or args.max_actions < 2 or not 0 <= args.seed < args.seed + args.games <= 2**64):
        parser.error("収集範囲または探索予算が不正です")
    if args.seed < 10_000_100 and args.seed + args.games > 10_000_000:
        parser.error("回帰評価用の seed 10000000〜10000099 は訓練に使えません")
    torch.set_num_threads(1)
    model = load_model(args.model)
    if input_spec(model) != (1288, True):
        parser.error("カード埋め込み付きH2モデルを指定してください")
    data = collect(args, model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        torch.save(data, stream)
    meta = data["metadata"]
    print(f"{len(meta['proofs'])}ターン / {len(data['sizes'])}局面 / "
          f"{data['positive'].sum().item()}正解手 C++再生={meta['native_verified']} {meta['searches']}")


if __name__ == "__main__":
    main()
