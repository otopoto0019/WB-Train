"""Refresh search targets, train, and evaluate against a frozen incumbent each round."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wb.paths import DECKS, ROOT, OPPONENTS


def promote(after, pairs):
    # Tiny smoke tests and intervals spanning parity never replace the incumbent.
    interval = after["seed_win_rate_ci95"]
    return pairs >= 128 and interval is not None and interval[0] > .5


def run(*argv):
    subprocess.run([sys.executable, *map(str, argv)], check=True, cwd=ROOT)


def cycle(args):
    out = args.output.resolve()
    incumbent = args.model.resolve(strict=True)
    anchor = OPPONENTS / "policy1000000_I_G_3l.pt"
    deck = args.deck.resolve(strict=True)
    out.mkdir(parents=True)
    history, records = [], []
    seed = args.seed
    for index in range(1, args.rounds + 1):
        folder = out / f"round_{index:03d}"
        folder.mkdir()
        teacher = folder / "teacher.pt"
        candidate = folder / "candidate.pt"
        report = folder / "comparison.json"
        train_seed = seed + args.collect_games
        test_seed = train_seed + args.games + 1
        run("tools/collect_search.py", "--model", incumbent, "--deck", deck,
            "--games", args.collect_games, "--seed", seed, "--nodes", args.nodes,
            "--output", teacher, *(["--wins-only"] if args.wins_only else []))
        opponents = list(dict.fromkeys([anchor, incumbent, *history[-2:]]))
        run("train.py", "--config", "configs/train.yaml", "--config", "configs/phase7.yaml",
            "--runs-dir", folder / "train", "--output", candidate, "--load", incumbent,
            "--games", args.games, "--seed", train_seed, "--device", args.device,
            "--workers", args.workers, "--batch-size", args.batch_size,
            "--p1", deck, "--p2", deck, "--search-data", teacher, "--opponents", *opponents)
        run("compare.py", incumbent, candidate, "--deck", deck, "--seed", test_seed,
            "--pairs", args.pairs, "--report", report)
        after = json.loads(report.read_text(encoding="utf8"))["after"]
        accepted = promote(after, args.pairs)
        records.append(dict(round=index, parent=str(incumbent), candidate=str(candidate),
                            opponents=list(map(str, opponents)), promoted=accepted,
                            seeds=dict(teacher=seed, training=train_seed, evaluation=test_seed),
                            win_rate=after["win_rate"], ci95=after["seed_win_rate_ci95"]))
        print(json.dumps(records[-1], ensure_ascii=False), flush=True)
        history.append(candidate)
        if accepted:
            incumbent = candidate
        (out / "rounds.json").write_text(json.dumps(records, ensure_ascii=False, indent=2),
                                         encoding="utf8")
        seed = test_seed + args.pairs
    shutil.copyfile(incumbent, out / "best.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="H2 64×3、価値モデル付き")
    parser.add_argument("--deck", type=Path, default=DECKS / "w_zikkentai.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--collect-games", type=int, default=32)
    parser.add_argument("--nodes", type=int, default=48)
    parser.add_argument("--wins-only", action="store_true")
    parser.add_argument("--games", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=40_000_000)
    parser.add_argument("--pairs", type=int, default=512)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if min(args.rounds, args.collect_games, args.nodes, args.games, args.pairs,
           args.workers, args.batch_size) < 1:
        parser.error("局数、探索予算、並列設定は正の整数です")
    end = args.seed + args.rounds * (args.collect_games + args.games + args.pairs + 1)
    if args.seed < 0 or end >= 2**31 or (args.seed < 10_000_100 and end > 10_000_000):
        parser.error("seed 範囲が不正か、回帰評価範囲と重複しています")
    if args.output.exists():
        parser.error("新規の出力先を指定してください")
    cycle(args)


if __name__ == "__main__":
    main()
