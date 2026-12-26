"""Train flat and hierarchical H2 policies with matched seeds, then swap seats."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wb.evaluation.compare import main as compare


def run(args, directory, seed, hierarchical):
    mode = "hierarchical" if hierarchical else "flat"
    output = directory / mode
    override = directory / (mode + ".yaml")
    override.write_text(yaml.safe_dump({"model": {"hierarchical_fusion": hierarchical}}),
                        encoding="utf8")
    cmd = [sys.executable, str(ROOT / "train.py"), "--runs-dir", str(output)]
    for config in [*args.config, override]:
        cmd.extend(["--config", str(config)])
    cmd.extend(["--games", str(args.games), "--seed", str(seed),
                "--p1", str(args.deck), "--p2", str(args.deck)])
    for key in ("device", "workers", "batch_size", "state_every"):
        value = getattr(args, key)
        if value is not None:
            cmd.extend(["--" + key.replace("_", "-"), str(value)])
    subprocess.run(cmd, check=True)
    metadata, = output.glob("*/metadata.json")
    info = json.loads(metadata.read_text(encoding="utf8"))
    return metadata.parent / "checkpoints/final.pt", {
        "run": str(metadata.parent), "games_s": info["games_s"], "elapsed_s": info["elapsed_s"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", action="append", type=Path)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--games", type=int, default=20000, help="各条件の学習局数")
    parser.add_argument("--pairs", type=int, default=500, help="各seedの評価ペア数")
    parser.add_argument("--eval-seed", type=int, default=11000000)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--workers", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--state-every", type=int)
    parser.add_argument("--deck", type=Path, default=ROOT / "data/decks/w_zikkentai.json")
    parser.add_argument("--lethal-hp", type=int, default=10)
    parser.add_argument("--lethal-nodes", type=int, default=64)
    parser.add_argument("--lethal-depth", type=int, default=10)
    args = parser.parse_args()
    if min(args.games, args.pairs, args.lethal_hp, args.lethal_nodes) < 1 or not 1 <= args.lethal_depth <= 64:
        parser.error("局数・ペア・体力・ノード数は正、深さは1〜64で指定してください")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("学習seedが重複しています")
    if any(s < args.eval_seed + args.pairs and args.eval_seed < s + args.games for s in args.seeds):
        parser.error("学習と評価のseed範囲を分けてください")
    args.config = args.config or [ROOT / "configs/train.yaml"]
    for path in args.config:
        config = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        if {"load", "output"} & config.get("training", {}).keys():
            parser.error("比較では設定の load と output を外してください")
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    root = Path(mkdtemp(prefix="fusion_", dir=args.runs_dir.resolve()))
    print(f"融合比較 {root}", flush=True)
    summary = []
    for seed in args.seeds:
        directory = root / str(seed)
        directory.mkdir()
        flat, a = run(args, directory, seed, False)
        hierarchical, b = run(args, directory, seed, True)
        report = compare([str(flat), str(hierarchical), "--deck", str(args.deck),
                          "--seed", str(args.eval_seed), "--pairs", str(args.pairs),
                          "--measure-lethal", "--lethal-nodes", str(args.lethal_nodes),
                          "--lethal-depth", str(args.lethal_depth), "--lethal-hp", str(args.lethal_hp),
                          "--report", str(directory / "evaluation.json")])
        summary.append(dict(seed=seed, training_games=args.games, evaluation_games=report["games"],
                            flat={**a, **report["before"]}, hierarchical={**b, **report["after"]}))
        (root / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                           encoding="utf8")
    for result in summary:
        print(f"seed={result['seed']} 階層型勝率={result['hierarchical']['win_rate']:.2%} "
              f"通常={result['flat']['games_s']:.2f}局/秒 階層型={result['hierarchical']['games_s']:.2f}局/秒")
    print(root / "summary.json")


if __name__ == "__main__":
    main()
