import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

import torch

from wb.evaluation.compare import main as compare
from wb.paths import DECKS, OPPONENTS, ROOT
from wb.training.state import read


class PhaseThreeTests(TestCase):
    def test_four_games_per_deal_with_replay_and_values(self):
        paths = sorted(OPPONENTS.glob("policy1000000_I_G_3l*.pt"))
        report = compare([*map(str, paths), "--deck", str(DECKS / "p1.json"),
                          "--other-deck", str(DECKS / "p2.json"), "--seed", "12000000",
                          "--pairs", "2", "--value-metrics", "--measure-lethal"])
        self.assertEqual(report["games"], 8)
        for seed in (12000000, 12000001):
            seats = {(g["after_seat"], g["after_deck"]) for g in report["outcomes"] if g["seed"] == seed}
            self.assertEqual(seats, {(0, 0), (0, 1), (1, 0), (1, 1)})
        for side in ("before", "after"):
            result = report[side]
            self.assertEqual(sum(g["count"] for g in result["value_errors"].values()),
                             result["fusion"]["decisions"])
        self.assertEqual(sum(c["games"] for c in report["after"]["by_deck_and_seat"]), 8)
        self.assertEqual(len(report["after"]["seed_win_rate_ci95"]), 2)
        self.assertTrue(all("first_deck" in g for g in report["misses"]))

    def test_ppo_pfsp_resume(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("WB_")}
        env.update(WB_INFERENCE="worker", WB_SIMULATOR="python")
        with TemporaryDirectory() as folder:
            def run(name, *args):
                directory = Path(folder) / name
                proc = subprocess.run([sys.executable, str(ROOT / "train.py"),
                                       "--runs-dir", str(directory), *args],
                                      cwd=folder, env=env, capture_output=True, timeout=120)
                self.assertEqual(proc.returncode, 0, proc.stderr.decode(errors="replace"))
                return next(directory.glob("*/checkpoints"))

            full = run("full", "--config", str(ROOT / "configs/train.yaml"), "--config",
                       str(ROOT / "configs/phase3.yaml"), "--device", "cpu", "--algorithm", "ppo",
                       "--workers", "1", "--batch-size", "3", "--games", "6", "--state-every", "3",
                       "--train-chunk", "19", "--hierarchical-fusion", "--self-rate", ".5",
                       "--load", str(OPPONENTS / "policy1000000_I_G_3l.pt"))
            metrics = (full.parent / "metrics.jsonl").read_text(encoding="utf8").splitlines()
            self.assertEqual(len(metrics), 2)
            for line in metrics:
                record = json.loads(line)
                self.assertEqual(len(record["epochs"]), 3)
                self.assertLess(abs(record["epochs"][0]["approx_kl"]), 1e-5)
                self.assertEqual(record["epochs"][0]["clip_fraction"], 0)
                self.assertIn("7+", record["value_errors"])
            resumed = run("resumed", "--resume", str(full / "resume_00000003.pt"))
            a, b = (read(p / "resume.pt") for p in (full, resumed))
            self.assertEqual(a["updates"], 6)
            for key in ("model", "optimizer"):
                torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)
            for key in ("results", "schedule", "entropy_coef", "updates"):
                self.assertEqual(a[key], b[key])
