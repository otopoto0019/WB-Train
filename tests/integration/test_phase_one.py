import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

import torch

from wb.evaluation.compare import main as compare
from wb.paths import OPPONENTS, ROOT
from wb.rollout.scheduler import schedule
from wb.training.state import read


class PhaseOneTests(TestCase):
    def test_schedule_resume_between_blocks(self):
        original = schedule(781, 3, 0.73, 56)
        for _ in range(287):
            next(original)
        resumed = schedule(781, 3, 0.73, 56)
        resumed.load_state_dict(original.state_dict())
        self.assertEqual(list(original), list(resumed))

    def test_diagnostics_leave_game_unchanged(self):
        models = [str(p) for p in sorted(OPPONENTS.glob("policy1000000_I_G_3l*.pt"))]
        with TemporaryDirectory() as root:
            args = [*models, "--seed", "10000006", "--pairs", "1"]
            baseline = compare([*args, "--report", str(Path(root) / "plain.json")])
            path = Path(root) / "measured.json"
            compare([*args, "--measure-lethal", "--report", str(path)])
            measured = json.loads(path.read_text())
            self.assertEqual(measured["outcomes"], baseline["outcomes"])
            self.assertEqual(measured["after"]["fusion"], baseline["after"]["fusion"])
            miss = next(m for m in measured["misses"] if m["side"] == "before")
            self.assertEqual((miss["seat"], miss["turn"], miss["winner"]), (1, 9, 0))
            self.assertEqual(measured["before"]["lethal"]["miss_then_lost_games"], 1)
            self.assertEqual(miss["path"][0], ["attack", 0, -1])

    def test_checkpoint_resume_matches_continuous(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("WB_")}
        env.update(WB_SIMULATOR="python", WB_INFERENCE="central")
        with TemporaryDirectory() as root:
            def train(name, *arguments):
                directory = Path(root) / name
                proc = subprocess.run([sys.executable, str(ROOT / "train.py"),
                                       "--runs-dir", str(directory), *arguments],
                                      cwd=root, env=env, capture_output=True, timeout=120)
                self.assertEqual(proc.returncode, 0, proc.stderr.decode(errors="replace"))
                path, = directory.glob("*/checkpoints")
                return path

            full = train("full", "--config", str(ROOT / "configs/train.yaml"), "--device", "cpu",
                         "--workers", "1", "--batch-size", "2", "--state-every", "3",
                         "--games", "7", "--hierarchical-fusion")
            checkpoint = full / "resume_00000004.pt"
            self.assertEqual(read(checkpoint)["updates"], 2)
            resumed = train("continued", "--resume", str(checkpoint))
            a, b = [read(p / "resume.pt") for p in (full, resumed)]
            self.assertEqual((b["games"], b["updates"]), (7, 4))
            self.assertTrue(b["config"]["model"]["hierarchical_fusion"])
            self.assertNotEqual(b["entropy_coef"], .01)
            for field in ("results", "schedule", "entropy_coef", "contract"):
                self.assertEqual(a[field], b[field])
            for field in ("numpy", "python", "cuda"):
                self.assertEqual(a["rng"][field], b["rng"][field])
            self.assertTrue(torch.equal(a["rng"]["cpu"], b["rng"]["cpu"]))
            for field in ("model", "optimizer"):
                torch.testing.assert_close(a[field], b[field], rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, "再開用"):
                read(full / "final.pt")
