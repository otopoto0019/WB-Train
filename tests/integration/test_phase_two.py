"""Exercise the mixed trainer with the optional card encoder and teacher together."""
from argparse import Namespace
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

import torch

from tools.collect_lethal import collect
from wb.models.checkpoint import load_model
from wb.paths import DECKS, OPPONENTS, ROOT
from wb.training.state import read


class PhaseTwoTests(TestCase):
    def test_distilled_resume_and_data_identity(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("WB_")}
        env.update(WB_SIMULATOR="python", WB_INFERENCE="central")
        source = OPPONENTS / "policy1000000_I_G_3l.pt"
        args = Namespace(deck=DECKS / "w_zikkentai.json", seed=20_000_001, games=1,
                         hp=10, max_actions=24, nodes=12, depth=10)
        data = collect(args, load_model(source))
        with TemporaryDirectory() as folder:
            teacher = Path(folder) / "wins.pt"
            torch.save(data, teacher)

            def train(name, *argv, expect_error=False):
                directory = Path(folder) / name
                proc = subprocess.run([sys.executable, str(ROOT / "train.py"), "--runs-dir",
                                       str(directory), *argv], cwd=folder, env=env,
                                      capture_output=True, timeout=120)
                if expect_error:
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertIn(b"lethal_sha256", proc.stderr)
                    return
                self.assertEqual(proc.returncode, 0, proc.stderr.decode(errors="replace"))
                self.assertIn(b"lethal_nll=", proc.stdout)
                return next(directory.glob("*/checkpoints"))

            full = train("full", "--config", str(ROOT / "configs/train.yaml"),
                         "--config", str(ROOT / "configs/phase2.yaml"), "--device", "cpu",
                         "--workers", "1", "--batch-size", "2", "--games", "4", "--state-every", "2",
                         "--load", str(source), "--lethal-data", str(teacher), "--lethal-batch", "2",
                         "--hierarchical-fusion")
            checkpoint = str(full / "resume_00000002.pt")
            resumed = train("resumed", "--resume", checkpoint)
            a, b = [read(path / "resume.pt") for path in (full, resumed)]
            self.assertEqual(a["config"]["model"]["card_encoder"], "shared")
            for field in ("model", "optimizer"):
                torch.testing.assert_close(a[field], b[field], atol=0, rtol=0)
            self.assertTrue(a["model"]["cards.policy.weight"].abs().sum() > 0)
            data["metadata"]["seed"] += 1
            torch.save(data, teacher)
            train("changed", "--resume", checkpoint, expect_error=True)
