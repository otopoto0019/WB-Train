"""Compatibility checks for the package migration from f7eba14."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import torch

from wb.features.schema import schema, source_hashes
from wb.paths import DECKS, OPPONENTS, ROOT, checkpoint_path, deck_path
from wb.training.config import resolve


class LayoutTests(TestCase):
    def test_set_11_input_identity(self):
        # The schema includes the training CLI source, including the resume options.
        self.assertEqual(schema()["sha256"],
                         "099649e34ed47f0045b49a6d275ae4e1ee18e70e4954826e93b87f018543c02a")

    def test_changed_input_is_detected(self):
        original = Path.read_text
        def edited(path, *args, **kwargs):
            text = original(path, *args, **kwargs)
            return text + "# changed" if path.name == "history.py" else text

        with mock.patch.object(Path, "read_text", edited):
            changed = source_hashes()
        self.assertNotEqual(changed["train_policy.py"], source_hashes()["train_policy.py"])

    def test_legacy_paths(self):
        name = "policy1000000_I_G_3l.pt"
        self.assertEqual(checkpoint_path(ROOT / "pt" / name), OPPONENTS / name)
        self.assertEqual(deck_path(ROOT / "p1.json"), DECKS / "p1.json")
        with TemporaryDirectory() as directory:
            custom = Path(directory) / "p1.json"
            custom.touch()
            self.assertEqual(deck_path(custom), custom)

    def test_config_precedence(self):
        with mock.patch.dict(os.environ, WB_OVERLAP="0"):
            args = resolve([ROOT / "configs/train.yaml"], ["--batch-size=4"])
            self.assertEqual(os.environ["WB_OVERLAP"], "0")
            self.assertIn("--batch-size=4", args)
            self.assertNotIn("--batch-size=128", args)
            self.assertIn("--train-chunk=2048", args)

    def test_run_from_another_directory(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("WB_")}
        env["WB_SIMULATOR"] = "python"
        with TemporaryDirectory() as output:
            args = [sys.executable, str(ROOT / "train.py"), "--config", str(ROOT / "configs/train.yaml"),
                    "--runs-dir", output, "--device", "cpu", "--workers", "1",
                    "--games", "2", "--batch-size", "2"]
            result = subprocess.run(args, cwd=output, env=env, capture_output=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))
            run, = Path(output).glob("*/metadata.json")
            meta = json.loads(run.read_text(encoding="utf8"))
            self.assertEqual(meta["options"]["games"], 2)
            self.assertIn("completed", meta)
            self.assertTrue((run.parent / "config.yaml").is_file())
            path = run.parent / "checkpoints/final.pt"
            saved = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(saved["input_schema_sha256"], schema()["sha256"])
