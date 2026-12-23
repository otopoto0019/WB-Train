"""Compare native games with a source-only installation in a fresh interpreter."""
from hashlib import sha256
import importlib.util
from importlib.machinery import EXTENSION_SUFFIXES
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


def traces():
    from rl_api import ShadowverseEnv
    results = []
    for seed in range(48):
        deck = ["p1.json", "p2.json", "w_zikkentai.json"]
        env = ShadowverseEnv(Path(deck[seed % 3]), Path(deck[(seed // 3) % 3]))
        rng = random.Random(seed + 100)
        t = env.reset(seed)
        digest = sha256()
        for step in range(2000):
            digest.update(json.dumps(vars(t), sort_keys=True, separators=(",", ":")).encode())
            if t.done:
                break
            t = env.step(rng.randrange(len(t.actions)))
        else:
            raise AssertionError(f"game {seed} did not terminate")
        results.append((step, digest.hexdigest()))
    return json.dumps(results)


@unittest.skipUnless(importlib.util.find_spec("_wb_combat"), "build native simulator first")
class SimulatorParity(unittest.TestCase):
    def test_all_modules_and_games(self):
        from build_native import simulator_sources
        sources = simulator_sources()
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "engine").mkdir()
            for source in sources:
                module = importlib.import_module(".".join(source.with_suffix("").parts))
                self.assertTrue(module.__file__.endswith(tuple(EXTENSION_SUFFIXES)), module.__file__)
                shutil.copy(source, root / source)
            for name in ("engine/__init__.py", "pool.zip", "p1.json", "p2.json",
                         "w_zikkentai.json", "test_simulator.py"):
                shutil.copy(name, root / name)
            reference = subprocess.check_output([sys.executable, "-E", "test_simulator.py"],
                                                cwd=folder, text=True)
        self.assertEqual(json.loads(reference), json.loads(traces()))


if __name__ == "__main__":
    print(traces())
