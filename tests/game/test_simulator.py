from wb.paths import DECKS
"""Standalone simulator differential and integration tests."""
from collections import defaultdict
from io import StringIO
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from wb.game.battle import Player, Unit
from wb.game.catalog import CARDS, ROTATION, deck, implemented, living_followers, top_matching_index
from wb.environment.native_env import lib, NativeEnv, NativeLoggedEnv, NativeWorkerEnv
from wb.monitoring.play_log import LoggedEnv
from wb.environment.python_env import ROOT, ShadowverseEnv

CLI = ROOT / "build" / ("wb_sim.exe" if sys.platform == "win32" else "wb_sim")


def canonical(state):
    return json.dumps(vars(state), sort_keys=True, ensure_ascii=False)


def generated_decks(seeds=None):
    groups = defaultdict(list)
    for cid, card in ROTATION.items():
        if implemented(cid):
            groups[card["class"]].append(cid)
    names = sorted(set(groups) - {"ニュートラル"})
    if seeds is None:
        seeds = range(int(os.getenv("WB_PARITY_GAMES", len(names)**2)))
    for seed in seeds:
        rng = random.Random(seed)
        yield seed, tuple(rng.sample(3 * (groups[names[(seed // len(names)**seat) % len(names)]]
                                          + groups["ニュートラル"]), 40) for seat in range(2))


class CardQueries(unittest.TestCase):
    def test_search_order_and_empty_deck(self):
        player = Player([10001110, 10001120])
        self.assertEqual(top_matching_index(player, lambda card: True), 1)
        self.assertEqual(top_matching_index(player, lambda card: card is CARDS[10001110]), 0)
        self.assertIsNone(top_matching_index(player, lambda card: False))
        self.assertEqual(player.deck, [10001110, 10001120])
        self.assertIsNone(top_matching_index(Player([]), lambda card: True))

    def test_living_followers_preserve_order_and_identity(self):
        board = [Unit(10001110, 1, hp) for hp in (2, 0, -1, 1)]
        first, last = living_followers(Player([], board=board))
        self.assertIs(first, board[0])
        self.assertIs(last, board[3])


@unittest.skipUnless(lib, "build wb_sim first")
class SimulatorParity(unittest.TestCase):
    def compare_game(self, seed, decks):
        reference = ShadowverseEnv(_decks=decks)
        native = NativeEnv(_decks=decks)
        rng = random.Random(seed + 100)
        a, b = reference.reset(seed), native.reset(seed)
        for step in range(2000):
            self.assertEqual(canonical(a), canonical(b), f"seed={seed}, step={step}")
            if a.done:
                native.close()
                return
            k = rng.randrange(len(a.actions))
            a, b = reference.step(k), native.step(k)
        self.fail(f"seed {seed} did not terminate")

    def test_bundled(self):
        decks = [deck(DECKS / name, False) for name in ("p1.json", "p2.json", "w_zikkentai.json")]
        for seed in range(48):
            self.compare_game(seed, (decks[seed % 3], decks[(seed // 3) % 3]))

    def test_all_classes(self):
        for seed, decks in generated_decks():
            self.compare_game(seed, decks)

    def test_ring_rng(self):
        # The evolved ring effect draws one target, including for a singleton.
        self.compare_game(*next(generated_decks([642])))

    def test_lifetime(self):
        env = NativeEnv()
        t = env.reset(2**50 + 17)
        self.assertEqual(t, ShadowverseEnv().reset(2**50 + 17))
        for bad in (-1, len(t.actions), 2**40):
            with self.assertRaises(ValueError):
                env.step(bad)
        with self.assertRaises(TypeError):
            env.step(False)
        self.assertEqual(env.reset(2**50 + 17), t)
        env.close()
        env.close()
        with self.assertRaises(RuntimeError):
            env.step(0)

    def test_logs(self):
        streams = [StringIO(), StringIO()]
        envs = [cls(DECKS / "p1.json", DECKS / "p2.json", stream)
                for cls, stream in zip((LoggedEnv, NativeLoggedEnv), streams)]
        rng = random.Random(129)
        for env in envs:
            t = env.reset(5)
        while not t.done:
            k = rng.randrange(len(t.actions))
            for env in envs:
                t = env.step(k)
        self.assertEqual(streams[0].getvalue(), streams[1].getvalue())

    def test_h2(self):
        import wb.features.h2.worker as worker_h2
        import wb.features.backend as feature_backend
        import torch
        for seed, decks in generated_decks(range(int(os.getenv("WB_H2_GAMES", 49)))):
            reference = worker_h2.WorkerEnv(_decks=decks)
            native = NativeWorkerEnv(_decks=decks)
            a, b = reference.reset(seed), native.reset(seed)
            rng = random.Random(seed + 100)
            while not a.done:
                self.assertEqual((a.player, len(a.actions)), (b.player, len(b.actions)))
                if len(a.actions) > 1:
                    for x, y in zip(worker_h2.parts(a), feature_backend.parts(b)):
                        torch.testing.assert_close(x, y, atol=0, rtol=0,
                                                   msg=lambda msg: f"seed={seed} {msg}")
                k = rng.randrange(len(a.actions))
                a, b = reference.step(k), native.step(k)
            self.assertEqual((b.done, b.rewards, b.winner), (True, a.rewards, a.winner))

    def test_feature_buffers(self):
        import wb.features.backend as feature_backend
        env = NativeWorkerEnv()
        state = env.reset(123)
        c, m = feature_backend.parts(state)
        self.assertEqual(c.data_ptr(), state.observation.context.ctypes.data)
        self.assertEqual(m.data_ptr(), state.observation.moves.ctypes.data)
        self.assertFalse(lib.wb_features(env._handle, c.data_ptr(), c.numel() - 1,
                                         m.data_ptr(), m.numel()))
        self.assertFalse(lib.wb_features(env._handle, c.data_ptr(), c.numel(),
                                         m.data_ptr(), m.numel() - 1))
        saved = c.clone(), m.clone()
        env.step(0)
        env.close()
        self.assertTrue(c.equal(saved[0]) and m.equal(saved[1]))


@unittest.skipUnless(CLI.exists(), "build the CLI first")
class Standalone(unittest.TestCase):
    def test_isolated_replay(self):
        seed = 97
        env = ShadowverseEnv()
        t = env.reset(seed)
        rng = random.Random(seed)
        expected, choices = [canonical(t)], []
        while not t.done:
            k = rng.randrange(len(t.actions))
            choices.append(str(k))
            t = env.step(k)
            expected.append(canonical(t))
        with TemporaryDirectory() as tmp:
            for path in (CLI, DECKS / "p1.json", DECKS / "p2.json"):
                shutil.copy(path, tmp)
            result = subprocess.run([str(Path(tmp) / CLI.name), str(seed), "p1.json", "p2.json"],
                                    cwd=tmp, input="\n".join(choices), capture_output=True,
                                    encoding="utf8", check=True, timeout=30,
                                    env={"PATH": "", "SystemRoot": os.environ.get("SystemRoot", "")})
        self.assertEqual([json.loads(row) for row in result.stdout.splitlines()],
                         [json.loads(row) for row in expected])

@unittest.skipUnless(hasattr(lib, "wb_decision"), "rebuild native simulator")
class ForcedSteps(unittest.TestCase):
    def test_worker_decisions(self):
        import numpy as np
        reference, worker = NativeWorkerEnv(), NativeWorkerEnv()
        worker.enable_forced_steps()
        forced = 0
        for seed in range(8):
            a, b = reference.reset(seed), worker.reset(seed)
            while True:
                while not a.done and len(a.actions) == 1:
                    a = reference.step(0)
                    forced += 1
                self.assertEqual((a.player, a.actions, a.done, a.rewards),
                                 (b.player, b.actions, b.done, b.rewards))
                if a.done:
                    break
                np.testing.assert_array_equal(a.observation.moves, b.observation.moves)
                np.testing.assert_array_equal(a.observation.context, b.observation.context)
                a, b = reference.step(0), worker.step(0)
        self.assertGreater(forced, 0)
