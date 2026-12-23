import unittest
import torch

import worker_h2
from catalog import ROOT, deck
from native_env import NativeEnv, NativeWorkerEnv, lib


@unittest.skipUnless(lib, "build wb_sim first")
class FusionMasks(unittest.TestCase):
    def test_full_hand_and_selected_action(self):
        # Seed 3 reaches four fusion sources with eight materials each.
        cards = deck(ROOT / "w_zikkentai.json", False)
        decks = (cards, cards)
        ref = worker_h2.WorkerEnv(_decks=decks)
        public = NativeEnv(_decks=decks)
        fast = NativeWorkerEnv(_decks=decks)
        envs = ref, public, fast
        states = [env.reset(3) for env in envs]
        selected = False
        for _ in range(20):
            a, b, c = states
            self.assertEqual(a.actions, b.actions)
            self.assertEqual(len(a.actions), len(c.actions))
            if len(a.actions) > 1:
                context, moves = worker_h2.parts(a)
                self.assertTrue(torch.equal(context, torch.from_numpy(c.observation.context)))
                self.assertTrue(torch.equal(moves, torch.from_numpy(c.observation.moves)))
            if selected:
                self.assertFalse(any(x[0] == "fuse" for x in a.actions))
                return
            index = 0
            if ("fuse", 8, *range(8)) in a.actions:
                index = 4 * 255
                self.assertEqual(a.actions[index], ("fuse", 8, *range(8)))
                selected = True
            states = [env.step(index) for env in envs]
        self.fail("full hand was never reached")
