import importlib.util
import random
import unittest

import torch
import wb.features.h2.worker as worker_h2


@unittest.skipUnless(importlib.util.find_spec("_wb_features"), "build native features first")
class FeatureParity(unittest.TestCase):
    def test_games(self):
        import _wb_features
        for seed in range(24):
            env = (worker_h2.WorkerEnv() if seed < 12 else
                   worker_h2.WorkerEnv("w_zikkentai.json", "p1.json"))
            rng = random.Random(seed)
            state = env.reset(seed)
            while not state.done:
                for expected, actual in zip(worker_h2.parts(state), _wb_features.parts(state)):
                    torch.testing.assert_close(torch.from_numpy(actual), expected, rtol=0, atol=0)
                state = env.step(rng.randrange(len(state.actions)))

    def test_fusion_and_modified_cards(self):
        from dataclasses import replace
        from wb.game.mechanics import HandCard
        from wb.game.effects import fusion
        import _wb_features

        state = worker_h2.WorkerEnv().reset(17)
        player = state.observation.own
        card = HandCard(10933110, 3)
        card.materials = (10001110,)
        card.attack_bonus = 2
        card.health_bonus = 1
        player.hand[:] = [card] + [10001110] * 8
        state = replace(state, actions=(("end",), *fusion.moves(player)))
        self.assertEqual(len(state.actions), 256)
        for expected, actual in zip(worker_h2.parts(state), _wb_features.parts(state)):
            torch.testing.assert_close(torch.from_numpy(actual), expected, rtol=0, atol=0)
