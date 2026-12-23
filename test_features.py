import importlib.util
import random
import unittest

import torch
import worker_h2


@unittest.skipUnless(importlib.util.find_spec("_wb_features"), "build native features first")
class FeatureParity(unittest.TestCase):
    def test_games(self):
        import _wb_features
        for seed in range(12):
            env = worker_h2.WorkerEnv()
            rng = random.Random(seed)
            state = env.reset(seed)
            while not state.done:
                for expected, actual in zip(worker_h2.parts(state), _wb_features.parts(state)):
                    torch.testing.assert_close(torch.from_numpy(actual), expected, rtol=0, atol=0)
                state = env.step(rng.randrange(len(state.actions)))
