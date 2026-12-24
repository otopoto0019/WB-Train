import unittest
import numpy as np
from native_env import NativeWorkerEnv, advance_group, lib


@unittest.skipUnless(hasattr(lib, "wb_step_batch"), "build native batch API")
class BatchTests(unittest.TestCase):
    def test_batch(self):
        games = {}
        refs = []
        for i in range(6):
            env, ref = NativeWorkerEnv(), NativeWorkerEnv()
            env.enable_forced_steps()
            ref.enable_forced_steps()
            games[i] = [env, env.reset(i)]
            refs.append(ref)
            ref.reset(i)
        for _ in range(20):
            ids = [i for i, (_, t) in games.items() if not t.done]
            if not ids:
                break
            choices = [i % len(games[i][1].actions) for i in ids]
            advance_group(games, ids, choices)
            for i, choice in zip(ids, choices):
                t, expected = games[i][1], refs[i].step(choice)
                self.assertEqual((t.done, t.actions, t.rewards, t.player),
                                 (expected.done, expected.actions, expected.rewards, expected.player))
                if not t.done:
                    np.testing.assert_array_equal(t.observation.moves, expected.observation.moves)

    def test_output_buffers(self):
        import torch
        from native_env import write_group
        envs = [NativeWorkerEnv() for _ in range(3)]
        for env in envs:
            env.defer_features = True
        states = [env.reset(i) for i, env in enumerate(envs)]
        refs = [NativeWorkerEnv().reset(i).observation for i in range(3)]
        c = torch.empty(3, 1140)
        m = torch.empty(sum(len(obs.moves) for obs in refs), 148)
        write_group(states, c, m)
        np.testing.assert_array_equal(c, np.stack([obs.context for obs in refs]))
        np.testing.assert_array_equal(m, np.concatenate([obs.moves for obs in refs]))
        with self.assertRaises(ValueError):
            write_group(states, c, m[:-1])
