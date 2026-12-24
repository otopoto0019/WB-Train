import unittest
import numpy as np
from wb.models.policy import EmbeddingPolicy
from wb.environment.native_env import NativeWorkerEnv, advance_group, lib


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
        from wb.environment.native_env import write_group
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

    def test_replay(self):
        import torch
        from types import SimpleNamespace
        from unittest.mock import patch
        import wb.rollout.replay as cr
        import wb.rollout.opponent_pool as pool
        args = SimpleNamespace(seed=3, p1="p1.json", p2="p2.json", opponent_action="argmax")
        model = EmbeddingPolicy(1288)
        for capacity in (4000, 2**22):
            results = []
            for mode in ("0", "1"):
                buf = torch.empty(1, capacity)
                pool.init_worker([model, model], buf)
                with patch.dict("os.environ", WB_DIRECT_ROWS=mode):
                    result = pool.play(0, [(-1,-1), (0,1), (-1,-1)], args, False, 0)
                    results.append(cr.receive(result, buf, 0))
            (a, x), (b, y) = results
            self.assertEqual(x, y)
            self.assertEqual(len(a), len(b))
            for (da, pa, ca), (db, pb, cb) in zip(a, b):
                self.assertEqual((da, ca), (db, cb))
                for left, right in zip(pa, pb):
                    np.testing.assert_array_equal(left, right)

    @unittest.skipUnless(hasattr(lib, "wb_sample"), "build native sampler")
    def test_sampler(self):
        import torch
        from wb.rollout.sampler import sample
        sizes = [3, 2, 1, 4]
        for x in (torch.arange(10, dtype=torch.float32), torch.full((10,), 1e25)):
            for seed in range(10):
                torch.manual_seed(seed)
                expected = sample(x, sizes, "compatible")
                state = torch.get_rng_state()
                torch.manual_seed(seed)
                self.assertEqual(sample(x, sizes, "native"), expected)
                self.assertTrue(torch.equal(torch.get_rng_state(), state))
        with self.assertRaises(ValueError):
            sample(torch.full((10,), float("nan")), sizes, "native")

    def test_packed_weights(self):
        import wb.rollout.inference.scorer as cpu_features
        import torch
        from wb.models.policy import EmbeddingPolicy
        model = EmbeddingPolicy(1288)
        packed = cpu_features.make_scorer(model, pack_weights=True)
        ref = cpu_features.make_scorer(model)
        x, moves = torch.randn(2, 1140), torch.zeros(9, 148)
        with torch.inference_mode():
            for _ in range(2):
                model.net[0].weight.add_(0.001)
                packed.refresh()
                torch.testing.assert_close(packed(x, moves, [4,5]), ref(x, moves, [4,5]),
                                           atol=2e-6, rtol=1e-4)

    def test_refill(self):
        import torch
        from types import SimpleNamespace
        from unittest.mock import patch
        import wb.rollout.opponent_pool as pool
        args = SimpleNamespace(seed=1, p1="p1.json", p2="p2.json", opponent_action="argmax")
        model = EmbeddingPolicy(1288)
        pool.init_worker([model, model])
        matches = [(-1,-1), (0,0), (0,1)]*2
        with patch.dict("os.environ", WB_ACTIVE_GAMES="2"):
            rounds, finished = pool.play(8, matches, args, False)
        self.assertEqual(sorted(r[0] for r in finished), list(range(8,14)))
        for decisions, _, choices in rounds:
            self.assertLessEqual(len(decisions), 2)
            self.assertEqual(len(decisions), len(choices))
            for number, seat, *_ in decisions:
                self.assertIn(matches[number-8][1], (-1,seat))
