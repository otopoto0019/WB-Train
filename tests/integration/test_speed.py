import unittest
import wb.rollout.opponent_pool as pool


class SpeedTests(unittest.TestCase):
    def test_grouping(self):
        for count in range(1, 34):
            plan = list(pool.schedule(count, 2, .5, 0))
            for jobs in range(1, count+1):
                self.assertCountEqual(plan, pool.group_matches(plan, jobs))

    def test_fusion_transfer(self):
        import torch
        import wb.rollout.replay as cr
        buf = torch.empty(1, 3000)
        writer = cr.RoundWriter(buf, 0)
        ctx = torch.randn(1140)
        moves = torch.zeros(256, 148)
        moves[:, 5] = 1
        moves[:, 11] = torch.arange(256)
        _, _, meta = writer.pack([(ctx, moves)], [256])
        self.assertEqual(len(meta), 4)
        rounds, _ = cr.receive(([(None, meta, None)], []), buf, 0)
        self.assertTrue((rounds[0][1].moves == moves.numpy()).all())

    def test_fusion_gradients(self):
        from unittest.mock import patch
        import torch
        from wb.models.projection import split_logits
        from wb.models.policy import EmbeddingPolicy
        model = EmbeddingPolicy(1288)
        c = torch.randn(1, 1140)
        moves = torch.randn(16, 148).repeat(10, 1)
        moves[:, 108::4] = torch.arange(10)
        moves[1:, 5] = 1
        def run(mode):
            with patch.dict("os.environ", WB_SHARE_FUSION=mode):
                y = split_logits(model, c, moves, [160])
                return (y, *torch.autograd.grad(y.mean(), tuple(model.parameters())))
        for a, b in zip(run("0"), run("1")):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-4)

    def test_sparse_history(self):
        from unittest.mock import patch
        import torch
        from wb.models.projection import context_projection
        x = torch.randn(4, 1140)
        x[:, 415:1040] = 0
        x[0, 416] = x[2, 1039] = 1
        layer = torch.nn.Linear(1140, 64)
        with patch.dict("os.environ", WB_SPARSE_HISTORY="1"):
            y = context_projection(x, layer.weight, layer.bias)
        ref = layer(x)
        torch.testing.assert_close(y, ref)
        for a, b in zip(*(torch.autograd.grad(v.sum(), tuple(layer.parameters())) for v in (y, ref))):
            torch.testing.assert_close(a, b)

    def test_hierarchical(self):
        import torch
        import math
        from wb.models.policy import EmbeddingPolicy
        from wb.models.projection import split_logits
        model = EmbeddingPolicy(1288)
        model.hierarchical = True
        x = torch.randn(2, 1140)
        m = torch.zeros(6, 148)
        for i, slots in enumerate(((0, 1), (0, 2), (0, 1, 2), (1, 0)), 1):
            m[i, 5] = 1
            for j, slot in enumerate(slots):
                m[i, 10+2*j] = math.log(2)
                m[i, 11+2*j] = math.log1p(slot)
        logits = split_logits(model, x, m, [5, 1])
        torch.testing.assert_close(logits[:5], model(torch.cat((x[:1].expand(5,-1), m[:5]), 1)))
        logits.sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
            prob = split_logits(model, x, m, [5, 1])[:5].softmax(0)
            torch.testing.assert_close(prob, torch.tensor([.5, 1/12, 1/12, 1/12, .25]))

    def test_hierarchical_checkpoint(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import torch
        from wb.models.policy import EmbeddingPolicy
        from wb.models.checkpoint import save_policy
        from wb.evaluation.compare import load_model
        model = EmbeddingPolicy(1288)
        model.hierarchical = True
        rows = torch.zeros(2, 1288)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "hier.pt"
            save_policy(model, 1288, path)
            restored = load_model(path)
            self.assertTrue(restored.hierarchical)
            torch.testing.assert_close(model(rows), restored(rows))

    def test_full_hand_hierarchy(self):
        import math
        import torch
        from wb.models.policy import EmbeddingPolicy
        from wb.models.projection import split_logits
        rows = torch.zeros(256, 148)
        rows[1:, 5] = 1
        for mask in range(1, 256):
            slots = [8] + [i for i in range(8) if mask & (1 << i)]
            for j, slot in enumerate(slots):
                rows[mask, 10+2*j] = math.log(2)
                rows[mask, 11+2*j] = math.log1p(slot)
        model = EmbeddingPolicy(1288)
        model.hierarchical = True
        seen = []
        model.net[2].register_forward_pre_hook(lambda _, args: seen.append(len(args[0])))
        logits = split_logits(model, torch.zeros(1, 1140), rows, [256])
        self.assertEqual(seen, [9])  # End turn plus eight singleton materials
        self.assertEqual(len(logits), 256)
        self.assertTrue(torch.isfinite(logits).all())

class ExpansionTests(unittest.TestCase):
    def test_batch_slot_order(self):
        import itertools
        import torch
        from wb.features.h2.fusion import expand_batch
        for n in range(1, 9):
            moves = torch.zeros(n+2, 148)
            moves[1:-1, 112] = torch.arange(1, n+1)
            moves[-1, 0] = 9
            out = expand_batch([(None, moves)], [(n,)], [2**n+1])
            expected = [list(ids)+[0]*(9-k) for k in range(1, n+1)
                        for ids in itertools.combinations(range(1,n+1), k)]
            self.assertEqual(out[1:-1,112::4].tolist(), expected)
            self.assertEqual(out[-1,0], 9)

class DynamicBatchTests(unittest.TestCase):
    def test_grow_and_shrink(self):
        import torch
        from wb.rollout.inference.scorer import make_scorer
        from wb.models.policy import EmbeddingPolicy
        from wb.models.projection import split_logits
        model = EmbeddingPolicy(1288)
        score = make_scorer(model)
        with torch.inference_mode():
            for sizes in ([2, 5], [1000, 253], [9], [8192], [8193]):
                c = torch.randn(len(sizes), 1140)
                m = torch.randn(sum(sizes), 148)
                m[:,108::4] = torch.arange(10)
                torch.testing.assert_close(score(c, m, sizes), split_logits(model, c, m, sizes),
                                           rtol=1e-4, atol=2e-6)
