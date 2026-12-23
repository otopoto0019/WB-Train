import unittest
import opponent_pool as pool


class SpeedTests(unittest.TestCase):
    def test_grouping(self):
        for count in range(1, 34):
            plan = list(pool.schedule(count, 2, .5, 0))
            for jobs in range(1, count+1):
                self.assertCountEqual(plan, pool.group_matches(plan, jobs))

    def test_fusion_transfer(self):
        import torch
        import compact_rows as cr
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
        from split_logits import split_logits
        from train_policy import EmbeddingPolicy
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
        from split_logits import context_projection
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
