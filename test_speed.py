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
