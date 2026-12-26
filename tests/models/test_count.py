import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from wb.features.h2.fusion import expand
from wb.models.checkpoint import load_model, save_policy
from wb.models.count import attach_count
from wb.models.policy import EmbeddingPolicy
from wb.models.projection import split_logits
from wb.rollout.inference.scorer import make_scorer


def candidates(n):
    moves = np.zeros((1+n, 148), np.float32)
    moves[0, 1] = 1
    for i in range(n):
        moves[i+1, 5] = 1
        moves[i+1, 10:14] = np.log1p([1, 0, 1, i+1])
        moves[i+1, 108] = 2
        moves[i+1, 112] = i+1
    return torch.from_numpy(expand(moves, (n,)))


class CountTests(unittest.TestCase):
    def test_mass_mask_greedy_and_gradient(self):
        model = EmbeddingPolicy(1288, depth=1)
        attach_count(model)
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
            model.net[0].weight[0, 1145] = 8
            model.net[-1].weight[0, 0] = 1
            model.fusion_count.output.bias[1] = 6
        moves = [candidates(i) for i in (1, 3, 8)]
        c = torch.zeros(3, 1140)
        logits = split_logits(model, c, torch.cat(moves), list(map(len, moves)))
        for m, scores in zip(moves, logits.split(list(map(len, moves)))):
            k = (m[:, 12:28:2] != 0).sum(1)
            n = int(k.max())
            self.assertEqual(k[scores.argmax()], min(2, n))
            torch.testing.assert_close(scores[1:].logsumexp(0), torch.tensor(8.))
            mass = torch.stack([scores[k == i].logsumexp(0) for i in range(1, n+1)])
            torch.testing.assert_close(mass - 8, model.fusion_count.output.bias[:n].log_softmax(0))
        (-logits[-1]).backward()
        self.assertLess(model.fusion_count.output.bias.grad[7], 0)

    def test_dense_worker_and_reload(self):
        model = EmbeddingPolicy(1288)
        attach_count(model)
        c, m = torch.rand(1, 1140), candidates(4)
        expected = model(torch.cat((c.expand(len(m), -1), m), 1))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "count.pt"
            save_policy(model, 1288, path)
            loaded = load_model(path)
            with torch.inference_mode():
                torch.testing.assert_close(make_scorer(loaded)(c, m, [len(m)]), expected)
