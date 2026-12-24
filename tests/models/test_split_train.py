import unittest
import torch

import wb.training.cuda.transfer as compact_rows
from wb.models.projection import split_logits
from wb.models.policy import Policy, EmbeddingPolicy


class SplitTraining(unittest.TestCase):
    def check_device(self, device):
        sizes = [2, 255, 1, 7]
        for model in (Policy(1288), EmbeddingPolicy(1288, depth=3)):
            model.to(device)
            rows = []
            for size in sizes:
                moves = torch.randn(size, 148)
                moves[:, -40::4] = torch.arange(10)
                rows.append(compact_rows.CompactRow(torch.randn(1140).numpy(), moves.numpy()))
            contexts, moves = compact_rows.tensors(rows, device)
            repeated = torch.repeat_interleave(contexts, torch.tensor(sizes, device=device), dim=0)
            ref = model(torch.cat((repeated, moves), dim=1))
            actual = split_logits(model, contexts, moves, sizes)
            torch.testing.assert_close(actual, ref, atol=2e-6, rtol=1e-5)
            weights = torch.randn_like(ref) / len(ref)
            grads = [torch.autograd.grad(y, tuple(model.parameters()), weights)
                     for y in (actual, ref)]
            for a, b in zip(*grads):
                torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-4)

    def test_cpu(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            self.check_device("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda(self):
        self.check_device("cuda")
