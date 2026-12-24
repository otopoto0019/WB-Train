import unittest
import torch
import tools.focus as focus
from wb.environment.python_env import VOCAB
from wb.models.value import EmbeddingPolicyWithBaseline


class CheckModel(unittest.TestCase):
    def test_export(self):
        ns = {}
        exec(focus.standalone(), ns)
        self.assertEqual(ns['VOCAB_SIZE'], max(VOCAB.values())+1)
        a = EmbeddingPolicyWithBaseline(1288, 1140, depth=3)
        b = ns['EmbeddingPolicyWithBaseline'](1288, 1140, depth=3)
        b.load_state_dict(a.state_dict())
        x = torch.randn(8,1288)
        x[:, -40::4] = torch.arange(10)
        self.assertTrue(torch.equal(a(x), b(x)))
        self.assertTrue(torch.equal(a.value_net(x[:, :1140]), b.value_net(x[:, :1140])))
        (b(x).sum()+b.value_net(x[:, :1140]).sum()).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in b.parameters()))

    def test_views(self):
        for key in focus.topics:
            compile(focus.extract(key), key, 'exec')
