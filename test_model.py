import unittest
import torch
import focus
import train_policy as tp


class CheckModel(unittest.TestCase):
    def test_export(self):
        ns = {}
        exec(focus.standalone(), ns)
        self.assertEqual(ns['VOCAB_SIZE'], max(tp.VOCAB.values())+1)
        a = tp.EmbeddingPolicyWithBaseline(1288, 1140, depth=3)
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
