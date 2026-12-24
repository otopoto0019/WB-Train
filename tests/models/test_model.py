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

    def test_set_11_checkpoint_upgrade(self):
        from wb.paths import OPPONENTS
        from wb.models.checkpoint import upgrade_rotation_weights
        checkpoint = torch.load(OPPONENTS/'policy1000000_I_G_3l.pt', map_location='cpu', weights_only=True)
        state = dict(checkpoint['state_dict'])
        state.update({'value_net.'+k: v for k, v in checkpoint['value_state_dict'].items()})
        old = state['card_embedding.weight']
        upgrade_rotation_weights(state)
        model = EmbeddingPolicyWithBaseline(1288, 1140, depth=3)
        model.load_state_dict(state)
        self.assertTrue(torch.equal(old[1], model.card_embedding.weight[1]))
        self.assertFalse(model.card_embedding.weight[VOCAB[11101110]].any())
        x = torch.randn(5, 1140)
        expected = model.value_net[-2:](model.value_net[:2](x))
        self.assertTrue(torch.equal(model.value_net(x), expected))

    def test_views(self):
        for key in focus.topics:
            compile(focus.extract(key), key, 'exec')
