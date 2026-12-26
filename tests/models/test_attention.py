import tempfile
import unittest
from pathlib import Path

import torch

from tests.models.test_count import candidates
from wb.models.cards import HAND, attach, encode, value_scores
from wb.models.checkpoint import load_model, save_policy
from wb.models.count import attach_count
from wb.models.projection import split_logits
from wb.models.value import EmbeddingPolicyWithBaseline


class AttentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)
        self.model = EmbeddingPolicyWithBaseline(1288, 1140)
        attach(self.model, "shared")
        self.c = torch.zeros(2, 1140)
        self.c[0, HAND:HAND+14:7] = torch.tensor([1., 2.]).log1p()
        self.moves = [candidates(3), candidates(2)]

    def test_upgrade_and_padding(self):
        model, c = self.model, self.c
        inputs = (c, torch.cat(self.moves), list(map(len, self.moves)))
        logits = split_logits(model, *inputs)
        value = value_scores(model, c)
        attach(model, "transformer", migrate=True)
        torch.testing.assert_close(logits, split_logits(model, *inputs), rtol=0, atol=0)
        torch.testing.assert_close(value, value_scores(model, c), rtol=0, atol=0)
        with torch.no_grad():
            att = model.cards.attention
            att.delta.weight.normal_()
            att.output.weight.normal_()
            other = c.clone()
            other[:, HAND+62] = 10
            other[0, HAND:HAND+14] = c[0, HAND:HAND+14].reshape(2, 7).flip(0).flatten()
            def features(x):
                _, pool, memory = encode(model, x)
                result = att.cross(torch.ones(2, 218), memory, None)
                return pool, result
            pool, result = features(c)
            self.assertTrue(result.isfinite().all())
            self.assertFalse(pool[1].any())
            torch.testing.assert_close((pool, result), features(other))

    def test_candidate_gradients_and_restore(self):
        model, c = self.model, self.c
        attach(model, "transformer")
        attach_count(model)
        att = model.cards.attention
        with torch.no_grad():
            att.delta.weight.normal_(std=.02)
            att.output.weight.normal_(std=.02)
        logits = split_logits(model, c, torch.cat(self.moves), list(map(len, self.moves)))
        def dense(net):
            return torch.cat([net(torch.cat((row.expand(len(m), -1), m), 1))
                              for row, m in zip(c, self.moves)])
        torch.testing.assert_close(logits, dense(model))
        logits.square().mean().backward()
        for layer in (att.encoder.self_attn.out_proj, att.query, att.kv, att.delta):
            self.assertGreater(layer.weight.grad.abs().sum(), 0.)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "transformer.pt"
            save_policy(model, 1288, path)
            restored = load_model(path, with_value=True)
            with torch.inference_mode():
                torch.testing.assert_close(logits, dense(restored))
                torch.testing.assert_close(value_scores(model, c), value_scores(restored, c))
