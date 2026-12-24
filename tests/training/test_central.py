import os
from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np
import torch

import wb.rollout.inference.central as central
from wb.rollout.worker import PackedRows
from wb.models.policy import EmbeddingPolicy


class CentralInference(TestCase):
    @mock.patch.dict(os.environ)
    def test_inference_mode(self):
        os.environ.pop("WB_INFERENCE", None)
        self.assertFalse(central.enabled())
        os.environ["WB_INFERENCE"] = "central"
        self.assertTrue(central.enabled())
        os.environ["WB_INFERENCE"] = "worker"
        self.assertFalse(central.enabled())
        os.environ["WB_INFERENCE"] = "invalid"
        with self.assertRaises(ValueError):
            central.enabled()

    def test_routing(self):
        def part(worker, game, seat, n):
            packed = PackedRows(np.zeros((1, 3), np.float32), np.zeros((n, 2), np.float32))
            return worker, [(game, seat, n)], packed

        groups = {0: [part(0, 7, 1, 2), part(1, 9, 0, 3)], 1: [part(0, 8, 0, 3)]}
        history = []
        with mock.patch.object(central, "predict", side_effect=[
            torch.tensor([0., -1000., -1000., 0., -1000.]), torch.tensor([0., 1., 2.])
        ]) as predict:
            commands = central.decide(groups, ["learner", "fixed"],
                                      SimpleNamespace(opponent_action="argmax"), 7, history, None)
        self.assertEqual(predict.call_count, 2)
        self.assertEqual(commands, {0: {7: 0, 8: 2}, 1: {9: 1}})
        self.assertEqual([h[1:] for h in history], [(0, 1, 0), (2, 0, 1)])

    def test_logits(self):
        model = EmbeddingPolicy(1288, depth=3)
        packed = PackedRows(torch.randn(2, 1140).numpy(), torch.randn(5, 148).numpy())
        packed.moves[:, -40::4] = np.arange(10)
        expected = model(torch.cat(packed.unpack([2, 3])))
        torch.testing.assert_close(central.predict(model, packed, [2, 3]), expected)
