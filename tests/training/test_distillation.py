from argparse import Namespace
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import torch

from tools.collect_lethal import collect, replay
from wb.environment.python_env import ShadowverseEnv
from wb.models.cards import attach
from wb.models.checkpoint import load_model
from wb.models.value import EmbeddingPolicyWithBaseline
from wb.paths import DECKS, OPPONENTS
from wb.training.distillation import Teacher, pack, winning_set_loss


class DistillationTests(TestCase):
    def test_set_probability_and_gradient(self):
        scores = torch.tensor([1., 2., 3., 4., 5.]).log().requires_grad_()
        mask = torch.tensor([True, False, True, True, True])
        loss = winning_set_loss(scores, mask, [3, 2])
        self.assertAlmostEqual(loss.item(), -math.log(4/6) / 2)
        loss.backward()
        torch.testing.assert_close(scores.grad, torch.tensor([-1/24, 1/6, -1/8, 0., 0.]))
        extreme = torch.tensor([1000., -1000.])
        self.assertEqual(winning_set_loss(extreme, mask[:2].flip(0), [2]), 2000.)

    def test_collect_replay_and_update(self):
        deck = DECKS / "w_zikkentai.json"
        args = Namespace(deck=deck, seed=20_000_001, games=1, hp=10, max_actions=24,
                         nodes=12, depth=10)
        source = load_model(OPPONENTS / "policy1000000_I_G_3l.pt")
        data = collect(args, source)
        proof = data["metadata"]["proofs"][0]
        lines = proof["lines"]
        self.assertGreaterEqual(len(lines), 2)
        self.assertGreater(len(data["sizes"]), 1)
        self.assertEqual(data["positive"][:data["sizes"][0]].sum(), len(lines))
        with self.assertRaises(ValueError):
            replay(ShadowverseEnv(deck, deck), args.seed, proof["prefix"], (("end",),), proof["seat"])
        with TemporaryDirectory() as folder:
            path = Path(folder) / "teacher.pt"
            torch.save(data, path)
            teacher = Teacher(path)
            model = EmbeddingPolicyWithBaseline(1288, 1140)
            attach(model, "shared")
            model.hierarchical = True
            rng = torch.get_rng_state()
            loss = teacher.loss(model, "cpu", 2, 42, 10)
            self.assertTrue(torch.equal(loss, teacher.loss(model, "cpu", 2, 42, 10)))
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            loss.backward()
            self.assertTrue(model.cards.static.weight.grad.abs().sum() > 0)
            self.assertTrue(all(p.grad is None for p in model.value_net.parameters()))

    def test_invalid_data(self):
        with self.assertRaises(ValueError):
            pack([], {})
        data = pack([(torch.zeros(1140), torch.zeros(2, 148), torch.tensor([False, False]))], {})
        with TemporaryDirectory() as folder:
            path = Path(folder) / "teacher.pt"
            torch.save(data, path)
            with self.assertRaisesRegex(ValueError, "正解手"):
                Teacher(path)
            data["schema"] = "mismatch"
            torch.save(data, path)
            with self.assertRaisesRegex(ValueError, "スキーマ"):
                Teacher(path)
