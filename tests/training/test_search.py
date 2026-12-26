from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import torch

from tools.collect_search import collect, verify
from tools.selfplay_search import promote
from wb.environment.python_env import ShadowverseEnv
from wb.models.checkpoint import load_model
from wb.paths import DECKS, OPPONENTS
from wb.training.distillation import Teacher, winning_set_loss


class SearchTests(TestCase):
    def test_search_replay_loss_and_validation(self):
        args = Namespace(deck=DECKS / "w_zikkentai.json", seed=20_000_001, games=1,
                         nodes=32, margin=0., turn=4, wins_only=False)
        model = load_model(OPPONENTS / "policy1000000_I_G_3l.pt", with_value=True)
        data = collect(args, model)
        proofs = data["metadata"]["proofs"]
        self.assertTrue(any(p["won"] for p in proofs))
        self.assertTrue(any(not p["won"] for p in proofs))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "teacher.pt"
            torch.save(data, path)
            with self.assertRaisesRegex(ValueError, "形式"):
                Teacher(path)
            teacher = Teacher(path, search=True)
            self.assertEqual(teacher.weights.tolist(), [1 if p["won"] else .25 for p in proofs])
            loss = teacher.loss(model, "cpu", 8, 77, 1)
            self.assertEqual(loss, teacher.loss(model, "cpu", 8, 77, 1))
            loss.backward()
            self.assertGreater(model.net[0].weight.grad.abs().sum(), 0.)
            self.assertTrue(all(p.grad is None for p in model.value_net.parameters()))
            record = next(p for p in proofs if not p["won"])
            record["baseline"] = record["score"]
            torch.save(data, path)
            with self.assertRaisesRegex(ValueError, "改善幅"):
                Teacher(path, search=True)

    def test_invalid_replay(self):
        deck = DECKS / "w_zikkentai.json"
        env = ShadowverseEnv(deck, deck)
        root = env.reset(123)
        with self.assertRaisesRegex(ValueError, "未完了"):
            verify(env, 123, [], root, (), False)
        with self.assertRaisesRegex(ValueError, "勝利手順"):
            verify(env, 123, [], root, (root.actions[0],), True)

    def test_confidence_and_promotion(self):
        logits = torch.zeros(4, requires_grad=True)
        mask = torch.tensor([True, False, True, False])
        winning_set_loss(logits, mask, [2, 2], torch.tensor([1., .25])).backward()
        torch.testing.assert_close(logits.grad[:2], 4 * logits.grad[2:])
        result = {"seed_win_rate_ci95": [.52, .57]}
        self.assertFalse(promote(result, 2))
        self.assertTrue(promote(result, 512))
        self.assertFalse(promote({"seed_win_rate_ci95": [.5, .54]}, 512))
