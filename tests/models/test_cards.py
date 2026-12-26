import argparse
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import torch

from wb.environment.python_env import ShadowverseEnv, VOCAB
from wb.features.encoder import input_parts, policy_inputs
from wb.game.catalog import CARDS
from wb.models.cards import HAND, TAGS, attach, encode, slots, static_table, value_scores
from wb.models.checkpoint import load_model, save_policy
from wb.models.factory import create_model
from wb.models.projection import split_logits
from wb.models.value import EmbeddingPolicyWithBaseline
from wb.paths import DECKS, OPPONENTS
from wb.rollout.collector import sync_policy
from wb.rollout.inference.scorer import make_scorer
from wb.training.gradient import policy_parameters


class CardTests(TestCase):
    def setUp(self):
        torch.manual_seed(306)
        deck = DECKS / "w_zikkentai.json"
        self.state = ShadowverseEnv(deck, deck).reset(42)

    def test_static_table_and_context_ids(self):
        table = static_table()
        self.assertEqual(table.shape, (len(VOCAB) + 1, 40))
        self.assertFalse(table[0].any())
        self.assertTrue(table.any(0).all())
        cid = next(i for i, card in CARDS.items() if "【守護】" in card["abilities"])
        row = table[VOCAB[cid]]
        self.assertEqual(row[TAGS.index("【守護】") - len(TAGS)], 1)
        self.assertAlmostEqual(row[0].item(), CARDS[cid]["cost"] / 10)
        context = torch.zeros(len(table), 1140)
        ids = torch.arange(len(table))
        context[:, HAND] = ids.float().log1p()
        self.assertTrue(torch.equal(slots(context)[0][:, 0], ids))

    def test_pooling_masks_empty_slots_and_preserves_zones(self):
        model = EmbeddingPolicyWithBaseline(1288, 1140)
        attach(model, "shared")
        c, _ = input_parts(self.state, 1288, True)
        swapped = c.clone()
        swapped[HAND:HAND+14] = c[HAND:HAND+14].view(2, 7).flip(0).flatten()
        swapped[HAND+62] = 9  # Nonzero field on padding must be ignored.
        _, pool = encode(model, torch.stack([c, swapped]))
        torch.testing.assert_close(pool[0], pool[1])
        self.assertTrue(pool[:, :32].any())
        self.assertFalse(pool[:, 32:].any())

    def test_migration_checkpoint_and_value(self):
        args = argparse.Namespace(candidate_features="h2", value_baseline=True, card_embedding=True,
                                  depth=3, hidden=64, hierarchical_fusion=False, card_encoder="off",
                                  load=OPPONENTS / "policy1000000_I_G_3l.pt")
        parser = argparse.ArgumentParser()
        old, width = create_model(self.state, args, parser)
        x = policy_inputs(self.state, old)
        with TemporaryDirectory() as folder:
            for mode in ("static", "shared"):
                args.card_encoder = mode
                model, _ = create_model(self.state, args, parser)
                self.assertTrue(torch.equal(old(x), model(x)))
                self.assertTrue(torch.equal(value_scores(old, x[:, :1140]),
                                            value_scores(model, x[:, :1140])))
                with torch.no_grad():
                    model.cards.static.weight.fill_(.02)
                    if mode == "shared":
                        model.cards.policy.weight.fill_(.02)
                        model.value_net.zone.weight.fill_(.02)
                path = Path(folder) / (mode + ".pt")
                save_policy(model, width, path)
                restored = load_model(path)
                self.assertEqual(restored.cards.mode, mode)
                self.assertTrue(torch.equal(model(x), restored(x)))
                training, _ = create_model(self.state, argparse.Namespace(**{
                    **vars(args), "load": path, "card_encoder": None}), parser)
                torch.testing.assert_close(model.state_dict(), training.state_dict(), atol=0, rtol=0)
                if mode == "static":
                    promoted, _ = create_model(self.state, argparse.Namespace(**{
                        **vars(args), "load": path, "card_encoder": "shared"}), parser)
                    self.assertTrue(torch.equal(model(x), promoted(x)))

    def test_worker_sync_dense_split_and_gradients(self):
        ctx, moves = input_parts(self.state, 1288, True)
        for mode in ("static", "shared"):
            model = EmbeddingPolicyWithBaseline(1288, 1140)
            attach(model, mode)
            worker = deepcopy(model)
            scorer = make_scorer(worker, pack_weights=True)
            with torch.no_grad():
                model.cards.static.weight.add_(.1)
            sync_policy(worker, model)
            ref = model(policy_inputs(self.state, model))
            sizes = [len(moves)] * 2
            inputs = ctx.repeat(2, 1), moves.repeat(2, 1), sizes
            scores = split_logits(model, *inputs)
            torch.testing.assert_close(scores, ref.repeat(2))
            torch.testing.assert_close(scores, scorer(*inputs))
            scores.square().sum().backward()
            params = {id(p) for p in policy_parameters(model)}
            for p in model.cards.parameters():
                self.assertIn(id(p), params)
                self.assertTrue(p.grad.isfinite().all() and p.grad.abs().sum() > 0)
            if mode == "shared":
                model.zero_grad()
                with torch.no_grad():
                    model.value_net.base[-2].weight.fill_(.1)
                value_scores(model, ctx.unsqueeze(0)).sum().backward()
                self.assertTrue(model.cards.entity[0].weight.grad.abs().sum() > 0)
                self.assertTrue(model.value_net.zone.weight.grad.abs().sum() > 0)
