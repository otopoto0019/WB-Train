from unittest import TestCase
import torch

from wb.environment.python_env import ShadowverseEnv
from wb.evaluation.beam import advance, plan_turn
from wb.evaluation.lethal import fork, state_key
from wb.features.encoder import policy_inputs
from wb.models.value import EmbeddingPolicyWithBaseline


class BeamTests(TestCase):
    def setUp(self):
        self.env = ShadowverseEnv()
        self.env.reset(123)
        self.env.step(0)
        self.env.step(0)
        self.game = self.env._game
        self.own, self.other = self.game.players
        self.own.hand.clear()
        self.own.extra = False
        for _ in range(2):
            u = self.game.summon(self.own, 10001110)
            u.fresh = False
            u.atk = 2
        self.model = EmbeddingPolicyWithBaseline(1288, 1140)
        with torch.no_grad():
            for p in self.model.parameters():
                p.zero_()

    def plan(self, **kw):
        t = self.env._transition()
        return plan_turn(self.env, t, self.model, self.model(policy_inputs(t, self.model)), **kw)

    def test_win_line_and_hidden_invariance(self):
        self.other.hp = 4
        key = state_key(self.game)
        result = self.plan()
        self.assertEqual(key, state_key(self.game))
        self.assertTrue(result.won)
        self.assertEqual(len(result.line), 2)
        self.other.hand.reverse()
        self.own.deck.reverse()
        self.other.deck.reverse()
        self.assertEqual(self.plan().line, result.line)
        for action in result.line:
            self.game.step(action)
        self.assertEqual(self.game.winner, 0)

    def test_node_budget_and_value_ranking(self):
        self.assertFalse(self.plan(nodes=1).line)
        self.assertFalse(self.plan().line)
        # Assign higher value to boards where the enemy has taken damage.
        from unittest.mock import patch
        from wb.models.cards import PLAYER_WIDTH
        def evaluate(model, x):
            return -x[:, 2 + PLAYER_WIDTH].expm1() / 20
        with patch("wb.evaluation.beam.value_scores", evaluate):
            result = self.plan(prior=0)
        self.assertFalse(result.won)
        self.assertEqual(result.line[-1], ("end",))
        self.assertEqual(len(result.line), 3)
        self.assertGreater(result.score, result.baseline)
        self.assertLessEqual(result.nodes, 48)

    def test_end_effects_stop_before_draw(self):
        self.own.crests.append(10524122)
        g = fork(self.game)
        cards = len(g.players[1].deck)
        advance(g, ("end",))
        self.assertEqual(g.active, 0)
        self.assertEqual(cards, len(g.players[1].deck))
        self.assertIn(90021350, g.players[0].hand)
