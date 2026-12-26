from collections import Counter
from itertools import islice
from unittest import TestCase

import numpy as np
import torch

from wb.environment.python_env import ShadowverseEnv
from wb.features.encoder import policy_inputs
from wb.models.cards import attach
from wb.models.policy import EmbeddingPolicy
from wb.monitoring.value import TURN_COLUMN, ValueErrors
from wb.rollout.scheduler import schedule
from wb.training.trajectory import clipped_surrogate, lambda_returns


class TrajectoryTests(TestCase):
    def test_lambda_returns_same_seat_only(self):
        # Game 1 is learner vs fixed opponent. Game 0 contains both seats.
        keys = [(0, 0), (1, 1), (0, 0), (0, 1), (1, 1), (0, 0)]
        history = [(None, g, s, 0) for g, s in keys]
        values = [0., 0., .3, -.5, -.2, .8]
        rewards = [(1., -1.), (1., -1.)]
        self.assertEqual(lambda_returns(history, rewards, values, 1), [1, -1, 1, -1, -1, 1])
        self.assertEqual(lambda_returns(history, rewards, values, 0), [.3, -.2, .8, -1, -1, 1])
        np.testing.assert_allclose(lambda_returns(history, rewards, values, .5),
                                   [.6, -.6, .9, -1., -1., 1.])

    def test_ppo_clips_only_beneficial_direction(self):
        logp = torch.tensor([1.5, .5, .5, 1.5]).log().requires_grad_()
        advantage = torch.tensor([1., -1., 1., -1.])
        loss, kl, clipped = clipped_surrogate(logp, torch.zeros(4), advantage, .2)
        torch.testing.assert_close(loss, torch.tensor([-1.2, .8, -.5, 1.5]))
        self.assertEqual(clipped, 4)
        self.assertGreater(kl, 0)
        loss.sum().backward()
        torch.testing.assert_close(logp.grad, torch.tensor([0., 0., -.5, 1.5]))

    def test_value_error_bands(self):
        meter = ValueErrors()
        row = np.zeros(1140)
        for turn in (0, 1, 3, 4, 6, 7):
            row[1], row[TURN_COLUMN] = int(turn == 0), np.log1p(turn)
            meter.add(row, .25, -1.)
        groups = meter.report()
        self.assertEqual({k: v["count"] for k, v in groups.items()},
                         {"mulligan": 1, "1-3": 2, "4-6": 2, "7+": 1})
        self.assertEqual(groups["7+"]["mse"], 1.25 ** 2)

    def test_pfsp_exploration_seats_and_resume(self):
        results = Counter()
        plan = schedule(800, 3, .75, 9, results=results, uniform=.3)
        np.testing.assert_allclose(plan.probabilities(), [1/3] * 3)
        prefix = list(islice(plan, 50))
        results[0, 0, "games"] = results[1, 1, "games"] = 200
        results[0, 0, "wins"] = 200
        weights = plan.probabilities()
        self.assertGreater(weights[1], weights[2])
        self.assertGreater(weights[2], weights[0])
        self.assertGreaterEqual(min(weights), .09999)
        resumed = schedule(800, 3, .75, 9, results=results.copy(), uniform=.3)
        resumed.load_state_dict(plan.state_dict())
        tail = list(plan)
        self.assertEqual(tail, list(resumed))
        counts = Counter(prefix + tail)
        self.assertEqual(counts[-1, -1], 600)
        for i in range(3):
            self.assertLessEqual(abs(counts[i, 0] - counts[i, 1]), 1)

    def test_hidden_order_does_not_change_logits(self):
        env = ShadowverseEnv()
        state = env.reset(831)
        model = EmbeddingPolicy(1288)
        attach(model, "shared")
        x = policy_inputs(state, model)
        other = env._game.players[1 - state.player]
        other.hand.reverse()
        for player in env._game.players:
            player.deck.reverse()
        y = policy_inputs(env._transition(), model)
        self.assertTrue(torch.equal(x, y))
        self.assertTrue(torch.equal(model(x), model(y)))
