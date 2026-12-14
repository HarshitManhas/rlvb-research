import tempfile
import unittest
from pathlib import Path

import numpy as np

from rlvb.evaluate import evaluate
from rlvb.model import Agent
from rlvb.teacher import policy, rewards
from rlvb.train import credit, clipped_weights, divergence, fit
from rlvb.worlds import CASES, START, available, catalogue, observe, support


class Signals(unittest.TestCase):
    def test_all_posteriors_against_replay(self):
        for task, h in catalogue():
            consistent = 0
            for secret in range(4):
                replay = START
                for a, result in enumerate(h):
                    if result:
                        replay = observe(task, secret, replay, a)
                if replay == h:
                    consistent |= 1 << secret
            self.assertEqual(support(task, h), consistent)
            if not available(h):
                self.assertEqual(consistent.bit_count(), 1)

    def test_invalid_probes_and_contradictions(self):
        with self.assertRaises(ValueError):
            observe(0, 0, (1,0,0,0), 0)
        with self.assertRaises(ValueError):
            support(2, (1,1,0,0))

    def test_every_teacher_distribution(self):
        for task, h in catalogue():
            b = support(task, h)
            p = policy(task, b, available(h))
            self.assertAlmostEqual(p.sum(), 1.)
            self.assertTrue((p >= 0).all())
            self.assertTrue(all(p[i] == 0 for i, x in enumerate(h) if x))
            if b.bit_count() == 1:
                self.assertEqual(p[b.bit_length()+3], 1.)
            else:
                self.assertGreater(p[:4].sum(), .5)

    def test_line_and_action_rewards(self):
        for task, h in catalogue():
            action = rewards(task, h, False)
            np.testing.assert_allclose(action[0], action[-1])
            both = rewards(task, h, True)
            self.assertEqual(both.max(axis=1).argmax()+1, support(task,h))
        # A lucky guess receives no credit for future observations.
        self.assertLess(rewards(0, START, False)[0,4], rewards(0, START, False)[0,0])


class Learning(unittest.TestCase):
    def test_group_weights(self):
        scores = np.array([[1., 2., 3.], [0., 0., -200.]])
        np.testing.assert_allclose(credit(scores, "grpo"), [[-1.5,0,1.5],[10,10,-20]])
        np.testing.assert_allclose(credit(scores, "em").sum(axis=1), 1)
        np.testing.assert_allclose(clipped_weights(np.array([1,-1,1,-1]),
                                   np.array([1.5,.5,.5,1.5])), [0,0,.5,-1.5])

    def test_joint_probabilities_and_action_mask(self):
        states = catalogue()
        joint, _ = Agent().forward(states)
        np.testing.assert_allclose(joint.sum(axis=(1,2)), 1)
        np.testing.assert_allclose(divergence(joint,joint), 0)
        for i, (_, h) in enumerate(states):
            for a, v in enumerate(h):
                if v:
                    self.assertEqual(joint[i,:,a].sum(), 0)

    def test_gradient_by_finite_differences(self):
        agent = Agent()
        states = [(i, START) for i in range(len(CASES))]
        rng = np.random.default_rng(15)
        prob, cache = agent.forward(states)
        coeff = rng.normal(size=prob.shape)
        grad = agent.gradients(cache, coeff)
        def objective():
            return (np.log(agent.forward(states)[0]) * coeff).sum()
        for key, param in agent.params.items():
            direction = rng.normal(size=param.shape)
            param += 1e-6 * direction
            plus = objective()
            param -= 2e-6 * direction
            minus = objective()
            param += 1e-6 * direction
            self.assertAlmostEqual((plus-minus)/2e-6, (direction*grad[key]).sum(), places=5)

    def test_uniform_policy(self):
        agent = Agent()
        for param in agent.params.values():
            param.fill(0)
        result = evaluate(agent)["Overall"]
        self.assertAlmostEqual(result["accuracy"], .25)
        self.assertAlmostEqual(result["exact_line"], 1/15)

    def test_training_and_round_trip(self):
        for method in ("grpo", "em"):
            trained, log = fit(method, phases=30)
            self.assertGreater(evaluate(trained)["Overall"]["accuracy"], .85)
            self.assertTrue(all(np.isfinite(s["kl"]) for s in log[1:]))
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "test.npz"
                trained.save(path)
                self.assertEqual(evaluate(trained), evaluate(Agent.load(path)))

    def test_repeatability(self):
        a, _ = fit("em", seed=2, phases=2)
        b, _ = fit("em", seed=2, phases=2)
        for k in a.params:
            np.testing.assert_array_equal(a.params[k], b.params[k])


if __name__ == "__main__":
    unittest.main()
