import unittest

from optimizer.schedule_study import TrialCost, checkpoints, simulate
from optimizer.scheduler import EXTRA_RULES, RULES, Ready, Scheduler


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.batch = {
            "a": [
                TrialCost(0.2, 1, None),
                TrialCost(0.0, 2, 0.9),
                TrialCost(0.7, 1, None),
            ],
            "b": [
                TrialCost(0.3, 1, None),
                TrialCost(0.5, 1, 0.8),
                TrialCost(0.4, 1, 0.4),
            ],
        }

    def test_dependencies_and_recovery(self):
        for rule in (*RULES, *EXTRA_RULES):
            trace = simulate(self.batch, rule, 5)
            for sid in self.batch:
                self.assertEqual([v[3] for v in trace if v[2] == sid], [2, 3])
            self.assertEqual(trace[-1][0], 5)
            self.assertAlmostEqual(trace[-1][1], 0.6)
            self.assertIsNone(checkpoints(self.batch, trace)["first_0.8"])

    def test_no_peeking_or_skipping(self):
        first = simulate(self.batch, "score", 1)
        self.assertEqual(first[0][2], "a")
        self.assertEqual(checkpoints(self.batch, first)["0.25"]["completed"], 0)
        self.batch["b"][1] = TrialCost(0.99, 0.01, 0.8)
        self.batch["a"][2] = TrialCost(0.999, 1, 0.999)
        self.assertEqual(simulate(self.batch, "score", 1)[0], first[0])

    def test_exploration(self):
        policy = Scheduler("explore", 12)
        queue = [Ready(str(i), 2, 0.2, i / 10) for i in range(10)]
        for _ in range(4):
            item, flag = policy.pick(queue)
            self.assertFalse(flag)
            self.assertEqual(item, queue[-1])
            policy.observe(item, 1, 0.2)
        item, flag = policy.pick(queue)
        self.assertTrue(flag)
        self.assertIn(item, queue[:5])

    def test_cost_and_rounds(self):
        a, b = Ready("a", 3, 0.1, 0.9), Ready("b", 2, 0.1, 0.8)
        self.assertEqual(Scheduler("round_score", 21).pick([a, b])[0], b)
        policy = Scheduler("adaptive", 1)
        self.assertEqual(policy.pick([a, b])[0], a)
        policy.observe(a, 10, 0.1)
        self.assertEqual(policy.pick([a, b])[0], b)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            Ready("a", 2, 0.7, float("nan"))
        with self.assertRaises(ValueError):
            Scheduler("random", 1).observe(Ready("a", 3, 0.6, 0.8), -1, 0.9)
