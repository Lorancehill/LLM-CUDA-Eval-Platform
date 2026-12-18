import unittest
from types import SimpleNamespace

import numpy as np

from optimizer.forecast import features, fit, predict
from optimizer.forecast_rank import allocate
from optimizer.trajectories import assign, fingerprint, outcome


def trial(step, us=50, base=30, error=""):
    return SimpleNamespace(id=str(step), us=us, base=base, ratio=base / us, error=error)


class TrajectoryTests(unittest.TestCase):
    def test_group(self):
        a = fingerprint("int i = 1;")
        self.assertEqual(a, fingerprint("// sample\n int i=1;"))
        split = assign(
            {
                "first": (10, {a, "b"}),
                "second": (151, {"c"}),
                "last": (201, {a}),
                "both": (20, {"c"}),
            }
        )
        self.assertEqual(
            split,
            {
                "first": "purged",
                "second": "validation",
                "last": "test",
                "both": "purged",
            },
        )

    def test_previous_best(self):
        result = outcome([trial(1), trial(2, 100)], trial(3, 60), False)
        self.assertGreater(result[0], 0)
        self.assertEqual(result[-1], "below_gate")
        self.assertEqual(result[2], 1)

    def test_failures(self):
        for error, expected in [("candidate", 0), ("infra", None), ("timeout", None)]:
            self.assertEqual(
                outcome([trial(1)], trial(2, error=error), False)[4], expected
            )
        self.assertIsNone(outcome([trial(1, error="candidate")], trial(2), False)[4])

    def test_gates(self):
        self.assertEqual(outcome([trial(1)], trial(2, 35), False)[-1], "hit")
        self.assertEqual(outcome([trial(1)], trial(2, 35), True)[-1], "repeat")
        self.assertEqual(
            outcome([trial(1)], trial(2, 35, 40), False)[-1], "reference_drift"
        )
        self.assertEqual(outcome([trial(1)], trial(2, 48, 28), False)[-1], "below_gate")

    def test_prefix(self):
        context = {
            "arm": "B",
            "step": 1,
            "us": 50,
            "ref": 40,
            "fastest": 50,
            "parent": {},
        }
        for mode in ("timing", "parent"):
            self.assertEqual(
                features(mode, **context),
                features(mode, **context, candidate={"threads": 256}),
            )
        with self.assertRaises(ValueError):
            features("timing", **dict(context, arm="A"))

    def test_model(self):
        x = np.array([[1.0, 1.0], [2.0, 1.0], [3.0, 1.0], [4.0, 1.0]])
        model = fit(x, np.array([0, 0, 1, 1]), 1)
        p = predict(model, x)
        self.assertTrue(np.all(np.diff(p) > 0))
        self.assertTrue(np.isfinite(p).all())

    def test_queues(self):
        pool = [
            {
                "id": str(i),
                "arm": "B",
                "step": step,
                "hit": int(i == 3),
                "reward": 0.0,
                "slowest": i,
                "timing": i,
                "parent": i,
                "candidate": 3 - i,
            }
            for i in range(4)
            for step in (1, 2)
        ]
        result = allocate(pool)
        self.assertEqual(result["random"]["hits"], 0.5)
        self.assertEqual(result["candidate"]["hits"], 0)
        self.assertEqual(result["timing"]["hits"], 2)
        self.assertEqual(result["parent"]["budget"], 2)
