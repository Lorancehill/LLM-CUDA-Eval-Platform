import random
import unittest

from optimizer.marginal import Example, estimates, examples, train
from optimizer.marginal_checks import diagnostics
from optimizer.marginal_resample import resample
from optimizer.marginal_study import priority
from optimizer.schedule_study import TrialCost, simulate
from optimizer.scheduler import Ready


def attempt(i, t):
    return {
        "attempt": i,
        "code": "float z;",
        "ok": True,
        "returncode": 0,
        "validation_errors": [0] * 5,
        "l3": {"guard": "pass"},
        "paired_calls": 50,
        "paired_us": [[t] * 5, [30] * 5],
        "timing_source": "paired_event_v2",
        "eval_wall_sec": 3,
        "gpu_queue_sec": 1,
    }


class MarginalTests(unittest.TestCase):
    def test_no_target_leakage(self):
        data = {
            "run_id": "unit",
            "matrix_size": 512,
            "feedback_enabled": True,
            "attempts": [attempt(1, 100), attempt(2, 200), attempt(3, 50)],
        }
        a, b = examples(data, "B")
        self.assertEqual(a.gain, 0)
        self.assertAlmostEqual(b.gain, 0.3)
        self.assertEqual(b.cost, 2)
        data["attempts"][2].update(ok=False, returncode=2, eval_wall_sec=4)
        other = examples(data, "B")[1]
        self.assertEqual(other.x, b.x)
        self.assertEqual((other.gain, other.cost), (0, 3))

    def test_repair_after_failure(self):
        data = {
            "run_id": "unit",
            "matrix_size": 512,
            "feedback_enabled": True,
            "attempts": [attempt(1, 100), attempt(2, 200), attempt(3, 50)],
        }
        data["attempts"][1].update(ok=False, returncode=2)
        self.assertAlmostEqual(examples(data, "C")[1].gain, 0.3)
        data["attempts"][1]["gpu_queue_sec"] = 4
        with self.assertRaises(ValueError):
            examples(data, "C")

    def test_conditional_regression(self):
        rows = [
            Example(str(i), 2, (1.0,), g, 2.0)
            for i, g in enumerate([0.0, 0.0, 0.2, 0.4])
        ]
        p, mag, c = estimates(train(rows, 1.0), [[1.0]])
        self.assertAlmostEqual(p[0], 0.5)
        self.assertAlmostEqual(mag[0], 0.3)
        self.assertAlmostEqual(c[0], 2.0)

    def test_formula(self):
        item = Ready("a", 2, 0.2, 0.1)
        table = {("a", 2): {"p": 0.5, "magnitude": 0.3, "cost": 2, "uncertainty": 0.1}}
        self.assertAlmostEqual(priority("bonus_half", item, table), 0.1)
        self.assertAlmostEqual(priority("rate", item, table), 0.075)

    def test_resample(self):
        t = [TrialCost(0.1, 1, None), TrialCost(0.3, 1, 0.5), TrialCost(0.9, 1, 0.8)]
        b = {"a": t, "b": t}
        table = {(s, i): s for s in b for i in (2, 3)}
        new, f = resample(b, table, {"a": "B", "b": "C"}, random.Random(1))
        self.assertEqual(len(new), 2)
        self.assertEqual(f["B-0", 2], f["B-0", 3])

    def test_order_and_area(self):
        b = {
            "a": [
                TrialCost(0.1, 1, None),
                TrialCost(0.3, 1, 0.5),
                TrialCost(0.9, 1, 0.8),
            ]
        }
        trace = simulate(b, "fifo", 1, rank=lambda item: item.step)
        self.assertEqual([r[3] for r in trace], [2, 3])
        self.assertAlmostEqual(diagnostics(b, trace)["area_mean"], 0.2)
