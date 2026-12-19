import unittest
from math import comb

from optimizer import arbitrate as exp
from optimizer import live_reuse, reuse, selective, uncertainty, wave_study
from optimizer.arbitration_report import conflicts, feedback
from optimizer.interleave_report import ORDERS


def series(n, other):
    return [[100.0] * n, [other] * n, [70.0] * n]


class ArbitrationTests(unittest.TestCase):
    def test_holdout(self):
        self.assertEqual(len(set(exp.SIZES)), 16)
        self.assertFalse(
            set(exp.NEW).intersection(
                live_reuse.SIZES
                + reuse.SIZES
                + selective.SIZES
                + uncertainty.SIZES
                + wave_study.SIZES
                + wave_study.CHECK
            )
        )
        self.assertIn("L3_GUARD", exp.code())

    def test_bounds(self):
        for n, q in exp.LOOKS.items():
            self.assertLessEqual(
                2 * sum(comb(n, i) for i in range(q + 1)) / 2**n, 0.05 / 4
            )
            self.assertGreater(
                2 * sum(comb(n, i) for i in range(q + 2)) / 2**n, 0.05 / 4
            )

    def test_feedback_and_retry(self):
        decisive = exp.assess(series(12, 94))
        self.assertEqual(feedback(decisive)["state"], "both")
        close = exp.assess(series(30, 100.4))
        self.assertEqual(feedback(close, close)["state"], "tie")
        self.assertFalse(feedback(close, close)["usable"])
        with self.assertRaises(ValueError):
            feedback(close)
        with self.assertRaises(ValueError):
            feedback(decisive, close)
        x = series(30, 97)
        x[2][2] = 90
        flagged = exp.assess(x)
        self.assertEqual(feedback(flagged, flagged)["state"], "uncertain")
        self.assertEqual(
            feedback(flagged, exp.assess(series(30, 103)))["state"], "deep_k"
        )
        self.assertTrue(conflicts("both", [3, -2]))
        self.assertFalse(conflicts("tie", [3, -2]))

    def test_drift_and_invalid(self):
        x = series(24, 99)
        x[2][:6] = [78] * 6
        self.assertIn("cublas drift", exp.assess(x)["flags"])
        for bad in [0, float("inf"), float("nan")]:
            with self.assertRaises(ValueError):
                exp.assess(series(12, bad))

    def test_stopping_replay(self):
        lines = [
            f"{i} {a} 50 {series(24, 90)[a][i]}"
            for i in range(24)
            for a in ORDERS[i % 6]
        ]
        self.assertEqual(exp.parse(lines[:36], "512", "early")["n"], 12)
        with self.assertRaises(ValueError):
            exp.parse(lines, "512", "early")

    def test_abstain_on_incompatible_clean_runs(self):
        initial = exp.assess(series(30, 100))
        later = exp.assess(series(30, 103))
        result = feedback(initial, later)
        self.assertFalse(result["usable"])
        self.assertEqual(result["state"], "uncertain")
        self.assertIn("disjoint intervals", result["warnings"])
        for value in (99, 101):
            self.assertEqual(exp.assess(series(12, value))["state"], "tie")
        with self.assertRaises(ValueError):
            exp.assess([])
