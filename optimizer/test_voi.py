import unittest
from unittest.mock import patch

from optimizer import live_reuse, reuse, selective, uncertainty, voi, wave_study
from optimizer.voi_report import passed, score


class VoiTests(unittest.TestCase):
    def test_no_overlap(self):
        previous = (
            voi.dep.SIZES
            + voi.dep.STRESS
            + voi.dep.closed_loop.SIZES
            + voi.arb.SIZES
            + live_reuse.SIZES
            + reuse.SIZES
            + selective.SIZES
            + uncertainty.SIZES
            + wave_study.SIZES
            + wave_study.CHECK
        )
        self.assertEqual(len(set(voi.SIZES)), 24)
        self.assertFalse(set(voi.SIZES).intersection(previous))

    def test_cross_fit_and_units(self):
        self.assertEqual(voi.value([1, 0], [50, 2], 1, 500000), -0.5)
        self.assertEqual(voi.value([1, 1], [1, 3], 1, 500000), 0)
        self.assertLess(voi.value([0.9, 0.9], [-3, -1], 1, 1000000), 0)
        for bad in (-1, float("nan"), 1.1):
            with self.assertRaises(ValueError):
                voi.value([bad, 0], [0, 0], 1, 500000)

    @patch("optimizer.voi.DRAWS", 20)
    def test_resampling(self):
        row = {
            "events": [
                f"{r} {a} 10 {t}"
                for r in range(12)
                for a, t in enumerate([100, 95, 60])
            ]
        }
        self.assertEqual(voi.resample(row, "both", 1), 1)
        self.assertEqual(voi.resample(row, "deep_k", 1), 0)
        row["events"].pop()
        with self.assertRaises(ValueError):
            voi.resample(row, "both", 1)

    def test_cost_and_frozen_choice(self):
        t = {
            "strict": "deep_k",
            "third": "both",
            "label": None,
            "policy_s": 0.125,
            "extra_s": 0.5,
            "policy": {"eligible": True, "probe_at": [500000], "direct": "both"},
            "ref": {
                p: {"us": {"both": 9, "deep_k": 11}} for p in ("forward", "reverse")
            },
        }
        rows = {"case": t}
        self.assertEqual(score(rows, "voi", 500000)["mean_net_s"], 0.375)
        self.assertEqual(score(rows, "voi", 50000)["mean_net_s"], -0.125)
        self.assertEqual(score(rows, "direction", 500000)["mean_net_s"], 1)
        self.assertFalse(passed({m: score(rows, m, 500000) for m in ("voi", "always")}))
        t["label"] = "deep_k"
        with self.assertRaises(ValueError):
            score(rows, "voi", 500000)
