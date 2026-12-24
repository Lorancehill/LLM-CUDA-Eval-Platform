import unittest

from optimizer import wave_study as study
from optimizer.action_run import program
from optimizer.interaction import source
from optimizer.pilot import variant
from optimizer.wave_report import geometry


class WaveTests(unittest.TestCase):
    def test_balance(self):
        schedule = study.plan()
        self.assertEqual(list(schedule), list(study.PHASES))
        for forward, reverse in zip(study.PHASES[::2], study.PHASES[1::2], strict=True):
            jobs = schedule[forward]
            self.assertCountEqual(
                jobs, [(s, a) for s in study.SIZES for a in study.PARAMS]
            )
            self.assertEqual(jobs[::-1], schedule[reverse])
            for i in range(0, len(jobs), 2):
                self.assertEqual(jobs[i][0], jobs[i + 1][0])

    def test_probes(self):
        for a, threads in [("deep_k", 256), ("both", 128)]:
            self.assertEqual(variant(study.PARAMS[a]), source(a))
            self.assertIn(f"&resident, matmul, {threads}, 0", program(a, suite="waves"))
            self.assertNotIn("&resident", program(a, suite="holdout"))

    def test_capacity(self):
        c = study.capacity("28 5 128 1536 80 16384")
        for side in (784, 800, 816, 832):
            g = geometry(f"{side}x{side}x960", c)
            self.assertEqual(g["waves"], 169 / 140)
            self.assertAlmostEqual(g["theoretical_pct"], 100 * 640 / 1536)
        for text in ("0 1 2 3 4 5", "28 7 256 1536 64 16384", "28 5"):
            with self.assertRaises(ValueError):
                study.capacity(text)

    def test_frozen_window(self):
        schedule = study.check_plan()
        self.assertFalse(set(study.CHECK) & set(study.SIZES))
        self.assertEqual(
            list(schedule["choices"].values()), ["both"] + ["deep_k"] * 4 + ["both"]
        )
        for blocks in (130, 195):
            self.assertEqual(study.recommend(f"64x{blocks * 64}x960", 130), "both")
        with self.assertRaises(ValueError):
            study.recommend("800", 0)
