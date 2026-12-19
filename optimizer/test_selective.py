import unittest

from optimizer import selective as exp
from optimizer import wave_study as wave
from optimizer.action_run import program
from optimizer.selective_report import charged, decide, validate_cost


class SelectiveTests(unittest.TestCase):
    def test_plan_and_split(self):
        expected = [(s, a) for s in exp.SIZES for a in wave.PARAMS]
        self.assertEqual(len(set(expected)), 48)
        self.assertFalse(set(exp.SIZES) & set(wave.SIZES + wave.CHECK))
        schedule = exp.plan()
        for phase in exp.PHASES:
            self.assertCountEqual(schedule[phase], expected)
        self.assertEqual(schedule["test"][::-1], schedule["reverse"])
        for a in wave.PARAMS:
            self.assertIn("GEMM_SHORT_PROBE", program(a, suite="selective"))
            self.assertNotIn("GEMM_SHORT_PROBE", program(a, suite="wave_check"))

    def test_grid_weight_and_cost(self):
        history = {"768x768x960": -4, "768x832x960": -5, "800x800x960": -6}
        pred = exp.predict("768x832x128", history)
        self.assertFalse(pred["reasons"])
        self.assertEqual(exp.choose(pred, {}), "deep_k")
        history["832x832x960"] = -6
        self.assertEqual(pred, exp.predict("768x832x128", history))
        picks = decide(pred, {"both": 1, "deep_k": 2})
        self.assertEqual(picks["selective"], "deep_k")
        self.assertEqual(picks["full"], "both")
        self.assertEqual(charged("selective", pred, picks["selective"]), ["deep_k"])
        self.assertEqual(len(charged("full", pred, picks["full"])), 2)

    def test_reject_or_probe(self):
        h = {"768x768x960": -4, "768x832x960": 5, "800x800x960": -6}
        with self.assertRaises(ValueError):
            exp.predict("800x800x960", h)
        pred = exp.predict("1024", h)
        self.assertIn("split_vote", pred["reasons"])
        self.assertIn("extrapolation", pred["reasons"])
        self.assertEqual(exp.choose(pred, {"deep_k": 2, "both": 1}), "both")
        self.assertEqual(len(charged("selective", pred, "both")), 2)
        for x in (float("nan"), -1, True, 0):
            with self.assertRaises(ValueError):
                validate_cost(x)
