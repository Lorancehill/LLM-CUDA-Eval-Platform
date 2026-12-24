import unittest

from optimizer import reuse, selective, wave_study
from optimizer.action_run import program
from optimizer.reuse_report import account, net, policies


class ReuseTests(unittest.TestCase):
    def test_holdout_and_balance(self):
        sizes = set(reuse.SIZES)
        self.assertEqual(len(sizes), 20)
        self.assertFalse(
            sizes.intersection(selective.SIZES + wave_study.SIZES + wave_study.CHECK)
        )
        plan = reuse.plan()
        for phase in selective.PHASES:
            self.assertCountEqual(
                plan[phase], [(s, a) for s in sizes for a in wave_study.PARAMS]
            )
        self.assertEqual(plan["test"][::-1], plan["reverse"])
        self.assertIn("GEMM_SHORT_PROBE", program("both", suite="reuse"))

    def test_break_even(self):
        self.assertFalse(reuse.should_probe(4, 1, 250000))
        self.assertTrue(reuse.should_probe(4, 1, 250001))
        self.assertFalse(reuse.should_probe(-3, 1, 1000000))
        for args in [(1, 0, 1), (float("nan"), 1, 5), (1, 1, True), (1, 1, 0)]:
            with self.assertRaises(ValueError):
                reuse.should_probe(*args)

    def test_negative_value_and_leakage(self):
        history = {
            str(i): {
                "times": {"both": 12, "deep_k": 10},
                "choices": {"wave": "deep_k", "full": "both"},
            }
            for i in range(100, 105)
        }
        self.assertLess(reuse.estimate("256", history), 0)
        with self.assertRaises(ValueError):
            reuse.estimate("100", history)

    def test_budget_match(self):
        preds = {
            s: {"base": "both", "probe_at": [5] if s == "32" else []}
            for s in ["32", "64"]
        }
        old = {s: {"model": "both", "reasons": []} for s in preds}
        p = policies(preds, old, 5)
        self.assertTrue(p["adaptive"]["32"][1])
        self.assertFalse(p["adaptive"]["64"][1])
        self.assertFalse(p["largest"]["32"][1])
        self.assertTrue(p["largest"]["64"][1])

    def test_charge_once_and_respect_probe_mistake(self):
        row = {
            "time": {"deep_k": 10, "both": 12},
            "cost": {"deep_k": 1, "both": 2},
            "winner": "both",
        }
        self.assertEqual(net(row, "deep_k", 1000000), -4)
        result = account(
            {"x": ("deep_k", True), "y": ("deep_k", False)},
            {"x": row, "y": row},
            {"deep_k": 3, "both": 4},
            1000000,
        )
        self.assertEqual(result["total_s"], 7 + 4 + 22)
        self.assertEqual(result["hits"], 1)
