import unittest

from optimizer import live_reuse, reuse, selective, wave_study
from optimizer import uncertainty as exp
from optimizer.uncertainty_report import compare


class IntervalTests(unittest.TestCase):
    def test_split_and_balance(self):
        self.assertEqual(len(set(exp.SIZES)), 20)
        known = (
            live_reuse.SIZES
            + reuse.SIZES
            + selective.SIZES
            + wave_study.SIZES
            + wave_study.CHECK
        )
        self.assertFalse(set(exp.SIZES).intersection(known))
        plan = exp.plan()
        for phase in selective.PHASES:
            self.assertCountEqual(
                plan[phase], [(s, a) for s in exp.SIZES for a in wave_study.PARAMS]
            )
        self.assertEqual(plan["test"][::-1], plan["reverse"])

    def test_rank_and_scale(self):
        self.assertEqual(exp.quantile(list(range(1, 21))), 17)
        for bad in ([], [0] * 19 + [-1], [0] * 19 + [float("nan")]):
            with self.assertRaises(ValueError):
                exp.quantile(bad)
        self.assertEqual(exp.scale("640", {100, 144}), (1, False))
        self.assertEqual(exp.scale("128", {100, 144}), (4, True))

    def test_budget(self):
        rows = {
            "a": {"gain_us": 4, "upper_us": 5, "cost_s": 1, "ood": False},
            "b": {"gain_us": 2, "upper_us": 9, "cost_s": 2, "ood": True},
        }
        picks = exp.allocate(rows, 1)
        self.assertEqual(picks, {"point": ["a"], "interval": ["b"], "ood_first": ["b"]})
        with self.assertRaises(ValueError):
            exp.allocate(rows, 3)

    def test_exact_control(self):
        result = compare(
            {"a": -1, "b": 2, "c": 2}, {"point": ["a"], "interval": ["c"]}, 1
        )
        self.assertEqual(result["random_at_least_as_good"], 2 / 3)
        self.assertEqual(result["seconds"]["random_mean"], 1)
        self.assertTrue(result["meets_target"])
        with self.assertRaises(ValueError):
            compare({"a": 0, "b": 1}, {"interval": ["a", "a"]}, 2)
