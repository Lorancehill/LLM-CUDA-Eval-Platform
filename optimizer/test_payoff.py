import unittest
from collections import Counter
from unittest.mock import patch

from optimizer import payoff as e
from optimizer.payoff_report import project


class PayoffTests(unittest.TestCase):
    def setUp(self):
        self.rows = {str(i): {} for i in range(110)}
        with patch.object(e.risk, "forecast", return_value={"us": 1, "extra": "small"}):
            self.study = e.Study(self.rows, 0.1)

    def test_strict_threshold(self):
        for n, action in ((99999, "base"), (100000, "base"), (100001, "small")):
            self.assertEqual(
                set(self.study.decisions(dict.fromkeys(e.SIZES, n)).values()), {action}
            )
        self.assertEqual(len(self.study.fixed), 12)

    def test_cohorts(self):
        self.assertEqual(len(set(e.SIZES)), 24)
        self.assertEqual(Counter(e.workload("mixed").values()), {10000: 12, 500000: 12})
        self.rows.pop("0")
        self.rows[e.SIZES[0]] = {}
        with self.assertRaises(ValueError):
            e.Study(self.rows, 0.1)

    def test_schedule(self):
        seen = Counter()
        for p, g in self.study.schedule():
            self.assertEqual(len({self.study.pool(p, s) for s in g}), 1)
            seen.update((p, s) for s in g)
        self.assertEqual(seen, Counter((p, s) for p in e.POLICIES for s in e.SIZES))

    def test_shared_build(self):
        r = {"forward": {"us": 2, "loss": 0}, "reverse": {"us": 4, "loss": 2}}
        rows = {"a": {"base": r}, "b": {"small": r}}
        z = project(
            rows,
            {"a": {"base": 1}, "b": {"small": 2}},
            {"a": "base", "b": "small"},
            {"a": 1000000, "b": 2000000},
            5,
        )
        self.assertEqual(z["expanded"], 1)
        self.assertEqual(z["total"], 17)
        self.assertEqual(z["reverse"]["above_one"], 2)

    def test_allocation_count(self):
        from math import comb

        from optimizer.payoff_report import sensitivity

        rows = {
            s: {"base": {"forward": {"us": 2}}, "small": {"forward": {"us": 1}}}
            for s in e.SIZES
        }
        costs = {s: {"base": 1, "small": 1.1} for s in e.SIZES}
        z = sensitivity(
            rows, costs, self.study, dict.fromkeys(e.SIZES, "base"), "forward"
        )
        self.assertEqual(z["net_faster"], comb(24, 12))
        self.assertAlmostEqual(z["mean_saved_s"], 4.8)

    def test_repeat_reverses_only_screening(self):
        plan = self.study.plan()
        self.study.repeat = True
        repeated = self.study.plan()
        self.assertEqual(repeated.pop("warmup"), e.SIZES[0])
        order = [(p, s) for p, g in plan.pop("schedule") for s in g]
        self.assertEqual(
            order[::-1], [(p, s) for p, g in repeated.pop("schedule") for s in g]
        )
        self.assertEqual(plan, repeated)
