import unittest
from collections import Counter
from itertools import combinations
from math import comb

from optimizer import multi as m
from optimizer import risk
from optimizer.risk_report import count_subsets


class RiskTests(unittest.TestCase):
    def test_subsets(self):
        gains = [0, 0, 1, 2, 3, 3, 4]
        for k in range(len(gains) + 1):
            values = [sum(x) for x in combinations(gains, k)]
            for t in (0, 2, 5, 13):
                counts = count_subsets(gains, k, t)
                self.assertEqual(sum(counts.values()), comb(len(gains), k))
                self.assertEqual(counts["better"], sum(x > t for x in values))
                self.assertEqual(counts["tied"], values.count(t))
        with self.assertRaises(ValueError):
            count_subsets([], 1, 0)

    def test_design(self):
        times = {a: 2 if a != "small" else 1 for a in m.ARMS}
        refs = {o: {"us": times} for o in risk.ORDERS}
        rows = {f"{i}x512x256": refs for i in range(1, 87)}
        study = risk.Study(rows)
        self.assertEqual(len(set(study.SIZES)), 24)
        self.assertEqual(len(study.expand), 12)
        seen = Counter()
        for p, g in study.schedule():
            self.assertEqual(len({study.pool(p, s) for s in g}), 1)
            seen.update((p, s) for s in g)
        self.assertEqual(
            seen, Counter((p, s) for p in study.POLICIES for s in study.SIZES)
        )
        for p, n in zip(study.POLICIES, (72, 84, 84, 96), strict=True):
            self.assertEqual(sum(len(m.pool(study.pool(p, s))) for s in study.SIZES), n)
        for s in study.expand:
            self.assertEqual(study.pool("risk", s)[-1], "small")
            self.assertAlmostEqual(study.pred[s]["us"], 1)
        rows.pop(next(iter(rows)))
        rows[study.SIZES[0]] = refs
        with self.assertRaises(ValueError):
            risk.Study(rows)

    def test_four_arm_mapping(self):
        arms = ("deep_k", "both", "half_m", "small")
        lines = [f"{r} {i} 50 1" for r in range(10) for i in m.order(4, r, False)]
        self.assertEqual(
            tuple(m.parse(lines, "512", arms, "first")), arms + ("cublas",)
        )

    def test_break_even(self):
        from optimizer.risk_report import break_even

        values = {
            p: {
                "tuning": cost,
                "forward": {"runtime_us": us},
                "reverse": {"runtime_us": us},
            }
            for p, cost, us in [("base", 1, 15), ("risk", 2, 10)]
        }
        self.assertEqual(break_even(values)["calls"], 200000)
        values["risk"]["forward"]["runtime_us"] = 20
        self.assertIsNone(break_even(values)["calls"])
