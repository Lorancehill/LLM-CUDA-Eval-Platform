import unittest
from collections import Counter
from itertools import permutations
from unittest.mock import patch

from optimizer import guarded_risk as g
from optimizer.guarded_report import matched_counts, passes


class GuardedTests(unittest.TestCase):
    def test_matched_counts(self):
        for choices in (
            ("small", "base", "grow", "base", "grow"),
            ("base",) * 5,
            ("small",) * 5,
        ):
            losses = {i: {"base": i, "small": i % 2, "grow": 2} for i in range(5)}

            def loss(seq, losses=losses):
                return sum(losses[i][p] for i, p in enumerate(seq))

            values = [loss(v) for v in set(permutations(choices))]
            observed = matched_counts(losses, dict(enumerate(choices)))
            self.assertEqual(observed["total"], len(values))
            self.assertEqual(observed["better"], sum(v < loss(choices) for v in values))
            self.assertEqual(observed["tied"], values.count(loss(choices)))

    def test_design(self):
        pred = {s: {"extra": "small", "gain": i} for i, s in enumerate(g.SIZES)}
        with patch.object(g, "forecast", return_value=pred):
            study = g.Study({}, {})
        self.assertEqual(len(set(g.SIZES)), 24)
        seen = Counter()
        for p, group in study.schedule():
            self.assertEqual(len({study.pool(p, s) for s in group}), 1)
            seen.update((p, s) for s in group)
        self.assertEqual(seen, Counter((p, s) for p in g.POLICIES for s in g.SIZES))
        for choices in study.choices.values():
            self.assertEqual(sum(v != "base" for v in choices.values()), 12)
            for s, p in choices.items():
                self.assertEqual(study.pool(p, s)[:3], g.risk.base(s))
        self.assertEqual(study.choices["hardware"][g.SIZES[-1]], "small")
        with self.assertRaises(ValueError):
            g.allocate(pred, 25)

    def test_gain(self):
        times = {a: 10 for a in g.h.m.ARMS}
        times.update(small=8, grow=12)
        r = {o: {"us": times} for o in g.ORDERS}
        self.assertEqual(g.benefit(r, g.SIZES[0], "small"), 25)
        self.assertEqual(g.benefit(r, g.SIZES[0], "grow"), 0)

    def test_primary_requires_both_orders(self):
        result = {
            p: {o: {"mean": x, "worst": x, "above_one": int(x > 1)} for o in g.ORDERS}
            for p, x in [("base", 3), ("fixed", 2), ("hardware", 1)]
        }
        self.assertTrue(passes(result))
        result["hardware"]["reverse"]["worst"] = 4
        self.assertFalse(passes(result))
