import unittest
from collections import Counter

from optimizer import upside_study as exp
from optimizer.test_residency_guard import capacity
from optimizer.upside_report import comparison, hindsight


class UpsideTests(unittest.TestCase):
    def test_fresh_pairs(self):
        seen = set(exp.wc.rg.gen.Holdout.SIZES) | set(exp.wc.rg.Boundary.SIZES)
        for name in exp.wc.SEEDS:
            seen.update(exp.wc.sample(name))
        for cls in (exp.Study, exp.Replicate):
            self.assertEqual(cls.SIZES, exp.sample(cls.seed))
            self.assertEqual(len(set(cls.SIZES)), 24)
            self.assertFalse(seen & set(cls.SIZES))
            for i, s in enumerate(cls.SIZES):
                self.assertTrue(exp.wc.rg.zone(s, capacity()))
                m, n, k = exp.g.h.dimensions(s)
                self.assertEqual(cls.SIZES[i ^ 1], f"{n}x{m}x{k}")
                self.assertEqual(k % 2, i // 2 % 2)
            seen.update(cls.SIZES)

    def test_top_four_locked(self):
        pred = {i: {"gain": i} for i in range(24)}
        est = {i: {"score": -i} for i in pred}
        core, top, explore = exp.allocate(pred, est)
        self.assertEqual(core, [23, 22, 21, 20])
        self.assertEqual({s for s, p in top.items() if p == "grow"}, set(range(18, 24)))
        self.assertEqual(
            {s for s, p in explore.items() if p == "grow"}, set(core) | {0, 1}
        )
        self.assertEqual(
            exp.allocate(dict(reversed(pred.items())), est), (core, top, explore)
        )
        with self.assertRaises(ValueError):
            exp.allocate(pred, {})

    def setUp(self):
        self.losses = {s: {"base": 0.0, "grow": 0.0} for s in range(24)}
        self.core = list(range(4))
        self.choices = {
            name: {
                s: "grow" if s in self.core or s in extra else "base"
                for s in self.losses
            }
            for name, extra in (
                ("hardware", (4, 5)),
                ("explore", (6, 7)),
                ("pure", (8, 9)),
            )
        }

    def compare(self):
        return comparison(self.losses, self.choices, self.core)

    def test_all_draws_tie(self):
        for d in self.losses.values():
            d["base"] = 0.1
        z = self.compare()
        self.assertEqual(z["count"], 190)
        self.assertEqual(z["explore"]["tied_random_draws"], 190)
        self.assertFalse(z["explore"]["passed"])
        self.assertEqual(z["explore"]["saved_vs_random_pp"], 0)

    def test_two_high_value_items(self):
        for s in (6, 7):
            self.losses[s]["base"] = 12
        z = self.compare()
        self.assertAlmostEqual(z["random_mean"], 0.9)
        self.assertAlmostEqual(z["random_above_one"], 1.8)
        self.assertTrue(z["explore"]["passed"])
        self.assertEqual(z["explore"]["tied_random_draws"], 1)
        self.assertEqual(z["hardware"]["better_random_draws"], 37)

    def test_tail_veto(self):
        self.losses[4]["base"] = 9
        self.losses[6]["base"] = 8
        self.losses[7]["base"] = 8
        z = self.compare()["explore"]
        self.assertGreater(z["saved_vs_top_pp"], 0)
        self.assertFalse(z["passed"])

    def test_cannot_drop_core(self):
        d = self.choices["pure"]
        d[0], d[10] = d[10], d[0]
        self.assertEqual(Counter(d.values())["grow"], 6)
        with self.assertRaises(ValueError):
            self.compare()

    def test_estimate_rejects_overlap(self):
        rows = dict.fromkeys(exp.Study.SIZES)
        with self.assertRaises(ValueError):
            exp.estimate(rows, capacity(), rows)

    def test_hindsight_respects_budget_and_counts_harm(self):
        self.losses[0]["grow"] = 24
        for s in (4, 5, 6):
            self.losses[s]["base"] = 12
        z = hindsight(self.losses, self.core)
        self.assertEqual(z["free_mean"], 0)
        self.assertEqual(z["locked_mean"], 1.5)
        self.assertEqual(z["lock_cost_pp"], 1.5)
        self.assertEqual(len(set(z["locked"])), 6)
        self.assertEqual(len(set(z["free"])), 6)
