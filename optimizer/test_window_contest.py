import unittest
from itertools import combinations
from statistics import mean
from types import SimpleNamespace

from optimizer import window_contest as wc
from optimizer import window_report as wr
from optimizer.test_residency_guard import capacity


class ContestTests(unittest.TestCase):
    def test_holdouts(self):
        seen = set(wc.rg.Boundary.SIZES) | set(wc.rg.gen.Holdout.SIZES)
        for c in wc.SEEDS:
            sizes = wc.sample(c)
            self.assertEqual(len(set(sizes)), 24)
            self.assertFalse(set(sizes) & seen)
            seen.update(sizes)
            for i, s in enumerate(sizes):
                m, n, k = wc.rg.g.h.dimensions(s)
                self.assertEqual(sizes[i ^ 1], f"{n}x{m}x{k}")
                self.assertEqual(k % 2, (i // 8 + i // 2) % 2)
            if c == "pressure":
                self.assertEqual(sum(wc.rg.zone(s, capacity()) for s in sizes), 16)

    def test_enumeration(self):
        losses = {
            s: {"base": float(i), "grow": float(6 - i)}
            for i, s in enumerate("abcdefgh")
        }
        for width in range(9):
            inside = list(losses)[:width]
            for budget in (0, 2, 4, 8):
                selected = list(losses)[:budget]
                choices = {s: "grow" if s in selected else "base" for s in losses}

                def value(assignment):
                    return mean(
                        losses[s]["grow" if s in assignment else "base"] for s in losses
                    )

                v = wr.ablation(losses, choices, inside, budget)
                all_values = [value(a) for a in combinations(losses, budget)]
                valid = [
                    value(a)
                    for a in combinations(losses, budget)
                    if len(set(a) & set(inside)) == min(width, budget)
                ]
                self.assertAlmostEqual(v["uniform"], mean(all_values))
                self.assertAlmostEqual(v["uniform_window"], mean(valid))
                self.assertAlmostEqual(
                    sum(v["contribution_pp"].values()), mean(valid) - value(selected)
                )
                self.assertEqual(v["rank"]["total"], len(valid))
                self.assertEqual(
                    v["rank"]["better"], sum(x < value(selected) for x in valid)
                )
                self.assertEqual(v["rank"]["tied"], valid.count(value(selected)))

    def test_invalid_priority(self):
        for choices, inside, k in [
            ({"a": "base", "b": "grow"}, ["a"], 1),
            ({"a": "small"}, ["a"], 1),
            ({"a": "grow"}, ["b"], 1),
            ({"a": "base"}, [], 1),
        ]:
            with self.assertRaises(ValueError):
                wr.routing(choices, inside, k)

    def test_no_advantage_when_gains_identical(self):
        choices = {s: "grow" if i < 12 else "base" for i, s in enumerate(range(24))}
        losses = {s: {"base": 1.1, "grow": 0.7} for s in choices}
        self.assertEqual(wr.ablation(losses, choices, range(10), 12)["advantage_pp"], 0)

    def test_fractional_tie(self):
        choices = {s: "grow" if s < 4 else "base" for s in range(24)}
        losses = {s: {"base": 0.1, "grow": 0} for s in choices}
        self.assertEqual(wr.ablation(losses, choices, [], 4)["advantage_pp"], 0)

    def test_curve_preserves_primary(self):
        sizes = wc.sample("pressure")
        cap = capacity()
        pred = {s: {"gain": i, "extra": "small"} for i, s in enumerate(sizes)}
        losses = {s: {"base": 2.0, "grow": 0.0, "small": 1.0} for s in sizes}
        study = SimpleNamespace(
            SIZES=sizes,
            cap=cap,
            inside=[s for s in sizes if wc.rg.zone(s, cap)],
            pred={"hardware": pred},
        )
        curve = wr.budget_curve(study, losses)
        self.assertEqual([v["budget"] for v in curve], list(range(0, 25, 2)))
        self.assertEqual(curve[0]["full"], 2)
        self.assertEqual(curve[6]["full"], 1)
        self.assertEqual(curve[-1]["model"], 0)
        self.assertEqual(curve[-1]["full"], 1 / 3)
        self.assertTrue(all(v["advantage_pp"] == 0 for v in curve))
