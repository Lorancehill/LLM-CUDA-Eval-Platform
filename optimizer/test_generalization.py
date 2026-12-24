import unittest
from collections import Counter
from unittest.mock import patch

from optimizer import generalization as gen
from optimizer import generalization_report as rep


class GeneralizationTests(unittest.TestCase):
    def setUp(self):
        pred = {s: {"extra": "grow", "gain": i} for i, s in enumerate(rep.SIZES)}
        with patch.object(gen.g, "forecast", return_value=pred):
            self.runs = [gen.Holdout({}, {}, r) for r in (False, True)]

    def test_pairing(self):
        self.assertEqual(gen.sample(), rep.SIZES)
        self.assertEqual(len(set(rep.SIZES)), 24)
        self.assertTrue(set(rep.SIZES).isdisjoint(gen.g.SIZES))
        for i in range(0, 24, 2):
            a, b, k = gen.g.h.dimensions(rep.SIZES[i])
            self.assertEqual((b, a, k), gen.g.h.dimensions(rep.SIZES[i + 1]))
            self.assertEqual(k % 2, i // 2 % 2)
        with self.assertRaises(ValueError):
            gen.Holdout({rep.SIZES[0]: {}}, {}, False)

    def test_order_and_pools(self):
        first, second = self.runs
        self.assertEqual(first.choices, second.choices)
        for branch in first.choices.values():
            self.assertEqual(sum(v != "base" for v in branch.values()), 12)

        def jobs(study):
            for p, sizes in study.schedule():
                self.assertEqual(len({study.pool(p, s) for s in sizes}), 1)
                for s in sizes:
                    yield p, s

        self.assertEqual(list(jobs(first))[::-1], list(jobs(second)))
        self.assertEqual(
            Counter(jobs(first)),
            Counter((p, s) for p in first.POLICIES for s in rep.SIZES),
        )

    def test_leave_pair_out(self):
        z = rep.pair_effect([4, 2, -1, -1, 0, 0])
        self.assertEqual(z["by_pair"], [3, -1, 0])
        self.assertEqual(z["leave_one_out"], [-0.5, 1.5])

    def test_repeated_losses(self):
        def run(winner, loss):
            score = {"loss": loss, "coverage_loss": 0, "selection_loss": loss}
            return {
                "rows": {
                    "a": {
                        "base": {"winner": winner, "forward": score, "reverse": score}
                    }
                }
            }

        metric = rep.policy_metrics(
            [run("x", 0), run("y", 2)], {"chosen": {"a": "base"}}
        )["chosen"]
        self.assertEqual(metric["mean"], 1)
        self.assertEqual(metric["changed"], 1)
        self.assertEqual(metric["hits_all"], 0)
        self.assertEqual(metric["ever_above_one"], 1)

    def test_failure_modes_sum_to_loss(self):
        study = self.runs[0]

        def branch(floor):
            point = {"coverage_loss": floor, "selection_loss": 0.25}
            return {"forward": point, "reverse": point}

        rows = {
            s: {"base": branch(4), "grow": branch(2), "small": branch(1)}
            for s in rep.SIZES
        }
        stats = rep.failure_modes([{"rows": rows}], study)
        self.assertEqual(
            stats["mean_pp"],
            {
                "outside_pool": 1,
                "missed_size": 1.5,
                "wrong_extra": 0.5,
                "selection": 0.25,
            },
        )
        self.assertEqual(stats["useful_expansions"], [24, 24])

    def test_capacity_window(self):
        from optimizer.capacity_diagnostic import zone

        cap = {
            a: {"sms": 26, "blocks_per_sm": n, "max_threads_per_sm": 1536}
            for a, n in (("grow", 6), ("both", 5), ("deep_k", 4))
        }
        for count in (130, 131, 156, 157):
            self.assertEqual(zone(f"{64 * count}x64x512", cap), 130 < count <= 156)
