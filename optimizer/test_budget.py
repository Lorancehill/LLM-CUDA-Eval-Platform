import unittest
from itertools import combinations

from optimizer.budget import ACTIONS, PINS, RULES, choose, plan, source
from optimizer.budget_report import score
from optimizer.budget_run import program


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.hist = [
            (dict(zip(ACTIONS, g, strict=True)), dict.fromkeys(ACTIONS, 1))
            for g in (
                (0.40, 0.25, 0.0, 0.0),
                (0.12, 0.03, 0.22, 0.0),
                (0.30, 0.12, 0.0, 0.0),
            )
        ]

    def test_plan(self):
        p = plan()
        self.assertEqual(len(set(p["screen"])), 40)
        self.assertEqual(p["confirm"], p["screen"][::-1])
        self.assertFalse(set(p["screen"]) & set(p["train"]))
        for f in PINS:
            self.assertEqual(len({source(f, a) for a in ("base", *ACTIONS)}), 5)
        for a in ("base", *ACTIONS):
            code = program("vector", a)
            self.assertIn("K % 4 == 0", code)
            self.assertIn("N % 4 == 0", code)
            self.assertNotIn("paired_target < paired_calls", code)
            self.assertIn("paired_r < 30", code)

    def test_equal_cost_in_probes(self):
        for b in (1, 2, 3):
            for rule in RULES:
                seen = []
                paths = choose(
                    self.hist, rule, b, lambda a, seen=seen: seen.append(a) or 0.02
                )
                self.assertEqual(seen, [a for path in paths for a in path["probes"]])
                for path in paths:
                    self.assertEqual(len(set(path["probes"])), b)
                    self.assertEqual(path["selected"], "base")
                if rule == "random":
                    self.assertEqual(
                        [tuple(p["probes"]) for p in paths],
                        list(combinations(ACTIONS, b)),
                    )
                else:
                    self.assertEqual(len(paths), 1)
        for bad in (0, 5, True):
            with self.assertRaises(ValueError):
                choose(self.hist, "gain", bad, lambda a: 0)

    def test_adaptation(self):
        def probes(first):
            return choose(self.hist, "adaptive", 2, lambda a: first)[0]["probes"]

        self.assertEqual(probes(0.12), ["flip_x", "padding"])
        self.assertEqual(probes(0.40), ["flip_x", "flip_y"])

    def test_confirmation_cannot_reselect(self):
        paths = choose(self.hist, "gain", 2, lambda a: 0.3 if a == "flip_x" else 0.1)

        def row(t):
            return {"kernel": [t] * 30, "reference": [10] * 30, "calls": 10}

        data = {(320, "scalar", a): row(10) for a in (*ACTIONS, "base")}
        confirm = {
            **data,
            (320, "scalar", "flip_x"): row(12),
            (320, "scalar", "flip_y"): row(5),
        }
        report = score(320, "scalar", paths, data, confirm)
        self.assertAlmostEqual(report["gain"], -0.2)
        self.assertEqual(report["loss"], 1)
        self.assertAlmostEqual(report["event_ms"], 12)


class RotationTests(unittest.TestCase):
    def test_rotate_preserves_choices(self):
        from optimizer.budget_rotation import rotate, swap

        rows = {(320, "vector", a): a for a in ("base", *ACTIONS)}
        for start in ("base", *ACTIONS):
            rotated = rotate(rows, start)
            self.assertEqual(rotated[320, "vector", "base"], start)
            self.assertEqual(rotate(rotated, start), rows)
            self.assertNotIn(start, [swap(a, start) for a in ACTIONS])
