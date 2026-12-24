import unittest
from collections import Counter

from optimizer import residency_guard as rg
from optimizer.residency_report import compare, passes


def capacity():
    return {
        a: {"sms": 26, "blocks_per_sm": n, "max_threads_per_sm": 1536}
        for a, n in (("both", 5), ("deep_k", 4), ("grow", 6))
    }


class ResidencyTests(unittest.TestCase):
    def setUp(self):
        self.sizes = rg.sample()
        self.cap = capacity()
        self.pred = {s: {"gain": 0, "extra": "small"} for s in self.sizes}

    def test_bands(self):
        self.assertEqual(len(set(self.sizes)), 24)
        self.assertFalse(
            set(self.sizes) & (set(rg.gen.Holdout.SIZES) | set(rg.g.SIZES))
        )
        for i, s in enumerate(self.sizes):
            m, n, k = rg.g.h.dimensions(s)
            self.assertEqual(self.sizes[i ^ 1], f"{n}x{m}x{k}")
            lo, hi = rg.BANDS[i // 8]
            blocks = rg.g.h.geometry(s, "grow", self.cap["grow"])["blocks"]
            self.assertTrue(lo <= blocks <= hi)
            self.assertEqual(k % 2, (i // 8 + i // 2) % 2)
            self.assertEqual(min(m, n) <= 96, i % 8 < 2)

    def test_window_ties_and_cutoff(self):
        for budget in (0, 4, 8, 12, 24):
            a = rg.allocate(self.pred, self.cap, budget)
            b = rg.allocate(dict(reversed(self.pred.items())), self.cap, budget)
            self.assertEqual(a, b)
            self.assertEqual(Counter(a["window"].values())["grow"], min(8, budget))
            for p in a.values():
                self.assertEqual(list(p.values()).count("base"), 24 - budget)
            for i, s in enumerate(self.sizes):
                self.assertEqual(a["paired"][s], a["paired"][self.sizes[i ^ 1]])
        for invalid in (-2, 3, 26):
            with self.assertRaises(ValueError):
                rg.allocate(self.pred, self.cap, invalid)
        del self.pred[self.sizes[0]]
        with self.assertRaises(ValueError):
            rg.allocate(self.pred, self.cap)

    def test_ranking(self):
        for s, v in zip(self.sizes, (7, 0, 4, 4)):
            self.pred[s]["gain"] = v
        a = rg.allocate(self.pred, self.cap, 2)
        self.assertEqual(
            [s for s, p in a["paired"].items() if p != "base"], list(self.sizes[2:4])
        )
        self.assertEqual(a["window"][self.sizes[0]], "base")
        self.assertEqual(
            rg.allocate(self.pred, self.cap, 10)["window"][self.sizes[0]], "small"
        )

    def test_gate(self):
        for metric, value in (("mean", 2), ("above_one", 2), ("worst", 4)):
            d = {
                p: {
                    o: {"mean": 2, "above_one": 2, "worst": 3}
                    for o in ("forward", "reverse")
                }
                for p in ("fixed", "base", "hardware", "window")
            }
            for r in d["window"].values():
                r.update(mean=1, above_one=1)
            self.assertTrue(passes(d, "window"))
            d["window"]["reverse"][metric] = value
            self.assertFalse(passes(d, "window"))

    def test_displacement(self):
        choices = {
            "hardware": dict.fromkeys("abcd", "base"),
            "window": dict.fromkeys("abcd", "base"),
        }
        choices["hardware"]["a"] = "grow"
        choices["window"]["d"] = "grow"
        data = {
            p: {
                "per_shape": {
                    s: {"mean": v} for s, v in zip("abcd", values, strict=True)
                }
            }
            for p, values in (("hardware", [0, 0, 0, 4]), ("window", [2, 0, 0, 0]))
        }
        out = compare(data, choices, "window")
        self.assertEqual(out["effect"]["mean_pp"], 0.5)
        self.assertEqual(out["changes"]["a"]["saved_pp"], -2)
