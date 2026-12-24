import unittest
from collections import Counter

from optimizer import multi as m
from optimizer import shape_run as exp
from optimizer.shape_report import score


class ShapeTests(unittest.TestCase):
    def test_schedule(self):
        seen = Counter()
        for p, group in exp.schedule():
            self.assertEqual(len({exp.pool(p, s) for s in group}), 1)
            seen.update((s, p) for s in group)
        self.assertEqual(seen, Counter((s, p) for s in exp.SIZES for p in exp.POLICIES))
        self.assertFalse(set(exp.SIZES).intersection(m.SIZES + m.THIN))

    def test_shortlist(self):
        for s, extra in (("63x2048x512", "half_m"), ("2048x63x512", "half_n")):
            arms = exp.shortlist(s)
            self.assertEqual(arms, m.pool(4) + (extra,))
            self.assertIn("ARM_COUNT=5;", m.program(arms))
            lines = [f"{r} {i} 50 1" for r in range(12) for i in m.order(5, r, False)]
            self.assertEqual(len(m.parse(lines, s, arms, "first")[extra]), 12)
        with self.assertRaises(ValueError):
            m.pool(m.pool(4) + ("both",))

    def test_decomposition(self):
        times = {"a": 10, "b": 11, "c": 12, "cublas": 1}
        row = score(times, ("b", "c"), "c")
        self.assertAlmostEqual(row["coverage_loss"], 10)
        self.assertAlmostEqual(row["selection_loss"], 10)
        with self.assertRaises(ValueError):
            score(times, ("b", "c"), "a")

    def test_static_floors(self):
        from optimizer.shape_report import static_floors

        ref = {"us": {a: i + 1 for i, a in enumerate(m.ARMS)}}
        scores = static_floors({"s": {"forward": ref, "reverse": ref}})
        self.assertEqual(len(scores), 56)
        self.assertEqual(scores[",".join(m.ARMS[-5:])]["forward"], 300)
