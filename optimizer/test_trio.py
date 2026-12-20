import unittest
from collections import Counter

from optimizer import multi as m
from optimizer import shape_run, trio
from optimizer.trio_report import passes


class TrioTests(unittest.TestCase):
    def test_boundaries(self):
        for d in (63, 64, 65, 95, 96, 97, 127, 128, 129, 159, 160, 161):
            for a, b, side in ((d, 2304, "half_m"), (2304, d, "half_n")):
                expected = side if d in (65, 95, 96, 129, 159, 160) else "grow"
                self.assertEqual(trio.dynamic(f"{a}x{b}x704"), trio.CORE + (expected,))

    def test_design(self):
        self.assertEqual(len(set(trio.SIZES)), 24)
        self.assertTrue(set(trio.SIZES).isdisjoint(m.THIN + m.SIZES + shape_run.SIZES))
        seen = Counter()
        positions = Counter()
        for i, (p, g) in enumerate(trio.schedule()):
            self.assertEqual(len({trio.pool(p, s) for s in g}), 1)
            seen.update((s, p) for s in g)
            positions[p, i % 4] += 1
        self.assertEqual(
            seen, Counter((s, p) for s in trio.SIZES for p in trio.POLICIES)
        )
        self.assertEqual(set(positions.values()), {2})
        self.assertEqual(len(trio.drivers()), 5)

    def test_balanced_triples(self):
        lines = [f"{r} {i} 50 1" for r in range(8) for i in m.order(3, r, False)]
        for n in (trio.FIXED, trio.dynamic("2304x95x704"), trio.dynamic("64x2304x704")):
            self.assertEqual(tuple(m.parse(lines, "512", n, "first")), n + ("cublas",))
        for bad in (("both",) * 3, ("both", "bad", "grow")):
            with self.assertRaises(ValueError):
                m.pool(bad)

    def test_primary(self):
        data = {
            p: {"tuning": t, "forward": {"mean": v}, "reverse": {"mean": v}}
            for p, t, v in (("fixed", 1, 2), ("dynamic", 1, 1), ("full", 2, 0))
        }
        self.assertTrue(passes(data))
        data["fixed"]["reverse"]["mean"] = 1
        self.assertFalse(passes(data))
