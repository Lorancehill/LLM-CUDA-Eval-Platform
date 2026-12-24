import unittest

from optimizer import boundary as b
from optimizer import grid_control as g
from optimizer import ncu
from optimizer.boundary_profile import blocks, counters
from optimizer.boundary_report import contrast


class BoundaryTests(unittest.TestCase):
    def test_design(self):
        seen = {s for r in b.ROWS for s in b.Sweep(r).SIZES}
        self.assertEqual(
            seen, {f"{r}x{n}x{k}" for r in b.ROWS for n in b.COLUMNS for k in b.INNER}
        )
        self.assertEqual(len(seen), 36)
        self.assertTrue(set(g.SIZES) <= seen)

    def test_control(self):
        src = g.drivers()[g.ARMS]
        self.assertEqual(src.count("__global__ void matmul("), 2)
        self.assertEqual(src.count("/ BN + 1,"), 2)
        for a in g.ARMS[:2]:
            self.assertIn(a + "::matmul<<<", src)
        for a, expected in zip(
            b.PROBE_ARMS, [(156, 208), (104, 104), (78, 104), (52, 52)], strict=True
        ):
            self.assertEqual(tuple(blocks(1664, n, a) for n in (96, 97)), expected)

    def test_ratio(self):
        self.assertAlmostEqual(
            contrast({"a": 10, "b": 20}, {"a": 15, "b": 24}, "a", "b"), 25
        )

    def test_counter_integrity(self):
        h = "ID,Kernel Name,Metric Name,Metric Value\n"
        a, b = ncu.COUNTERS
        raw = h + f"0,matmul(),{a},156\n0,matmul(),{b},1000\n"
        self.assertEqual(counters(raw, 156)[b], 1000)
        for bad in (
            raw + raw,
            raw.replace("156", "152"),
            raw.replace("1000", "nan"),
            h,
        ):
            with self.assertRaises(ValueError):
                counters(bad, 156)
