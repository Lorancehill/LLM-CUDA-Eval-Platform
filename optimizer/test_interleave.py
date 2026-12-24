import unittest
from collections import Counter

from optimizer.interleave import ARMS, MODES, program
from optimizer.interleave_report import ORDERS, diagnostics, expected_arm, parse


class InterleaveTests(unittest.TestCase):
    def test_balance(self):
        for mode in range(2):
            seq = [expected_arm(mode, j, 0) for j in range(180)]
            self.assertEqual(Counter(seq), {0: 60, 1: 60, 2: 60})
            self.assertEqual(seq[::-1], [expected_arm(mode, j, 1) for j in range(180)])
            if mode:
                self.assertEqual(
                    Counter(tuple(seq[i : i + 3]) for i in range(0, 180, 3)),
                    {p: 10 for p in ORDERS},
                )
        code = program()
        for name in ARMS[:2]:
            self.assertIn(f"namespace {name}", code)
        self.assertIn("L3_GUARD", code)
        self.assertIn("L3_INPUT_WRITE", code)

    def test_spikes_and_drift(self):
        self.assertEqual(diagnostics([10] * 58 + [12, 8])["spikes"], 0)
        self.assertEqual(diagnostics([10] * 58 + [13, 7])["spikes"], 2)
        self.assertAlmostEqual(
            diagnostics([10] * 50 + [11.1] * 10)["window_ratio"], 1.11
        )

    def test_reject_bad_launch(self):
        events = []
        for m in range(2):
            for i in range(180):
                a = expected_arm(m, i, 0)
                t = (10, 9, 5)[a]
                start = len(events) * 100 + 1
                events.append(f"{m} {i} {a} 50 {t} {start} {start + 90}")
        row = {"checks": {a: {"errors": [0] * 5} for a in ARMS[:2]}, "events": events}
        r = parse(row, "512", 0, [(5, [1, 2, 3, 4, 5])])
        for m in MODES:
            self.assertAlmostEqual(r[m]["gain"], 10)
            self.assertEqual(r[m]["flags"], [])
        self.assertEqual(r[MODES[1]]["samples"], 0)
        for bad in ["0 0 1 50 10 1 91", "0 0 0 50 nan 1 91", "0 0 0 50 10 91 1"]:
            events[0] = bad
            with self.assertRaises(ValueError):
                parse(row, "512", 0, [])
        events.pop()
        with self.assertRaises(ValueError):
            parse(row, "512", 0, [])
