import itertools
import unittest
from collections import Counter
from unittest.mock import patch

from optimizer import multi as m
from optimizer.multi_report import regret


class MultiTests(unittest.TestCase):
    def test_balanced(self):
        for n in (4, 8):
            w = n + 1
            rows = [m.order(n, r, False) for r in range(2 * w)]
            for column in zip(*rows, strict=True):
                self.assertEqual(Counter(column), Counter({i: 2 for i in range(w)}))
            pairs = Counter((a, b) for row in rows for a, b in itertools.pairwise(row))
            self.assertEqual(
                pairs,
                Counter({(i, j): 2 for i in range(w) for j in range(w) if i != j}),
            )
            for i, row in enumerate(rows):
                self.assertEqual(row[::-1], m.order(n, i, True))
            self.assertIn("L3_GUARD", m.program(n))
            self.assertEqual(len({m.source(a) for a in m.pool(n)}), n)

    def test_timing_validation(self):
        lines = [f"{r} {i} 50 10" for r in range(10) for i in m.order(4, r, False)]
        self.assertEqual(len(m.parse(lines, "512", 4, "first")["both"]), 10)
        for bad in ["0 0 50 nan", "0 0 50 -1", "0 1 50 20", "0 0 1 50"]:
            with self.assertRaises(ValueError):
                m.parse([bad] + lines[1:], "512", 4, "first")
        with self.assertRaises(ValueError):
            m.parse(lines[:-1], "512", 4, "first")

    @patch("optimizer.multi.DRAWS", 8)
    def test_admission(self):
        data = {a: [100.0] * 10 for a in (*m.pool(4), "cublas")}
        data["cublas"] = [20.0] * 10
        data["grow"] = [90.0] * 10
        self.assertEqual(m.choose("512", data)["label"], "grow")
        data["grow"] = [99.5] * 10
        with self.assertRaises(ValueError):
            m.choose("512", data)
        choice = m.choose("512", data, data)
        self.assertEqual(choice["stage"], "agreement")
        self.assertIsNone(choice["label"])
        data["cublas"][0] = 99
        self.assertEqual(m.choose("512", data, data)["stage"], "value")
        self.assertEqual(regret(m.assess(data)["us"], "grow"), 0)


class RunTests(unittest.IsolatedAsyncioTestCase):
    async def test_all_phases(self):
        import tempfile
        from pathlib import Path

        from optimizer import multi_run as runner

        for sizes in (m.SIZES, m.THIN):
            seen = []

            async def fake_batch(root, w, refs, n, jobs, pool, seen=seen, sizes=sizes):
                self.assertEqual(pool, sizes)
                seen.extend(jobs)
                return {
                    (s, p): {
                        a: [100.0 if a == "keep" else 120.0] * 18
                        for a in (*m.pool(n), "cublas")
                    }
                    for s, p in jobs
                }

            with (
                tempfile.TemporaryDirectory() as folder,
                patch.object(runner, "docker"),
                patch.object(runner, "batch", fake_batch),
                patch("gemm_checks.prepare"),
                patch("gemm_checks.write_inputs"),
                patch("async_eval.collect_env_snapshot", return_value={}),
                patch("async_eval._git_snapshot", return_value={}),
            ):
                await runner.run(Path(folder) / "test", 8, sizes)
            for p in ("first", "fixed", "forward", "reverse"):
                self.assertCountEqual([s for s, k in seen if k == p], sizes)
