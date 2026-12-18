import unittest

from optimizer.features import inspect_source, parse_ptxas
from optimizer.pilot import GRID, samples, variant
from optimizer.replay import replay
from optimizer.report import replay_grid


class ExperimentTests(unittest.TestCase):
    def test_unknown(self):
        f = inspect_source(
            "// BM = 32;\n#define TM 4\nint TM = 8; int TN = 2*4; dim3 block(X, 8);"
        )
        self.assertIsNone(f["block"])
        self.assertTrue(all(v is None for v in f["tile"].values()))

    def test_grid(self):
        self.assertEqual(len(set(map(variant, GRID))), 16)
        for p in GRID:
            k, _, m, n = p
            f = inspect_source(variant(p))
            self.assertEqual(f["tile"], {"BM": 64, "BN": 64, "BK": k, "TM": m, "TN": n})
            self.assertEqual(f["threads"] * m * n, 4096)
            self.assertEqual(f["barriers"], 2)
        with self.assertRaises(ValueError):
            variant((8, 0, 1, 1))

    def test_ptxas(self):
        a, b = parse_ptxas(
            "ptxas info : Compiling entry function 'a'\nUsed 35 registers, 2048 bytes smem\nptxas info : Compiling entry function 'b'\n4 bytes spill loads"
        )
        self.assertIsNone(a["spill_loads"])
        self.assertIsNone(b["registers"])
        self.assertEqual(
            (a["registers"], a["smem_bytes"], b["spill_loads"]), (35, 2048, 4)
        )

    def test_timing(self):
        log = "0 50 4\n1 50 2\n1 50 3\n0 50 6"
        self.assertEqual(samples(log, 2)["kernel"], [4, 6])
        for v in ("0 50 nan", "1 50 4", "0 49 4", "0 50 0", ""):
            with self.assertRaises(ValueError):
                samples(log.replace("0 50 4", v), 2)

    def test_prefix(self):
        a = {
            "attempt": 1,
            "ok": True,
            "code": variant(GRID[0]),
            "returncode": 0,
            "validation_errors": [0] * 5,
            "l3": {"guard": "pass"},
            "paired_calls": 50,
            "paired_us": [[50] * 5, [30] * 5],
            "timing_source": "paired_event_v2",
        }
        self.assertEqual(next(replay("s", [a, None]))["action"], "thread_tile_neighbor")
        for patch in (
            {"l3": {}},
            {"paired_us": []},
            {"infra_error": "x"},
            {"validation_errors": [1] * 5},
        ):
            self.assertEqual(next(replay("s", [{**a, **patch}]))["action"], "hold")

    def test_adaptive(self):
        def row(m, n, us):
            return {
                "id": f"{m}-{n}",
                "session": "s",
                "sha": f"{m}-{n}",
                "kernel": [us] * 5,
                "reference": [40] * 5,
                "features": inspect_source(variant((8, 0, m, n))),
                "resources": [
                    {"smem_bytes": 4096, "spill_loads": 0, "spill_stores": 0}
                ],
            }

        table = {
            (2, 4): row(2, 4, 50),
            (4, 4): row(4, 4, 60),
            (2, 8): row(2, 8, 40),
            (8, 4): row(8, 4, 70),
        }
        self.assertEqual(replay_grid(table, True), "2-8")
        self.assertEqual(replay_grid(table, False), "2-4")
