import unittest

from optimizer import live_batch as batch
from optimizer import live_reuse as live
from optimizer import reuse, selective, wave_study
from optimizer.live_report import audit


class LiveTests(unittest.TestCase):
    def test_separate_and_balanced(self):
        self.assertEqual(len(set(live.SIZES)), 12)
        self.assertFalse(
            set(live.SIZES).intersection(
                reuse.SIZES + selective.SIZES + wave_study.SIZES + wave_study.CHECK
            )
        )
        schedule = live.schedule()
        self.assertEqual(
            schedule["warm"], [(s, order[::-1]) for s, order in schedule["cold"][::-1]]
        )
        for rows in schedule.values():
            self.assertCountEqual([s for s, _ in rows], live.SIZES)
            for method in live.METHODS:
                for i in range(3):
                    self.assertEqual(sum(order[i] == method for s, order in rows), 4)

    def test_branch(self):
        pred = {"base": "both", "other": "deep_k", "gain_us": 2, "cost_s": 1}
        self.assertEqual(live.targets("adaptive", pred), ["both", "deep_k"])
        self.assertEqual(batch.actions("adaptive", pred), ["both"])
        self.assertEqual(live.targets("wave", pred), ["both"])
        self.assertEqual(batch.actions("full", pred), ["both", "deep_k"])
        pred["gain_us"] = 0
        self.assertEqual(live.targets("adaptive", pred), ["both"])

    def test_guarded_deployment(self):
        for a in live.ACTIONS:
            code = batch.program(a)
            self.assertIn(f"? {batch.CALLS} : 1", code)
            self.assertIn('pass == 2 && !std::getenv("LIVE_BATCH")', code)
            self.assertLess(code.index("LIVE_BATCH"), code.index("L3_GUARD"))
            self.assertNotIn("LIVE_BATCH", live.program(a))

    def test_reject_missing_probe_or_compile(self):
        row = {"probes": {"both": {}}, "builds": {}}
        for requested in (["both"], ["both", "deep_k"]):
            with self.assertRaises(ValueError):
                audit(row, requested, set(), live.SIZES[0])
