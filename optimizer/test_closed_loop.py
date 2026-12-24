import unittest

from optimizer import arbitrate, live_reuse, reuse, selective, uncertainty, wave_study
from optimizer import closed_loop as cl
from optimizer.loop_report import verify


class ClosedLoopTests(unittest.TestCase):
    def test_split_and_driver(self):
        self.assertEqual(len(set(cl.SIZES)), 12)
        self.assertFalse(
            set(cl.SIZES).intersection(
                arbitrate.SIZES
                + live_reuse.SIZES
                + selective.SIZES
                + reuse.SIZES
                + wave_study.SIZES
                + wave_study.CHECK
                + uncertainty.SIZES
            )
        )
        text = cl.program()
        self.assertIn('!std::getenv("ONLY_ARM")', text)
        self.assertIn("L3_GUARD", text)
        self.assertIn("L3_INPUT_WRITE", text)

    def test_ablation(self):
        history = {
            str(i): {
                "choices": {"wave": "deep_k", "full": "deep_k"},
                "times": {"deep_k": 100},
            }
            for i in range(251, 256)
        }
        p = {
            "history": history,
            "cost": 1,
            "q": 3,
            "bonus": 0.25,
            "requests": {"1024": 1000000},
        }
        self.assertEqual(cl.decide("loop", "1024", p, history)["phase"], "early")
        self.assertEqual(cl.decide("point", "1024", p, history)["phase"], "both")
        self.assertEqual(cl.decide("wave", "1024", p, history)["phase"], "both")
        self.assertEqual(cl.decide("fixed", "1024", p, history)["phase"], "fixed")
        with self.assertRaises(ValueError):
            cl.decide("loop", "251", p, history)

    def test_training_gate(self):
        h = {}
        p = {"base": "deep_k", "phase": "early"}

        def row(t):
            return {
                "decision": arbitrate.assess([[100] * 30, [t] * 30, [70] * 30]),
                "events": ["0 0 10 100", f"0 1 10 {t}"],
            }

        for a, b in [(row(100), row(100)), (row(100), row(95))]:
            self.assertFalse(cl.update("loop", "512", p, a, b, h)["learned"])
        self.assertFalse(cl.update("static", "512", p, row(95), None, h)["learned"])
        self.assertEqual(h, {})
        self.assertTrue(cl.update("loop", "512", p, row(95), None, h)["learned"])
        self.assertEqual(h["512"]["times"]["both"], 95)

    def test_single_cannot_supply_comparison(self):
        row = {
            "phase": "both",
            "checks": {"both": {"errors": [0] * 5}},
            "events": [],
            "decision": None,
            "process_s": 1,
            "check_s": 1,
        }
        self.assertEqual(verify(row, "512", "both"), 2)
        row["events"] = ["0 0 20 2"]
        with self.assertRaises(ValueError):
            verify(row, "512", "both")

    def test_sensitivity_decomposition(self):
        from optimizer.loop_sensitivity import decompose

        row = {
            "loop": {"cost_s": 2, "choice": "both"},
            "wave": {"cost_s": 1, "choice": "deep_k"},
        }
        ref = {"times": {"both": 12, "deep_k": 14}, "flags": []}
        d = {
            "detail": {"s": row},
            "references": {"s": {"forward": ref, "reverse": ref}},
        }
        result = decompose(d, {"s": 1000000}, "wave")
        self.assertEqual(result["total_s"], 1)
        self.assertEqual(result["fixed_choices_demand_s"]["0.5"], 0)
