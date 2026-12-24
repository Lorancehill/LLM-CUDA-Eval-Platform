import unittest

from optimizer import arbitrate as arb
from optimizer import deployment as exp
from optimizer import live_reuse, reuse, selective, uncertainty, wave_study
from optimizer.deployment_report import evaluate, validate_label


def sample(gain):
    return arb.assess([[100] * 30, [100 - gain] * 30, [80] * 30])


class DeploymentTests(unittest.TestCase):
    def test_holdout(self):
        prior = (
            arb.SIZES
            + exp.closed_loop.SIZES
            + live_reuse.SIZES
            + reuse.SIZES
            + selective.SIZES
            + uncertainty.SIZES
            + wave_study.SIZES
            + wave_study.CHECK
        )
        self.assertEqual(len(set(exp.SIZES + exp.STRESS)), 32)
        self.assertFalse(set(exp.SIZES) & set(prior))

    def test_same_direction_disjoint(self):
        for base, target, sign in [("deep_k", "both", 1), ("both", "deep_k", -1)]:
            result = exp.closed_loop.route(base, sample(0.5 * sign), sample(3 * sign))
            self.assertEqual(result["strict"], base)
            self.assertEqual(result["provisional"], target)
            self.assertIsNone(result["label"])
            self.assertTrue(result["third_needed"])

    def test_disagree_or_tie(self):
        for one, two in [(-0.5, 3), (0.5, 0.5), (0, 3), (0.5, 1)]:
            t = exp.closed_loop.route("deep_k", sample(one), sample(two))
            self.assertEqual(t["provisional"], "deep_k")
            self.assertIsNone(t["label"])
        row = sample(3)
        row.update(state="anomaly", flags=["spike"])
        t = exp.closed_loop.route("deep_k", sample(0.5), row)
        self.assertEqual(t["provisional"], "deep_k")
        self.assertIsNone(t["label"])

    def test_locked_label(self):
        row = exp.closed_loop.route("deep_k", sample(3))
        row.update(third="both", flagged=False)
        validate_label(row)
        row["provisional"] = "deep_k"
        with self.assertRaises(ValueError):
            validate_label(row)

    def test_noop_is_not_success(self):
        t = {
            "provisional": "deep_k",
            "strict": "deep_k",
            "third": "deep_k",
            "extra_s": 1,
        }
        self.assertFalse(evaluate({"s": t}, 1000)["passed"])
        t.update(
            provisional="both",
            third="both",
            ref={p: {"us": {"both": 10, "deep_k": 11}} for p in ("forward", "reverse")},
        )
        result = evaluate({"s": t}, 500000)
        self.assertTrue(result["passed"])
        self.assertEqual(result["scores"]["third"]["mean_net_s"], -0.5)
        t["ref"]["reverse"]["us"]["both"] = 12
        self.assertFalse(evaluate({"s": t}, 500000)["passed"])

    def test_opt_in_cannot_change_training(self):
        h = {}
        args = (
            "loop",
            "576x704x896",
            {"base": "deep_k", "phase": "early"},
            {"decision": sample(0.5)},
            {"decision": sample(3)},
            h,
        )
        strict = exp.closed_loop.update(*args)
        shadow = exp.closed_loop.update(*args, provisional=True)
        self.assertEqual(strict["choice"], "deep_k")
        self.assertEqual(shadow["choice"], "both")
        self.assertFalse(shadow["learned"])
        self.assertFalse(strict["learned"])
        self.assertEqual(h, {})
