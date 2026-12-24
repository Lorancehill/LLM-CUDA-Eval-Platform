import unittest

from gemm_shape import dimensions
from optimizer.action_report import evaluate
from optimizer.action_run import SIZES, program
from optimizer.actions import TEST, TILES, TRAIN, decide, plan, relative_work, source
from optimizer.budget_run import fixture_program
from optimizer.features import inspect_source
from optimizer.pilot import variant


class ActionTests(unittest.TestCase):
    def test_shapes(self):
        self.assertEqual(len(set(map(dimensions, SIZES))), len(SIZES))
        schedule = plan()
        self.assertEqual(schedule["test"][::-1], schedule["reverse"])
        self.assertEqual(set(schedule["test"]), {(s, a) for s in TEST for a in TILES})
        self.assertFalse(set(schedule["test"]) & set(schedule["train"]))

    def test_geometry(self):
        self.assertEqual(source("keep"), variant((16, 0, 4, 4)))
        for a, (m, n, k, t) in TILES.items():
            features = inspect_source(source(a))
            self.assertEqual(
                features["tile"], {"BM": m, "BN": n, "BK": k, "TM": t, "TN": 4}
            )
            self.assertEqual(features["block"], [n // 4, m // t, 1])
            self.assertEqual(features["threads"] * t * 4, m * n)
            self.assertIn("argv[1][0]-'A'", program(a))
        with self.assertRaises(ValueError):
            fixture_program("", SIZES)

    def test_tail(self):
        self.assertEqual(relative_work("32x64x64", "half_m"), 0.5)
        self.assertEqual(relative_work("32x64x64", "half_n"), 1)
        self.assertEqual(relative_work("64x64x16", "deep_k"), 2)

    def test_fixed_split(self):
        rows = {s: dict.fromkeys(TILES, 1.0) for s in TRAIN}
        with self.assertRaises(ValueError):
            decide("256x256x256", rows)
        with self.assertRaises(ValueError):
            decide(TEST[0], {**rows, TEST[0]: {}})
        rows = {s: {a: 1.0 if a == "keep" else 0.98 for a in TILES} for s in TRAIN}
        self.assertEqual(decide(TEST[0], rows)["choices"]["global"], "keep")

    def test_oracle_is_diagnostic(self):
        train = {s: dict.fromkeys(TILES, 1.0) for s in TRAIN}
        choices = {s: decide(s, train) for s in TEST}
        times = {s: {**dict.fromkeys(TILES, 1.0), "grow": 2.0} for s in TEST}
        r = evaluate(times, choices)
        self.assertEqual(r["fixed"]["losses"], len(TEST))
        self.assertEqual(r["global"]["mean_gain"], 0.0)
        self.assertEqual(r["oracle"]["mean_regret"], 0.0)


class InteractionTests(unittest.TestCase):
    def test_factorial(self):
        from optimizer import interaction

        schedule = interaction.plan()
        self.assertEqual(schedule["test"][::-1], schedule["reverse"])
        self.assertEqual(len(set(schedule["test"])), 32)
        self.assertFalse(
            set(map(dimensions, SIZES)) & set(map(dimensions, interaction.SIZES))
        )
        for action in ("keep", "grow", "deep_k"):
            self.assertEqual(source(action), interaction.source(action))
        self.assertEqual(
            interaction.source("both"), source("grow").replace("BK = 16", "BK = 32")
        )
        self.assertEqual(interaction.choice("640x640x128"), "deep_k")
        self.assertEqual(interaction.choice("640x640x1024"), "grow")

    def test_holdout(self):
        from optimizer import interaction

        self.assertFalse(
            set(map(dimensions, interaction.HOLDOUT))
            & set(map(dimensions, SIZES + interaction.SIZES))
        )
        self.assertEqual(interaction.grid_choice("576x704x384"), "deep_k")
        self.assertEqual(interaction.grid_choice("640x640x384"), "both")
        self.assertEqual(interaction.grid_choice("608x608x960"), "both")
        self.assertNotEqual(
            program("keep", suite="factorial"), program("keep", suite="holdout")
        )

    def test_proposal_scope(self):
        from optimizer.interaction import propose

        self.assertIsNone(propose(512, "unknown"))
        parent = source("keep")
        self.assertIsNone(propose("4194305x1x1", parent))
        result = propose("608x608x960", parent)
        self.assertEqual(result["blocks"], 100)
        self.assertEqual(result["action"], "both")
        self.assertIn("paired_retest", result["required_checks"])
