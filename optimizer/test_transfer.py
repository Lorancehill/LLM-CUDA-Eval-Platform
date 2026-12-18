import unittest
from unittest.mock import patch

from optimizer.transfer import PARENTS, TRAIN, actions, name, propose, schedule
from optimizer.transfer_report import evaluate, screen


class TransferTests(unittest.TestCase):
    def test_grid(self):
        order = schedule()
        self.assertEqual(len(set(order["profiles"])), 12)
        self.assertEqual(order["forward"][::-1], order["reverse"])
        self.assertEqual(len(set(order["forward"])), 24)
        self.assertTrue(set(TRAIN).isdisjoint(PARENTS))
        for size, p in order["profiles"]:
            for child in actions(p).values():
                self.assertIn((size, child), order["forward"])

    @patch("optimizer.transfer.predict")
    def test_veto(self, predict):
        predict.return_value = {
            "action": "grow",
            "neighbor": TRAIN[0],
            "predicted_gains": {"grow": 0.25},
        }
        costs = {q: 100 for p in TRAIN for q in actions(p).values()}
        for p in TRAIN:
            costs[actions(p)["grow"]] = 75
        costs[actions(TRAIN[2])["grow"]] = 110
        self.assertEqual(propose(PARENTS[0], {}, {}, costs)["guarded"], "keep")
        self.assertEqual(propose(PARENTS[1], {}, {}, costs)["guarded"], "grow")
        costs[actions(TRAIN[2])["grow"]] = 98
        self.assertEqual(propose(PARENTS[0], {}, {}, costs)["guarded"], "keep")

    def test_probe(self):
        choice = {"ncu": "grow", "guarded": "keep"}
        self.assertEqual(screen(choice, {"keep": 100, "grow": 98}), "keep")
        self.assertEqual(screen(choice, {"keep": 100, "grow": 95}), "grow")
        self.assertEqual(screen({"ncu": "remap", "guarded": "remap"}, {}), "remap")

    def test_reverse_never_selects_probe_action(self):
        order = schedule()
        choices = {
            name(size, p): {
                "fixed": "grow",
                "ncu": "grow",
                "static": "keep",
                "guarded": "keep",
                "keep": "keep",
            }
            for size, p in order["profiles"]
        }
        t = {(s, p): 100 if p[2] == 4 else 80 for s, p in order["forward"]}
        rev = {(s, p): 100 if p[2] == 4 else 120 for s, p in order["reverse"]}
        result = evaluate(choices, t, rev)
        self.assertNotIn("probe", result["summary"]["forward"])
        self.assertEqual(result["summary"]["reverse"]["probe"]["losses"], 12)
        self.assertEqual(result["avoided"], [])
        self.assertEqual(result["missed"], [])
        self.assertEqual(len(evaluate(choices, t, t)["missed"]), 12)
        self.assertEqual(len(evaluate(choices, rev, rev)["avoided"]), 12)
