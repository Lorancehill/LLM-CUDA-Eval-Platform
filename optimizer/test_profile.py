import unittest

import profiler
from optimizer.ncu import BANK, METRICS, parse
from optimizer.profile_report import same_json, score
from optimizer.profile_study import TEST, TRAIN, actions, decisions, plan, predict


def sample(value):
    return {name: value for name in METRICS}


class ProfileTests(unittest.TestCase):
    def test_parse(self):
        header = "ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n"
        lines = [
            f"0,matmul(float),{name},{unit},42\n"
            for name, unit in zip(
                METRICS, ["ns", "%", "%", "%", "%", "", ""], strict=True
            )
        ]
        raw = header + "".join(lines)
        self.assertEqual(parse(raw), sample(42))
        for bad in (
            raw + lines[0],
            raw.replace("ns", "us"),
            raw.replace("matmul", "other"),
            raw.replace(",42", ",nan"),
            raw.replace(",42", ",101"),
            header + "".join(lines[:-1]),
            raw.replace(",42", ",0"),
        ):
            with self.assertRaises(ValueError):
                parse(bad)

    def test_no_leakage(self):
        split = plan()
        self.assertTrue(set(split["train"]).isdisjoint(split["test"]))
        self.assertEqual(
            set(split["test"]), {p for q in TEST for p in actions(q).values()}
        )
        profiles = {p: {"metrics": sample(40)} for p in TRAIN + TEST}
        train = {q: 10 for q in split["train"]}
        d = decisions(profiles, train)
        for profile in profiles.values():
            profile["metrics"][profiler.METRICS[0]] = 100000
        self.assertEqual(d, decisions(profiles, train))
        self.assertEqual(d[0]["choices"]["combined"]["action"], "keep")
        with self.assertRaises(ValueError):
            same_json(d, d[1:])

    def test_profile_changes_action(self):
        profiles = {p: {"metrics": sample(30)} for p in TRAIN + TEST}
        train = {q: 10 for q in plan()["train"]}
        train[actions(TRAIN[-1])["grow"]] = 5
        profiles[TRAIN[-1]]["metrics"][BANK] = 0
        p = TEST[0]
        self.assertEqual(predict(p, profiles, train, "ncu")["action"], "keep")
        profiles[p]["metrics"][BANK] = 0
        self.assertEqual(predict(p, profiles, train, "ncu")["action"], "grow")
        self.assertEqual(predict(p, profiles, train, "static")["action"], "keep")

    def test_regret(self):
        profiles = {p: {"metrics": sample(30)} for p in TRAIN + TEST}
        d = decisions(profiles, dict.fromkeys(plan()["train"], 10))
        s = score(d, {p: 10 if p[2] == 4 else 12 for p in plan()["test"]})["summary"]
        self.assertEqual(s["fixed"]["slowdowns"], 8)
        self.assertAlmostEqual(s["fixed"]["mean_regret"], 0.2)
        self.assertEqual(s["combined"]["fastest"], 8)


class RepeatTests(unittest.TestCase):
    def test_repeat_detects_disagreement(self):
        from copy import deepcopy

        from optimizer.profile_repeat import compare

        profiles = {p: {"metrics": sample(30)} for p in TRAIN + TEST}
        first = decisions(profiles, dict.fromkeys(plan()["train"], 10))
        second = deepcopy(first)
        second[1]["choices"]["combined"]["action"] = "grow"
        changes = compare(first, second)
        self.assertEqual(changes["combined"], [TEST[1]])
        self.assertFalse(changes["ncu"])
        with self.assertRaises(ValueError):
            compare(first, second[::-1])
