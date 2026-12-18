import json
import os
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from optimizer.forecast import features
from optimizer.policy import Trial
from optimizer.shadow import before, context, load_models, observe
from optimizer.shadow_batch import Ledger, schedule


def dummy_models():
    models = {}
    for mode in ("timing", "parent", "candidate"):
        n = len(
            features(
                mode,
                arm="C",
                step=1,
                us=20,
                ref=15,
                fastest=20,
                parent={},
                candidate={},
            )
        )
        models[mode] = {
            "mode": mode,
            "center": [0] * n,
            "scale": [1] * n,
            "weights": [0] * (n + 1),
        }
    return models


class ShadowTests(unittest.TestCase):
    def test_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            order = schedule(20)
            ledger = Ledger(Path(tmp), order)
            tickets = {ledger.reserve(s) for s, _ in order for _ in range(3)}
            self.assertEqual(len(tickets), 120)
            with self.assertRaises(RuntimeError):
                ledger.reserve(order[0][0])
            with self.assertRaises(FileExistsError):
                Ledger(Path(tmp), order)

    def test_stopped(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Ledger(Path(tmp), schedule(1))
            ledger.stopped = True
            with self.assertRaises(RuntimeError):
                ledger.reserve("shadow-B-01")
            with self.assertRaises(ValueError):
                load_models(Path(__file__))

    def test_context(self):
        t = Trial(
            "1", "s", sha256(b"code").hexdigest(), kernel=(50,) * 5, reference=(30,) * 5
        )
        self.assertEqual(
            before(dummy_models(), context("B", [t], "code")),
            {"timing": 0.5, "parent": 0.5},
        )
        with self.assertRaises(ValueError):
            context("B", [t], "wrong")
        self.assertIsNone(context("C", [Trial("1", "s", "x", error="infra")], "x"))


class IntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_loop_no_model_or_gpu(self):
        import async_eval as ae

        events = []

        async def fake_chat(messages):
            events.append(("chat", len(messages)))
            text = "__global__ void matmul(){}"
            msg = SimpleNamespace(content=text)
            return (
                SimpleNamespace(choices=[SimpleNamespace(message=msg)], model="dummy"),
                {},
                None,
            )

        async def fake_gpu(size, refs, a):
            events.append(("gpu", a["attempt"]))
            a.update(
                ok=True,
                time_sec=0.00005,
                l3={"guard": "pass"},
                paired_us=[[50] * 5, [30] * 5],
                paired_calls=50,
                timing_source="paired_event_v2",
                returncode=0,
                validation_errors=[0] * 5,
                paired_ratio=0.6,
            )
            return np.zeros(1), None

        fake = SimpleNamespace(**vars(ae))
        fake.PAIRED = True
        fake._run_candidate = fake_gpu
        original = ae._chat_completion
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, FEEDBACK_ENABLED="1"),
            patch.object(ae, "PAIRED", True),
            patch.object(ae.gemm_checks, "prepare", return_value=None),
            patch("builtins.print"),
        ):
            dest = Path(tmp)
            await observe(
                fake,
                "test-shadow",
                {},
                dummy_models(),
                dest,
                arm="B",
                completion=fake_chat,
            )
            rows = [
                json.loads(line)
                for line in (dest / "test-shadow" / "shadow.jsonl")
                .read_text()
                .splitlines()
            ]
            self.assertEqual(
                [(r["stage"], r["step"]) for r in rows],
                [
                    (s, i)
                    for i in (1, 2)
                    for s in ("before_generation", "before_evaluation")
                ],
            )
            self.assertEqual(
                events,
                [
                    ("chat", 1),
                    ("gpu", 1),
                    ("chat", 3),
                    ("gpu", 2),
                    ("chat", 5),
                    ("gpu", 3),
                ],
            )
            self.assertIs(ae._chat_completion, original)


class DiagnosticTests(unittest.TestCase):
    def test_matched_selection(self):
        from optimizer.shadow_diagnostics import compare
        from optimizer.shadow_replay import summarize

        rows = [
            {
                "id": f"{arm}{i}",
                "step": step,
                "arm": arm,
                "hit": int(i == 0),
                "reward": 0.1 if not i else 0.0,
                "reason": "hit" if not i else "below_gate",
                "timing": i / 4,
                "parent": 0.5,
                "candidate": 1 - i / 4,
                "slowest": i + 1,
            }
            for arm in "BC"
            for step in (1, 2)
            for i in range(4)
        ]
        summary = summarize(rows)
        report = compare(rows, summary)["queues"]
        self.assertEqual(report["candidate"]["new_hits"], 4)
        self.assertEqual(report["slowest"]["missed"], 4)
        self.assertEqual(report["candidate"]["missed"], 0)
        self.assertIsNone(summarize(rows[:-1])["ranking"])

    def test_reject_bad_digest(self):
        from optimizer.shadow_replay import parse

        with self.assertRaises(ValueError):
            parse({"raw": "test", "sha": "bad", "id": "01C1"}, "01C", 1)
