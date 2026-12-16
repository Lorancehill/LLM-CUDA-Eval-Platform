"""Offline metric and protocol regressions."""

import math
from types import SimpleNamespace

import l3
import run_experiment as batch
import summarize as m


def attempt(i=1, ref=8, us=10):
    return {
        "attempt": i,
        "ok": True,
        "l3": {"guard": "pass", "status": "guard_only"},
        "validation_errors": [0] * 5,
        "paired_us": [[us] * 5, [ref] * 5],
        "timing_source": m.SOURCE,
        "paired_calls": 50,
        "usage": {"total_tokens": 100},
        "api_calls": 1,
    }


def test_example():
    rows = []
    for ref in (50, 60, 70, 80, 85, 90, 100, 110, 0, 0):
        a = [attempt(i, ref, 100) for i in range(1, 4)]
        if not ref:
            for r in a:
                r["ok"] = False
        rows.append(m.score(a))
    s = m.summary(rows)
    assert s["N"] == s["N_valid"] == 10
    assert [s[f"P{k}"]["hits"] for k in m.LEVELS] == [8, 5, 3, 2]
    assert math.isclose(s["Q"], 0.635)
    assert s["P80"]["tokens_per_success"] == 600


def test_sources_partial_and_errors():
    a = [attempt(), attempt(2, 6, 9), attempt(3, 1, 1)]
    a[2].update(timing_source="ncu", effective_time=1e-9)
    r = m.score(a)
    assert r["best"] == 0.8 and r["unmeasured"] and not r["valid"]
    for x in (float("nan"), 0, -1, True, float("inf")):
        assert m.ratio(attempt(ref=x)) is None
    assert m.score(a[:1])["best"] == 0.8 and not m.score(a[:1])["valid"]
    a[2].update(ok=False, infra_error="api")
    s = m.summary([m.score(a), m.score([])])
    assert s["N"] == 2 and s["N_valid"] == 0 and s["P80"]["valid_rate"] is None
    assert s["P80"]["rate"] == 0.5 and s["mean_tokens"] is None
    assert m.wilson(0, 20)[0] == 0 and m.wilson(20, 20)[1] == 1
    assert m.score([attempt()], strict=True)["unverified"]
    a = attempt()
    a["l3"].update(
        status="pass", tools=[{"tool": t, "status": "pass"} for t in l3.TOOLS]
    )
    assert m.score([a], strict=True)["best"] == 0.8
    a["l3"]["tools"][1]["status"] = "unavailable"
    assert m.score([a], strict=True)["best"] == 0


def test_l3_limit():
    log = """========= Invalid __global__ read of size 16 bytes
========= ERROR SUMMARY: 385 errors
========= ERROR SUMMARY: 380 errors were not printed. Use --print-limit option to adjust the number of printed errors"""
    assert l3.classify("memcheck", 86, log)["status"] == "finding"


def test_batch():
    args = SimpleNamespace(
        exp="test",
        abc=True,
        order_seed=1,
        kb="0,1",
        sizes="512",
        repeats=2,
        model=None,
        topk=None,
    )
    cells = batch.build_cells(args)
    for block in (cells[:3], cells[3:]):
        assert {c["condition"] for c in block} == set("ABC")
        for c in block:
            env = batch._child_env(args, c, "dry")
            assert env["PAIRED_EVENTS"] == "1"
            assert env["FEEDBACK_ENABLED"] == str(int(c["condition"] != "A"))
            assert env["KNOWLEDGE_ENABLED"] == str(int(c["condition"] == "C"))


def test_policy():
    import policy_stats as ps

    rows = []
    for i in range(20):
        a = [attempt(1, 1), attempt(2, 8 if i == 0 else 4), attempt(3, 2)]
        rows.append(m.score(a, block=i))
    s = m.summary(rows)
    assert s["P80"]["at1"]["hits"] == 0 and s["P80"]["hits"] == 1
    assert s["P80"]["tokens_per_success_ci95"][1] == "inf"
    assert (
        s["P90"]["tokens_per_success"] == "inf"
        and s["P90"]["tokens_per_success_ci95"] is None
    )
    assert s["Q_ci95"][0] <= s["Q"] <= s["Q_ci95"][1]
    assert ps.prefix_curve(rows, "tokens", [199, 200])[1]["P80"] == 0.05
    assert ps.prefix_curve(rows, "tokens", [199])[0]["P80"] == 0
    comp = ps.contrast(rows, [m.score([], block=i) for i in range(20)], 80)
    assert comp["difference"] == 0.05 and comp["exact_mcnemar_p"] == 1
    assert comp["conservative_ci95"][0] < 0 < comp["conservative_ci95"][1]
    skipped = m.summary([rows[0], m.score([])])
    assert skipped["mean_tokens"] is None and skipped["known_tokens_n"] == 1
    assert skipped["known_mean_tokens"] == 300 and skipped["token_curve"] is None
    assert skipped["P80"]["tokens_per_success"] is None
    assert m.ratio({**attempt(), "paired_calls": 51}) is None


def test_stream_gate():
    import asyncio
    from unittest.mock import patch

    import async_eval as ae

    assert not ae.uses_private_stream(
        '// cudaStreamCreate\n"cudaStreamCreateWithFlags" /*cuStreamCreate*/'
    )
    with patch.object(ae, "PAIRED", True), patch.object(ae, "_docker_run") as docker:
        for suffix in ("", "WithFlags", "WithPriority"):
            r = {"code": "cudaStreamCreate" + suffix + "(&s);"}
            asyncio.run(ae._run_candidate(512, None, r))
            assert r["protocol_error"] == "non_default_stream"
        docker.assert_not_called()


def test_manifest():
    import csv
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import gemm_checks

    with TemporaryDirectory() as tmp:
        f = Path(tmp)
        with (f / "summary.csv").open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(["run_id", "condition", "repeat", "status", "order_seed"])
            writer.writerow(["id", "A", 1, "ok", 1])
        p = f / "runs/id/512.json"
        p.parent.mkdir(parents=True)
        d = {
            "success": True,
            "metric_protocol": m.SOURCE,
            "max_attempts": 3,
            "l3_policy": "guards",
            "prompt_version": "gemm_v3_signed_cancel",
            "feedback_enabled": False,
            "knowledge": {"enabled": False},
            "validation": {
                "cases": list(gemm_checks.CASE_NAMES),
                "seed": gemm_checks.SEED,
            },
            "attempts_used": 3,
            "budget_exhausted": False,
            "stop_reason": "attempt_limit",
            "model": "fake",
            "attempts": [{**attempt(i), "model": "M"} for i in range(1, 4)],
            "generation_budget": {"K": 3},
            "env": {
                "git_dirty": True,
                "git_commit": "deadbeef",
                "gpu": "test",
                "cuda_image": "test",
            },
        }
        p.write_text(json.dumps(d))
        assert next(iter(m.experiment(f, 512, "guards", pilot=True)))[1]["valid"]
        for dirty, model in [(True, "M"), (False, "other")]:
            d["env"]["git_dirty"] = dirty
            d["attempts"][2]["model"] = model
            p.write_text(json.dumps(d))
            try:
                list(m.experiment(f, 512, "guards"))
            except ValueError:
                continue
            raise AssertionError("dirty or mixed run accepted")


def test_block_weights():
    import policy_stats as ps

    rows = [m.score([attempt(j, ref=i) for j in range(1, 4)], block=i) for i in [2, 1]]
    groups = dict.fromkeys("ABC", rows)
    aligned, counts = ps.matched(groups, 2)
    assert not counts.flags.writeable
    assert m.summary(aligned["A"], counts) == m.summary(aligned["C"], counts)
    for bad in (
        rows[:1],
        rows + rows,
        [rows[0], rows[0]],
        [*rows[:1], dict(rows[1], block=3)],
    ):
        try:
            ps.matched({**groups, "C": bad}, 2)
        except ValueError:
            continue
        raise AssertionError("invalid block list accepted")
    try:
        ps.matched(groups, 3)
    except ValueError:
        return
    raise AssertionError("missing final block accepted")


def test_execution_timeout():
    a = [attempt(i) for i in range(1, 4)]
    for r in a[1:]:
        r.update(ok=False, infra_error="execution_timeout")
    s = m.summary([m.score(a)])
    assert s["execution_timeout"] == s["infra"] == 1 and s["N_valid"] == 0
    assert s["P80"]["hits"] == 1 and s["paired_calls_histogram"] == {50: 1}


def test_power():
    import paired_power as power
    import policy_stats as ps

    assert ps.exact_p(512, 512) == ps.exact_p(1024, 1024) == 1
    assert ps.exact_p(6, 0) == 0.03125 and ps.exact_p(5, 0) == 0.0625
    assert math.isclose(power.powers(0.1, 0.1, 6)[6], 0.1**6)
    assert max(power.powers(0, 0.3, 100)) <= 0.05
    assert 0.803 < power.powers(0.1, 0.3, 250)[250] < 0.804
    for n in range(1, 25):
        for i in range(n + 1):
            assert (ps.exact_p(i, n - i) <= 0.05) == (
                min(i, n - i) <= power.critical(n)
            )


def test_plan():
    import json
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        plan = {
            "sizes": [512],
            "repeats": 1,
            "order_seed": 7,
            "order": [[g, 1] for g in "ACB"],
        }
        (folder / "abc_plan.json").write_text(json.dumps(plan))
        path = folder / "summary.csv"
        path.write_text("condition,repeat,order_seed\nA,1,7\nC,1,7\nB,1,7\n")
        assert m.planned_repeats(folder, 512, False) == 1
        path.write_text("condition,repeat,order_seed\nA,1,7\nC,1,7\n")
        try:
            m.planned_repeats(folder, 512, False)
        except ValueError:
            return
        raise AssertionError("truncated manifest accepted")


if __name__ == "__main__":
    test_plan()
    test_power()
    test_block_weights()
    test_execution_timeout()
    test_policy()
    test_stream_gate()
    test_manifest()
    test_example()
    test_sources_partial_and_errors()
    test_l3_limit()
    test_batch()
