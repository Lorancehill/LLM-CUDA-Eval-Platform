import asyncio
from unittest.mock import patch

import async_eval
import l3


def test_l3_reports():
    for tool, msg in zip(
        l3.TOOLS,
        [
            "Invalid __global__ read",
            "Race reported between",
            "Uninitialized __global__ memory read",
            "Barrier error detected",
        ],
    ):
        assert (
            l3.classify(tool, 86, f"========= {msg}\n========= ERROR SUMMARY: 1 error")[
                "status"
            ]
            == "finding"
        )
        assert (
            l3.classify(tool, 0, "========= ERROR SUMMARY: 0 errors")["status"]
            == "pass"
        )
    report = "========= Race reported between two threads\n========= RACECHECK SUMMARY: 1 hazard displayed (0 errors, 1 warning)"
    assert l3.classify("racecheck", 0, report)["status"] == "finding"


def test_l3_never_assume_pass():
    assert l3.classify("memcheck", 0, "")["status"] == "inconclusive"
    assert (
        l3.classify("memcheck", None, "========= ERROR SUMMARY: 0 errors", True)[
            "status"
        ]
        == "timeout"
    )
    msg = "========= Error: Failed to initialize WDDM debugger interface\n========= ERROR SUMMARY: 2 errors"
    assert l3.classify("memcheck", 86, msg)["status"] == "unavailable"
    assert l3.audit_summary([{"attempt": 1}], 1) == "unknown"
    assert l3.guard_status(71, "") == "inconclusive"
    assert l3.guard_status(71, "L3_GUARD case=2") == "boundary_write"
    assert l3.guard_status(72, "L3_INPUT_WRITE case=4") == "input_write"


def test_l3_stop_at_finding():
    clean = (0, b"", b"========= ERROR SUMMARY: 0 errors", False)
    fault = (
        86,
        b"",
        b"========= Race reported between threads\n========= RACECHECK SUMMARY: 1 hazard displayed (1 error, 0 warnings)",
        False,
    )
    with patch.object(async_eval, "_docker_run", side_effect=[clean, fault]):
        r = asyncio.run(async_eval._audit("/tmp", "a.cu"))
        assert [e["status"] for e in r] == ["pass", "finding"]
    with patch.object(async_eval, "_docker_run", return_value=clean):
        r = asyncio.run(async_eval._audit("/tmp", "a.cu"))
        assert [e["tool"] for e in r] == list(l3.TOOLS)


if __name__ == "__main__":
    test_l3_reports()
    test_l3_never_assume_pass()
    test_l3_stop_at_finding()
