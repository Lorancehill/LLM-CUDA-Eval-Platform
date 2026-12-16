"""Compute Sanitizer reports and runtime guard classification (no GPU imports)."""

import re

TOOLS = ("memcheck", "racecheck", "initcheck", "synccheck")


def classify(tool, rc, text, timed_out=False):
    """A process exit code alone cannot distinguish tool failure from a finding."""
    diagnostic = "\n".join(
        line for line in text.splitlines() if line.startswith("=========")
        and not re.search(r"\d+ errors? were not printed", line)
    )
    summary = re.findall(
        r"(?:ERROR|RACECHECK) SUMMARY:\s*(\d+)\s+(?:errors?|hazards?)\b", diagnostic
    )
    if timed_out:
        status = "timeout"
    elif re.search(
        r"Failed to initialize|Device not supported|No attachable process|"
        r"target application did not terminate|injection failed|permission denied|"
        r"No CUDA-capable device|failed to connect|could not initialize",
        text,
        re.IGNORECASE,
    ):
        status = "unavailable"
    elif len(summary) != 1:
        status = "inconclusive"
    elif int(summary[0]) > 0:
        signatures = {
            "memcheck": r"Invalid __|misaligned address|out of bounds|hardware exception",
            "racecheck": r"hazard detected|Race reported|Write After|Read After|race between|hazard at",
            "initcheck": r"Uninitialized __|uninitialized access",
            "synccheck": r"Barrier error|Divergent thread|Invalid arguments|Warpgroup",
        }
        status = (
            "finding"
            if re.search(signatures[tool], diagnostic, re.IGNORECASE)
            else "inconclusive"
        )
    elif rc == 0 and not re.search(
        r"========= (?:Error:|Warning:|Target application returned an error)",
        diagnostic,
        re.IGNORECASE,
    ):
        status = "pass"
    else:
        status = "inconclusive"
    return {
        "tool": tool,
        "status": status,
        "rc": rc,
        "diagnostic": (diagnostic or text)[:1800],
    }


def guard_status(rc, stderr):
    if rc == 71 and "L3_GUARD " in stderr:
        return "boundary_write"
    if rc == 72 and "L3_INPUT_WRITE " in stderr:
        return "input_write"
    return "pass" if rc == 0 else "inconclusive"


def audit_status(attempt):
    report = attempt.get("l3")
    return report.get("status", "unknown") if isinstance(report, dict) else "unknown"


def audit_summary(attempts, best_attempt):
    best = next((a for a in attempts if a.get("attempt") == best_attempt), {})
    return audit_status(best)
