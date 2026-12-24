"""Replay decisions without using the two held-out measurements for selection."""

from optimizer import arbitrate as exp
from optimizer.profile_study import save
from optimizer.selective_report import read, same_json, validate_cost


def record(root, s, phase):
    row = read(root / phase / f"{s}.json")
    for a in exp.ARMS[:2]:
        same_json(row["checks"][a]["errors"], [0] * 5)
    decision = exp.parse(row["events"], s, phase)
    same_json(decision, row["decision"])
    return decision, validate_cost(row["process_s"]) + validate_cost(row["check_s"])


def feedback(first, second=None):
    """Only material, clean wins are eligible for optimizer training."""
    state = exp.resolve(first, second)
    active = second if second is not None else first
    warnings = first["flags"] + (second["flags"] if second else [])
    if second and exp.disjoint(first, second):
        warnings.append("disjoint intervals")
    return {
        "state": state,
        "usable": state in exp.ARMS[:2],
        "bounds": active["bounds"],
        "gain": active["gain"],
        "retested": second is not None,
        "rounds": first["n"] + (second["n"] if second else 0),
        "warnings": warnings,
    }


def conflicts(state, gains):
    return (state == "both" and min(gains) < -1) or (
        state == "deep_k" and max(gains) > 1
    )


def summarize(rows):
    n = len(rows)
    result = {
        "n": n,
        "decisive": sum(t["usable"] for t in rows),
        "ties": sum(t["state"] == "tie" for t in rows),
        "retested": sum(t["retested"] for t in rows),
        "conflicts": sum(conflicts(t["state"], t["long"]) for t in rows),
        "confirmed": sum(
            t["usable"]
            and all((g if t["state"] == "both" else -g) > 1 for g in t["long"])
            for t in rows
        ),
        "fixed_decisive": sum(t["fixed"] in exp.ARMS[:2] for t in rows),
        "fixed_conflicts": sum(conflicts(t["fixed"], t["long"]) for t in rows),
        "rounds": sum(t["rounds"] for t in rows),
        "fixed_rounds": 60 * n,
        "seconds": sum(t["seconds"] for t in rows),
        "fixed_seconds": sum(t["fixed_seconds"] for t in rows),
    }
    result["passed"] = (
        result["decisive"] >= 0.75 * n
        and not result["conflicts"]
        and result["rounds"] < 60 * n
        and result["seconds"] < result["fixed_seconds"]
    )
    return result


def report(root):
    same_json(read(root / "plan.json"), exp.plan())
    detail = {}
    for s in exp.SIZES:
        first, cost = record(root, s, "early")
        fixed, fixed_cost = record(root, s, "fixed")
        other = None
        if exp.retry(first):
            other, extra = record(root, s, "retry")
            cost += extra
        elif (root / "retry" / f"{s}.json").exists():
            raise ValueError("unplanned retry")
        decision = feedback(first, other)
        # Only now attach held-out outcomes, retaining even flagged runs.
        long = [record(root, s, p)[0] for p in ("forward", "reverse")]
        detail[s] = {
            **decision,
            "seconds": cost,
            "fixed": fixed["state"],
            "fixed_seconds": fixed_cost,
            "long": [t["gain"] for t in long],
            "long_states": [t["state"] for t in long],
        }
    return {
        "all": summarize(list(detail.values())),
        "new": summarize([detail[s] for s in exp.NEW]),
        "detail": detail,
    }


if __name__ == "__main__":
    import sys
    from pathlib import Path

    root = Path(sys.argv[1])
    save(root / "summary.json", report(root))
