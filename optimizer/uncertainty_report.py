"""Exact random-budget benchmark and held-out interval diagnostics."""

from itertools import combinations
from math import comb, fsum

from optimizer import uncertainty as exp
from optimizer.profile_study import save
from optimizer.reuse_report import measurements, net, read, same_json


def compare(values, choices, budget):
    if not 0 <= budget <= len(values):
        raise ValueError("invalid budget")
    scores = {}
    for k, picked in choices.items():
        if (
            len(set(picked)) != budget
            or len(picked) != budget
            or not set(picked) <= set(values)
        ):
            raise ValueError("unmatched budget")
        scores[k] = fsum(values[s] for s in picked)
    scores["random_mean"] = fsum(values.values()) * budget / len(values)
    scores["oracle"] = fsum(sorted(values.values(), reverse=True)[:budget])
    scores["full"] = fsum(values.values())
    tail = sum(
        fsum(v) >= scores["interval"] for v in combinations(values.values(), budget)
    )
    return {
        "seconds": scores,
        "random_at_least_as_good": tail / comb(len(values), budget),
        "meets_target": scores["interval"]
        > max(scores["point"], scores["random_mean"]),
    }


def report(previous, training, calibration, root, *, retest=False):
    frozen = exp.freeze(previous, training, calibration)
    same_json(read(root / "frozen.json"), frozen)
    pred = frozen["predictions"]
    rows, _, orders = measurements(
        root / "events",
        "uncertainty",
        exp.plan(),
        pred,
        retest=root / "retest" if retest else None,
    )
    detail = {}
    for s, p in pred.items():
        row = rows[s]
        gain = row["time"][p["base"]] - row["time"][row["winner"]]
        detail[s] = {
            "gain_us": gain,
            "covered": p["lower_us"] <= gain <= p["upper_us"],
            "stable": row["stable"],
            "winner": row["winner"],
            "time": row["time"],
            "extra_s": next(t for a, t in row["cost"].items() if a != p["base"]),
            "net_s": net(row, p["base"], exp.CALLS),
        }
    summary = {}
    for phase, times in orders.items():
        values = {
            s: net({**r, "time": times[s]}, pred[s]["base"], exp.CALLS)
            for s, r in rows.items()
        }
        summary[phase] = compare(values, frozen["choices"], exp.BUDGET)
    passed = all(t["meets_target"] for t in summary.values())
    summary["mean"] = compare(
        {s: r["net_s"] for s, r in detail.items()}, frozen["choices"], exp.BUDGET
    )
    return {"passed": passed, "summary": summary, "detail": detail}


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    cli = argparse.ArgumentParser()
    cli.add_argument("paths", type=Path, nargs=4)
    cli.add_argument("--retest", action="store_true")
    args = cli.parse_args()
    save(
        args.paths[-1] / ("retest.json" if args.retest else "summary.json"),
        report(*args.paths, retest=args.retest),
    )
