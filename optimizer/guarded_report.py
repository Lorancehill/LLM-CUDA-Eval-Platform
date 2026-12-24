"""Replay precommitted expansion policies on shared measurements."""

import csv
import sys
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from math import comb
from pathlib import Path
from statistics import mean

from optimizer import guarded_risk as g
from optimizer.multi_report import ORDERS, load
from optimizer.payoff_report import project
from optimizer.profile_study import save
from optimizer.selective_report import read, validate_cost
from optimizer.shape_report import evaluate


def matched_counts(losses, choices):
    """Exact workload assignments with identical counts of both extras.

    Losses are quantized once to one billionth of a percentage point.
    """
    counts = Counter(choices.values())
    limit = (counts["grow"], counts["small"])

    def units(s, p):
        return round(losses[s][p] * 1e9)

    target = sum(units(s, p) for s, p in choices.items())

    def half(sizes):
        sums = {(0, 0): [0]}
        for s in sizes:
            next_sums = defaultdict(list)
            for (i, j), values in sums.items():
                for p, u, v in (
                    ("base", i, j),
                    ("grow", i + 1, j),
                    ("small", i, j + 1),
                ):
                    if u <= limit[0] and v <= limit[1]:
                        inc = units(s, p)
                        next_sums[u, v].extend(x + inc for x in values)
            sums = next_sums
        return sums

    sizes = list(choices)
    mid = len(sizes) // 2
    left = half(sizes[:mid])
    right = half(sizes[mid:])
    better = tied = total = 0
    for (i, j), values in left.items():
        other = sorted(right.get((limit[0] - i, limit[1] - j), []))
        if not other:
            continue
        total += len(values) * len(other)
        for v, n in Counter(values).items():
            k = bisect_left(other, target - v)
            better += n * k
            tied += n * (bisect_right(other, target - v) - k)
    if total != comb(len(sizes), limit[0]) * comb(len(sizes) - limit[0], limit[1]):
        raise ValueError("incomplete assignments")
    return {
        "better": better,
        "tied": tied,
        "worse": total - better - tied,
        "total": total,
    }


def passes(data):
    return all(
        data["hardware"][o]["mean"] < data["fixed"][o]["mean"]
        and data["hardware"][o]["above_one"] < data["base"][o]["above_one"]
        and data["hardware"][o]["worst"] <= data["base"][o]["worst"]
        for o in ORDERS
    )


def report(root, study, *, supplement=None):
    probes, rows = evaluate(root, study, shared=True)
    load(root / "warmup", 8, study.SIZES[0], "first")
    costs = {}
    for s in study.SIZES:
        costs[s] = {}
        for p in g.POLICIES:
            _, cost = load(root / p, study.pool(p, s), s, "first")
            costs[s][p] = cost + validate_cost(
                read(root / p / f"{s}-choice.json")["seconds"]
            )
    decisions = {p: dict.fromkeys(study.SIZES, p) for p in g.POLICIES} | study.choices
    if supplement:
        if decisions.keys() & supplement.keys():
            raise ValueError("supplement shadows a registered policy")
        for choices in supplement.values():
            if set(choices) != set(study.SIZES) or not set(choices.values()) <= set(
                g.POLICIES
            ):
                raise ValueError("invalid supplementary allocation")
        decisions.update(supplement)
    build = probes["base"]["build"]
    calls = study.plan()["calls"]

    def replay(choices):
        metrics = project(rows, costs, choices, dict.fromkeys(study.SIZES, 1), build)
        for o in ORDERS:
            for key in ("coverage_loss", "selection_loss"):
                metrics[o][key] = mean(rows[s][p][o][key] for s, p in choices.items())
        del metrics["total"]
        for o in ORDERS:
            del metrics[o]["total"]
        metrics["totals"] = {
            str(c): build
            + metrics["tuning"]
            + c * mean(metrics[o]["runtime"] for o in ORDERS)
            for c in calls
        }
        return metrics

    summary = {p: replay(v) for p, v in decisions.items()}
    matched = {
        o: matched_counts(
            {s: {p: r[p][o]["loss"] for p in g.POLICIES} for s, r in rows.items()},
            decisions["hardware"],
        )
        for o in ORDERS
    }
    return {
        "passed": passes(summary),
        "summary": summary,
        "matched": matched,
        "costs": costs,
        "rows": rows,
        "curve": [
            replay(g.allocate(study.pred["hardware"], n))
            for n in range(len(study.SIZES) + 1)
        ],
    }


def export(root, z, study, *, supplement=None):
    choices = study.choices | (supplement or {})
    save(root / "summary.json", z)
    with (root / "decisions.csv").open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "size",
                "order",
                "policy",
                "extra",
                "winner",
                "best8",
                "loss_pct",
                "coverage_pct",
                "selection_pct",
                "selected_us",
                "tuning_s",
                "reference_flags",
            ]
        )
        for s, row in z["rows"].items():
            for o in ORDERS:
                for name in z["summary"]:
                    p = choices[name][s] if name in choices else name
                    x = row[p][o]
                    w.writerow(
                        [
                            s,
                            o,
                            name,
                            p,
                            row[p]["winner"],
                            row[o]["winner"],
                            x["loss"],
                            x["coverage_loss"],
                            x["selection_loss"],
                            x["us"],
                            z["costs"][s][p],
                            " ".join(row[o]["flags"]),
                        ]
                    )


if __name__ == "__main__":
    root, *paths = map(Path, sys.argv[1:])
    study = g.Study(g.history(paths), read(root / "capacity.json"))
    export(root, report(root, study), study)
