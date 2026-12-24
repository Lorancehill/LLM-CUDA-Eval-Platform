"""Replay the boundary study and compare frozen policies with hindsight pools."""

import csv
from statistics import mean

from optimizer import trio
from optimizer.multi_report import ORDERS, regret
from optimizer.profile_study import save
from optimizer.selective_report import read
from optimizer.shape_report import evaluate, static_floors


def development_baseline(previous, orientation):
    """Use only long references from the three development suites."""
    rows = read(orientation / "summary.json")["rows"].copy()
    for name in ("8", "thin"):
        prev = read(previous / name / "summary.json")["detail"]
        rows.update({s: r["reference"] for s, r in prev.items()})
    if len(rows) != 38 or set(rows).intersection(trio.SIZES):
        raise ValueError("unexpected development set")
    floors = static_floors(rows, 3)
    best = min(floors, key=lambda a: mean(floors[a].values()))
    if tuple(best.split(",")) != trio.FIXED:
        raise ValueError("fixed control does not match development optimum")
    return floors


def passes(summary):
    dyn = summary["dynamic"]
    return dyn["tuning"] < summary["full"]["tuning"] and all(
        dyn[o]["mean"] <= 1 and dyn[o]["mean"] < summary["fixed"][o]["mean"]
        for o in ORDERS
    )


def report(root):
    summary, rows = evaluate(root, trio)
    # Counterfactual pool coverage only. No additional short measurements.
    for s, row in rows.items():
        a, b, _ = trio.dimensions(s)
        arms = trio.CORE + ("half_m" if a < b else "half_n",)
        row["orientation_floor"] = {}
        for o in ORDERS:
            times = row[o]["us"]
            row["orientation_floor"][o] = regret(times, min(arms, key=times.get))
    return {
        "passed": passes(summary),
        "summary": summary,
        "rows": rows,
        "static_floors": static_floors(rows, 3),
    }


def export(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as out:
        w = csv.writer(out)
        w.writerow(
            [
                "size",
                "order",
                "policy",
                "third_dynamic",
                "winner",
                "best8",
                "best_available",
                "time_us",
                "loss_pct",
                "coverage_pct",
                "selection_pct",
                "orientation_floor_pct",
                "screen_flags",
                "reference_flags",
            ]
        )
        for s, row in rows.items():
            for o in ORDERS:
                for p in trio.POLICIES:
                    x = row[p][o]
                    w.writerow(
                        [
                            s,
                            o,
                            p,
                            trio.dynamic(s)[-1],
                            row[p]["winner"],
                            row[o]["winner"],
                            x["available"],
                            x["us"],
                            x["loss"],
                            x["coverage_loss"],
                            x["selection_loss"],
                            row["orientation_floor"][o],
                            " ".join(row[p]["flags"]),
                            " ".join(row[o]["flags"]),
                        ]
                    )


if __name__ == "__main__":
    import sys
    from pathlib import Path

    root = Path(sys.argv[1])
    result = report(root)
    save(root / "summary.json", result)
    export(root / "decisions.csv", result["rows"])
