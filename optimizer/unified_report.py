"""Audit common-binary experiments and score frozen feature predictions."""

import csv
from statistics import mean

from optimizer import feature_probe as fp
from optimizer import unified as u
from optimizer.multi_report import ORDERS
from optimizer.profile_study import save
from optimizer.selective_report import read, same_json
from optimizer.shape_report import evaluate


def ablate(rows, predictions):
    results = {}
    for drop in ("none", *fp.FIELDS):
        results[drop] = {}
        for order in ORDERS:
            losses = [
                fp.floor(rows[s][order]["us"], predictions[s][drop]["extra"])
                for s in u.SIZES
            ]
            results[drop][order] = {
                "mean": mean(losses),
                "worst": max(losses),
                "above_one": sum(x > 1 for x in losses),
            }
    return results


def report(root, history):
    predictions = read(root / "predictions.json")
    same_json(fp.predict(history), predictions)
    summary, rows = evaluate(root, u, shared=True)
    padding = summary["padding"]
    passed = padding["tuning"] < summary["full"]["tuning"] and all(
        padding[o]["mean"] <= 1 and padding[o]["mean"] < summary["fixed"][o]["mean"]
        for o in ORDERS
    )
    groups = {}
    for name, subset in (
        ("thin", u.SIZES[:16]),
        ("regular", u.SIZES[16:]),
        ("K320", u.SIZES[::2]),
        ("K960", u.SIZES[1::2]),
    ):
        groups[name] = {
            p: {o: mean(rows[s][p][o]["loss"] for s in subset) for o in ORDERS}
            for p in u.POLICIES
        }
    return {
        "passed": passed,
        "summary": summary,
        "groups": groups,
        "ablation": ablate(rows, predictions),
        "rows": rows,
    }


def export(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as out:
        w = csv.writer(out)
        w.writerow(
            ["size", "order", "policy", "arms", "winner", "best8", "best_available", "time_us", "loss_pct", "coverage_pct", "selection_pct", "screen_flags", "reference_flags"]
        )
        for s, row in rows.items():
            for o in ORDERS:
                for p in u.POLICIES:
                    x = row[p][o]
                    w.writerow(
                        [
                            s,
                            o,
                            p,
                            " ".join(u.m.pool(u.pool(p, s))),
                            row[p]["winner"],
                            row[o]["winner"],
                            x["available"],
                            x["us"],
                            x["loss"],
                            x["coverage_loss"],
                            x["selection_loss"],
                            " ".join(row[p]["flags"]),
                            " ".join(row[o]["flags"]),
                        ]
                    )


if __name__ == "__main__":
    import sys
    from pathlib import Path

    root, prev, orient, bound = map(Path, sys.argv[1:])
    result = report(root, fp.history(prev, orient, bound))
    save(root / "summary.json", result)
    export(root / "decisions.csv", result["rows"])
