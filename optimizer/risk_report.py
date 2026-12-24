"""Separate extra-arm placement from identity using independent long traces."""

import csv
from bisect import bisect_left, bisect_right
from itertools import combinations
from math import comb, fsum
from statistics import mean

from optimizer import risk
from optimizer.multi_report import ORDERS, regret
from optimizer.profile_study import save
from optimizer.shape_report import evaluate


def count_subsets(gains, k, target):
    """Count k-subsets with smaller, equal and larger total gain to 1e-9 pp."""
    if not 0 <= k <= len(gains):
        raise ValueError("invalid budget")
    mid = len(gains) // 2
    smaller = larger = 0
    for n in range(max(0, k - len(gains) + mid), min(k, mid) + 1):
        right = sorted(fsum(x) for x in combinations(gains[mid:], k - n))
        for left in combinations(gains[:mid], n):
            t = target - fsum(left)
            smaller += bisect_left(right, t - 1e-9)
            larger += len(right) - bisect_right(right, t + 1e-9)
    return {
        "worse": smaller,
        "tied": comb(len(gains), k) - smaller - larger,
        "better": larger,
    }


def coverage(row, s, o, extra):
    t = row[o]["us"]
    return regret(t, min(risk.base(s) + (extra,), key=t.get))


def allocation(rows, study, o):
    base = [rows[s]["base"][o]["coverage_loss"] for s in study.SIZES]
    gains = [
        b - coverage(rows[s], s, o, "grow")
        for b, s in zip(base, study.SIZES, strict=True)
    ]
    placed = fsum(
        g for s, g in zip(study.SIZES, gains, strict=True) if s in study.expand
    )
    actual = fsum(
        b - rows[s]["risk"][o]["coverage_loss"]
        for s, b in zip(study.SIZES, base, strict=True)
    )
    return {
        "base": mean(base),
        "risk": mean(base) - actual / len(base),
        "same_positions_grow": mean(base) - placed / len(base),
        "expected_random_grow": mean(base) - mean(gains) * risk.BUDGET / len(base),
        "best_grow": mean(base)
        - fsum(sorted(gains, reverse=True)[: risk.BUDGET]) / len(base),
        "vs_placement": count_subsets(gains, risk.BUDGET, placed),
        "vs_risk": count_subsets(gains, risk.BUDGET, actual),
    }


def coverage_curve(rows, study, order):
    """Replay nested prefixes. No short timing or build cost is inferred."""
    losses = {s: rows[s]["base"][order]["coverage_loss"] for s in study.SIZES}
    points = []
    for s in [None, *study.ranking]:
        if s is not None:
            losses[s] = coverage(rows[s], s, order, study.pred[s]["extra"])
        points.append(
            {
                "added": s,
                "mean": mean(losses.values()),
                "worst": max(losses.values()),
                "above_one": sum(v > 1 for v in losses.values()),
            }
        )
    return points


def break_even(summary):
    """Uniform calls per shape. Negative savings never repay positive tuning cost."""

    def runtime(p):
        return mean(summary[p][o]["runtime_us"] for o in ORDERS)

    us = runtime("base") - runtime("risk")
    extra = summary["risk"]["tuning"] - summary["base"]["tuning"]
    return {
        "extra_s": extra,
        "saved_us_per_sweep": us,
        "calls": max(0, extra * 1e6 / us) if us > 0 else None,
    }


def report(root, study):
    summary, rows = evaluate(root, study, shared=True)
    r = summary["risk"]
    passed = r["tuning"] < summary["always"]["tuning"] and all(
        r[o]["above_one"] < summary["base"][o]["above_one"]
        and r[o]["mean"] < summary["periodic"][o]["mean"]
        for o in ORDERS
    )
    return {
        "passed": passed,
        "break_even": break_even(summary),
        "coverage_curve": {o: coverage_curve(rows, study, o) for o in ORDERS},
        "summary": summary,
        "rows": rows,
        "allocation": {o: allocation(rows, study, o) for o in ORDERS},
    }


def export(path, rows, study):
    with path.open("x", encoding="utf-8-sig", newline="") as out:
        w = csv.writer(out)
        w.writerow(
            [
                "size",
                "order",
                "policy",
                "arms",
                "predicted_gain_us",
                "predicted_extra",
                "winner",
                "best8",
                "best_available",
                "time_us",
                "loss_pct",
                "coverage_pct",
                "selection_pct",
                "screen_flags",
                "reference_flags",
            ]
        )
        for s, row in rows.items():
            for o in ORDERS:
                for p in study.POLICIES:
                    x = row[p][o]
                    w.writerow(
                        [
                            s,
                            o,
                            p,
                            " ".join(study.pool(p, s)),
                            study.pred[s]["us"],
                            study.pred[s]["extra"],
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

    root, *paths = map(Path, sys.argv[1:])
    study = risk.study(paths)
    z = report(root, study)
    save(root / "summary.json", z)
    export(root / "decisions.csv", z["rows"], study)
