"""Audit both complete repetitions, keeping transposed pairs together."""

import csv
import sys
from pathlib import Path
from statistics import mean

from optimizer import generalization as gen
from optimizer import guarded_report as gr
from optimizer.multi_report import ORDERS
from optimizer.profile_study import save
from optimizer.selective_report import read, same_json

SIZES = gen.Holdout.SIZES


def pair_effect(deltas):
    """Positive differences favor hardware. Omit one M/N pair at a time."""
    effects = [mean(deltas[i : i + 2]) for i in range(0, len(deltas), 2)]
    omitted = [mean(effects[:i] + effects[i + 1 :]) for i in range(len(effects))]
    return {
        "mean_pp": mean(effects),
        "by_pair": effects,
        "leave_one_out": [min(omitted), max(omitted)],
        "better": sum(v > 0 for v in effects),
        "tied": effects.count(0),
        "worse": sum(v < 0 for v in effects),
    }


def policy_metrics(results, choices):
    out = {}
    for name, branches in choices.items():
        per_shape = {}
        for s, p in branches.items():
            selected = [r["rows"][s][p] for r in results]
            records = [d[o] for d in selected for o in ORDERS]
            per_shape[s] = {
                "mean": mean(v["loss"] for v in records),
                "worst": max(v["loss"] for v in records),
                "changed": selected[0]["winner"] != selected[1]["winner"],
                "hits": sum(v["loss"] == 0 for v in records),
                "coverage": mean(v["coverage_loss"] for v in records),
                "selection": mean(v["selection_loss"] for v in records),
            }
        out[name] = {
            "per_shape": per_shape,
            "hits_all": sum(d["hits"] == 4 for d in per_shape.values()),
            "changed": sum(d["changed"] for d in per_shape.values()),
            "ever_above_one": sum(d["worst"] > 1 for d in per_shape.values()),
            "worst": max(d["worst"] for d in per_shape.values()),
            **{
                k: mean(d[k] for d in per_shape.values())
                for k in ("mean", "coverage", "selection")
            },
        }
    return out


def failure_modes(results, study):
    """Post hoc decomposition; no hindsight quantities are used for allocations."""
    buckets = {
        "outside_pool": [],
        "missed_size": [],
        "wrong_extra": [],
        "selection": [],
    }
    expansion_counts = []
    for result in results:
        for o in ORDERS:
            count = 0
            for s, row in result["rows"].items():
                action = study.choices["hardware"][s]
                floor = min(row[p][o]["coverage_loss"] for p in study.POLICIES)
                count += int(row["base"][o]["coverage_loss"] > floor)
                lost = row[action][o]["coverage_loss"] - floor
                buckets["outside_pool"].append(floor)
                buckets["missed_size"].append(lost if action == "base" else 0)
                buckets["wrong_extra"].append(lost if action != "base" else 0)
                buckets["selection"].append(row[action][o]["selection_loss"])
            expansion_counts.append(count)
    return {
        "mean_pp": {k: mean(v) for k, v in buckets.items()},
        "useful_expansions": expansion_counts,
    }


def aggregate(results, study):
    if len(results) != 2:
        raise ValueError("two independent screenings required")
    policies = {p: dict.fromkeys(SIZES, p) for p in study.POLICIES} | study.choices
    data = policy_metrics(results, policies)
    groups = {
        "narrow": SIZES[:8],
        "rectangular": SIZES[8:16],
        "near_square": SIZES[16:],
        "tall": SIZES[::2],
        "wide": SIZES[1::2],
        "aligned": [s for s in SIZES if gen.g.h.dimensions(s)[2] % 32 == 0],
        "odd": [s for s in SIZES if gen.g.h.dimensions(s)[2] % 2],
    }
    return {
        "passed": all(r["passed"] for r in results),
        "passes": [r["passed"] for r in results],
        "failure_modes": failure_modes(results, study),
        "policies": data,
        "pair_effects": {
            p: pair_effect(
                [
                    data[p]["per_shape"][s]["mean"]
                    - data["hardware"]["per_shape"][s]["mean"]
                    for s in SIZES
                ]
            )
            for p in ("base", "fixed", "tile", "rule")
        },
        "strata": {
            key: {
                p: mean(t["per_shape"][s]["mean"] for s in subset)
                for p, t in data.items()
            }
            for key, subset in groups.items()
        },
        "reference_flags": sum(
            bool(row[o]["flags"])
            for r in results
            for row in r["rows"].values()
            for o in ORDERS
        ),
        "stable_reference": sum(
            len({r["rows"][s][o]["winner"] for r in results for o in ORDERS}) == 1
            for s in SIZES
        ),
    }


def replay(root, paths):
    runs = gen.studies(paths, read(root / "run1" / "capacity.json"))
    same_json([s.plan() for s in runs], read(root / "frozen.json")["plans"])
    results = []
    for i, study in enumerate(runs, 1):
        path = root / f"run{i}"
        same_json(study.cap, read(path / "capacity.json"))
        results.append(gr.report(path, study))
    return runs, results, aggregate(results, runs[0])


def export(root, runs, results, z, *, supplement=None):
    choices = runs[0].choices | (supplement or {})
    for i, (study, result) in enumerate(zip(runs, results, strict=True), 1):
        gr.export(root / f"run{i}", result, study, supplement=supplement)
    save(root / "summary.json", z)
    with (root / "stability.csv").open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "size",
                "policy",
                "branch",
                "run1",
                "run2",
                "ref1f",
                "ref1r",
                "ref2f",
                "ref2r",
                "mean_pct",
                "worst_pct",
                "coverage_pct",
                "selection_pct",
            ]
        )
        for s in runs[0].SIZES:
            for name, d in z["policies"].items():
                p = choices[name][s] if name in choices else name
                row = d["per_shape"][s]
                w.writerow(
                    [
                        s,
                        name,
                        p,
                        *[r["rows"][s][p]["winner"] for r in results],
                        *[r["rows"][s][o]["winner"] for r in results for o in ORDERS],
                        *[row[k] for k in ("mean", "worst", "coverage", "selection")],
                    ]
                )


if __name__ == "__main__":
    root, *paths = map(Path, sys.argv[1:])
    export(root, *replay(root, paths))
