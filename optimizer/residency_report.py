"""Replay the registered window and paired policies against shared raw timings."""

import sys
from pathlib import Path
from statistics import mean

from optimizer import generalization_report as rep
from optimizer import guarded_report as gr
from optimizer import residency_guard as rg
from optimizer.multi_report import ORDERS
from optimizer.selective_report import read, same_json


def passes(summary, policy):
    return all(
        summary[policy][o]["mean"]
        < min(summary[p][o]["mean"] for p in ("hardware", "fixed"))
        and summary[policy][o]["worst"] <= summary["hardware"][o]["worst"]
        and summary[policy][o]["above_one"] < summary["base"][o]["above_one"]
        for o in ORDERS
    )


def compare(data, choices, policy):
    sizes = list(choices["hardware"])
    diffs = {
        s: data["hardware"]["per_shape"][s]["mean"]
        - data[policy]["per_shape"][s]["mean"]
        for s in sizes
    }
    changed = {}
    for s in sizes:
        old, new = choices["hardware"][s], choices[policy][s]
        if old != new:
            changed[s] = {"from": old, "to": new, "saved_pp": diffs[s]}
    return {"changes": changed, "effect": rep.pair_effect(list(diffs.values()))}


def replay(root, paths):
    runs = rg.studies(paths, read(root / "run1" / "capacity.json"))
    same_json(rg.freeze(runs), read(root / "frozen.json"))
    results = []
    for i, study in enumerate(runs, 1):
        path = root / f"run{i}"
        same_json(study.cap, read(path / "capacity.json"))
        result = gr.report(path, study)
        result["hardware_passed_legacy"] = result.pop("passed")
        result["passes"] = {
            p: passes(result["summary"], p) for p in ("window", "paired")
        }
        result["passed"] = result["passes"]["window"]
        results.append(result)
    sizes = study.SIZES
    choices = {p: dict.fromkeys(sizes, p) for p in study.POLICIES} | study.choices
    data = rep.policy_metrics(results, choices)
    # Descriptive ranking over all placements with the same extra-arm counts.
    losses = {
        s: {p: data[p]["per_shape"][s]["mean"] for p in study.POLICIES} for s in sizes
    }
    groups = {
        key: sizes[i * 8 : i * 8 + 8]
        for i, key in enumerate(("below", "inside", "above"))
    }
    groups["short_le96"] = [s for s in sizes if min(rg.g.h.dimensions(s)[:2]) <= 96]
    return (
        runs,
        results,
        {
            "passed": all(r["passed"] for r in results),
            "passes": [r["passes"] for r in results],
            "policies": data,
            # Hold every in-window choice fixed; rank only the residual budget.
            "outside_placements": gr.matched_counts(
                losses,
                {s: choices["window"][s] for s in groups["below"] + groups["above"]},
            ),
            "matched_placements": {
                p: gr.matched_counts(losses, choices[p])
                for p in ("hardware", "window", "paired", "fixed")
            },
            "vs_hardware": {
                p: compare(data, choices, p) for p in ("window", "paired", "fixed")
            },
            "strata": {
                k: {
                    p: mean(d["per_shape"][s]["mean"] for s in group)
                    for p, d in data.items()
                }
                for k, group in groups.items()
            },
            "reference_flags": sum(
                bool(row[o]["flags"])
                for r in results
                for row in r["rows"].values()
                for o in ORDERS
            ),
            "stable_reference": sum(
                len({r["rows"][s][o]["winner"] for r in results for o in ORDERS}) == 1
                for s in sizes
            ),
        },
    )


if __name__ == "__main__":
    root, *paths = map(Path, sys.argv[1:])
    rep.export(root, *replay(root, paths))
