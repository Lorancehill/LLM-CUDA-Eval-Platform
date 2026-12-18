"""Exploratory sensitivity analysis. All starting variants share the same timings."""

import json
import sys
from pathlib import Path

from optimizer.budget import ACTIONS, PINS, RULES, TEST
from optimizer.budget_report import aggregate, audit, load, score
from optimizer.budget_run import decisions


def swap(action, start):
    if action == "base":
        return start
    return "base" if action == start else action


def rotate(rows, start):
    return {(s, f, swap(a, start)): r for (s, f, a), r in rows.items()}


def replay(root):
    original = audit(root)
    train, screen, confirm = (load(root, p) for p in ("train", "screen", "confirm"))
    results = {}
    summary = {}
    for start in ("base", *ACTIONS):
        first = rotate(screen, start)
        choices = decisions(rotate(train, start), first)
        second = rotate(confirm, start)
        for b in (1, 2, 3):
            for rule in RULES:
                for size in TEST:
                    for family in PINS:
                        key = f"{size}/{family}/{b}/{rule}"
                        paths = choices[key]
                        metrics = score(size, family, paths, first, second)
                        if start == "base" and metrics != original["detail"][key]:
                            raise ValueError("baseline replay mismatch")
                        results[f"{start}/{key}"] = {
                            "metrics": metrics,
                            "paths": [
                                {
                                    "probes": [swap(a, start) for a in path["probes"]],
                                    "selected": swap(path["selected"], start),
                                }
                                for path in paths
                            ],
                        }
    for b in (1, 2, 3):
        for rule in RULES:
            for group in ("all", *PINS):
                summary[f"{group}/{b}/{rule}"] = aggregate(
                    [
                        results[f"{start}/{size}/{f}/{b}/{rule}"]["metrics"]
                        for start in ("base", *ACTIONS)
                        for size in TEST
                        for f in PINS
                        if group in ("all", f)
                    ]
                )
    return {"summary": summary, "detail": results}


if __name__ == "__main__":
    print(json.dumps(replay(Path(sys.argv[1])), indent=2, allow_nan=False))
