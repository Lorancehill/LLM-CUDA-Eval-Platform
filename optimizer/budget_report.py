"""Replay equal-probe choices and score exclusively against reverse-pass labels."""

import json
import sys
from math import isfinite, prod
from pathlib import Path
from statistics import mean, median

from gemm_shape import dimensions
from optimizer.budget import ACTIONS, PINS, RULES, TEST, THRESHOLD, plan
from optimizer.budget_run import decisions, digest
from optimizer.profile_report import same_json
from optimizer.report import read


def load(root, phase):
    rows = {}
    for s, f, a in plan()[phase]:
        path = root / phase / f"{s}-{f}-{a}.json"
        row = read(path)
        count = max(2, min(50, int(50 * 512**3 / prod(dimensions(s)))))
        expected = [s, f, a, phase, digest(f, a), [0] * 5, "pass", count]
        same_json(
            [
                row[x]
                for x in (
                    "size",
                    "family",
                    "action",
                    "phase",
                    "sha",
                    "errors",
                    "guard",
                    "calls",
                )
            ],
            expected,
        )
        for k in ("kernel", "reference"):
            if len(row[k]) != 30 or not all(
                type(x) in (int, float) and isfinite(x) and x > 0 for x in row[k]
            ):
                raise ValueError(path)
        rows[s, f, a] = row
    return rows


def event_us(row):
    return row["calls"] * (sum(row["kernel"]) + sum(row["reference"]))


def score(s, f, paths, screen, confirm):
    times = {a: median(confirm[s, f, a]["kernel"]) for a in ("base", *ACTIONS)}
    gains = [1 - times[p["selected"]] / times["base"] for p in paths]
    return {
        "gain": mean(gains),
        "loss": mean(g <= -THRESHOLD for g in gains),
        "win": mean(g >= THRESHOLD for g in gains),
        "regret": mean(times[p["selected"]] / min(times.values()) - 1 for p in paths),
        "event_ms": mean(
            sum(event_us(screen[s, f, a]) for a in p["probes"]) for p in paths
        )
        / 1000,
    }


def aggregate(rows):
    return {k: mean(row[k] for row in rows) for k in rows[0]}


def audit(root):
    same_json(plan(), read(root / "plan.json"))
    screen = load(root, "screen")
    paths = decisions(load(root, "train"), screen)
    same_json(paths, read(root / "decisions.json"))
    confirm = load(root, "confirm")
    detail = {}
    summary = {}
    for b in (1, 2, 3):
        for r in RULES:
            for s in TEST:
                for f in PINS:
                    k = f"{s}/{f}/{b}/{r}"
                    detail[k] = score(s, f, paths[k], screen, confirm)
            for group in ("all", *PINS):
                summary[f"{group}/{b}/{r}"] = aggregate(
                    [
                        detail[f"{s}/{f}/{b}/{r}"]
                        for s in TEST
                        for f in PINS
                        if group in ("all", f)
                    ]
                )
    return {"summary": summary, "detail": detail}


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
