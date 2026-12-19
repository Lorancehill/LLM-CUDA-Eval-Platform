"""Interval-guided allocation of a fixed number of additional GEMM probes."""

import random
from math import ceil, isfinite
from statistics import median

from optimizer import reuse, selective
from optimizer.wave_study import PARAMS, SLOTS, recommend

SIZES = (
    "384x832x768",
    "832x384x1152",
    "512x640x448",
    "640x512x1216",
    "448x768x1024",
    "768x448x384",
    "576x640x704",
    "640x576x1344",
    "640x704x576",
    "704x640x1152",
    "704x704x640",
    "704x704x1344",
    "767x831x577",
    "831x767x1089",
    "704x1088x704",
    "1088x704x1216",
    "896x960x512",
    "960x896x1152",
    "1024x1216x704",
    "1216x1024x960",
)
BUDGET = 8
CALLS = 1_000_000
LEVEL = 0.8


def plan():
    rng = random.Random(121908)

    def order():
        return [
            (s, a)
            for s in rng.sample(SIZES, len(SIZES))
            for a in rng.sample(list(PARAMS), 2)
        ]

    probe, test = order(), order()
    return {"probe": probe, "test": test, "reverse": test[::-1]}


def scale(size, grids):
    b = selective.blocks(size)
    # A larger interval outside the observed grid range; no coverage guarantee there.
    ood = b < min(grids) or b > max(grids)
    distance = min(abs(b - x) for x in grids)
    return (2 if ood else 1) * (1 + min(distance, 32) / 32), ood


def quantile(scores):
    rank = ceil((len(scores) + 1) * LEVEL)
    if rank > len(scores) or any(not isfinite(v) or v < 0 for v in scores):
        raise ValueError("invalid calibration set")
    return sorted(scores)[rank - 1]


def allocate(rows, budget):
    if type(budget) is not int or not 0 <= budget <= len(rows):
        raise ValueError("invalid probe budget")

    def score(s):
        return rows[s]["gain_us"] * CALLS / 1e6 - rows[s]["cost_s"]

    def upper(s):
        return rows[s]["upper_us"] * CALLS / 1e6 - rows[s]["cost_s"]

    return {
        "point": sorted(rows, key=lambda s: (-score(s), s))[:budget],
        "ood_first": sorted(rows, key=lambda s: (not rows[s]["ood"], -score(s), s))[
            :budget
        ],
        "interval": sorted(rows, key=lambda s: (-upper(s), s))[:budget],
    }


def freeze(previous, training, calibration):
    from optimizer import live_reuse, reuse_report, selective_report

    history = selective_report.replay(previous, training)["detail"]
    cal = reuse_report.replay(previous, training, calibration)["detail"]
    if set(SIZES).intersection(set(history) | set(cal) | set(live_reuse.SIZES)):
        raise ValueError("overlapping holdout")
    grids = {selective.blocks(s) for s in history}
    errors = []
    for s, row in cal.items():
        actual = row["time"][recommend(s, SLOTS)] - row["time"][row["winner"]]
        errors.append(abs(actual - reuse.estimate(s, history)) / scale(s, grids)[0])
    q = quantile(errors)
    costs = {a: median(r["cost"][a] for r in cal.values()) for a in PARAMS}
    rows = {}
    for s in SIZES:
        base = recommend(s, SLOTS)
        other = next(a for a in PARAMS if a != base)
        gain = reuse.estimate(s, history)
        factor, ood = scale(s, grids)
        rows[s] = {
            "base": base,
            "gain_us": gain,
            "cost_s": costs[other],
            "ood": ood,
            "lower_us": gain - q * factor,
            "upper_us": gain + q * factor,
        }
    return {
        "budget": BUDGET,
        "calls": CALLS,
        "level": LEVEL,
        "q": q,
        "predictions": rows,
        "choices": allocate(rows, BUDGET),
        "criterion": "Interval net seconds saved vs wave must exceed both matched point ranking and uniform random expectation in both independent timing orders.",
    }


if __name__ == "__main__":
    import asyncio
    import sys
    from pathlib import Path

    from optimizer.action_run import run
    from optimizer.profile_study import save

    prev, train, cal, root = map(Path, sys.argv[1:])
    frozen = freeze(prev, train, cal)
    root.mkdir(parents=True, exist_ok=False)
    save(root / "frozen.json", frozen)
    asyncio.run(run(root / "events", suite="uncertainty"))
