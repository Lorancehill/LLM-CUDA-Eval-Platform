"""Exploratory leave-one-feature-out coverage study using prior long traces only."""

from math import log2
from statistics import mean, pstdev

from gemm_shape import dimensions
from optimizer import multi, shape_run, trio, unified
from optimizer.multi_report import ORDERS, regret
from optimizer.profile_study import save
from optimizer.selective_report import read

FIELDS = ("direction", "tile", "wave", "intensity")
EXTRAS = ("grow", "half_m", "half_n")


def vector(s):
    a, b, _ = dimensions(s)
    f = trio.features(s)
    return {
        "direction": log2(a / b),
        "tile": f["tile_util"],
        "wave": f["wave_proxy"],
        "intensity": log2(f["ideal_flop_per_byte"]),
    }


def history(previous, orientation, boundary):
    rows = {}
    for name, sizes in (("8", multi.SIZES), ("thin", multi.THIN)):
        records = read(previous / name / "summary.json")["detail"]
        rows.update({s: records[s]["reference"] for s in sizes})
    for path, sizes in ((orientation, shape_run.SIZES), (boundary, trio.SIZES)):
        records = read(path / "summary.json")["rows"]
        rows.update({s: records[s] for s in sizes})
    if len(rows) != 62 or set(rows).intersection(unified.SIZES):
        raise ValueError("overlapping cohorts")
    return rows


def floor(times, extra):
    return regret(times, min(trio.CORE + (extra,), key=times.get))


def predict(rows):
    train = {s: vector(s) for s in rows}
    scale = {f: pstdev(v[f] for v in train.values()) for f in FIELDS}
    losses = {
        s: {e: mean(floor(row[o]["us"], e) for o in ORDERS) for e in EXTRAS}
        for s, row in rows.items()
    }
    result = {}
    for s in unified.SIZES:
        x = vector(s)
        result[s] = {}
        for drop in ("none", *FIELDS):

            def distance(t, drop=drop, x=x):
                return sum(
                    ((x[f] - train[t][f]) / scale[f]) ** 2 for f in FIELDS if f != drop
                )

            near = sorted(train, key=lambda t: (distance(t), t))[:5]
            costs = {e: mean(losses[t][e] for t in near) for e in EXTRAS}
            result[s][drop] = {
                "extra": min(EXTRAS, key=costs.get),
                "neighbors": near,
                "costs": costs,
            }
    return result


if __name__ == "__main__":
    import sys
    from pathlib import Path

    root, prev, orient, bound = map(Path, sys.argv[1:])
    save(root / "predictions.json", predict(history(prev, orient, bound)))
