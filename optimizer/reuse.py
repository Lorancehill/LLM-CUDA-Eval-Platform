"""Predict the value of paying for a second validated GEMM candidate."""

import random
from math import isfinite, prod
from statistics import mean, median

from gemm_shape import dimensions
from optimizer import selective
from optimizer import wave_study as wave

SIZES = (
    "320x1088x512",
    "1088x320x1280",
    "576x704x320",
    "704x576x1152",
    "512x960x512",
    "960x512x1280",
    "640x832x512",
    "832x640x1152",
    "704x768x320",
    "768x704x1280",
    "640x1024x512",
    "1024x640x1152",
    "575x1277x513",
    "1277x575x1153",
    "768x1024x512",
    "1024x768x1280",
    "896x896x320",
    "896x896x1280",
    "1024x1152x512",
    "1152x1024x1152",
)
HORIZONS = (1000, 50000, 250000, 1000000)
PRIMARY = 250000


def plan():
    rng = random.Random(121906)

    def order():
        return [
            (s, a)
            for s in rng.sample(SIZES, len(SIZES))
            for a in rng.sample(list(wave.PARAMS), 2)
        ]

    probe, test = order(), order()
    return {"probe": probe, "test": test, "reverse": test[::-1]}


def volume(s):
    return prod(dimensions(s))


def estimate(size, history):
    """Transfer realized gains, including mistakes by short probes, per unit work."""
    if size in history or len(history) < 5:
        raise ValueError("invalid split")
    blocks = selective.blocks
    near = sorted(history, key=lambda s: (abs(blocks(s) - blocks(size)), s))[:5]

    def value(s):
        row = history[s]
        t = row["times"]
        return (t[row["choices"]["wave"]] - t[row["choices"]["full"]]) / volume(s)

    return mean(value(s) for s in near) * volume(size)


def should_probe(gain_us, cost_s, calls):
    if (
        type(calls) is not int
        or calls < 1
        or not isfinite(gain_us)
        or not isfinite(cost_s)
        or cost_s <= 0
    ):
        raise ValueError("invalid cost inputs")
    return gain_us * calls > cost_s * 1e6


def freeze(previous, training):
    from optimizer.selective_report import read, replay

    history = replay(previous, training)["detail"]
    build = read(training / "events/build.json")
    # Historical runs were batched. Approximate single-container overhead from builds.
    overhead = median(max(0, r["container_s"] - r["compile_s"]) for r in build.values())
    costs = {
        a: median(row["costs"][a] for row in history.values()) + overhead
        for a in wave.PARAMS
    }
    predictions = {}
    for s in SIZES:
        base = wave.recommend(s, wave.SLOTS)
        other = next(a for a in wave.PARAMS if a != base)
        gain = estimate(s, history)
        predictions[s] = {
            "base": base,
            "gain_us": gain,
            "cost_s": costs[other],
            "probe_at": [n for n in HORIZONS if should_probe(gain, costs[other], n)],
        }
    return {"primary": PRIMARY, "horizons": HORIZONS, "predictions": predictions}


if __name__ == "__main__":
    import asyncio
    import sys
    from pathlib import Path

    from optimizer.action_run import run
    from optimizer.profile_study import save

    prev, train, root = map(Path, sys.argv[1:])
    root.mkdir(parents=True, exist_ok=False)
    save(root / "frozen.json", freeze(prev, train))
    asyncio.run(run(root / "events", suite="reuse"))
