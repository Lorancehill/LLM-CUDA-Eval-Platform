"""Allocate a fixed number of extra GEMM arms using prior time savings."""

import asyncio
import random
from hashlib import sha256
from math import log2
from pathlib import Path
from statistics import mean

from gemm_shape import dimensions
from optimizer import feature_probe, trio, unified
from optimizer import multi as m
from optimizer.multi_report import ORDERS
from optimizer.selective_report import read
from optimizer.shape_run import benchmark

POLICIES = ("base", "periodic", "risk", "always")
CASES = (
    (93, 1856, 288),
    (93, 1856, 928),
    (96, 1664, 384),
    (157, 3264, 352),
    (157, 3264, 992),
    (160, 3456, 288),
    (751, 783, 608),
    (751, 783, 1008),
    (801, 833, 417),
    (448, 960, 576),
    (640, 1152, 896),
    (320, 1664, 736),
)
SIZES = tuple(f"{a}x{b}x{k}" for x, y, k in CASES for a, b in ((x, y), (y, x)))
EXTRAS = ("grow", "small", "keep", "strided")
BUDGET = 12


def base(s):
    return unified.pool("direction", s)


def vector(s):
    a, b, k = dimensions(s)
    return (log2(a), log2(b), log2(k), 4 * trio.features(s)["tile_util"])


def forecast(s, rows):
    x = vector(s)

    def distance(t):
        return sum((a - b) ** 2 for a, b in zip(x, vector(t), strict=True))

    near = sorted(rows, key=lambda t: (distance(t), t))[:3]
    weights = [1 / (0.05 + distance(t)) for t in near]

    def saving(t, arm):
        def gain(times):
            return max(0, min(times[a] for a in base(t)) - times[arm])

        return mean(gain(rows[t][o]["us"]) for o in ORDERS)

    estimates = {
        a: sum(w * saving(t, a) for t, w in zip(near, weights, strict=True))
        / sum(weights)
        for a in EXTRAS
    }
    extra = max(EXTRAS, key=estimates.get)
    return {
        "neighbors": near,
        "extra": extra,
        "us": estimates[extra],
        "estimates": estimates,
    }


class Study:
    POLICIES = POLICIES
    SIZES = SIZES

    def __init__(self, rows):
        if len(rows) != 86 or set(rows).intersection(SIZES):
            raise ValueError("invalid development cohort")
        self.pred = {s: forecast(s, rows) for s in SIZES}
        order = list(SIZES)
        random.Random(8642).shuffle(order)
        self.ranking = sorted(order, key=lambda s: -self.pred[s]["us"])
        self.expand = self.ranking[:BUDGET]

    def pool(self, p, s):
        i = SIZES.index(s)
        # Alternate the expanded orientation across adjacent pairs.
        if p == "always" or (p == "periodic" and i % 2 == i // 2 % 2):
            return base(s) + ("grow",)
        if p == "risk" and s in self.expand:
            return base(s) + (self.pred[s]["extra"],)
        if p not in POLICIES:
            raise ValueError("unknown policy")
        return base(s)

    def schedule(self):
        for i in range(0, len(SIZES), 6):
            shift = i // 6
            for p in POLICIES[shift:] + POLICIES[:shift]:
                groups = {}
                for s in SIZES[i : i + 6]:
                    groups.setdefault(self.pool(p, s), []).append(s)
                for g in groups.values():
                    yield p, g

    def drivers(self):
        return {8: m.program(8, SIZES, runtime=True)}

    def plan(self):
        return {
            "sizes": SIZES,
            "schedule": list(self.schedule()),
            "predictions": self.pred,
            "expanded": self.expand,
            "pools": {p: [self.pool(p, s) for s in SIZES] for p in POLICIES},
            "sha": sha256(self.drivers()[8].encode()).hexdigest(),
            "calls": [1000, 10000, 100000, 500000],
            "primary": "Risk must reduce count above 1% vs base, lower mean loss vs periodic in both orders, and cost less tuning time than always.",
        }


def study(paths):
    a, b, c, d = paths
    rows = feature_probe.history(a, b, c)
    prior = read(d / "summary.json")["rows"]
    rows.update({s: prior[s] for s in unified.SIZES})
    return Study(rows)


if __name__ == "__main__":
    import sys

    root, *paths = map(Path, sys.argv[1:])
    asyncio.run(benchmark(root, study(paths), runtime=True))
