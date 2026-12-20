"""One binary for all frozen shortlists and independent eight-arm audits."""

import asyncio
import sys
from hashlib import sha256
from pathlib import Path

from gemm_shape import dimensions
from optimizer import multi as m
from optimizer import trio
from optimizer.shape_run import benchmark

POLICIES = ("fixed", "direction", "padding", "full")
FIXED = ("deep_k", "half_m", "half_n")
PAIRS = ((95, 1792), (159, 1792), (95, 3328), (159, 3328), (576, 896), (832, 1088))
GROUPS = tuple(
    tuple(
        f"{a}x{b}x{k}"
        for u, v in group
        for a, b in [(v, u) if swap else (u, v)]
        for k in (320, 960)
    )
    for group in (PAIRS[:2], PAIRS[2:4], PAIRS[4:5], PAIRS[5:])
    for swap in (False, True)
)
SIZES = tuple(s for g in GROUPS for s in g)


def pool(p, s):
    a, b, _ = dimensions(s)
    return {
        "fixed": FIXED,
        "direction": trio.CORE + ("half_m" if a < b else "half_n",),
        "padding": trio.dynamic(s),
        "full": 8,
    }[p]


def schedule():
    for i, g in enumerate(GROUPS):
        for p in POLICIES[i % 4 :] + POLICIES[: i % 4]:
            yield p, g


def drivers():
    return {8: m.program(8, SIZES, runtime=True)}


def plan():
    return {
        "sizes": SIZES,
        "schedule": list(schedule()),
        "pools": {p: [pool(p, s) for s in SIZES] for p in POLICIES},
        "features": {s: trio.features(s) for s in SIZES},
        "sha": sha256(drivers()[8].encode()).hexdigest(),
        "calls": [1000, 10000, 100000, 500000],
        "primary": "Padding must beat fixed mean loss in both orders, stay <=1% each, and screen faster than full. Separately compare padding vs direction on regular shapes.",
    }


if __name__ == "__main__":
    asyncio.run(benchmark(Path(sys.argv[1]), sys.modules[__name__], runtime=True))
