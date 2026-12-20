"""Paired boundary sweep against frozen three-, five- and eight-arm controls."""

import asyncio
import sys
from hashlib import sha256
from pathlib import Path

from gemm_shape import dimensions
from optimizer import multi as m
from optimizer.shape_run import benchmark
from optimizer.wave_study import SLOTS

CORE = ("deep_k", "both")
FIXED = CORE + ("half_m",)
FIVE = ("deep_k", "grow", "both", "half_m", "half_n")
POLICIES = ("fixed", "dynamic", "five", "full")
# Each block shares the same dynamic pool. Rotate the four screening policies.
GROUPS = tuple(
    tuple(
        f"{a}x{b}x704" for d in ds for a, b in [(d, 2304) if side == 0 else (2304, d)]
    )
    for ds in ((65, 95, 96), (129, 159, 160))
    for side in (0, 1)
) + (
    ("63x2304x704", "2304x64x704", "97x2304x704"),
    ("2304x63x704", "64x2304x704", "2304x97x704"),
    ("127x2304x704", "2304x128x704", "704x832x448"),
    ("2304x127x704", "128x2304x704", "832x704x448"),
)
SIZES = tuple(s for group in GROUPS for s in group)


def features(s):
    a, b, k = dimensions(s)

    def tiles(x, t):
        return (x + t - 1) // t

    blocks = tiles(a, 64) * tiles(b, 64)
    return {
        "tile_util": a * b / (blocks * 4096),
        "wave_proxy": blocks / (tiles(blocks, SLOTS) * SLOTS),
        "ideal_flop_per_byte": 2 * a * b * k / (4 * (a * k + b * k + a * b)),
        "save_m": tiles(a, 32) < 2 * tiles(a, 64),
        "save_n": tiles(b, 32) < 2 * tiles(b, 64),
    }


def dynamic(s):
    a, b, _ = dimensions(s)
    f = features(s)
    if a < b and f["save_m"]:
        return CORE + ("half_m",)
    if b < a and f["save_n"]:
        return CORE + ("half_n",)
    return CORE + ("grow",)


def pool(p, s):
    return {"fixed": FIXED, "dynamic": dynamic(s), "five": FIVE, "full": 8}[p]


def schedule():
    for i, g in enumerate(GROUPS):
        for p in POLICIES[i % 4 :] + POLICIES[: i % 4]:
            yield p, g


def drivers():
    pools = dict.fromkeys(pool(p, g[0]) for p, g in schedule())
    return {n: m.program(n, SIZES) for n in pools}


def plan():
    return {
        "sizes": SIZES,
        "schedule": list(schedule()),
        "pools": {p: [pool(p, s) for s in SIZES] for p in POLICIES},
        "features": {s: features(s) for s in SIZES},
        "slots_proxy": SLOTS,
        "sha": {
            str(n): sha256(src.encode()).hexdigest() for n, src in drivers().items()
        },
        "calls": [1000, 10000, 100000, 500000],
        "primary": "Dynamic mean loss strictly below fixed three and <=1% vs best eight in both orders, screening cheaper than full eight.",
    }


if __name__ == "__main__":
    asyncio.run(benchmark(Path(sys.argv[1]), sys.modules[__name__]))
