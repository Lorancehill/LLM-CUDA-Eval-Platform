"""Hold N=96 fixed and launch one extra, output-masked column of CTAs."""

import asyncio
import sys
from hashlib import sha256
from pathlib import Path

from optimizer import boundary
from optimizer import multi as m
from optimizer.shape_run import benchmark

ARMS = m.GRID_CONTROL
SIZES = tuple(f"{r}x96x{k}" for r in boundary.ROWS for k in boundary.INNER)
POLICIES = ()


def schedule():
    return ()


def drivers():
    return {ARMS: m.program(ARMS, SIZES)}


def plan():
    return {
        "sizes": SIZES,
        "arms": ARMS,
        "sha": sha256(drivers()[ARMS].encode()).hexdigest(),
        "primary": "Both extra-column launches should increase median time in each order. Only grid.x changes.",
    }


if __name__ == "__main__":
    asyncio.run(
        benchmark(Path(sys.argv[1]), sys.modules[__name__], warmup=True, reference=ARMS)
    )
