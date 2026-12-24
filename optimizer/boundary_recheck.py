"""Post hoc bridge to four earlier shapes where small won at K=512."""

import asyncio
import sys
from hashlib import sha256
from pathlib import Path

from optimizer import multi as m
from optimizer.shape_run import benchmark

SIZES = tuple(f"{r}x{n}x512" for n in (97, 94, 100, 96) for r in (1920, 1728))
POLICIES = ()


def schedule():
    return ()


def drivers():
    return {8: m.program(8, SIZES, runtime=True)}


def plan():
    return {
        "sizes": SIZES,
        "sha": sha256(drivers()[8].encode()).hexdigest(),
        "warmup": SIZES[0],
        "note": "Exploratory exact repeat of N=94 and 97, additional controls N=96 and 100.",
    }


if __name__ == "__main__":
    asyncio.run(
        benchmark(Path(sys.argv[1]), sys.modules[__name__], runtime=True, warmup=True)
    )
