"""Independent long-timing sweep of the 96/97 column tile boundary."""

import asyncio
import sys
from hashlib import sha256
from pathlib import Path

from optimizer import multi as m
from optimizer.profile_study import save
from optimizer.shape_run import benchmark

ROWS = (1664, 1984)
INNER = (256, 512)
COLUMNS = tuple(range(92, 101))
# Interleave widths and K to avoid a monotonic width / time trend.
ORDER = (94, 99, 92, 97, 96, 100, 93, 98, 95)
PROBE_ARMS = ("small", "half_m", "half_n", "keep")


class Sweep:
    POLICIES = ()

    def __init__(self, rows):
        if rows not in ROWS:
            raise ValueError("unknown sweep")
        self.SIZES = tuple(
            f"{rows}x{n}x{k}"
            for i, n in enumerate(ORDER)
            for k in (INNER if i % 2 == 0 else INNER[::-1])
        )

    def schedule(self):
        return ()

    def drivers(self):
        return {8: m.program(8, self.SIZES, runtime=True)}

    def plan(self):
        return {
            "sizes": self.SIZES,
            "warmup": self.SIZES[0],
            "sha": sha256(self.drivers()[8].encode()).hexdigest(),
        }


def plan():
    return {
        "runs": [Sweep(r).plan() for r in ROWS],
        "arms": m.ARMS,
        "ncu": {"m": ROWS[0], "n": [96, 97], "k": 512, "arms": PROBE_ARMS},
        "primary": "In all M,K cells and both orders, small/half_m increases from N=96 to 97. Check aligned 96 to 100 separately. No speed threshold tuned on this sweep.",
        "secondary": "Check half_n/keep as a second BN contrast. Count small wins among all eight and report controls, dispersion and flags.",
    }


async def run(root):
    root.mkdir(parents=True)
    save(root / "plan.json", plan())
    for r in ROWS:
        await benchmark(root / str(r), Sweep(r), runtime=True, warmup=True)


if __name__ == "__main__":
    asyncio.run(run(Path(sys.argv[1])))
