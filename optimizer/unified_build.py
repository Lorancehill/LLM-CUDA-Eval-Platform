"""Measure standalone rebuild costs separately from the GPU timing experiment."""

import asyncio
import tempfile
from pathlib import Path
from time import perf_counter

from optimizer import unified as u
from optimizer.budget_run import docker
from optimizer.profile_study import save


async def measure(root):
    pools = list(dict.fromkeys(u.pool("padding", s) for s in u.SIZES))
    order = [8, u.FIXED, *pools]
    samples = {str(n): [] for n in order}
    for seq in (order, order[::-1], order[2:] + order[:2]):
        for n in seq:
            with tempfile.TemporaryDirectory() as tmp:
                w = Path(tmp)
                src = u.drivers()[8] if n == 8 else u.m.program(n, u.SIZES)
                (w / "driver.cu").write_text(src)
                start = perf_counter()
                await docker(w, "nvcc -O3 -arch=sm_120 driver.cu -lcublas -o compare")
                samples[str(n)].append(perf_counter() - start)
    save(root / "rebuild.json", samples)


if __name__ == "__main__":
    import sys

    asyncio.run(measure(Path(sys.argv[1])))
