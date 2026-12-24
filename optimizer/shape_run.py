"""Freeze orientation-based shortlists before measuring independent references."""

import asyncio
import tempfile
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from gemm_shape import dimensions
from optimizer import multi as m
from optimizer.budget_run import docker
from optimizer.multi_run import batch
from optimizer.profile_study import save

CASES = (
    (63, 2048, 512),
    (64, 2560, 1024),
    (66, 3584, 640),
    (95, 2560, 640),
    (97, 3584, 512),
    (127, 2048, 1024),
    (128, 3584, 1024),
    (129, 2048, 640),
    (160, 2560, 512),
)
SIZES = tuple(f"{a}x{b}x{k}" for d, l, k in CASES for a, b in ((d, l), (l, d)))
POLICIES = ("base", "shape", "full")


def shortlist(s):
    rows, cols, _ = dimensions(s)
    return m.pool(4) + ("half_m" if rows < cols else "half_n",)


def pool(policy, s):
    return {"base": 4, "shape": shortlist(s), "full": 8}[policy]


def schedule():
    for i in range(6):
        group = SIZES[(i % 2) + 6 * (i // 2) : 6 * (i // 2 + 1) : 2]
        for policy in POLICIES[i % 3 :] + POLICIES[: i % 3]:
            yield policy, group


def drivers():
    return {
        n: m.program(n, SIZES) for n in (4, 8, shortlist(SIZES[0]), shortlist(SIZES[1]))
    }


def plan():
    return {
        "sizes": SIZES,
        "schedule": list(schedule()),
        "pools": {s: shortlist(s) for s in SIZES},
        "sha": {
            str(n): sha256(src.encode()).hexdigest() for n, src in drivers().items()
        },
        "primary": "Shape vs full: cheaper screening and mean loss <=1% per order vs best of eight. Compare base and report worst loss and count above 1%.",
        "calls": [1000, 10000, 100000, 500000],
    }


async def run(root):
    import sys

    await benchmark(root, sys.modules[__name__])


async def benchmark(
    root, study, *, runtime=False, warmup=False, reference=8, verify_device=None
):
    import async_eval as ae
    import gemm_checks as gc

    root.mkdir(parents=True, exist_ok=False)
    save(root / "plan.json", study.plan())
    save(
        root / "env.json", {"git": ae._git_snapshot(), "env": ae.collect_env_snapshot()}
    )
    for p in study.POLICIES:
        (root / p).mkdir()
    with tempfile.TemporaryDirectory() as tmp:
        work = {}
        costs = {}
        for i, (n, src) in enumerate(study.drivers().items()):
            w = Path(tmp) / str(i)
            w.mkdir()
            work[n] = w
            (w / "driver.cu").write_text(src)
            start = perf_counter()
            await docker(w, "nvcc -O3 -arch=sm_120 driver.cu -lcublas -o compare")
            costs[str(n)] = perf_counter() - start
        save(root / "build.json", costs)
        if verify_device is not None:
            await verify_device(work[reference], root)
        refs = {}
        for s in study.SIZES:
            refs[s] = gc.prepare(s)
            for n in (
                {reference}
                if runtime
                else {reference, *(study.pool(p, s) for p in study.POLICIES)}
            ):
                gc.write_inputs(work[n] / f"{s}.bin", s)
        if warmup:
            s = study.SIZES[0]
            (root / "warmup").mkdir()
            await batch(
                root / "warmup",
                work[reference],
                refs,
                reference,
                [(s, "first")],
                study.SIZES,
                prefix_dir="warmup-",
                runtime=runtime,
            )
        for p, group in study.schedule():
            n = study.pool(p, group[0])
            if any(study.pool(p, s) != n for s in group):
                raise ValueError("mixed pools in batch")
            data = await batch(
                root / p,
                work[reference if runtime else n],
                refs,
                n,
                [(s, "first") for s in group],
                study.SIZES,
                prefix_dir=p + "-",
                runtime=runtime,
            )
            for s in group:
                start = perf_counter()
                winner = m.assess(data[s, "first"])["winner"]
                save(
                    root / p / f"{s}-choice.json",
                    {"winner": winner, "seconds": perf_counter() - start},
                )
        for phase, seq in (("forward", study.SIZES), ("reverse", study.SIZES[::-1])):
            await batch(
                root,
                work[reference],
                refs,
                reference,
                [(s, phase) for s in seq],
                study.SIZES,
                runtime=runtime,
            )


if __name__ == "__main__":
    import sys

    asyncio.run(run(Path(sys.argv[1])))
