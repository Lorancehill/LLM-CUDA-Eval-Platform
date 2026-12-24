"""Short deployment cross-check: execute the entire requested batch after selection."""

import asyncio
import tempfile
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

from optimizer import live_reuse as live
from optimizer.budget_run import docker
from optimizer.profile_study import save
from optimizer.reuse import should_probe

CALLS = 4096
SIZES = live.SIZES[::3]
METHODS = ("adaptive", "full")


def program(a):
    code = live.program(a)
    launch = "launch_gemm(a,b,c,rows,cols,inner);"
    bench = "if (pass == 2) {"
    if code.count(bench) != 1 or code.count(launch) != 2:
        raise ValueError("driver changed")
    # Leave the five guarded cases intact. Replace the third case's one launch
    # by the full deployment loop and check the final output before returning.
    return code.replace(
        launch,
        f'for(int j=0;j<((pass==2 && std::getenv("LIVE_BATCH")) ? {CALLS} : 1);++j) {launch}',
        1,
    ).replace(bench, 'if (pass == 2 && !std::getenv("LIVE_BATCH")) {')


def actions(method, p):
    if method not in METHODS:
        raise ValueError(method)
    if method == "full" or should_probe(p["gain_us"], p["cost_s"], CALLS):
        return [p["base"], p["other"]]
    return [p["base"]]


async def execute(w, s, method, p):
    import gemm_checks as gc

    start = perf_counter()
    requested = actions(method, p)
    refs = gc.prepare(s)
    gc.write_inputs(w / "inputs.bin", s)
    builds = {}
    probes = {}
    for a in requested:
        if not (w / a).is_file():
            begin = perf_counter()
            (w / "driver.cu").write_text(program(a))
            await docker(w, f"nvcc -O3 -arch=sm_120 driver.cu -lcublas -o {a}")
            builds[a] = perf_counter() - begin
        probes[a] = await live.measure(w, s, a, refs, True)
    choice = min(requested, key=lambda a: median(probes[a]["kernel"]))
    tune = perf_counter() - start
    selector = chr(65 + live.SIZES.index(s))
    await docker(w, f"LIVE_BATCH=1 ./{choice} {selector}")
    _, errors, diff = gc.check(w / "out.bin", s, refs)
    if any(errors):
        raise ValueError(errors)
    return {
        "choice": choice,
        "wall_s": tune,
        "builds": builds,
        "probes": probes,
        "errors": errors,
        "max_diff": diff,
        "end_to_end_s": perf_counter() - start,
    }


async def run(previous, training, root):
    pred = live.freeze(previous, training)["predictions"]
    root.mkdir(parents=True, exist_ok=False)
    save(
        root / "plan.json",
        {
            "sizes": SIZES,
            "calls": CALLS,
            "predictions": {s: pred[s] for s in SIZES},
            "sources": {
                a: sha256(program(a).encode()).hexdigest() for a in live.ACTIONS
            },
        },
    )
    with tempfile.TemporaryDirectory() as tmp:
        for m in METHODS:
            (Path(tmp) / m).mkdir()
        for mode in ("cold", "warm"):
            (root / mode).mkdir()
            for s in SIZES if mode == "cold" else SIZES[::-1]:
                order = (
                    METHODS
                    if (SIZES.index(s) + (mode == "warm")) % 2 == 0
                    else METHODS[::-1]
                )
                for m in order:
                    save(
                        root / mode / f"{s}-{m}.json",
                        await execute(Path(tmp) / m, s, m, pred[s]),
                    )
                print(mode, s, flush=True)


if __name__ == "__main__":
    import sys

    asyncio.run(run(*map(Path, sys.argv[1:])))
