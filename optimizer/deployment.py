"""Shadow deployment decisions on a shared, immutable arbitration trace."""

import asyncio
import tempfile
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from optimizer import arbitrate as arb
from optimizer import closed_loop, interleave, wave_study
from optimizer.budget_run import docker
from optimizer.loop_report import verify
from optimizer.loop_run import batch
from optimizer.profile_study import save

SIZES = tuple(
    f"{m}x{n}x{k}"
    for m, n in (
        (576, 704),
        (704, 576),
        (768, 1024),
        (1024, 768),
        (768, 1008),
        (1008, 768),
        (1024, 1216),
        (1216, 1024),
        (1088, 1088),
        (1152, 1088),
    )
    for k in (608, 1056)
)
STRESS = tuple(
    f"{m}x{n}x{k}"
    for m, n in ((768, 1024), (1024, 768), (1008, 768), (768, 1008))
    for k in (992, 1248, 1472)
)
ARMS = closed_loop.ARMS


def program(sizes=SIZES):
    return interleave.program(
        sizes=sizes, benchmark=Path(arb.__file__).with_suffix(".cuh").read_text()
    )


def plan(sizes=SIZES):
    return {
        "sizes": sizes,
        "sha": sha256(program(sizes).encode()).hexdigest(),
        "calls": 500000,
        "slots": wave_study.SLOTS,
        "criterion": "Provisional deployment must change at least one held-out choice, reduce aggregate runtime in both orders vs strict, and avoid regressions above 1% on every changed case. Training labels must stay identical.",
        "third": "One extra 60-triplet process only on unresolved arbitration. Charge process and validation time.",
    }


def decide(s, first, retry=None, third=None):
    verify(first, s, "early")
    if retry is not None:
        verify(retry, s, "retry")
    outcome = closed_loop.route(
        wave_study.recommend(s, wave_study.SLOTS),
        first["decision"],
        retry["decision"] if retry is not None else None,
    )
    if third is not None:
        if not outcome["third_needed"]:
            raise ValueError("unexpected extra trial")
        verify(third, s, "fixed")
        action = third["decision"]["state"]
        outcome["third"] = action if action in ARMS else outcome["strict"]
    elif not outcome["third_needed"]:
        outcome["third"] = outcome["strict"]
    return outcome


async def run(root, sizes=SIZES, *, policy=None):
    import async_eval as ae
    import gemm_checks as gc

    root.mkdir(parents=True, exist_ok=False)
    save(root / "plan.json", plan(sizes))
    save(
        root / "env.json", {"git": ae._git_snapshot(), "env": ae.collect_env_snapshot()}
    )
    if policy is not None:
        save(root / "policy.json", policy.config())
    with tempfile.TemporaryDirectory() as tmp:
        w = Path(tmp)
        (w / "driver.cu").write_text(program(sizes))
        await docker(w, "nvcc -O3 -arch=sm_120 driver.cu -lcublas -o compare")
        refs = {}
        for s in sizes:
            refs[s] = gc.prepare(s)
            gc.write_inputs(w / f"{s}.bin", s)

        async def measure(s, phase):
            row = (await batch(w, s, refs[s], {"shadow": phase}, sizes=sizes))["shadow"]
            save(root / f"{s}-{phase}.json", row)
            return row

        for s in sizes:
            first = await measure(s, "early")
            retry = await measure(s, "retry") if arb.retry(first["decision"]) else None
            result = decide(s, first, retry)
            save(root / f"{s}-before.json", result)
            if policy is not None:
                begin = perf_counter()
                prediction = policy.predict(s, first, retry)
                save(
                    root / f"{s}-policy.json",
                    {"decision": prediction, "seconds": perf_counter() - begin},
                )
            if result["third_needed"]:
                result = decide(s, first, retry, await measure(s, "fixed"))
            save(root / f"{s}-choices.json", result)
            print(s, result["state"], flush=True)
        for p in ("forward", "reverse"):
            for s in sizes if p == "forward" else sizes[::-1]:
                await measure(s, p)
            print(p, flush=True)


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("--stress", action="store_true")
    args = cli.parse_args()
    asyncio.run(run(args.root, STRESS if args.stress else SIZES))
