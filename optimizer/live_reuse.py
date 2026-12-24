"""Run the frozen reuse rule and controls with actual conditional compilation and probes."""

import asyncio
import random
import tempfile
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

from optimizer import reuse, wave_study
from optimizer.budget_run import docker, fixture_program
from optimizer.interaction import source
from optimizer.pilot import samples
from optimizer.profile_study import save

SIZES = (
    "448x768x640",
    "768x448x1152",
    "512x704x960",
    "704x512x384",
    "640x768x704",
    "768x640x1216",
    "701x895x449",
    "895x701x1217",
    "832x896x704",
    "896x832x1216",
    "1024x1216x448",
    "1216x1024x1088",
)
METHODS = ("wave", "adaptive", "full")
ACTIONS = tuple(wave_study.PARAMS)
HORIZON = 1000000


def schedule():
    rng = random.Random(121907)
    result = {}
    sizes = rng.sample(SIZES, len(SIZES))
    for mode in ("cold", "warm"):
        rows = []
        for i, s in enumerate(sizes):
            order = METHODS[i % 3 :] + METHODS[: i % 3]
            rows.append((s, order))
        result[mode] = (
            rows if mode == "cold" else [(s, order[::-1]) for s, order in rows[::-1]]
        )
    return result


def freeze(previous, training):
    from optimizer.selective_report import read, replay

    history = replay(previous, training)["detail"]
    builds = read(training / "events/build.json")
    overhead = median(
        max(0, r["container_s"] - r["compile_s"]) for r in builds.values()
    )
    predictions = {}
    for s in SIZES:
        base = wave_study.recommend(s, wave_study.SLOTS)
        alt = next(a for a in ACTIONS if a != base)
        cost = median(r["costs"][alt] for r in history.values()) + overhead
        gain = reuse.estimate(s, history)
        predictions[s] = {"base": base, "other": alt, "gain_us": gain, "cost_s": cost}
    return {
        "predictions": predictions,
        "schedule": schedule(),
        "calls": HORIZON,
        "criterion": "Both cache modes: lower measured tuning wall than full and lower projected total than wave and full. Require numerical checks on all launches.",
        "sources": {a: sha256(program(a).encode()).hexdigest() for a in ACTIONS},
    }


def targets(method, p):
    if method not in METHODS:
        raise ValueError(method)
    extra = method == "full" or (
        method == "adaptive" and reuse.should_probe(p["gain_us"], p["cost_s"], HORIZON)
    )
    return [p["base"], p["other"]] if extra else [p["base"]]


def program(action):
    code = fixture_program(source(action), SIZES, offset="A")
    if code.count("paired_r < 30") != 1:
        raise ValueError("benchmark changed")
    code = "#include <cstdlib>\n" + code.replace(
        "paired_r < 30", 'paired_r < (std::getenv("GEMM_SHORT_PROBE") ? 5 : 30)'
    )
    return wave_study.instrument(code, action)


async def compile_one(w, a):
    start = perf_counter()
    (w / "driver.cu").write_text(program(a))
    await docker(w, f"nvcc -O3 -arch=sm_120 driver.cu -lcublas -o {a}")
    return perf_counter() - start


async def measure(w, s, a, refs, short):
    import gemm_checks as gc

    start = perf_counter()
    prefix = "GEMM_SHORT_PROBE=1 " if short else ""
    selector = chr(65 + SIZES.index(s))
    await docker(w, f"{prefix}./{a} {selector}")
    _, errors, diff = gc.check(w / "out.bin", s, refs)
    cap = wave_study.capacity((w / "capacity.txt").read_text())
    if any(errors) or cap["sms"] * cap["blocks_per_sm"] != (
        130 if a == "both" else 104
    ):
        raise ValueError((s, a, errors, cap))
    result = samples((w / "paired.txt").read_text(), 5 if short else 30)
    return {
        **result,
        "capacity": cap,
        "errors": errors,
        "max_diff": diff,
        "wall_s": perf_counter() - start,
    }


async def tune(w, s, p, method):
    import gemm_checks as gc

    start = perf_counter()
    actions = targets(method, p)
    refs = gc.prepare(s)
    gc.write_inputs(w / "inputs.bin", s)
    builds = {}
    probes = {}
    for a in actions:
        if not (w / a).is_file():
            builds[a] = await compile_one(w, a)
        probes[a] = await measure(w, s, a, refs, True)
    choice = min(actions, key=lambda a: median(probes[a]["kernel"]))
    return {
        "choice": choice,
        "builds": builds,
        "probes": probes,
        "wall_s": perf_counter() - start,
    }


async def run(previous, training, root):
    import async_eval as ae
    import gemm_checks as gc

    plan = freeze(previous, training)
    root.mkdir(parents=True, exist_ok=False)
    save(root / "plan.json", plan)
    save(
        root / "env.json",
        {
            "env": ae.collect_env_snapshot(),
            "git": ae._git_snapshot(),
            "script": sha256(Path(__file__).read_bytes()).hexdigest(),
        },
    )
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        for method in METHODS:
            (base / method).mkdir()
        for mode, rows in plan["schedule"].items():
            (root / mode).mkdir()
            for s, methods in rows:
                for method in methods:
                    row = await tune(base / method, s, plan["predictions"][s], method)
                    save(root / mode / f"{s}-{method}.json", row)
                print(mode, s, flush=True)
        # Isolated outcome measurements only after every live decision.
        w = base / "full"
        for phase, order in [("forward", SIZES), ("reverse", SIZES[::-1])]:
            (root / phase).mkdir()
            for s in order:
                refs = gc.prepare(s)
                gc.write_inputs(w / "inputs.bin", s)
                for a in ACTIONS if phase == "forward" else ACTIONS[::-1]:
                    save(
                        root / phase / f"{s}-{a}.json",
                        await measure(w, s, a, refs, False),
                    )
                print(phase, s, flush=True)


if __name__ == "__main__":
    import sys

    asyncio.run(run(*map(Path, sys.argv[1:])))
