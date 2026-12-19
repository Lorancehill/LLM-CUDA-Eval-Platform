"""Build pinned tile variants once, then execute each shape in an isolated process."""

import asyncio
import os
import tempfile
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

from optimizer import interaction, wave_study
from optimizer.actions import TEST, TILES, TRAIN, decide, plan, source
from optimizer.budget_run import docker, fixture_program
from optimizer.features import parse_ptxas
from optimizer.pilot import samples
from optimizer.profile_study import save

SIZES = TRAIN + TEST


def shapes(suite):
    return {
        "main": SIZES,
        "factorial": interaction.SIZES,
        "holdout": interaction.HOLDOUT,
        "waves": wave_study.SIZES,
        "wave_check": wave_study.CHECK,
    }[suite]


def experiment_plan(suite):
    return {
        "main": plan,
        "factorial": interaction.plan,
        "holdout": interaction.holdout_plan,
        "waves": wave_study.plan,
        "wave_check": wave_study.check_plan,
    }[suite]()


def program(a, *, suite="main"):
    render = source if suite == "main" else interaction.source
    code = fixture_program(render(a), shapes(suite), offset="A")
    return wave_study.instrument(code, a) if suite in wave_study.SUITES else code


def digest(action, *, suite="main"):
    return sha256(program(action, suite=suite).encode()).hexdigest()


def timed(cmd):
    return "TIMEFORMAT='%R'; { time " + cmd + " 2>stderr.log; } 2>seconds.txt"


async def build(root, w, suite):
    records = {}
    actions = TILES if suite == "main" else interaction.ACTIONS
    if suite in wave_study.SUITES:
        actions = wave_study.PARAMS
    for a in actions:
        (w / "eval.cu").write_text(program(a, suite=suite))
        start = perf_counter()
        await docker(
            w, timed(f"nvcc -O3 -Xptxas=-v -arch=sm_120 eval.cu -lcublas -o {a}")
        )
        log = (w / "stderr.log").read_text()
        (root / f"{a}.log").write_text(log)
        records[a] = {
            "container_s": perf_counter() - start,
            "compile_s": float((w / "seconds.txt").read_text()),
            "sha": digest(a, suite=suite),
            "resources": parse_ptxas(log),
        }
        print("compiled", a, flush=True)
    save(root / "build.json", records)


async def run(root, *, suite="main"):
    import async_eval as ae
    import gemm_checks as gc

    root.mkdir(parents=True, exist_ok=False)
    schedule = experiment_plan(suite)
    sizes = shapes(suite)
    save(root / "plan.json", schedule)
    save(
        root / "env.json",
        {
            "env": ae.collect_env_snapshot(),
            "git": ae._git_snapshot(),
            "files": {
                p.name: sha256(p.read_bytes()).hexdigest()
                for p in Path(__file__).parent.glob("*.py")
            },
        },
    )
    with tempfile.TemporaryDirectory() as tmp:
        w = Path(tmp)
        await build(root, w, suite)
        refs = {}
        for size in sizes:
            refs[size] = gc.prepare(size)
            gc.write_inputs(w / f"{size}.bin", size)
        train = {s: {} for s in TRAIN}
        phases = (
            wave_study.PHASES
            if suite in wave_study.SUITES
            else ("train", "test", "reverse")
        )
        for phase in phases:
            if phase not in schedule:
                continue
            if phase == "test" and suite == "main":
                save(root / "decisions.json", {s: decide(s, train) for s in TEST})
            (root / phase).mkdir()
            order = schedule[phase]
            for start in range(0, len(order), 12):
                jobs = []
                batch = order[start : start + 12]
                for s, a in batch:
                    d = w / f"{phase}-{s}-{a}"
                    d.mkdir()
                    os.link(w / f"{s}.bin", d / "inputs.bin")
                    selector = chr(65 + sizes.index(s))
                    jobs.append(f"(cd {d.name} && " + timed(f"../{a} {selector}") + ")")
                await docker(w, " && ".join(jobs))
                for s, a in batch:
                    d = w / f"{phase}-{s}-{a}"
                    begin = perf_counter()
                    _, errors, diff = gc.check(d / "out.bin", s, refs[s])
                    check_s = perf_counter() - begin
                    if any(errors):
                        raise ValueError((s, a, errors))
                    row = dict(
                        size=s,
                        action=a,
                        phase=phase,
                        sha=digest(a, suite=suite),
                        errors=errors,
                        max_diff=diff,
                        guard="pass",
                        check_s=check_s,
                        process_s=float((d / "seconds.txt").read_text()),
                        **samples((d / "paired.txt").read_text(), 30),
                    )
                    if suite in wave_study.SUITES:
                        row["capacity"] = wave_study.capacity(
                            (d / "capacity.txt").read_text()
                        )
                    save(root / phase / f"{s}-{a}.json", row)
                    if phase == "train":
                        train[s][a] = median(row["kernel"])
                print(phase, start + len(batch), flush=True)


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument(
        "--suite",
        choices=("main", "factorial", "holdout", *wave_study.SUITES),
        default="main",
    )
    args = cli.parse_args()
    asyncio.run(run(args.root, suite=args.suite))
