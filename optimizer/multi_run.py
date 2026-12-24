"""Run the conditional stages and a separate fixed-budget control on one GPU."""

import asyncio
import os
import tempfile
from pathlib import Path
from time import perf_counter

from optimizer import multi as m
from optimizer.action_run import timed
from optimizer.budget_run import docker
from optimizer.profile_study import save


async def batch(root, w, refs, n, jobs, sizes, *, prefix_dir="", runtime=False):
    import gemm_checks as gc

    if prefix_dir and not prefix_dir.removesuffix("-").isalpha():
        raise ValueError("invalid measurement directory prefix")
    records = {}
    for start in range(0, len(jobs), 4):
        group = jobs[start : start + 4]
        cmds = []
        for s, p in group:
            d = w / f"{prefix_dir}{s}-{p}"
            d.mkdir()
            os.link(w / f"{s}.bin", d / "inputs.bin")
            prefix = "SCREEN=1 " if p in ("first", "retry") else ""
            if runtime:
                ids = "".join(str(m.ARMS.index(a)) for a in m.pool(n))
                prefix += f"GEMM_ARMS={ids} "
            cmd = f"{prefix}../compare {chr(65 + sizes.index(s))} {int(p in ('retry', 'reverse'))}"
            cmds.append(f"(cd {d.name} && " + timed(cmd) + ")")
        await docker(w, " && ".join(cmds))
        for s, p in group:
            d = w / f"{prefix_dir}{s}-{p}"
            begin = perf_counter()
            checks = {}
            for a in m.pool(n):
                _, errors, diff = gc.check(d / f"{a}.bin", s, refs[s])
                if any(errors):
                    raise ValueError((s, p, a, errors))
                checks[a] = {"errors": errors, "max_diff": diff}
            events = (d / "events.txt").read_text().splitlines()
            data = m.parse(events, s, n, p)
            check = perf_counter() - begin
            records[s, p] = data
            save(
                root / f"{s}-{p}.json",
                {
                    "events": events,
                    "checks": checks,
                    "process_s": float((d / "seconds.txt").read_text()),
                    "check_s": check,
                },
            )
        print(n, group[-1], start + len(group), flush=True)
    return records


async def run(root, n, sizes=m.SIZES):
    import async_eval as ae
    import gemm_checks as gc

    root.mkdir(parents=True, exist_ok=False)
    save(root / "plan.json", m.plan(n, sizes))
    save(
        root / "env.json", {"git": ae._git_snapshot(), "env": ae.collect_env_snapshot()}
    )
    with tempfile.TemporaryDirectory() as tmp:
        w = Path(tmp)
        (w / "driver.cu").write_text(m.program(n, sizes))
        begin = perf_counter()
        await docker(w, "nvcc -O3 -arch=sm_120 driver.cu -lcublas -o compare")
        save(root / "build.json", {"wall_s": perf_counter() - begin})
        refs = {}
        for s in sizes:
            refs[s] = gc.prepare(s)
            gc.write_inputs(w / f"{s}.bin", s)
        jobs = [
            (s, p)
            for i, s in enumerate(sizes)
            for p in (("first", "fixed") if i % 2 == 0 else ("fixed", "first"))
        ]
        pool = await batch(root, w, refs, n, jobs, sizes)
        retry = []
        decision_cost = {}
        for s in sizes:
            begin = perf_counter()
            if not m.assess(pool[s, "first"])["clear"]:
                retry.append((s, "retry"))
            decision_cost[s] = perf_counter() - begin
        pool.update(await batch(root, w, refs, n, retry, sizes))
        third = []
        for s in sizes:
            begin = perf_counter()
            choice = m.choose(s, pool[s, "first"], pool.get((s, "retry")))
            if choice["third"]:
                third.append((s, "third"))
            decision_cost[s] += perf_counter() - begin
            save(root / f"{s}-before.json", choice)
        pool.update(await batch(root, w, refs, n, third, sizes))
        for s in sizes:
            begin = perf_counter()
            fixed = m.assess(pool[s, "fixed"])["winner"]
            fixed_s = perf_counter() - begin
            if (s, "third") in pool:
                begin = perf_counter()
                result = m.assess(pool[s, "third"])
                decision_cost[s] += perf_counter() - begin
                selected = result["winner"] if result["clear"] else None
            else:
                selected = None
            save(
                root / f"{s}-selection.json",
                {
                    "fixed": fixed,
                    "third_winner": selected,
                    "decision_s": decision_cost[s],
                    "fixed_s": fixed_s,
                },
            )
        for phase in ("forward", "reverse"):
            await batch(
                root,
                w,
                refs,
                n,
                [(s, phase) for s in (sizes if phase == "forward" else sizes[::-1])],
                sizes,
            )


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("--thin", action="store_true")
    args = cli.parse_args()
    if args.thin:
        asyncio.run(run(args.root / "thin", 8, m.THIN))
    else:
        for n in (4, 8):
            asyncio.run(run(args.root / str(n), n))
