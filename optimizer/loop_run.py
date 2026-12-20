"""Run isolated policy histories and separate reference measurements."""

import asyncio
import os
import tempfile
from pathlib import Path
from time import perf_counter

from optimizer import arbitrate as arb
from optimizer import closed_loop as cl
from optimizer.action_run import timed
from optimizer.budget_run import docker
from optimizer.profile_study import save


async def batch(w, s, refs, jobs, *, sizes=cl.SIZES):
    import gemm_checks as gc

    cmds = []
    folders = {}
    for m, phase in jobs.items():
        d = w / f"{s}-{m}-{phase}"
        d.mkdir()
        folders[m] = d
        os.link(w / f"{s}.bin", d / "inputs.bin")
        prefix = {
            "early": "EARLY_STOP=1 ",
            "retry": "RECHECK=1 ",
            "both": "ONLY_ARM=1 ",
            "deep_k": "ONLY_ARM=0 ",
        }.get(phase, "")
        selector = chr(65 + sizes.index(s))
        cmd = f"{prefix}../compare {selector} {int(phase in ('retry', 'reverse'))}"
        cmds.append(f"(cd {d.name} && " + timed(cmd) + ")")
    await docker(w, " && ".join(cmds))
    rows = {}
    for m, phase in jobs.items():
        d = folders[m]
        begin = perf_counter()
        checks = {}
        for a in [phase] if phase in cl.ARMS else cl.ARMS:
            _, errors, diff = gc.check(d / f"{a}.bin", s, refs)
            if any(errors):
                raise ValueError((s, m, a, errors))
            checks[a] = {"errors": errors, "max_diff": diff}
        events = [] if phase in cl.ARMS else (d / "events.txt").read_text().splitlines()
        decision = arb.parse(events, s, phase) if events else None
        rows[m] = {
            "phase": phase,
            "checks": checks,
            "events": events,
            "decision": decision,
            "process_s": float((d / "seconds.txt").read_text()),
            "check_s": perf_counter() - begin,
        }
    return rows


async def run(previous, training, calibration, arb_root, root, *, reverse=False):
    import async_eval as ae
    import gemm_checks as gc

    plan = cl.freeze(previous, training, calibration, arb_root, reverse=reverse)
    root.mkdir(parents=True, exist_ok=False)
    save(root / "plan.json", plan)
    save(
        root / "env.json", {"git": ae._git_snapshot(), "env": ae.collect_env_snapshot()}
    )
    histories = {m: dict(plan["history"]) for m in cl.METHODS}
    with tempfile.TemporaryDirectory() as tmp:
        w = Path(tmp)
        start = perf_counter()
        (w / "driver.cu").write_text(cl.program())
        await docker(w, "nvcc -O3 -arch=sm_120 driver.cu -lcublas -o compare")
        save(root / "build.json", {"wall_s": perf_counter() - start})
        refs = {}
        for i, s in enumerate(plan["order"]):
            refs[s] = gc.prepare(s)
            gc.write_inputs(w / f"{s}.bin", s)
            j = i % len(cl.METHODS)
            order = cl.METHODS[j:] + cl.METHODS[:j]
            choices = {}
            latency = {}
            for m in order:
                begin = perf_counter()
                choices[m] = cl.decide(m, s, plan, histories[m])
                latency[m] = perf_counter() - begin
            save(root / f"{s}-before.json", choices)
            first = await batch(
                w, s, refs[s], {m: p["phase"] for m, p in choices.items()}
            )
            pending = {
                m: "retry"
                for m, r in first.items()
                if r["phase"] == "early" and arb.retry(r["decision"])
            }
            extra = await batch(w, s, refs[s], pending) if pending else {}
            for m in order:
                begin = perf_counter()
                outcome = cl.update(
                    m, s, choices[m], first[m], extra.get(m), histories[m]
                )
                latency[m] += perf_counter() - begin
                save(
                    root / f"{s}-{m}.json",
                    {
                        "first": first[m],
                        "retry": extra.get(m),
                        "outcome": outcome,
                        "policy_s": latency[m],
                    },
                )
            print(s, choices["loop"]["phase"], len(histories["loop"]), flush=True)
        save(root / "histories.json", histories)
        for phase in ("forward", "reverse"):
            for s in cl.SIZES if phase == "forward" else cl.SIZES[::-1]:
                row = await batch(w, s, refs[s], {phase: phase})
                save(root / f"{s}-{phase}.json", row[phase])
            print(phase, flush=True)


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument("paths", nargs=5, type=Path)
    cli.add_argument("--reverse", action="store_true")
    args = cli.parse_args()
    asyncio.run(run(*args.paths, reverse=args.reverse))
