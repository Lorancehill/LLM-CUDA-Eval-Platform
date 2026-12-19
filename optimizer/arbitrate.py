"""Bounded interleaved tuning with a fresh process for uncertain decisions."""

import asyncio
import os
import tempfile
from hashlib import sha256
from math import isfinite, prod
from pathlib import Path
from statistics import median

from gemm_shape import dimensions
from optimizer.action_run import timed
from optimizer.budget_run import docker
from optimizer.interleave import ARMS, FIELDS, program
from optimizer.interleave_report import ORDERS
from optimizer.profile_study import save

KNOWN = (
    "448x768x1024",
    "1024x1216x704",
    "1216x1024x960",
    "768x448x384",
    "384x832x768",
    "831x767x1089",
    "767x831x577",
    "896x960x512",
)
NEW = (
    "512x672x896",
    "672x512x576",
    "768x800x1024",
    "800x768x576",
    "960x928x640",
    "928x960x1088",
    "1088x1152x832",
    "1152x1088x544",
)
SIZES = KNOWN + NEW
LOOKS = {12: 1, 24: 5, 30: 7, 60: 19}
PHASES = ("early", "fixed", "retry", "forward", "reverse")


def code():
    return program(
        sizes=SIZES, benchmark=Path(__file__).with_suffix(".cuh").read_text()
    )


def plan():
    return {
        "known": KNOWN,
        "new": NEW,
        "sha": sha256(code().encode()).hexdigest(),
        "looks": LOOKS,
        "margin_pct": 1,
        "spike": 0.20,
        "drift": 0.10,
        "criterion": "Fewer timed batches and less total process + check time than fixed 60, no opposite decisive outcome vs either long run and at least 75% decisive coverage. Never force a tie.",
        "budget": 60,
        "retry_rule": "Abstain on retry flags or disjoint clean intervals.",
    }


def assess(x):
    if len(x) != 3:
        raise ValueError("expected three arms")
    n = len(x[0])
    if n not in LOOKS or any(
        len(v) != n or any(not isfinite(t) or t <= 0 for t in v) for v in x
    ):
        raise ValueError("invalid triplets")
    flags = []
    for a, v in zip(ARMS, x, strict=True):
        mid = median(v)
        windows = [median(v[i : i + 6]) for i in range(0, n, 6)] + [mid]
        if max(abs(t / mid - 1) for t in v) > 0.20:
            flags.append(a + " spike")
        if max(windows) / min(windows) > 1.10:
            flags.append(a + " drift")
    gains = sorted(100 * (a - b) / a for a, b in zip(x[0], x[1], strict=True))
    q = LOOKS[n]
    lo, hi = gains[q], gains[-1 - q]
    state = (
        "both"
        if lo > 1
        else "deep_k"
        if hi < -1
        else "tie"
        if lo >= -1 and hi <= 1
        else "uncertain"
    )
    return {
        "n": n,
        "gain": median(gains),
        "bounds": [lo, hi],
        "flags": flags,
        "state": "anomaly" if flags else state,
    }


def parse(lines, s, phase):
    n = len(lines) // 3
    if (
        n
        not in {
            "early": (12, 24, 30),
            "retry": (30,),
            "fixed": (60,),
            "forward": (60,),
            "reverse": (60,),
        }[phase]
        or len(lines) != 3 * n
    ):
        raise ValueError("wrong budget")
    reverse = phase in ("retry", "reverse")
    calls = max(2, min(50, int(50 * 512**3 / prod(dimensions(s)))))
    x = [[], [], []]
    for i, line in enumerate(lines):
        r, j = divmod(i, 3)
        arm = ORDERS[5 - r % 6][2 - j] if reverse else ORDERS[r % 6][j]
        a, b, c, v = line.split()
        if (int(a), int(b), int(c)) != (r, arm, calls):
            raise ValueError("wrong order")
        x[arm].append(float(v))
    result = assess(x)
    if phase == "early":
        for k in (12, 24):
            if k > n:
                break
            stop = assess([v[:k] for v in x])["state"] not in ("tie", "uncertain")
            if stop != (n == k):
                raise ValueError("stopping mismatch")
    return result


def retry(row):
    return row["state"] not in ARMS[:2]


def resolve(first, second=None):
    if retry(first) != (second is not None):
        raise ValueError("unexpected retry schedule")
    if second is None:
        return first["state"]
    if first["n"] + second["n"] > 60:
        raise ValueError("budget exceeded")
    if second["flags"] or disjoint(first, second):
        return "uncertain"
    return second["state"]


def disjoint(first, second):
    if first["flags"] or second["flags"]:
        return False
    a, b = first["bounds"]
    c, d = second["bounds"]
    return b < c or d < a


async def run(root):
    import async_eval as ae
    import gemm_checks as gc

    root.mkdir(parents=True, exist_ok=False)
    save(root / "plan.json", plan())
    save(
        root / "env.json", {"env": ae.collect_env_snapshot(), "git": ae._git_snapshot()}
    )
    with tempfile.TemporaryDirectory() as tmp:
        w = Path(tmp)
        (w / "driver.cu").write_text(code())
        await docker(w, "nvcc -O3 -arch=sm_120 driver.cu -lcublas -o compare")
        refs = {}
        for s in SIZES:
            refs[s] = gc.prepare(s)
            gc.write_inputs(w / f"{s}.bin", s)
        for phase in PHASES:
            (root / phase).mkdir()
        with (root / "gpu.csv").open("x") as out:
            proc = await asyncio.create_subprocess_exec(
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=" + FIELDS,
                "--format=csv,noheader,nounits",
                "-lms",
                "50",
                stdout=out,
            )
            try:
                await experiment(root, w, refs)
                if proc.returncode is not None:
                    raise RuntimeError("monitor stopped")
            finally:
                if proc.returncode is None:
                    proc.terminate()
                await asyncio.wait_for(proc.wait(), 10)


async def experiment(root, w, refs):
    from time import perf_counter

    import gemm_checks as gc

    pending = []
    primary = [
        (s, p)
        for i, s in enumerate(SIZES)
        for p in (("early", "fixed") if i % 2 == 0 else ("fixed", "early"))
    ]
    for stage in ("primary", "retry", "forward", "reverse"):
        jobs = (
            primary
            if stage == "primary"
            else pending
            if stage == "retry"
            else [(s, stage) for s in (SIZES if stage == "forward" else SIZES[::-1])]
        )
        for i in range(0, len(jobs), 4):
            batch = jobs[i : i + 4]
            cmds = []
            for s, p in batch:
                d = w / f"{p}-{s}"
                d.mkdir()
                os.link(w / f"{s}.bin", d / "inputs.bin")
                prefix = {"early": "EARLY_STOP=1 ", "retry": "RECHECK=1 "}.get(p, "")
                cmd = f"{prefix}../compare {chr(65 + SIZES.index(s))} {int(p in ('retry', 'reverse'))}"
                cmds.append(f"(cd {d.name} && " + timed(cmd) + ")")
            await docker(w, " && ".join(cmds))
            for s, p in batch:
                d = w / f"{p}-{s}"
                begin = perf_counter()
                checks = {}
                for a in ARMS[:2]:
                    _, errors, diff = gc.check(d / f"{a}.bin", s, refs[s])
                    if any(errors):
                        raise ValueError((s, a, errors))
                    checks[a] = {"errors": errors, "max_diff": diff}
                check_s = perf_counter() - begin
                lines = (d / "events.txt").read_text().splitlines()
                decision = parse(lines, s, p)
                if p == "early" and retry(decision):
                    pending.append((s, "retry"))
                save(
                    root / p / f"{s}.json",
                    {
                        "events": lines,
                        "checks": checks,
                        "decision": decision,
                        "process_s": float((d / "seconds.txt").read_text()),
                        "check_s": check_s,
                    },
                )
            print(stage, i + len(batch), flush=True)


if __name__ == "__main__":
    import sys

    asyncio.run(run(Path(sys.argv[1])))
