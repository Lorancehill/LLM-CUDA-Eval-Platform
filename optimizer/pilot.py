"""Local GEMM pilot. Only compile variants of a pinned repository fixture."""

import asyncio
import json
import random
import sys
import tempfile
import uuid
from hashlib import sha256
from math import isfinite
from pathlib import Path

from optimizer.features import inspect_source, parse_ptxas
from optimizer.policy import Trial, evidence, select

ROOT = Path(__file__).resolve().parents[1]
PIN = "02c9b3d2ecfe2846c00980f2164483968430510381fdae1c3174d3e74e3bc07b"
TILES = ((2, 4), (4, 4), (8, 4), (2, 8))
GRID = [(k, s, m, n) for k in (8, 32) for s in (0, 1) for m, n in TILES]


PROFILE_GRID = [(k, s, m, 4) for k in (12, 16, 24, 48) for s in (0, 1) for m in (4, 8)]


def variant(params):
    if any(type(x) is not int for x in params) or params not in GRID + PROFILE_GRID:
        raise ValueError("unsupported tile")
    k, s, m, n = params
    template = (ROOT / "protocols/v2.1/kernels/20A1.cuh").read_bytes()
    if sha256(template).hexdigest() != PIN:
        raise ValueError("template changed")
    code = (
        template.decode()
        .replace("BK = 16", f"BK = {k}")
        .replace("TM = 4, TN = 4", f"TM = {m}, TN = {n}")
        .replace("block(16, 16)", f"block({64 // n}, {64 // m})")
    )
    if s:
        code = code.replace(
            "threadIdx.y * TM + i", "threadIdx.y + i * blockDim.y"
        ).replace("threadIdx.x * TN + j", "threadIdx.x + j * blockDim.x")
    return code


def samples(text, rounds):
    lines = text.splitlines()
    if len(lines) != 2 * rounds:
        raise ValueError("missing pairs")
    times = [[], []]
    counts = set()
    for i, line in enumerate(lines):
        tag, count, value = line.split()
        side = (i // 2 + i % 2) % 2
        t = float(value)
        counts.add(int(count))
        if (
            int(tag) != side
            or not 2 <= int(count) <= 50
            or len(counts) != 1
            or not isfinite(t)
            or t <= 0
        ):
            raise ValueError("invalid paired events")
        times[side].append(t)
    return {"kernel": times[0], "reference": times[1], "calls": counts.pop()}


async def measure(params, rounds, refs, *, size=512):
    if type(rounds) is not int or rounds not in (5, 30):
        raise ValueError("unsupported timing budget")
    import async_eval as ae
    import gemm_checks as gc
    from gemm_shape import dimensions

    m, n, k = dimensions(size)
    code = variant(params)
    driver = (ROOT / "gemm_driver.cuh").read_text()
    bench = (ROOT / "paired.cuh").read_text()
    anchor = "if(fwrite(host,1,sc,output)!=sc)return 5;"
    if driver.count(anchor) != 1 or bench.count("paired_r < 5") != 1:
        raise ValueError("unexpected driver")
    driver = driver.replace(
        anchor,
        anchor + "\n" + bench.replace("paired_r < 5", f"paired_r < {rounds}") + "\n",
    )
    program = (
        "#include <cublas_v2.h>\n#include <cuda_runtime.h>\n"
        + code
        + f"\n#define GEMM_M {m}\n#define GEMM_N {n}\n#define GEMM_K {k}\n"
        + f'#define GEMM_CASES {len(gc.CASE_NAMES)}\n#define GEMM_OUTPUT "out.bin"\n'
        + driver
    )
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        gc.write_inputs(work / "inputs.bin", size)
        (work / "eval.cu").write_text(program)
        name = "opt-" + uuid.uuid4().hex[:12]
        cmd = ae._container(
            work,
            name,
            "nvcc -O3 -Xptxas=-v -arch=sm_120 eval.cu -lcublas -o test && ./test",
        )
        rc, _, err, timeout = await ae._docker_run(cmd, name, timeout=60)
        log = err.decode(errors="replace")
        if timeout or rc != 0 or ae.l3.guard_status(rc, log) != "pass":
            raise RuntimeError((params, rc, log[-800:]))
        _, errors, diff = gc.check(work / "out.bin", size, refs)
        if any(errors):
            raise ValueError((params, errors))
        return dict(
            id="-".join(map(str, params)),
            session=f"{params[0]}-{params[1]}",
            sha=sha256(code.encode()).hexdigest(),
            size=size,
            params=params,
            features=inspect_source(code),
            resources=parse_ptxas(log),
            max_diff=diff,
            errors=errors,
            guard="pass",
            **samples((work / "paired.txt").read_text(), rounds),
        )


def rank(rows):
    prior = []
    pool = []
    for r in rows:
        x = Trial(
            r["id"],
            r["session"],
            r["sha"],
            kernel=tuple(r["kernel"]),
            reference=tuple(r["reference"]),
        )
        pool.append(
            dict(
                id=x.id,
                session=x.session,
                ratio=x.ratio,
                speed=1 / x.us,
                **evidence(x, prior),
            )
        )
        prior.append(x.base)
    return {field: select(pool, 4, field) for field in ("priority", "ratio", "speed")}


async def main(dest):
    import gemm_checks as gc

    dest.mkdir(parents=True, exist_ok=False)

    def save(name, data):
        (dest / name).write_text(json.dumps(data, indent=2, allow_nan=False))

    rng = random.Random(1729)
    orders = [rng.sample(GRID, len(GRID)) for _ in range(2)]
    save("plan.json", {"orders": orders, "target": 0.8, "budget": 4, "template": PIN})
    refs = gc.prepare(512)
    for order, rounds, phase in zip(
        orders, (5, 30), ("screen", "confirm"), strict=True
    ):
        rows = []
        for p in order:
            row = await measure(p, rounds, refs)
            rows.append(row)
            save(phase + ".json", rows)
            print(phase, row["id"], flush=True)
        if phase == "screen":
            save("queue.json", rank(rows))


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))
