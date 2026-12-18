"""Synthetic one-token repair vs returning to the last valid template."""

import asyncio
import json
import random
import sys
import tempfile
import uuid
from hashlib import sha256
from pathlib import Path

from optimizer.pilot import measure, variant
from optimizer.policy import Trial, choose


async def probe(params):
    import async_eval as ae

    good = variant(params)
    token = "int bx = blockIdx.x, by = blockIdx.y;"
    bad = good.replace(token, token[:-1])
    if bad == good or bad.replace(token[:-1], token) != good:
        raise ValueError("fault injection")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "fault.cu").write_text("#include <cuda_runtime.h>\n" + bad)
        name = "fault-" + uuid.uuid4().hex[:12]
        cmd = ae._container(work, name, "nvcc -arch=sm_120 -c fault.cu")
        rc, _, err, timeout = await ae._docker_run(cmd, name, timeout=60)
        log = err.decode(errors="replace")
        if timeout or rc != 2 or 'expected a ";"' not in log:
            raise RuntimeError(log[-500:])
        return sha256(bad.encode()).hexdigest(), log[:500]


async def main(dest):
    import gemm_checks as gc

    dest.mkdir(parents=True, exist_ok=False)
    refs = gc.prepare(512)
    plan = []
    rng = random.Random(176)
    for k, s in ((8, 0), (32, 1), (8, 1), (32, 0)):
        m = 2 if (k == 8) == bool(s) else 4
        plan.append(
            {
                "repair": (k, s, m, 4),
                "rollback": (k, s, 8 // m, 4),
                "orders": [rng.sample(["repair", "rollback"], 2) for _ in range(3)],
            }
        )
    (dest / "plan.json").write_text(json.dumps(plan, indent=2))
    for spec in plan:
        base = await measure(spec["rollback"], 5, refs)
        fault, log = await probe(spec["repair"])
        session = base["session"]
        prev = Trial(
            "1",
            session,
            base["sha"],
            kernel=tuple(base["kernel"]),
            reference=tuple(base["reference"]),
            shared="True",
        )
        last = Trial("2", session, fault, error="compile", repair="local_syntax_fix")
        d = choose([prev, last])
        if d["action"] != "local_syntax_fix" or d["best"] != "1":
            raise ValueError(d)
        windows = []
        for order in spec["orders"]:
            windows.append({key: await measure(spec[key], 30, refs) for key in order})
        (dest / f"{session}.json").write_text(
            json.dumps(
                {"base": base, "diagnostic": log, "decision": d, "windows": windows},
                indent=2,
            )
        )
        print(session, flush=True)


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))
