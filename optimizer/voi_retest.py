"""Repeat outcome measurements without refreshing any policy inputs."""

import asyncio
import tempfile
from pathlib import Path

from optimizer import voi
from optimizer.budget_run import docker
from optimizer.deployment_report import references
from optimizer.loop_run import batch
from optimizer.voi_report import METHODS, passed, read, report, same_json, save, score


async def run(previous, root):
    import gemm_checks as gc

    original = report(previous, root)
    same_json(original, read(root / "summary.json"))
    out = root / "audit"
    out.mkdir(exist_ok=False)
    save(out / "plan.json", voi.dep.plan(voi.SIZES))
    with tempfile.TemporaryDirectory() as tmp:
        w = Path(tmp)
        (w / "driver.cu").write_text(voi.dep.program(voi.SIZES))
        await docker(w, "nvcc -O3 -arch=sm_120 driver.cu -lcublas -o compare")
        for i, s in enumerate(voi.SIZES):
            refs = gc.prepare(s)
            gc.write_inputs(w / f"{s}.bin", s)
            phases = ("forward", "reverse") if i % 2 == 0 else ("reverse", "forward")
            results = await batch(w, s, refs, {p: p for p in phases}, sizes=voi.SIZES)
            for p, row in results.items():
                save(out / f"{s}-{p}.json", row)
            if (i + 1) % 4 == 0:
                print(i + 1, flush=True)
    rows = original["detail"]
    for s, t in rows.items():
        t["ref"] = references(out, s)
    summary = {str(n): {m: score(rows, m, n) for m in METHODS} for n in voi.HORIZONS}
    save(
        out / "summary.json",
        {
            "passed": passed(summary[str(voi.PRIMARY)]),
            "summary": summary,
            "detail": rows,
        },
    )


if __name__ == "__main__":
    import sys

    asyncio.run(run(*map(Path, sys.argv[1:])))
