"""Reverse-order fresh timing for both the original and repeated proposals."""

import asyncio
import json
import sys
from pathlib import Path

from optimizer.pilot import measure
from optimizer.profile_repeat import compare
from optimizer.profile_report import reconstruct, same_json, score, timings
from optimizer.profile_study import plan, save
from optimizer.report import read, validate


async def main(root, repeat, dest):
    import gemm_checks as gc

    first = reconstruct(root)
    second = reconstruct(root, repeat)
    same_json(compare(first, second), read(repeat / "stability.json")["action_changes"])
    dest.mkdir(parents=True, exist_ok=False)
    order = plan()["test"][::-1]
    save(dest / "order.json", order)
    refs = gc.prepare(512)
    rows = []
    for p in order:
        row = await measure(p, 30, refs)
        validate(json.loads(json.dumps(row)), p, 30)
        rows.append(row)
        print(p, flush=True)
    save(dest / "test.json", rows)
    times = timings(dest, "test", order)
    for name, choices in [("original", first), ("repeat", second)]:
        report = score(choices, times)
        save(dest / f"{name}.json", report)
        print(name, report["summary"])


if __name__ == "__main__":
    asyncio.run(main(*map(Path, sys.argv[1:])))
