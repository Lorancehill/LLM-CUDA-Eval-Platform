"""Separate NCU validation of selected theoretical first-wave crossings."""

import asyncio
import sys
from hashlib import sha256
from pathlib import Path

from optimizer import boundary_profile as bp
from optimizer import hardware as h
from optimizer import ncu
from optimizer.hardware_report import crossings
from optimizer.profile_study import save
from optimizer.selective_report import read, same_json

ARMS = ("deep_k", "both", "half_n", "small")


async def run(root):
    import gemm_checks as gc

    cap = read(root / "capacity.json")
    same_json(cap, read(root / "plan.json")["capacity"])
    target = root / "ncu"
    target.mkdir()
    result = {}
    for a, x, y in crossings(cap):
        if a not in ARMS:
            continue
        for s in (x, y):
            path = target / f"{s}-{a}.csv"
            rec = await ncu.collect(None, gc.prepare(s), path, size=s, tile=a)
            same_json(rec["sha"], sha256(h.m.source(a).encode()).hexdigest())
            rec["counters"] = bp.counters(
                path.read_text(), h.geometry(s, a, cap[a])["blocks"]
            )
            save(path.with_suffix(".json"), rec)
            result[path.stem] = rec
            print(path.stem, rec["counters"], flush=True)
    save(target / "summary.json", result)


def audit(root):
    cap = read(root / "capacity.json")
    target = root / "ncu"
    results = read(target / "summary.json")
    for a, x, y in crossings(cap):
        if a not in ARMS:
            continue
        for s in (x, y):
            key = f"{s}-{a}"
            r = results[key]
            same_json(r, read(target / f"{key}.json"))
            same_json(
                [r["size"], r["tile"], r["sha"]],
                [s, a, sha256(h.m.source(a).encode()).hexdigest()],
            )
            raw = (target / f"{key}.csv").read_text()
            same_json(ncu.parse(raw), r["metrics"])
            same_json(
                bp.counters(raw, h.geometry(s, a, cap[a])["blocks"]), r["counters"]
            )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    asyncio.run(run(root))
    audit(root)
