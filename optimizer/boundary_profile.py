"""Collect Nsight metrics separately from the unprofiled timing sweep."""

import asyncio
import csv
import io
import sys
from hashlib import sha256
from pathlib import Path

from optimizer import actions, boundary, ncu
from optimizer.profile_study import save
from optimizer.selective_report import read, same_json


def blocks(m, n, arm):
    bm, bn, *_ = actions.TILES[arm]
    return ((m + bm - 1) // bm) * ((n + bn - 1) // bn)


def counters(raw, expected):
    result = {}
    header = None
    for row in csv.reader(io.StringIO(raw)):
        if "Metric Name" in row:
            header = row
        elif header and len(row) == len(header):
            entry = dict(zip(header, row, strict=True))
            key = entry["Metric Name"]
            if key in ncu.COUNTERS:
                if (
                    key in result
                    or entry["ID"] != "0"
                    or "matmul(" not in entry["Kernel Name"]
                ):
                    raise ValueError("bad counter launch")
                value = float(entry["Metric Value"].replace(",", ""))
                if not value.is_integer() or value <= 0:
                    raise ValueError("invalid counter")
                result[key] = int(value)
    if set(result) != set(ncu.COUNTERS) or result[ncu.COUNTERS[0]] != expected:
        raise ValueError(
            ("missing counter or unexpected block count", result, expected)
        )
    return result


async def run(root):
    import gemm_checks as gc

    plan = boundary.plan()
    same_json(plan, read(root / "plan.json"))
    config = plan["ncu"]
    target = root / "ncu"
    target.mkdir()
    m, k = config["m"], config["k"]
    results = {}
    for n in config["n"]:
        s = f"{m}x{n}x{k}"
        refs = gc.prepare(s)
        for arm in config["arms"]:
            path = target / f"{s}-{arm}.csv"
            result = await ncu.collect(None, refs, path, size=s, tile=arm)
            same_json(
                result["sha"], sha256(boundary.m.source(arm).encode()).hexdigest()
            )
            result["counters"] = counters(path.read_text(), blocks(m, n, arm))
            print(s, arm, result["counters"], flush=True)
            results[f"{s}-{arm}"] = result
            save(path.with_suffix(".json"), result)
    save(target / "summary.json", results)


if __name__ == "__main__":
    asyncio.run(run(Path(sys.argv[1])))
