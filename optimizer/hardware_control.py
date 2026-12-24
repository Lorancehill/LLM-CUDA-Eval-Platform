"""Compare identical extra CTA counts below and across a capacity boundary."""

import asyncio
import sys
from hashlib import sha256
from pathlib import Path

from optimizer import hardware as h
from optimizer import multi as m
from optimizer.multi_report import ORDERS, load
from optimizer.profile_study import save
from optimizer.selective_report import read, same_json
from optimizer.shape_run import benchmark

EDGES = {"deep_k": 3328, "both": 4160, "half_n": 4416, "small": 4416}
SIZES = tuple(f"{x}x94x512" for x in (3264, 3328, 4096, 4160, 4352, 4416))
POLICIES = ()


def schedule():
    return ()


def drivers():
    return {m.ROW_CONTROL: m.program(m.ROW_CONTROL, SIZES)}


def plan():
    return {
        "sizes": SIZES,
        "arms": m.ROW_CONTROL,
        "edges": EDGES,
        "sha": sha256(drivers()[m.ROW_CONTROL].encode()).hexdigest(),
        "test": "Post hoc: same extra 64 masked rows should cost more at M=edge than M=edge-64.",
    }


def report(root):
    same_json(plan(), read(root / "plan.json"))
    cap = read(root.parent / "capacity.json")
    load(root / "warmup", m.ROW_CONTROL, SIZES[0], "first")
    rows = {
        s: {o: m.assess(load(root, m.ROW_CONTROL, s, o)[0]) for o in ORDERS}
        for s in SIZES
    }
    comparison = {}
    for a, edge in EDGES.items():
        g = [h.geometry(f"{x}x94x512", a, cap[a]) for x in (edge - 64, edge, edge + 64)]
        if [x["waves"] for x in g] != [1, 1, 2]:
            raise ValueError("device boundary mismatch")
        comparison[a] = {}
        for o in ORDERS:
            values = []
            for r in (edge - 64, edge):
                t = rows[f"{r}x94x512"][o]["us"]
                values.append(100 * (t["rows_" + a] / t[a] - 1))
            comparison[a][o] = {"below": values[0], "across": values[1]}
    return {"rows": rows, "comparison": comparison}


if __name__ == "__main__":
    path = Path(sys.argv[1])
    asyncio.run(
        benchmark(path, sys.modules[__name__], warmup=True, reference=m.ROW_CONTROL)
    )
    save(path / "summary.json", report(path))
