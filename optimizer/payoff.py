"""Freeze cost-sensitive decisions before paired GEMM measurements."""

import asyncio
import random
from hashlib import sha256
from pathlib import Path
from statistics import median

from optimizer import feature_probe, risk, unified
from optimizer import multi as m
from optimizer.multi_report import load
from optimizer.selective_report import read, validate_cost
from optimizer.shape_run import benchmark

POLICIES = ("base", "small", "grow")
GROUPS = tuple(
    tuple(f"{a}x{b}x{k}" for d in (89, 94, 97) for a, b in [(d, l) if flip else (l, d)])
    for l in (1728, 1920)
    for k in (256, 512)
    for flip in (False, True)
)
SIZES = tuple(s for group in GROUPS for s in group)
CALLS = (10000, 100000, 500000, 1000000)


def workload(name):
    if name == "mixed":
        return {
            s: (500000 if (i // 12 + i % 3 + i // 3) % 2 else 10000)
            for i, s in enumerate(SIZES)
        }
    if name not in CALLS:
        raise ValueError("invalid workload")
    return dict.fromkeys(SIZES, name)


def incremental_cost(prior):
    def timing(p, s):
        n = risk.base(s) + (("grow",) if p == "always" else ())
        data, cost = load(prior / p, n, s, "first")
        record = read(prior / p / f"{s}-choice.json")
        if record["winner"] != m.assess(data)["winner"]:
            raise ValueError("invalid cost reference")
        return cost + validate_cost(record["seconds"])

    return validate_cost(
        median(timing("always", s) - timing("base", s) for s in risk.SIZES)
    )


class Study:
    SIZES = SIZES
    POLICIES = POLICIES

    def __init__(self, rows, cost, repeat=False):
        self.repeat = repeat
        if len(rows) != 110 or set(rows).intersection(SIZES):
            raise ValueError("invalid development cohort")
        self.cost = validate_cost(cost)
        self.pred = {s: risk.forecast(s, rows) for s in SIZES}
        if any(v["extra"] not in POLICIES[1:] for v in self.pred.values()):
            raise ValueError("unmeasured action")
        order = list(SIZES)
        random.Random(8642).shuffle(order)
        self.fixed = sorted(order, key=lambda s: -self.pred[s]["us"])[:12]

    def decisions(self, calls):
        return {
            s: v["extra"] if calls[s] * v["us"] > self.cost * 1e6 else "base"
            for s, v in self.pred.items()
        }

    def pool(self, p, s):
        if p not in POLICIES:
            raise ValueError("invalid probe")
        return risk.base(s) + (() if p == "base" else (p,))

    def schedule(self):
        for i, g in (
            reversed(list(enumerate(GROUPS))) if self.repeat else enumerate(GROUPS)
        ):
            j = i % 3
            order = POLICIES[j:] + POLICIES[:j]
            for p in order[::-1] if self.repeat else order:
                yield p, g[::-1] if self.repeat else g

    def drivers(self):
        return {8: m.program(8, SIZES, runtime=True)}

    def plan(self):
        return {
            "sizes": SIZES,
            **({"warmup": SIZES[0]} if self.repeat else {}),
            "schedule": list(self.schedule()),
            "pools": {p: [self.pool(p, s) for s in SIZES] for p in POLICIES},
            "predictions": self.pred,
            "cost_s": self.cost,
            "fixed": self.fixed,
            "calls": CALLS,
            "workloads": {str(k): workload(k) for k in (*CALLS, "mixed")},
            "net": {str(k): self.decisions(workload(k)) for k in (*CALLS, "mixed")},
            "sha": sha256(self.drivers()[8].encode()).hexdigest(),
            "primary": "Mixed workload: lower projected total than fixed 12 and no expansion in each long order. Report worst loss, all uniform workloads and small wins.",
        }


def study(paths, repeat=False):
    a, b, c, d, e = paths
    rows = feature_probe.history(a, b, c)
    for root, sizes in ((d, unified.SIZES), (e, risk.SIZES)):
        source = read(root / "summary.json")["rows"]
        rows.update({s: source[s] for s in sizes})
    return Study(rows, incremental_cost(e), repeat)


if __name__ == "__main__":
    import sys

    repeat = sys.argv[-1] == "--repeat"
    root, *paths = map(Path, sys.argv[1:-1] if repeat else sys.argv[1:])
    asyncio.run(benchmark(root, study(paths, repeat), runtime=True, warmup=repeat))
