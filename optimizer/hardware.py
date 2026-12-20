"""Per-arm tile and residency features for frozen, cost-matched GEMM rankings."""

import asyncio
import random
import sys
from hashlib import sha256
from math import ceil, log2
from pathlib import Path
from statistics import mean

from gemm_shape import dimensions
from optimizer import device_tiles as dev
from optimizer import feature_probe, unified
from optimizer import multi as m
from optimizer.multi_report import ORDERS
from optimizer.profile_study import save
from optimizer.selective_report import read, same_json
from optimizer.shape_run import benchmark

MS = (
    1472,
    1536,
    1600,
    1792,
    1856,
    2048,
    2112,
    2176,
    2304,
    2560,
    3072,
    3200,
    3264,
    3328,
    3392,
    3456,
    4032,
    4160,
    4224,
    4352,
    4416,
    4480,
    4544,
    4608,
)
SIZES = tuple(f"{r}x94x512" for r in MS)
POLICIES = ("direction", "tile", "hardware")
MODELS = ("tile", "legacy", "hardware")


def history(paths):
    a, b, c, *others = paths
    if len(others) != 4:
        raise ValueError("expected seven historical directories")
    rows = feature_probe.history(a, b, c)
    for p in others:
        data = read(p / "summary.json")["rows"]
        if set(data) & set(rows):
            raise ValueError("duplicate development shape")
        rows.update(data)
    for s, r in read(others[-1] / "audit.json")["recheck"].items():
        rows.setdefault(s, r)
    if len(rows) != 174 or set(rows) & set(SIZES):
        raise ValueError("invalid cohort")
    return rows


def geometry(s, a, cap):
    x, y, k = dimensions(s)
    bm, bn, bk, threads = dev.layout(a)
    blocks = ceil(x / bm) * ceil(y / bn)
    slots = cap["sms"] * cap["blocks_per_sm"]
    return {
        "blocks": blocks,
        "slots": slots,
        "waves": ceil(blocks / slots),
        "tile": x * y * k / (blocks * bm * bn * ceil(k / bk) * bk),
        "fill": blocks / (slots * ceil(blocks / slots)),
        "occupancy_limit": threads * cap["blocks_per_sm"] / cap["max_threads_per_sm"],
    }


def vector(s, hardware, mode):
    x = list(map(log2, dimensions(s)))
    for a in m.ARMS:
        g = geometry(s, a, hardware[a])
        x.append(g["tile"])
        if mode == "hardware":
            x.extend(
                [g["fill"], g["occupancy_limit"] * min(g["blocks"] / g["slots"], 1)]
            )
        elif mode == "legacy":
            ratio = g["blocks"] / 130
            x.extend([ratio / ceil(ratio), 0.5 * min(ratio, 1)])
        elif mode != "tile":
            raise ValueError("unknown model")
    return x


def predict(rows, hardware, mode):
    train = {s: vector(s, hardware, mode) for s in rows}
    targets = {}
    for s, row in rows.items():

        def normalize(t):
            best = min(t[a] for a in m.ARMS)
            return {a: t[a] / best - 1 for a in m.ARMS}

        labels = [normalize(row[o]["us"]) for o in ORDERS]
        targets[s] = {a: mean(l[a] for l in labels) for a in m.ARMS}
    out = {}
    for s in SIZES:
        x = vector(s, hardware, mode)
        dist = {
            t: sum((a - b) ** 2 for a, b in zip(x, y, strict=True))
            for t, y in train.items()
        }
        near = sorted(train, key=lambda t: (dist[t], t))[:5]
        w = {t: 1 / (dist[t] + 0.01) for t in near}
        scores = {
            a: sum(w[t] * targets[t][a] for t in near) / sum(w.values()) for a in m.ARMS
        }
        out[s] = {
            "neighbors": near,
            "scores": scores,
            "ranking": sorted(m.ARMS, key=scores.get),
        }
    return out


class Study:
    SIZES = SIZES
    POLICIES = POLICIES

    def __init__(self, rows, hardware):
        self.hardware = hardware
        self.models = {mode: predict(rows, hardware, mode) for mode in MODELS}

    def pool(self, p, s):
        if p == "direction":
            return unified.pool(p, s)
        return tuple(sorted(self.models[p][s]["ranking"][:3], key=m.ARMS.index))

    def schedule(self):
        seq = list(SIZES)
        random.Random(174).shuffle(seq)
        for j in range(6):
            i = j % 3
            for p in POLICIES[i:] + POLICIES[:i]:
                groups = {}
                for s in seq[4 * j : 4 * j + 4]:
                    groups.setdefault(self.pool(p, s), []).append(s)
                for g in groups.values():
                    yield p, g

    def drivers(self):
        return {8: dev.program(SIZES)}

    async def verify(self, w, root):
        cap = await dev.read_device(w)
        same_json(self.hardware, cap)
        save(root / "capacity.json", cap)

    def plan(self):
        return {
            "sizes": SIZES,
            "capacity": self.hardware,
            "models": self.models,
            "schedule": list(self.schedule()),
            "pools": {p: [self.pool(p, s) for s in SIZES] for p in POLICIES},
            "sha": sha256(self.drivers()[8].encode()).hexdigest(),
            "calls": [10000, 500000],
            "primary": "Hardware shortlist must have strictly lower mean loss after screening than tile and direction in each order, and worst loss <= 2% in each order.",
            "secondary": "Compare predicted top-1 and coverage to legacy 130-slot and tile models. Inspect adjacent M pairs crossing a residency threshold.",
        }


async def run(root, paths):
    study = Study(history(paths), await dev.probe())
    await benchmark(root, study, runtime=True, warmup=True, verify_device=study.verify)


if __name__ == "__main__":
    root, *paths = map(Path, sys.argv[1:])
    asyncio.run(run(root, paths))
