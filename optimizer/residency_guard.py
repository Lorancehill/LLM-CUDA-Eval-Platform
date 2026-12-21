"""Prospective paired stress test around the 5060 Laptop residency boundary."""

import asyncio
import random
import sys
from pathlib import Path

from optimizer import generalization as gen
from optimizer import guarded_risk as g
from optimizer.capacity_diagnostic import zone
from optimizer.profile_study import save
from optimizer.selective_report import read, same_json
from optimizer.shape_run import benchmark

SEED = 156130
BANDS = ((106, 130), (131, 156), (157, 182))
SHORT = ((66, 96), (200, 315), (322, 440), (480, 575))
GATE = (
    "Primary: window. Secondary: paired. In both runs and both orders require "
    "lower mean loss than hardware and fixed, worst no higher than hardware, "
    "and fewer >1% losses than base. No pooling to rescue failed runs."
)


def sample():
    rng = random.Random(SEED)
    sizes = []
    for j, (lo, hi) in enumerate(BANDS):
        for i, bounds in enumerate(SHORT):
            a = rng.randint(*bounds)
            tiles = (a + 63) // 64
            cols = rng.randint((lo + tiles - 1) // tiles, hi // tiles)
            b = 64 * cols - rng.randrange(64)
            k = 32 * rng.randint(6, 30)
            if (i + j) % 2:
                k += rng.randrange(1, 32, 2)
            sizes.extend((f"{b}x{a}x{k}", f"{a}x{b}x{k}"))
    return tuple(sizes)


def allocate(pred, cap, budget=g.BUDGET):
    if not 0 <= budget <= len(pred) or budget % 2:
        raise ValueError("paired allocation requires an even feasible budget")
    order = sorted(pred)
    random.Random(198).shuffle(order)
    windows = {s for s in order if zone(s, cap)}
    ranked = sorted(order, key=lambda s: (s not in windows, -pred[s]["gain"]))
    chosen = set(ranked[:budget])
    window = {
        s: ("grow" if s in windows else v["extra"]) if s in chosen else "base"
        for s, v in pred.items()
    }
    pairs = []
    for s in order:
        m, n, k = g.h.dimensions(s)
        twin = f"{n}x{m}x{k}"
        if twin not in pred or m == n:
            raise ValueError("expected disjoint M/N pairs")
        if m > n:
            pairs.append((s, twin))
    pairs.sort(key=lambda pair: -sum(pred[s]["gain"] for s in pair))
    chosen = {s for pair in pairs[: budget // 2] for s in pair}
    paired = {s: v["extra"] if s in chosen else "base" for s, v in pred.items()}
    return {"window": window, "paired": paired}


class Boundary(gen.Holdout):
    SIZES = sample()

    def __init__(self, rows, cap, repeat):
        if set(self.SIZES) & set(gen.Holdout.SIZES):
            raise ValueError("previous holdout reused")
        super().__init__(rows, cap, repeat)
        if {s for s in self.SIZES if zone(s, cap)} != set(self.SIZES[8:16]):
            raise ValueError("unexpected device capacity window")
        self.choices.update(allocate(self.pred["hardware"], cap))

    def plan(self):
        return {
            **super().plan(),
            "seed": SEED,
            "strata": BANDS,
            "short": SHORT,
            "primary": GATE,
            "secondary": "Compare displaced choices, coverage, selection and tuning costs.",
        }


def studies(paths, cap):
    rows = g.history(paths[:-1])
    same_json(g.Study(rows, cap).plan(), read(paths[-1] / "plan.json"))
    return [Boundary(rows, cap, r) for r in (False, True)]


def freeze(runs):
    return {"plans": [s.plan() for s in runs], "gate": GATE}


async def run(root, paths):
    runs = studies(paths, await g.h.dev.probe())
    root.mkdir(parents=True)
    save(root / "frozen.json", freeze(runs))
    for i, study in enumerate(runs, 1):
        await benchmark(
            root / f"run{i}",
            study,
            runtime=True,
            warmup=True,
            verify_device=study.verify,
        )


if __name__ == "__main__":
    root, *paths = map(Path, sys.argv[1:])
    asyncio.run(run(root, paths))
