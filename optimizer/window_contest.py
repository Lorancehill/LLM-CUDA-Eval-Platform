"""Freeze both cohorts before any measurements and reverse the second pass."""

import asyncio
import random
import sys
from pathlib import Path

from optimizer import residency_guard as rg
from optimizer.profile_study import save
from optimizer.selective_report import read, same_json
from optimizer.shape_run import benchmark

SEEDS = {"random": 156131, "pressure": 156132}
ORDER = (("random", 1), ("pressure", 1), ("pressure", 2), ("random", 2))
GATE = (
    "Evaluate cohorts separately. Retain the original window gate in each of four readings. "
    "Ranking ablation: force grow on both sides. In every reading require window_grow "
    "mean loss strictly below the exact uniform expectation with window priority. "
    "Also compare uniform without priority. No outcome-based exclusions."
)


def sample(cohort):
    rng = random.Random(SEEDS[cohort])
    sizes = []
    for j in range(3):
        for i in range(4):
            if cohort == "random":
                lo, hi, start, end = rg.gen.STRATA[j]
                a, b = rng.randint(lo, hi), rng.randint(start, end)
            else:
                a = rng.randint(*rg.SHORT[i])
                tiles = (a + 63) // 64
                # Two in-window pairs per short-edge class, plus one control.
                band = (0 if i % 2 == 0 else 2) if j == i % 3 else 1
                lo, hi = rg.BANDS[band]
                cols = rng.randint((lo + tiles - 1) // tiles, hi // tiles)
                b = cols * 64 - rng.randrange(64)
            k = rng.randint(6, 30) * 32
            if (i + j) % 2:
                k += rng.randrange(1, 32, 2)
            sizes.extend((f"{b}x{a}x{k}", f"{a}x{b}x{k}"))
    return tuple(sizes)


class Contest(rg.gen.Holdout):
    def __init__(self, rows, cap, repeat, cohort):
        self.cohort = cohort
        self.SIZES = sample(cohort)
        if set(self.SIZES) & (set(rg.gen.Holdout.SIZES) | set(rg.Boundary.SIZES)):
            raise ValueError("reused holdout")
        super().__init__(rows, cap, repeat)
        self.inside = tuple(s for s in self.SIZES if rg.zone(s, cap))
        if cohort == "pressure" and len(self.inside) != 16:
            raise ValueError("pressure requires sixteen eligible shapes")
        self.choices.update(rg.allocate(self.pred["hardware"], cap))
        self.choices["window_grow"] = {
            s: "base" if p == "base" else "grow"
            for s, p in self.choices["window"].items()
        }

    def plan(self):
        return {
            **super().plan(),
            "seed": SEEDS[self.cohort],
            "cohort": self.cohort,
            "inside": self.inside,
            "strata": rg.gen.STRATA if self.cohort == "random" else rg.BANDS,
            "primary": rg.GATE,
            "secondary": GATE,
        }


def studies(paths, cap):
    rows = rg.g.history(paths[:-1])
    same_json(rg.g.Study(rows, cap).plan(), read(paths[-1] / "plan.json"))
    if set(sample("random")) & set(sample("pressure")):
        raise ValueError("overlapping cohorts")
    return {(c, i): Contest(rows, cap, i == 2, c) for c, i in ORDER}


def freeze(runs):
    return {"order": ORDER, "plans": [runs[k].plan() for k in ORDER], "gate": GATE}


async def run(root, paths):
    runs = studies(paths, await rg.g.h.dev.probe())
    root.mkdir(parents=True)
    save(root / "frozen.json", freeze(runs))
    for (c, i), study in runs.items():
        await benchmark(
            root / c / f"run{i}",
            study,
            runtime=True,
            warmup=True,
            verify_device=study.verify,
        )


if __name__ == "__main__":
    root, *paths = map(Path, sys.argv[1:])
    asyncio.run(run(root, paths))
