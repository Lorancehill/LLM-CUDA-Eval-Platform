"""Two independent screenings on a seeded, unfiltered, paired shape cohort."""

import asyncio
import random
import sys
from pathlib import Path

from optimizer import guarded_risk as g
from optimizer.profile_study import save
from optimizer.selective_report import read, same_json
from optimizer.shape_run import benchmark

SEED = 949198
STRATA = ((40, 175, 1400, 4500), (180, 449, 980, 2112), (480, 767, 770, 1152))


def sample():
    rng = random.Random(SEED)
    sizes = []
    for lo, hi, start, end in STRATA:
        for i in range(4):
            a, b = rng.randint(lo, hi), rng.randint(start, end)
            k = rng.randint(6, 30) * 32
            if i % 2:
                k += rng.randrange(1, 32, 2)
            sizes.extend([f"{b}x{a}x{k}", f"{a}x{b}x{k}"])
    return tuple(sizes)


class Holdout(g.Study):
    SIZES = sample()

    def __init__(self, rows, cap, repeat):
        if (
            set(self.SIZES) & (set(rows) | set(g.SIZES) | {"4096x94x512"})
            or len(set(self.SIZES)) != 24
        ):
            raise ValueError("overlapping validation cohort")
        self.repeat = repeat
        super().__init__(rows, cap)
        # Simple control: give one extra to the narrow-column orientation per pair.
        self.choices["rule"] = {}
        for s in self.SIZES:
            m, n, _ = g.h.dimensions(s)
            self.choices["rule"][s] = (
                "base" if m < n else ("small" if n <= 96 else "grow")
            )

    def schedule(self):
        jobs = []
        for i in range(6):
            group = self.SIZES[8 * (i // 2) + i % 2 : 8 * (i // 2 + 1) : 2]
            j = i % 3
            for p in self.POLICIES[j:] + self.POLICIES[:j]:
                jobs.append((p, group))
        return [(p, s[::-1]) for p, s in jobs[::-1]] if self.repeat else jobs

    def plan(self):
        return {**super().plan(), "repeat": self.repeat, "seed": SEED, "strata": STRATA}


def studies(paths, cap):
    rows = g.history(paths[:-1])
    same_json(g.Study(rows, cap).plan(), read(paths[-1] / "plan.json"))
    return [Holdout(rows, cap, r) for r in (False, True)]


async def run(root, paths):
    runs = studies(paths, await g.h.dev.probe())
    root.mkdir(parents=True)
    save(
        root / "frozen.json",
        {
            "plans": [s.plan() for s in runs],
            "gate": "Both screenings must pass the original gate independently. No retuning.",
        },
    )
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
