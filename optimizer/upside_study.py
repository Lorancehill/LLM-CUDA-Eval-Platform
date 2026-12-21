"""Six grow probes under contention, with two reserved for disagreement."""

import asyncio
import random
import sys
from math import dist, hypot, log2
from pathlib import Path

from optimizer import guarded_risk as g
from optimizer import window_contest as wc
from optimizer.profile_study import save
from optimizer.selective_report import read, same_json
from optimizer.shape_run import benchmark

SEED = 156133
BUDGET = 6
CORE = 4
SHORT = ((66, 175), (180, 449), (480, 688))
GATE = (
    "In each of two screenings and both long orders, explore must reduce mean loss "
    "versus top six and exact uniform two-of-remaining after top four, without "
    "raising worst loss or count above 1% versus top six. Force grow throughout."
)


def sample(seed=SEED):
    rng = random.Random(seed)
    sizes = []
    for lo, hi in SHORT:
        for i in range(4):
            a = rng.randint(lo, hi)
            tiles = (a + 63) // 64
            cols = rng.randint(130 // tiles + 1, 156 // tiles)
            b = 64 * cols - rng.randrange(64)
            k = 32 * rng.randint(6, 30)
            if i % 2:
                k += rng.randrange(1, 32, 2)
            sizes.extend((f"{b}x{a}x{k}", f"{a}x{b}x{k}"))
    return tuple(sizes)


def wave_features(s, cap):
    geo = g.h.geometry(s, "grow", cap["grow"])
    return (geo["fill"], geo["tile"], log2(g.h.dimensions(s)[2]))


def estimate(rows, cap, pred):
    """Compare global hardware, local hardware and aspect-invariant local views."""
    train = {s: r for s, r in rows.items() if wc.rg.zone(s, cap)}
    if len(train) < 5 or set(rows) & set(pred):
        raise ValueError("need disjoint targets and five local neighbors")
    local = g.forecast(train, cap, "hardware", tuple(pred))
    vectors = {s: wave_features(s, cap) for s in train}
    targets = {s: g.benefit(r, s, "grow") for s, r in train.items()}
    out = {}
    for s, v in pred.items():
        x = wave_features(s, cap)
        distances = {t: dist(x, y) ** 2 for t, y in vectors.items()}
        near = sorted(train, key=lambda t: (distances[t], t))[:5]
        weights = {t: 1 / (distances[t] + 0.01) for t in near}
        wave = sum(targets[t] * weights[t] for t in near) / sum(weights.values())
        original = v["scores"]["grow"]
        hw = local[s]["scores"]["grow"]
        disagreement = hypot(max(0, hw - original), max(0, wave - original)) / 2**0.5
        out[s] = {
            "local": hw,
            "wave": wave,
            "local_near": local[s]["near"],
            "wave_near": near,
            "upside": disagreement,
            "score": v["gain"] + disagreement,
        }
    return out


def allocate(pred, estimates):
    if set(pred) != set(estimates) or len(pred) < BUDGET:
        raise ValueError("invalid estimate cohort")
    order = sorted(pred)
    random.Random(198).shuffle(order)
    order.sort(key=lambda s: -pred[s]["gain"])
    rest = sorted(order[CORE:], key=lambda s: -estimates[s]["score"])

    def choose(selected):
        return {s: "grow" if s in selected else "base" for s in pred}

    return (
        order[:CORE],
        choose(order[:BUDGET]),
        choose(order[:CORE] + rest[: BUDGET - CORE]),
    )


class Study(wc.rg.gen.Holdout):
    seed = SEED
    SIZES = sample()

    def __init__(self, rows, cap, repeat):
        super().__init__(rows, cap, repeat)
        prior = set(wc.rg.gen.Holdout.SIZES) | set(wc.rg.Boundary.SIZES)
        for c in wc.SEEDS:
            prior.update(wc.sample(c))
        if prior.intersection(self.SIZES) or not all(
            wc.rg.zone(s, cap) for s in self.SIZES
        ):
            raise ValueError("expected fresh in-window sizes")
        pred = self.pred["hardware"]
        self.estimates = estimate(rows, cap, pred)
        self.core, top, explore = allocate(pred, self.estimates)
        self.choices = {
            "hardware": top,
            "explore": explore,
            "fixed": {
                s: "grow" if i % 4 == i // 4 % 2 else "base"
                for i, s in enumerate(self.SIZES)
            },
        }

    def plan(self):
        return {
            **super().plan(),
            "budget": BUDGET,
            "core": self.core,
            "estimates": self.estimates,
            "seed": self.seed,
            "strata": SHORT,
            "primary": GATE,
            "secondary": "Report displaced choices, timing costs and exact uniform ranks.",
        }


class Replicate(Study):
    seed = SEED + 1
    SIZES = sample(seed)


def supplement(runs):
    result = []
    for r in runs:
        pure = {s: {"score": e["upside"]} for s, e in r.estimates.items()}
        result.append(allocate(r.pred["hardware"], pure)[2])
    return {"pure": result, "gate": GATE, "role": "secondary only"}


def studies(paths, cap, cls=Study):
    rows = g.history(paths[:-1])
    same_json(g.Study(rows, cap).plan(), read(paths[-1] / "plan.json"))
    if set(Study.SIZES) & set(Replicate.SIZES):
        raise ValueError("overlap")
    return [cls(rows, cap, r) for r in (False, True)]


def freeze(runs):
    return {"plans": [r.plan() for r in runs], "gate": GATE}


async def run(root, paths):
    cap = await g.h.dev.probe()
    batches = [studies(paths, cap, cls) for cls in (Study, Replicate)]
    root.mkdir(parents=True)
    folders = (root, root / "replicate")
    folders[1].mkdir()
    for path, runs in zip(folders, batches, strict=True):
        save(path / "frozen.json", freeze(runs))
    save(root / "supplement.json", supplement([b[0] for b in batches]))
    for path, runs in zip(folders, batches, strict=True):
        for i, study in enumerate(runs, 1):
            await benchmark(
                path / f"run{i}",
                study,
                runtime=True,
                warmup=True,
                verify_device=study.verify,
            )


if __name__ == "__main__":
    root, *paths = map(Path, sys.argv[1:])
    asyncio.run(run(root, paths))
