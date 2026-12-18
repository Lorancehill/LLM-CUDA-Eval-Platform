"""Compare one-step proposals before opening held-out timing labels."""

import asyncio
import json
import random
import sys
from hashlib import sha256
from math import log2
from pathlib import Path
from statistics import median

import profiler
from optimizer.ncu import BANK, WAVES, collect
from optimizer.pilot import PROFILE_GRID, measure
from optimizer.report import validate

TRAIN = [(k, s, 4, 4) for k in (8, 32) for s in (0, 1)]
TEST = [p for p in PROFILE_GRID if p[2] == 4]
METHODS = ("fixed", "static", "ncu", "combined")


def actions(p):
    k, s, _, _ = p
    return {"keep": p, "grow": (k, s, 8, 4), "remap": (k, 1 - s, 4, 4)}


def features(p, metrics, method):
    src = [log2(p[0]), p[1]]
    hw = [metrics[name] / 100 for name in profiler.METRICS[1:]] + [
        metrics[BANK] / metrics[WAVES]
    ]
    return {"static": src, "ncu": hw, "combined": src + hw}[method]


def predict(p, profiles, training, method):
    if method == "fixed":
        return {"action": "grow"}

    def vector(q):
        return features(q, profiles[q]["metrics"], method)

    rows = [vector(q) for q in TRAIN]
    scales = [max(max(col) - min(col), 0.05) for col in zip(*rows, strict=True)]
    query = vector(p)

    def distance(q):
        return sum(
            ((a - b) / s) ** 2 for a, b, s in zip(query, vector(q), scales, strict=True)
        )

    nearest = min(TRAIN, key=distance)
    gains = {
        a: 1 - training[t] / training[nearest] for a, t in actions(nearest).items()
    }
    winner = max(gains, key=gains.get)
    return {
        "action": winner if gains[winner] >= 0.03 else "keep",
        "neighbor": nearest,
        "predicted_gains": gains,
        "distance_sq": distance(nearest),
    }


def decisions(profiles, training):
    return [
        {
            "parent": p,
            "choices": {m: predict(p, profiles, training, m) for m in METHODS},
        }
        for p in TEST
    ]


def plan():
    rng = random.Random(68121)

    def order(items):
        return rng.sample(items, len(items))

    return {
        "profile": order(TRAIN + TEST),
        "train": order(sorted({t for p in TRAIN for t in actions(p).values()})),
        "test": order(PROFILE_GRID),
        "methods": METHODS,
        "threshold": 0.03,
    }


def save(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)


def key(p):
    return "-".join(map(str, p))


async def main(root):
    import async_eval as ae
    import gemm_checks as gc

    root.mkdir(parents=True, exist_ok=False)
    schedule = plan()
    save(root / "plan.json", schedule)
    save(
        root / "env.json",
        {
            "git": ae._git_snapshot(),
            "environment": ae.collect_env_snapshot(),
            "files": {
                p.name: sha256(p.read_bytes()).hexdigest()
                for p in Path(__file__).parent.glob("*.py")
            },
        },
    )
    refs = gc.prepare(512)
    profiles = {}
    for p in schedule["profile"]:
        profile = await collect(p, refs, root / f"{key(p)}.csv")
        profiles[p] = profile
        save(root / f"{key(p)}.json", profile)
        print("profile", p, profile["label"], flush=True)
    training = {}
    for phase in ("train", "test"):
        if phase == "test":
            save(root / "choices.json", decisions(profiles, training))
        rows = []
        for p in schedule[phase]:
            row = await measure(p, 30, refs)
            validate(json.loads(json.dumps(row)), p, 30)
            if phase == "train":
                training[p] = median(row["kernel"])
            rows.append(row)
            print(phase, p, flush=True)
        save(root / f"{phase}.json", rows)


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))
