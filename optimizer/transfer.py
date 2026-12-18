"""A fixed-history veto on unseen GEMM sizes. Save proposals before benchmark labels."""

import asyncio
import json
import random
import sys
from hashlib import sha256
from pathlib import Path

from optimizer.ncu import collect
from optimizer.pilot import measure
from optimizer.profile_report import reconstruct, timings
from optimizer.profile_study import TRAIN, actions, key, plan, predict, save
from optimizer.report import read, validate

SIZES = (256, 1024, "513x385x257")
PARENTS = [(bk, s, 4, 4) for bk in (12, 24) for s in (0, 1)]
THRESHOLD = 0.03


def schedule():
    rng = random.Random(121801)
    profiles = [(size, p) for size in SIZES for p in PARENTS]
    tiles = sorted({t for p in PARENTS for t in actions(p).values()})
    runs = [(size, t) for size in SIZES for t in tiles]
    rng.shuffle(profiles)
    rng.shuffle(runs)
    return {
        "profiles": profiles,
        "forward": runs,
        "reverse": runs[::-1],
        "threshold": THRESHOLD,
        "history": TRAIN,
    }


def propose(p, profile, history, costs):
    # Nearest hardware neighbor proposes. Both training BKs with the same
    # lane mapping must support the change, independent of query timings.
    prediction = predict(p, {**history, p: profile}, costs, "ncu")
    a = prediction["action"]
    gains = [1 - costs[actions(q)[a]] / costs[q] for q in TRAIN if q[1] == p[1]]
    passed = min(gains) >= THRESHOLD
    return {
        "ncu": a,
        "guarded": a if passed else "keep",
        "static": predict(p, {**history, p: profile}, costs, "static")["action"],
        "fixed": "grow",
        "keep": "keep",
        "support": gains,
        "neighbor": prediction["neighbor"],
        "predicted": prediction["predicted_gains"][a],
    }


def history_from(old):
    reconstruct(old)
    return {p: read(old / f"{key(p)}.json") for p in TRAIN}, timings(
        old, "train", plan()["train"]
    )


def name(size, p):
    return f"{size}-{key(p)}"


async def run(old, root):
    import async_eval as ae
    import gemm_checks as gc

    history, costs = history_from(old)
    root.mkdir(parents=True, exist_ok=False)
    order = schedule()
    save(root / "plan.json", order)
    save(
        root / "env.json",
        {
            "environment": ae.collect_env_snapshot(),
            "git": ae._git_snapshot(),
            "source": {
                p.name: sha256(p.read_bytes()).hexdigest()
                for p in Path(__file__).parent.glob("*.py")
            },
        },
    )
    refs = {size: gc.prepare(size) for size in SIZES}
    choices = {}
    for size, p in order["profiles"]:
        stem = name(size, p)
        profile = await collect(p, refs[size], root / f"{stem}.csv", size=size)
        save(root / f"{stem}.json", profile)
        choices[stem] = propose(p, profile, history, costs)
        print("profile", stem, flush=True)
    save(root / "choices.json", choices)
    for phase in ("forward", "reverse"):
        (root / phase).mkdir()
        for size, p in order[phase]:
            row = await measure(p, 30, refs[size], size=size)
            validate(json.loads(json.dumps(row)), p, 30)
            save(root / phase / f"{name(size, p)}.json", row)
            print(phase, size, p, flush=True)


if __name__ == "__main__":
    asyncio.run(run(*map(Path, sys.argv[1:])))
