"""Repeat test profiles against the original training references, without test labels."""

import asyncio
import sys
from pathlib import Path

from optimizer.ncu import collect
from optimizer.profile_report import reconstruct, timings
from optimizer.profile_study import METHODS, TEST, decisions, key, plan, save
from optimizer.report import read


def compare(first, second):
    changes = {name: [] for name in METHODS}
    for p, a, b in zip(TEST, first, second, strict=True):
        if tuple(a["parent"]) != p or tuple(b["parent"]) != p:
            raise ValueError("parent mismatch")
        for name in METHODS:
            if a["choices"][name]["action"] != b["choices"][name]["action"]:
                changes[name].append(p)
    return changes


async def main(root, dest):
    import gemm_checks as gc

    schedule = plan()
    first = reconstruct(root)
    profiles = {p: read(root / f"{key(p)}.json") for p in schedule["profile"]}
    training = timings(root, "train", schedule["train"])
    dest.mkdir(parents=True, exist_ok=False)
    refs = gc.prepare(512)
    labels = []
    for p in reversed(schedule["profile"]):
        if p not in TEST:
            continue
        new = await collect(p, refs, dest / f"{key(p)}.csv")
        if profiles[p]["sha"] != new["sha"]:
            raise ValueError("source mismatch")
        if profiles[p]["label"] != new["label"]:
            labels.append(p)
        profiles[p] = new
        save(dest / f"{key(p)}.json", new)
    second = decisions(profiles, training)
    save(dest / "choices.json", second)
    summary = {"label_changes": labels, "action_changes": compare(first, second)}
    save(dest / "stability.json", summary)
    print(summary)


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]), Path(sys.argv[2])))
