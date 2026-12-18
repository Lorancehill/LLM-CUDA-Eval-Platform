"""Exploratory queue allocation within arm and attempt. No rollout assumptions."""

import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

from optimizer.forecast import MODES, SQL, inputs, predict
from optimizer.profile_study import save
from optimizer.report import read


def allocate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["arm"], row["step"]].append(row)
    result = {}
    for rule in ("random", "slowest", *MODES):
        hits = benefit = budget = 0
        details = []
        for (arm, step), pool in sorted(groups.items()):
            count = len(pool) // 4
            if count == 0:
                raise ValueError("undersized queue")
            ranked = (
                pool
                if rule == "random"
                else sorted(pool, key=lambda r: (-r[rule], r["id"]))[:count]
            )
            caught = mean(r["hit"] for r in ranked) * count
            gain = mean(r["reward"] for r in ranked) * count
            hits += caught
            benefit += gain
            budget += count
            details.append(
                {
                    "arm": arm,
                    "step": step,
                    "size": len(pool),
                    "selected": count,
                    "hits": caught,
                    "ids": [] if rule == "random" else [r["id"] for r in ranked],
                }
            )
        result[rule] = {
            "budget": budget,
            "hits": hits,
            "precision": hits / budget,
            "credited_gain": benefit / budget,
            "groups": details,
        }
    return result


def evaluate(path):
    models = read(path / "forecast/models.json")
    db = sqlite3.connect(
        (path / "trajectories.sqlite").resolve().as_uri() + "?mode=ro", uri=True
    )
    db.row_factory = sqlite3.Row
    try:
        rows = [r for r in db.execute(SQL) if r["split"] == "test"]
    finally:
        db.close()
    records = []
    for r in rows:
        scores = {m: float(predict(models[m], [inputs(r, m)])[0]) for m in MODES}
        records.append(
            dict(
                id=r["id"],
                step=r["step"],
                arm=r["arm"],
                hit=r["hit"],
                reward=r["reward"],
                slowest=r["us"],
                **scores,
            )
        )
    return allocate(records)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    result = evaluate(root)
    save(root / "ranking.json", result)
    print(
        json.dumps(
            {
                k: [v["budget"], v["hits"], v["precision"], v["credited_gain"]]
                for k, v in result.items()
            }
        )
    )
