"""Paired sensitivity to session composition and initial order with frozen models."""

import random
import sys
from functools import partial
from pathlib import Path
from statistics import median

import numpy as np

from optimizer.marginal_study import load_splits, priority
from optimizer.profile_study import save
from optimizer.report import read
from optimizer.schedule_study import TrialCost, checkpoints, simulate


def resample(batch, forecasts, arms, rng):
    copy = {}
    predictions = {}
    for arm in ("B", "C"):
        pool = sorted(s for s in batch if arms[s] == arm)
        for i, s in enumerate(rng.choices(pool, k=len(pool))):
            alias = f"{arm}-{i}"
            copy[alias] = batch[s]
            for step in (2, 3):
                predictions[alias, step] = forecasts[s, step]
    if len(copy) != len(batch):
        raise ValueError("unknown arm")
    return copy, predictions


def sensitivity(batch, forecasts, arms, draws=500):
    rng = random.Random(121807)
    results = {rule: [] for rule in ("prob", "gain", "bonus_half")}
    for _ in range(draws):
        sampled, predictions = resample(batch, forecasts, arms, rng)
        seed = rng.randrange(2**32)
        baseline = checkpoints(sampled, simulate(sampled, "fifo", seed))["0.5"]["ratio"]
        for rule, deltas in results.items():
            rank = partial(priority, rule, forecasts=predictions)
            trace = simulate(sampled, "fifo", seed, rank=rank)
            deltas.append(checkpoints(sampled, trace)["0.5"]["ratio"] - baseline)
    return {k: np.quantile(v, [0.025, 0.5, 0.975]).tolist() for k, v in results.items()}


def main(live, training, archive, root):
    arms = dict(read(live / "plan.json")["order"])
    med = median(x.cost for x in load_splits(training, archive)["train"])
    report = {}
    for key in ("live", "disjoint", "historical"):
        batch = {
            s: [TrialCost(**x) for x in rows]
            for s, rows in read(root / f"{key}_inputs.json").items()
        }
        preds = {
            (x["session"], x["step"]): x for x in read(root / f"{key}_forecasts.json")
        }
        if key == "historical":
            arms = {s: s.split("-")[1] for s in batch}
        report[key] = {
            "median_cost_mae": float(
                np.mean(
                    [abs(t.seconds - med) for rows in batch.values() for t in rows[1:]]
                )
            ),
            "deltas": sensitivity(batch, preds, arms),
        }
    save(root / "resample.json", report)
    print(report)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
