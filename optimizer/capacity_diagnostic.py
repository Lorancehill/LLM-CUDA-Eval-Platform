"""Exploratory diagnostic only. Never adjusts the frozen validation choices."""

import csv
import sys
from pathlib import Path
from statistics import mean

from optimizer import generalization as gen
from optimizer.multi_report import ORDERS
from optimizer.selective_report import read, same_json


def zone(s, cap):
    geometry = {a: gen.g.h.geometry(s, a, cap[a]) for a in ("deep_k", "both", "grow")}
    return geometry["grow"]["waves"] == 1 and all(
        geometry[a]["waves"] > 1 for a in ("deep_k", "both")
    )


def advantage(row, s):
    def gain(t):
        return 100 * (min(t[a] for a in gen.g.risk.base(s)) / t["grow"] - 1)

    return [gain(row[o]["us"]) for o in ORDERS]


def diagnose(root, paths):
    train = gen.g.history(paths[:-1])
    cap = read(root / "run1" / "capacity.json")
    runs = gen.studies(paths, cap)
    summaries = []
    for i, run in enumerate(runs, 1):
        same_json(run.plan(), read(root / f"run{i}" / "plan.json"))
        summaries.append(read(root / f"run{i}" / "summary.json")["rows"])
    with (root / "capacity_diagnostic.csv").open(
        "x", encoding="utf-8-sig", newline=""
    ) as f:
        w = csv.writer(f)
        w.writerow(
            [
                "cohort",
                "size",
                "blocks",
                "grow_only_single_wave_among_three",
                "min_gain_pct",
                "mean_gain_pct",
                "max_gain_pct",
                "branch",
                "forecast_pct",
                "neighbors",
            ]
        )
        for s in (*train, *gen.Holdout.SIZES):
            previous = s in train
            values = (
                advantage(train[s], s)
                if previous
                else [v for r in summaries for v in advantage(r[s], s)]
            )
            pred = {} if previous else runs[0].pred["hardware"][s]
            w.writerow(
                [
                    "dev" if previous else "holdout",
                    s,
                    gen.g.h.geometry(s, "grow", cap["grow"])["blocks"],
                    zone(s, cap),
                    min(values),
                    mean(values),
                    max(values),
                    runs[0].choices["hardware"].get(s, ""),
                    pred.get("gain", ""),
                    " ".join(pred.get("near", [])),
                ]
            )


if __name__ == "__main__":
    root, *paths = map(Path, sys.argv[1:])
    diagnose(root, paths)
