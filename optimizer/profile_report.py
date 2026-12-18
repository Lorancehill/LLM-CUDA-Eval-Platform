"""Reconstruct decisions without test timings before scoring the holdout."""

import json
import sys
from hashlib import sha256
from pathlib import Path
from statistics import mean, median

import profiler
from optimizer.ncu import parse
from optimizer.pilot import variant
from optimizer.profile_study import METHODS, actions, decisions, key, plan
from optimizer.report import read, validate


def same_json(a, b):
    if json.dumps(a, sort_keys=True, allow_nan=False) != json.dumps(
        b, sort_keys=True, allow_nan=False
    ):
        raise ValueError("study artifact mismatch")


def timings(root, phase, order):
    times = {}
    for p, row in zip(order, read(root / f"{phase}.json"), strict=True):
        validate(row, p, 30)
        times[p] = median(row["kernel"])
    return times


def score(choices, times):
    detail = []
    for row in choices:
        p = tuple(row["parent"])
        costs = {a: times[q] for a, q in actions(p).items()}
        oracle = min(costs.values())
        outputs = {}
        for name in METHODS:
            choice = row["choices"][name]["action"]
            outputs[name] = {
                "action": choice,
                "gain": 1 - costs[choice] / costs["keep"],
                "regret": costs[choice] / oracle - 1,
            }
        detail.append({"parent": p, "cost_us": costs, "methods": outputs})
    summary = {}
    for name in METHODS:
        rows = [r["methods"][name] for r in detail]
        summary[name] = {
            "mean_gain": mean(r["gain"] for r in rows),
            "mean_regret": mean(r["regret"] for r in rows),
            "fastest": sum(r["regret"] == 0 for r in rows),
            "slowdowns": sum(r["gain"] <= -0.03 for r in rows),
            "changed_vs_static": sum(
                r["methods"][name]["action"] != r["methods"]["static"]["action"]
                for r in detail
            ),
        }
    return {"summary": summary, "detail": detail}


def reconstruct(root, repeat=None):
    schedule = plan()
    same_json(schedule, read(root / "plan.json"))
    profiles = {}
    for p in schedule["profile"]:
        source = repeat if repeat is not None and p not in schedule["train"] else root
        metrics = parse((source / f"{key(p)}.csv").read_text())
        profiles[p] = {
            "params": p,
            "sha": sha256(variant(p).encode()).hexdigest(),
            "metrics": metrics,
            "label": profiler.classify_bottleneck(metrics)[0],
        }
        same_json(profiles[p], read(source / f"{key(p)}.json"))
    train = timings(root, "train", schedule["train"])
    choices = decisions(profiles, train)
    same_json(choices, read((repeat or root) / "choices.json"))
    return choices


def audit(root):
    choices = reconstruct(root)
    schedule = plan()
    return score(choices, timings(root, "test", schedule["test"]))


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
