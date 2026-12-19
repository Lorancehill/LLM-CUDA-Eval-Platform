"""Rebuild decisions from training data alone, then evaluate both measurement orders."""

import json
from math import isfinite, prod
from pathlib import Path
from statistics import mean, median

from gemm_shape import dimensions
from optimizer import interaction
from optimizer.action_run import digest, experiment_plan, shapes
from optimizer.actions import RULES, TEST, decide, plan
from optimizer.profile_report import same_json
from optimizer.report import read


def load(root, phase, *, suite="main"):
    rows = {}
    schedule = experiment_plan(suite)
    for size, a in schedule[phase]:
        path = root / phase / f"{size}-{a}.json"
        r = read(path)
        expected = max(2, min(50, int(50 * 512**3 / prod(dimensions(size)))))
        same_json(
            [
                r[k]
                for k in ("size", "action", "phase", "sha", "guard", "errors", "calls")
            ],
            [size, a, phase, digest(a, suite=suite), "pass", [0] * 5, expected],
        )
        for key in ("kernel", "reference"):
            if len(r[key]) != (5 if phase == "probe" else 30) or any(
                type(t) not in (int, float) or not isfinite(t) or t <= 0 for t in r[key]
            ):
                raise ValueError(path)
        rows.setdefault(size, {})[a] = median(r["kernel"])
    return rows


def evaluate(times, decisions):
    result = {}
    for rule in (*RULES, "oracle"):
        detail = {}
        for s in TEST:
            t = times[s]
            winner = min(t, key=t.get)
            choice = winner if rule == "oracle" else decisions[s]["choices"][rule]
            detail[s] = {
                "action": choice,
                "us": t[choice],
                "best": winner,
                "gain": 1 - t[choice] / t["keep"],
                "regret": t[choice] / t[winner] - 1,
            }
        values = list(detail.values())
        result[rule] = {
            "mean_gain": mean(r["gain"] for r in values),
            "mean_regret": mean(r["regret"] for r in values),
            "fastest": sum(r["action"] == r["best"] for r in values),
            "wins": sum(r["gain"] >= 0.03 for r in values),
            "losses": sum(r["gain"] <= -0.03 for r in values),
            "detail": detail,
        }
    return result


def audit(root):
    same_json(plan(), read(root / "plan.json"))
    train = load(root, "train")
    decisions = {s: decide(s, train) for s in TEST}
    same_json(decisions, read(root / "decisions.json"))
    return {
        phase: evaluate(load(root, phase), decisions) for phase in ("test", "reverse")
    }


def factorial_report(root, *, suite="factorial"):
    schedule = experiment_plan(suite)
    same_json(schedule, read(root / "plan.json"))
    report = {}
    for phase in ("test", "reverse"):
        times = load(root, phase, suite=suite)
        detail = {}
        for s in shapes(suite):
            t = times[s]
            choice = schedule["choices"][s]
            single = min(t["grow"], t["deep_k"])
            detail[s] = {
                "us": t,
                "choice": choice,
                "fastest": min(t, key=t.get),
                "gain": {a: 1 - t[a] / t["keep"] for a in interaction.ACTIONS},
                "vs_deep": 1 - t[choice] / t["deep_k"],
                "policy_gain": 1 - t[choice] / t["keep"],
                "both_vs_single": 1 - t["both"] / single,
                "interaction_us": t["both"] - t["grow"] - t["deep_k"] + t["keep"],
            }
        report[phase] = {
            "detail": detail,
            "vs_deep": mean(v["vs_deep"] for v in detail.values()),
            "fastest": sum(v["choice"] == v["fastest"] for v in detail.values()),
            "policy_gain": mean(v["policy_gain"] for v in detail.values()),
            "mean_gain": {
                a: mean(v["gain"][a] for v in detail.values())
                for a in interaction.ACTIONS
            },
        }
    return report


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument(
        "--suite", choices=("main", "factorial", "holdout"), default="main"
    )
    args = cli.parse_args()
    report = (
        audit(args.root)
        if args.suite == "main"
        else factorial_report(args.root, suite=args.suite)
    )
    print(json.dumps(report, indent=2, allow_nan=False))
