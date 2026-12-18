"""Rebuild all profile-only decisions before reading either timing pass."""

import json
import sys
from hashlib import sha256
from pathlib import Path
from statistics import mean, median

import profiler
from optimizer.ncu import parse
from optimizer.pilot import variant
from optimizer.profile_report import same_json
from optimizer.profile_study import actions
from optimizer.report import read, validate
from optimizer.transfer import THRESHOLD, history_from, name, propose, schedule

RULES = ("keep", "fixed", "static", "ncu", "guarded")


def recover(old, root):
    history, costs = history_from(old)
    same_json(schedule(), read(root / "plan.json"))
    choices = {}
    for size, p in schedule()["profiles"]:
        stem = name(size, p)
        metrics = parse((root / f"{stem}.csv").read_text())
        profile = {
            "size": size,
            "params": p,
            "sha": sha256(variant(p).encode()).hexdigest(),
            "metrics": metrics,
            "label": profiler.classify_bottleneck(metrics)[0],
        }
        same_json(profile, read(root / f"{stem}.json"))
        choices[stem] = propose(p, profile, history, costs)
    same_json(choices, read(root / "choices.json"))
    return choices


def load_times(root, phase):
    times = {}
    for size, p in schedule()[phase]:
        row = read(root / phase / f"{name(size, p)}.json")
        same_json(row["size"], size)
        validate(row, p, 30)
        times[size, p] = median(row["kernel"])
    return times


def screen(choice, times):
    """Separate exploratory arm with an extra measurement for disputed edits."""
    a = choice["ncu"]
    if a == choice["guarded"]:
        return a
    return a if 1 - times[a] / times["keep"] >= THRESHOLD else "keep"


def summarize(rows):
    return {
        "mean_gain": mean(r["gain"] for r in rows),
        "mean_regret": mean(r["regret"] for r in rows),
        "losses": sum(r["gain"] <= -THRESHOLD for r in rows),
        "wins": sum(r["gain"] >= THRESHOLD for r in rows),
        "edits": sum(r["action"] != "keep" for r in rows),
    }


def evaluate(choices, forward, reverse):
    detail = {}
    for size, p in schedule()["profiles"]:
        stem = name(size, p)
        choice = choices[stem]
        selected = {key: choice[key] for key in RULES}
        # Exploratory controls added after observing mapping-dependent vetoes.
        selected["mapping_grow"] = "grow" if p[1] else "keep"
        selected["mapping_remap"] = "remap" if p[1] else "keep"
        item = {}
        for phase, times in [("forward", forward), ("reverse", reverse)]:
            us = {a: times[size, t] for a, t in actions(p).items()}
            item[phase] = {
                key: {
                    "action": a,
                    "us": us[a],
                    "gain": 1 - us[a] / us["keep"],
                    "regret": us[a] / min(us.values()) - 1,
                }
                for key, a in selected.items()
            }
            if phase == "forward":
                selected["probe"] = screen(choice, us)
        detail[stem] = item
    summary = {
        phase: {
            key: summarize([row[phase][key] for row in detail.values()])
            for key in next(iter(detail.values()))[phase]
        }
        for phase in ("forward", "reverse")
    }
    vetoes = [s for s, c in choices.items() if c["guarded"] != c["ncu"]]

    def both(stem, direction):
        return all(
            direction * detail[stem][phase]["ncu"]["gain"] >= THRESHOLD
            for phase in ("forward", "reverse")
        )

    return {
        "summary": summary,
        "vetoes": vetoes,
        "avoided": [s for s in vetoes if both(s, -1)],
        "missed": [s for s in vetoes if both(s, 1)],
        "detail": detail,
    }


def audit(old, root):
    choices = recover(old, root)
    return evaluate(choices, load_times(root, "forward"), load_times(root, "reverse"))


if __name__ == "__main__":
    print(json.dumps(audit(*map(Path, sys.argv[1:])), indent=2, allow_nan=False))
