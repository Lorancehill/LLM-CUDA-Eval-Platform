"""Replay selective probing, retaining one mandatory validation per shape."""

from math import isfinite
from statistics import mean

from optimizer import selective as exp
from optimizer.action_report import load, read, same_json
from optimizer.action_run import digest
from optimizer.profile_study import save
from optimizer.wave_study import PARAMS, SLOTS


def decide(pred, probe):
    return {
        "fixed": "deep_k",
        "wave": pred["wave"],
        "model": pred["model"],
        "selective": exp.choose(pred, probe),
        "full": min(PARAMS, key=probe.__getitem__),
    }


def charged(method, pred, action):
    if method == "full" or (method == "selective" and pred["reasons"]):
        return list(PARAMS)
    return [action]


def validate_cost(value):
    if type(value) not in (int, float) or not isfinite(value) or value <= 0:
        raise ValueError("invalid duration")
    return value


def replay(previous, root):
    frozen = exp.freeze(previous)
    same_json(read(root / "frozen.json"), frozen)
    d = root / "events"
    same_json(read(d / "plan.json"), exp.plan())
    build = read(d / "build.json")
    for a in PARAMS:
        same_json(build[a]["sha"], digest(a, suite="selective"))
    probe = load(d, "probe", suite="selective")
    preds = frozen["predictions"]
    picks = {s: decide(preds[s], probe[s]) for s in exp.SIZES}
    tests = [load(d, p, suite="selective") for p in ("test", "reverse")]
    caps = {}
    detail = {}
    for s in exp.SIZES:
        costs = {}
        for a in PARAMS:
            for phase in exp.PHASES:
                row = read(d / phase / f"{s}-{a}.json")
                cap = row["capacity"]
                same_json(cap, caps.setdefault(a, cap))
                if cap["sms"] * cap["blocks_per_sm"] != (SLOTS if a == "both" else 104):
                    raise ValueError("device changed")
                if phase == "probe":
                    costs[a] = sum(
                        validate_cost(row[k]) for k in ("process_s", "check_s")
                    )
        times = {a: mean(t[s][a] for t in tests) for a in PARAMS}
        detail[s] = {
            "times": times,
            "choices": picks[s],
            "probe": probe[s],
            "costs": costs,
            "winners": [min(t[s], key=t[s].get) for t in tests],
            "gain_pct": 100 * (1 - times["both"] / times["deep_k"]),
        }
    summary = {}
    for method in picks[exp.SIZES[0]]:
        jobs = [
            (s, a)
            for s in exp.SIZES
            for a in charged(method, preds[s], picks[s][method])
        ]
        selected = [r["times"][r["choices"][method]] for r in detail.values()]
        losses = [
            100 * (v / min(r["times"].values()) - 1)
            for v, r in zip(selected, detail.values(), strict=True)
        ]
        summary[method] = {
            "jobs": len(jobs),
            "compile_s": sum(
                validate_cost(build[a]["compile_s"])
                for a in sorted({a for _, a in jobs})
            ),
            "validation_s": sum(detail[s]["costs"][a] for s, a in jobs),
            "correct": losses.count(0),
            "mean_loss_pct": mean(losses),
            "max_loss_pct": max(losses),
            "sum_us": sum(selected),
            "vs_wave_pct": mean(
                100 * (1 - v / r["times"][r["choices"]["wave"]])
                for v, r in zip(selected, detail.values(), strict=True)
            ),
        }
    return {"summary": summary, "detail": detail}


if __name__ == "__main__":
    import sys
    from pathlib import Path

    previous, root = map(Path, sys.argv[1:])
    save(root / "summary.json", replay(previous, root))
