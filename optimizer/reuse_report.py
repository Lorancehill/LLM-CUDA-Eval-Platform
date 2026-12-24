"""Counterfactual reuse costs on independent long measurements."""

from statistics import mean

from optimizer import reuse, selective
from optimizer.action_run import digest
from optimizer.profile_study import save
from optimizer.selective_report import load, read, same_json, validate_cost
from optimizer.wave_study import PARAMS, SLOTS


def policies(predictions, old, calls):
    active = {s for s, p in predictions.items() if calls in p["probe_at"]}
    largest = set(sorted(predictions, key=reuse.volume, reverse=True)[: len(active)])
    return {
        "fixed": {s: ("deep_k", False) for s in predictions},
        "wave": {s: (p["base"], False) for s, p in predictions.items()},
        "prior": {s: (old[s]["model"], bool(old[s]["reasons"])) for s in predictions},
        "full": {s: (p["base"], True) for s, p in predictions.items()},
        "adaptive": {s: (p["base"], s in active) for s, p in predictions.items()},
        "largest": {s: (p["base"], s in largest) for s, p in predictions.items()},
    }


def account(actions, rows, build, calls):
    used = set()
    validation = 0
    selected = {}
    for s, (base, extra) in actions.items():
        row = rows[s]
        for a in PARAMS if extra else [base]:
            used.add(a)
            validation += row["cost"][a]
        selected[s] = row["winner"] if extra else base
    compile_s = sum(build[a] for a in sorted(used))
    runtime = sum(rows[s]["time"][a] for s, a in selected.items()) * calls / 1e6
    return {
        "extra": sum(extra for _, extra in actions.values()),
        "hits": sum(
            rows[s]["time"][a] == min(rows[s]["time"].values())
            for s, a in selected.items()
        ),
        "build_s": compile_s,
        "validation_s": validation,
        "execution_s": runtime,
        "total_s": compile_s + validation + runtime,
    }


def net(row, base, calls):
    other = next(a for a in PARAMS if a != base)
    return (row["time"][base] - row["time"][row["winner"]]) * calls / 1e6 - row["cost"][
        other
    ]


def measurements(d, suite, schedule, sizes, *, retest=None):
    same_json(read(d / "plan.json"), schedule)
    build = read(d / "build.json")
    for a in PARAMS:
        same_json(build[a]["sha"], digest(a, suite=suite))
    builds = {a: validate_cost(build[a]["container_s"]) for a in PARAMS}
    paths = {p: d for p in selective.PHASES}
    if retest is not None:
        same_json(
            read(retest / "plan.json"),
            {k: v for k, v in schedule.items() if k != "probe"},
        )
        repeated = read(retest / "build.json")
        for a in PARAMS:
            same_json(repeated[a]["sha"], build[a]["sha"])
        paths.update(test=retest, reverse=retest)
    probe, test, reverse = [load(paths[p], p, suite=suite) for p in selective.PHASES]
    orders = {"test": test, "reverse": reverse}
    rows = {}
    caps = {}
    for s in sizes:
        costs = {}
        for a in PARAMS:
            for phase in selective.PHASES:
                row = read(paths[phase] / phase / f"{s}-{a}.json")
                cap = row["capacity"]
                same_json(cap, caps.setdefault(a, cap))
                if cap["sms"] * cap["blocks_per_sm"] != (SLOTS if a == "both" else 104):
                    raise ValueError("capacity changed")
                if phase == "probe":
                    costs[a] = validate_cost(row["launch_s"]) + validate_cost(
                        row["check_s"]
                    )
        rows[s] = {
            "time": {a: mean([test[s][a], reverse[s][a]]) for a in PARAMS},
            "winner": min(PARAMS, key=probe[s].__getitem__),
            "cost": costs,
            "stable": min(PARAMS, key=test[s].__getitem__)
            == min(PARAMS, key=reverse[s].__getitem__),
        }
    return rows, builds, orders


def replay(previous, training, root):
    frozen = reuse.freeze(previous, training)
    same_json(read(root / "frozen.json"), frozen)
    pred = frozen["predictions"]
    history = read(training / "frozen.json")["history"]
    old = {s: selective.predict(s, history) for s in pred}
    plans = {str(n): policies(pred, old, n) for n in reuse.HORIZONS}
    rows, builds, _ = measurements(root / "events", "reuse", reuse.plan(), pred)
    summary = {}
    for h, methods in plans.items():
        n = int(h)
        # Both baseline binaries are already charged by the wave policy.
        methods["hindsight"] = {
            s: (p["base"], net(rows[s], p["base"], n) > 0) for s, p in pred.items()
        }
        summary[h] = {
            k: account(actions, rows, builds, n) for k, actions in methods.items()
        }
    return {"detail": rows, "summary": summary}


if __name__ == "__main__":
    import sys
    from pathlib import Path

    previous, training, root = map(Path, sys.argv[1:])
    save(root / "summary.json", replay(previous, training, root))
