"""Secondary diagnostics for cost error, budget sensitivity and fixed-count replay."""

import sys
from functools import partial
from math import fsum
from pathlib import Path
from statistics import mean

from optimizer.marginal_study import BASE, LEARNED, load_splits, priority
from optimizer.profile_study import save
from optimizer.report import read
from optimizer.schedule_study import SEEDS, datasets, simulate


def diagnostics(batch, trace):
    total = fsum(t.seconds for steps in batch.values() for t in steps[1:])
    start = mean(steps[0].ratio for steps in batch.values())
    values = {"equal_count": trace[len(batch) - 1][1]}
    for pct in (45, 50, 55):
        ready = [row for row in trace if row[0] <= total * pct / 100 + 1e-8]
        values[str(pct)] = ready[-1][1] if ready else start
        if pct == 50:
            values["completed"] = len(ready)
            values["third"] = sum(row[3] == 3 for row in ready)
    # Integrate best-so-far up to each completion, excluding its own gain.
    elapsed = area = 0.0
    current = start
    for row in trace:
        area += current * (row[0] - elapsed)
        elapsed, current = row[:2]
    values["area_mean"] = area / total
    return values


def inspect(batch, forecasts, train):
    errors = []
    for (sid, step), f in forecasts.items():
        steps = batch[sid]
        cost = steps[step - 1].seconds
        gain = max(0.0, steps[step - 1].ratio - max(x.ratio for x in steps[: step - 1]))
        errors.append(
            {
                "cost": cost,
                "gain": gain,
                "err": abs(cost - f["cost"]),
                "gain_err": (f["p"] * f["magnitude"] - gain) ** 2,
            }
        )
    avg = mean(t.cost for t in train)
    step_avg = {i: mean(t.cost for t in train if t.step == i) for i in (2, 3)}
    metrics = {
        "predicted_mae": mean(r["err"] for r in errors),
        "historical_mean_mae": mean(abs(avg - r["cost"]) for r in errors),
        "round_mae": mean(
            abs(step_avg[i] - batch[s][i - 1].seconds) for s, i in forecasts
        ),
        "gain_mse": mean(r["gain_err"] for r in errors),
    }
    summary = {}
    for rule in (*BASE, *LEARNED):
        rank = partial(priority, rule, forecasts=forecasts) if rule in LEARNED else None
        snapshots = [
            diagnostics(
                batch, simulate(batch, "fifo" if rank else rule, seed, rank=rank)
            )
            for seed in SEEDS
        ]
        summary[rule] = {k: mean(s[k] for s in snapshots) for k in snapshots[0]}
    return {"errors": metrics, "rules": summary}


def main(live, training, archive, dest):
    train = load_splits(training, archive)["train"]
    report = {}
    for name, batch in datasets(live, training, archive).items():
        forecasts = {
            (r["session"], r["step"]): r for r in read(dest / f"{name}_forecasts.json")
        }
        report[name] = inspect(batch, forecasts, train)
        print(name, report[name]["errors"])
        for k, v in report[name]["rules"].items():
            if k in (
                "prob",
                "gain",
                "rate",
                "bonus_one",
                "bonus_half",
                "fifo",
                "round_score",
            ):
                print(k, [round(x, 4) for x in v.values()])
    save(dest / "checks.json", report)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
