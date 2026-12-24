"""Replay fixed and learned priorities on the same dependency-constrained queues."""

import sqlite3
import sys
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import mean, median

from optimizer.marginal import calibrate, ensemble, errors, examples, predictions
from optimizer.profile_report import same_json
from optimizer.profile_study import save
from optimizer.report import read
from optimizer.schedule_study import FRACTIONS, SEEDS, checkpoints, datasets, simulate

LEARNED = ("prob", "gain", "rate", "bonus_half", "bonus_one", "round_rate")
BASE = ("fifo", "slowest", "score", "adaptive", "round_score")


def priority(rule, item, forecasts):
    f = forecasts[item.session, item.step]
    gain = f["p"] * f["magnitude"]
    if rule == "prob":
        return f["p"]
    if rule == "gain":
        return gain
    if rule == "round_rate":
        return (-item.step, gain / f["cost"])
    weight = {"rate": 0.0, "bonus_half": 0.5, "bonus_one": 1.0}[rule]
    return (gain + weight * f["uncertainty"]) / f["cost"]


def load_splits(training, archive):
    db = sqlite3.connect(
        (training / "trajectories.sqlite").resolve().as_uri() + "?mode=ro", uri=True
    )
    parts = {"train": [], "validation": [], "test": []}
    try:
        for sid, arm, split, checksum in db.execute(
            "select id,arm,split,log_sha from sessions where arm!='A' and split!='purged' order by rep,arm"
        ):
            if Path(sid).name != sid:
                raise ValueError(sid)
            path = archive / "runs" / sid / "512.json"
            if sha256(path.read_bytes()).hexdigest() != checksum:
                raise ValueError("changed input")
            data = read(path)
            if data["run_id"] != sid:
                raise ValueError(sid)
            parts[split].extend(examples(data, arm))
    finally:
        db.close()
    return parts


def compare(batch, forecasts, rule):
    def rank(item):
        return priority(rule, item, forecasts)

    snapshots = []
    times = []
    counts = []
    first = None
    for seed in SEEDS:
        trace = (
            simulate(batch, "fifo", seed, rank=rank)
            if rule in LEARNED
            else simulate(batch, rule, seed)
        )
        if first is None:
            first = trace
        snapshots.append(checkpoints(batch, trace))
        for i, row in enumerate(trace, 1):
            if row[1] >= 0.4:
                times.append(row[0])
                counts.append(i)
                break
    result = {str(f): mean(r[str(f)]["ratio"] for r in snapshots) for f in FRACTIONS}
    result.update(
        time40=median(times) if times else None,
        probes40=median(counts) if counts else None,
    )
    return result, first


def main(live, training, archive, dest):
    dest.mkdir(parents=True, exist_ok=False)
    save(
        dest / "plan.json",
        {
            "primary": "live at 50% extra evaluation time, bonus_half versus FIFO",
            "baselines": BASE,
            "learned": LEARNED,
            "fractions": FRACTIONS,
            "seeds": list(SEEDS),
            "replicas": 64,
            "bootstrap_seed": 121806,
            "penalties": [0.1, 1.0, 10.0, 100.0],
        },
    )
    parts = load_splits(training, archive)
    train = parts["train"]
    model, tuning = calibrate(train, parts["validation"])
    save(
        dest / "fit.json",
        {
            "model": model,
            "selection": tuning,
            "counts": {k: len(v) for k, v in parts.items()},
        },
    )
    replicas = ensemble(train, tuning["gain_penalty"])
    batches = datasets(live, training, archive)
    sessions = {
        sid: examples(read(live / sid / "512.json"), arm)
        for sid, arm in read(live / "plan.json")["order"]
    }
    for name, batch in batches.items():
        save(
            dest / f"{name}_inputs.json",
            {sid: [asdict(t) for t in steps] for sid, steps in batch.items()},
        )
        rows = (
            parts["test"]
            if name == "historical"
            else [r for sid in batch for r in sessions[sid]]
        )
        forecasts = predictions(model, replicas, rows)
        if set(forecasts) != {(s, i) for s in batch for i in (2, 3)}:
            raise ValueError("incomplete forecasts")
        save(
            dest / f"{name}_forecasts.json",
            [dict(session=s, step=i, **v) for (s, i), v in forecasts.items()],
        )
        results = {}
        traces = {}
        for rule in (*BASE, *LEARNED):
            results[rule], traces[rule] = compare(batch, forecasts, rule)
        for result in results.values():
            same_json(round(result["1.0"], 10), round(results["fifo"]["1.0"], 10))
        save(dest / f"{name}.json", {"errors": errors(model, rows), "rules": results})
        save(dest / f"{name}_traces.json", traces)
        print(name, errors(model, rows))
        for k, d in results.items():
            print(k, *[round(d[col], 4) for col in ("0.25", "0.5", "0.75", "time40")])


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
