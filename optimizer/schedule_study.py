"""Trace replay with sequential dependencies and fixed service-time cutoffs."""

import csv
import random
import sys
from dataclasses import asdict, dataclass
from math import fsum, isfinite
from pathlib import Path
from statistics import mean, median

from optimizer.profile_report import same_json
from optimizer.profile_study import save
from optimizer.replay import from_record
from optimizer.report import read
from optimizer.scheduler import RULES, Ready, Scheduler
from optimizer.shadow import after, context, load_models
from optimizer.shadow_audit import audit

SEEDS = range(121805, 121905)
FRACTIONS = (0.10, 0.25, 0.50, 0.75, 1.0)
TARGETS = (0.50, 0.70, 0.80)


@dataclass(frozen=True)
class TrialCost:
    ratio: float
    seconds: float
    score: float | None


def extract(data, arm, models):
    prefix = []
    steps = []
    records = data["attempts"]
    if (
        data["matrix_size"] != 512
        or data["feedback_enabled"] is not True
        or len(records) != 3
    ):
        raise ValueError("session contract")
    for i, a in enumerate(records):
        if a["attempt"] != i + 1:
            raise ValueError("attempt order")
        score = None
        if prefix and not prefix[-1].error:
            ctx = context(arm, prefix, records[i - 1]["code"])
            score = after(models, ctx, a["code"])
        t = from_record(data["run_id"], a)
        if t.error not in ("", "candidate"):
            raise ValueError("unverified execution")
        elapsed = a["eval_wall_sec"] - a["gpu_queue_sec"]
        if not isfinite(elapsed) or elapsed <= 0 or a["gpu_queue_sec"] < 0:
            raise ValueError("service time")
        steps.append(TrialCost(0.0 if t.error else t.ratio, elapsed, score))
        prefix.append(t)
    return steps


def datasets(live, training, archive):
    models = load_models(training / "forecast/models.json")
    summary, _ = audit(live, training)
    same_json(summary, read(live / "summary.json"))
    new = {
        sid: extract(read(live / sid / "512.json"), arm, models)
        for sid, arm in read(live / "plan.json")["order"]
    }
    old = {}
    with (archive / "summary.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            sid = row["run_id"]
            if row["condition"] in ("B", "C") and 201 <= int(row["repeat"]) <= 250:
                if Path(sid).name != sid:
                    raise ValueError("run id")
                data = read(archive / "runs" / sid / "512.json")
                if data["run_id"] != sid:
                    raise ValueError("run id")
                old[sid] = extract(data, row["condition"], models)
    if len(new) != 40 or len(old) != 100:
        raise ValueError("incomplete batch")
    return {
        "live": new,
        "disjoint": {s: t for s, t in new.items() if s not in summary["excluded"]},
        "historical": old,
    }


def simulate(batch, rule, seed, *, rank=None):
    policy = Scheduler(rule, seed)
    order = sorted(batch)
    random.Random(seed).shuffle(order)
    best = {sid: batch[sid][0].ratio for sid in order}
    queue = [Ready(sid, 2, best[sid], batch[sid][1].score) for sid in order]
    trace = []
    elapsed = 0.0
    total = fsum(best.values())
    while queue:
        if rank is None:
            item, explore = policy.pick(queue)
        else:
            item, explore = max(queue, key=rank), False
        queue.remove(item)
        sid = item.session
        result = batch[sid][item.step - 1]
        elapsed += result.seconds
        updated = max(item.best, result.ratio)
        policy.observe(item, result.seconds, updated)
        total += updated - item.best
        best[sid] = updated
        if item.step == 2:
            queue.append(Ready(sid, 3, updated, batch[sid][2].score))
        trace.append(
            (
                elapsed,
                total / len(best),
                sid,
                item.step,
                updated,
                explore,
                updated > item.best,
            )
        )
    return trace


def checkpoints(batch, trace):
    start = mean(t[0].ratio for t in batch.values())
    ceiling = mean(max(a.ratio for a in t) for t in batch.values())
    budget = fsum(a.seconds for t in batch.values() for a in t[1:])
    out = {}
    for frac in FRACTIONS:
        completed = [v for v in trace if v[0] <= budget * frac + 1e-8]
        val = completed[-1][1] if completed else start
        out[str(frac)] = {
            "ratio": val,
            "completed": len(completed),
            "explore": sum(x[5] for x in completed),
            "explore_improvements": sum(x[5] and x[6] for x in completed),
            "recovered": (val - start) / (ceiling - start) if ceiling > start else 0.0,
        }

    def first(match):
        return next((v[0] for v in trace if match(v)), None)

    for target in TARGETS:
        out[f"first_{target}"] = (
            0.0
            if any(t[0].ratio >= target for t in batch.values())
            else first(lambda v, t=target: v[4] >= t)
        )
    threshold = start + 0.8 * (ceiling - start)
    out["recover80"] = 0.0 if ceiling == start else first(lambda v: v[1] >= threshold)
    return out


def study(batch):
    out = {}
    for rule in RULES:
        results = [checkpoints(batch, simulate(batch, rule, seed)) for seed in SEEDS]
        out[rule] = {}
        for k, value in results[0].items():
            if isinstance(value, dict):
                out[rule][k] = {m: mean(row[k][m] for row in results) for m in value}
            else:
                out[rule][k] = (
                    median(row[k] for row in results) if value is not None else None
                )
    return {
        "n": len(batch),
        "base": mean(t[0].ratio for t in batch.values()),
        "first_cost": fsum(t[0].seconds for t in batch.values()),
        "extra_cost": fsum(a.seconds for t in batch.values() for a in t[1:]),
        "rules": out,
    }


def main(live, training, archive, dest):
    dest.mkdir(parents=True, exist_ok=False)
    save(
        dest / "plan.json",
        {
            "seeds": list(SEEDS),
            "fractions": FRACTIONS,
            "targets": TARGETS,
            "rules": RULES,
            "primary": "live, 0.5 extra service budget",
        },
    )
    for name, batch in datasets(live, training, archive).items():
        save(
            dest / f"{name}_inputs.json",
            {sid: [asdict(x) for x in t] for sid, t in batch.items()},
        )
        save(
            dest / f"{name}_trace.json",
            {rule: simulate(batch, rule, SEEDS[0]) for rule in RULES},
        )
        save(dest / f"{name}.json", study(batch))
        print(name, flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
