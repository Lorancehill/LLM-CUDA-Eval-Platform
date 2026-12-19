"""Validate live decisions before attaching independent GPU outcomes."""

from math import prod
from statistics import mean, median

from gemm_shape import dimensions
from optimizer import live_reuse as live
from optimizer.profile_study import save
from optimizer.selective_report import read, same_json, validate_cost


def validate(row, s, a, rounds):
    same_json(row["errors"], [0] * 5)
    cap = row["capacity"]
    if cap["sms"] * cap["blocks_per_sm"] != (130 if a == "both" else 104):
        raise ValueError("capacity mismatch")
    same_json(row["calls"], max(2, min(50, int(50 * 512**3 / prod(dimensions(s))))))
    validate_cost(row["wall_s"])
    for k in ("kernel", "reference"):
        if len(row[k]) != rounds:
            raise ValueError("incomplete measurements")
        for t in row[k]:
            validate_cost(t)
    return median(row["kernel"])


def audit(row, actions, cached, s):
    same_json(sorted(row["probes"]), sorted(actions))
    same_json(sorted(row["builds"]), sorted(set(actions) - cached))
    times = {a: validate(row["probes"][a], s, a, 5) for a in actions}
    same_json(row["choice"], min(actions, key=times.get))
    parts = sum(validate_cost(t) for t in row["builds"].values()) + sum(
        r["wall_s"] for r in row["probes"].values()
    )
    if validate_cost(row["wall_s"]) < parts:
        raise ValueError("invalid wall time")
    cached.update(actions)


def report(previous, training, root):
    plan = live.freeze(previous, training)
    same_json(read(root / "plan.json"), plan)
    cache = {m: set() for m in live.METHODS}
    detail = {}
    summary = {}
    for mode, schedule in plan["schedule"].items():
        group = {}
        for s, methods in schedule:
            group[s] = {}
            for method in methods:
                row = read(root / mode / f"{s}-{method}.json")
                audit(
                    row, live.targets(method, plan["predictions"][s]), cache[method], s
                )
                group[s][method] = {
                    "choice": row["choice"],
                    "wall": row["wall_s"],
                    "build": sum(row["builds"].values()),
                    "jobs": len(row["probes"]),
                }
        detail[mode] = group
    times = {}
    for s in live.SIZES:
        times[s] = {
            a: [
                validate(read(root / p / f"{s}-{a}.json"), s, a, 30)
                for p in ("forward", "reverse")
            ]
            for a in live.ACTIONS
        }
    for mode, group in detail.items():
        result = {}
        for method in live.METHODS:
            rows = {s: r[method] for s, r in group.items()}
            tune = sum(r["wall"] for r in rows.values())
            projected = [
                tune
                + sum(times[s][r["choice"]][i] for s, r in rows.items())
                * live.HORIZON
                / 1e6
                for i in range(2)
            ]
            result[method] = {
                "wall": tune,
                "total": mean(projected),
                "orders": projected,
                "build": sum(r["build"] for r in rows.values()),
                "jobs": sum(r["jobs"] for r in rows.values()),
                "hits": sum(
                    mean(times[s][r["choice"]]) == min(map(mean, times[s].values()))
                    for s, r in rows.items()
                ),
            }
        summary[mode] = result
    passed = all(
        v["adaptive"]["wall"] < v["full"]["wall"]
        and v["adaptive"]["total"] < min(v["wave"]["total"], v["full"]["total"])
        for v in summary.values()
    )
    return {"passed": passed, "summary": summary, "detail": detail, "times": times}


def direct(previous, training, root):
    from hashlib import sha256

    from optimizer import live_batch as batch

    pred = live.freeze(previous, training)["predictions"]
    same_json(
        read(root / "plan.json"),
        {
            "sizes": batch.SIZES,
            "calls": batch.CALLS,
            "predictions": {s: pred[s] for s in batch.SIZES},
            "sources": {
                a: sha256(batch.program(a).encode()).hexdigest() for a in live.ACTIONS
            },
        },
    )
    cache = {m: set() for m in batch.METHODS}
    result = {}
    for mode in ("cold", "warm"):
        result[mode] = {}
        for m in batch.METHODS:
            totals = []
            for s in batch.SIZES if mode == "cold" else batch.SIZES[::-1]:
                row = read(root / mode / f"{s}-{m}.json")
                audit(row, batch.actions(m, pred[s]), cache[m], s)
                same_json(row["errors"], [0] * 5)
                total = validate_cost(row["end_to_end_s"])
                if total <= row["wall_s"]:
                    raise ValueError("missing execution cost")
                totals.append(total)
            result[mode][m] = sum(totals)
    return result


if __name__ == "__main__":
    import sys
    from pathlib import Path

    previous, training, root = map(Path, sys.argv[1:])
    save(root / "summary.json", report(previous, training, root))
