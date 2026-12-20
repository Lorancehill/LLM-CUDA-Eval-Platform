"""Replay workload decisions using paired screening costs and held-out timings."""

import csv
from statistics import mean, median

from optimizer import payoff as exp
from optimizer.multi_report import ORDERS, load
from optimizer.profile_study import save
from optimizer.risk_report import count_subsets
from optimizer.selective_report import read, validate_cost
from optimizer.shape_report import evaluate


def project(rows, costs, choices, calls, build):
    tuning = sum(costs[s][p] for s, p in choices.items())
    result = {"expanded": sum(p != "base" for p in choices.values()), "tuning": tuning}
    for o in ORDERS:
        chosen = {s: rows[s][p][o] for s, p in choices.items()}
        runtime = sum(x["us"] * calls[s] / 1e6 for s, x in chosen.items())
        losses = [x["loss"] for x in chosen.values()]
        result[o] = {
            "runtime": runtime,
            "total": build + tuning + runtime,
            "hits": losses.count(0),
            "worst": max(losses),
            "mean": mean(losses),
            "above_one": sum(x > 1 for x in losses),
        }
    result["total"] = mean(result[o]["total"] for o in ORDERS)
    return result


def sensitivity(rows, costs, study, control, order):
    """Net savings are additive for per-shape thresholds with a shared build."""

    def savings(n):
        net = study.decisions(dict.fromkeys(study.SIZES, n))

        def cost(s, p):
            return costs[s][p] + rows[s][p][order]["us"] * n / 1e6

        return [cost(s, control[s]) - cost(s, net[s]) for s in study.SIZES]

    low, high = savings(10000), savings(500000)
    delta = [b - a for a, b in zip(low, high, strict=True)]
    counts = count_subsets(delta, len(delta) // 2, -sum(low))
    return {
        "net_faster": counts["better"],
        "tied": counts["tied"],
        "net_slower": counts["worse"],
        "mean_saved_s": (sum(low) + sum(high)) / 2,
    }


def report(root, study):
    if study.repeat:
        load(root / "warmup", 8, study.SIZES[0], "first")
    summary, rows = evaluate(root, study, shared=True)
    build = summary["base"]["build"]
    costs = {}
    for s in study.SIZES:
        costs[s] = {}
        for p in study.POLICIES:
            _, cost = load(root / p, study.pool(p, s), s, "first")
            costs[s][p] = cost + validate_cost(
                read(root / p / f"{s}-choice.json")["seconds"]
            )
    decisions = {p: dict.fromkeys(study.SIZES, p) for p in study.POLICIES}
    decisions["fixed"] = {
        s: study.pred[s]["extra"] if s in study.fixed else "base" for s in study.SIZES
    }
    workloads = {}
    for name, calls in study.plan()["workloads"].items():
        decisions["net"] = study.decisions(calls)
        workloads[name] = {
            p: project(rows, costs, d, calls, build) for p, d in decisions.items()
        }
    primary = workloads["mixed"]
    passed = all(
        primary["net"][o]["total"] < primary[p][o]["total"]
        for o in ORDERS
        for p in ("base", "fixed")
    )
    return {
        "passed": passed,
        "sensitivity": {
            p: {o: sensitivity(rows, costs, study, decisions[p], o) for o in ORDERS}
            for p in ("base", "fixed")
        },
        "workloads": workloads,
        "rows": rows,
        "costs": costs,
        "probes": summary,
        "increment_s": {
            p: median(c[p] - c["base"] for c in costs.values())
            for p in ("small", "grow")
        },
    }


def export(path, z, study):
    mixed = exp.workload("mixed")
    net = study.decisions(mixed)
    with path.open("x", encoding="utf-8-sig", newline="") as out:
        w = csv.writer(out)
        w.writerow(
            [
                "size",
                "order",
                "calls",
                "net",
                "fixed",
                "probe",
                "cost_s",
                "predicted_gain_us",
                "winner",
                "best8",
                "small_us",
                "best_base_us",
                "chosen_us",
                "loss_pct",
                "coverage_pct",
                "selection_pct",
                "flags",
            ]
        )
        for s, r in z["rows"].items():
            for o in ORDERS:
                t = r[o]["us"]
                for p in study.POLICIES:
                    x = r[p][o]
                    w.writerow(
                        [
                            s,
                            o,
                            mixed[s],
                            net[s],
                            study.pred[s]["extra"] if s in study.fixed else "base",
                            p,
                            z["costs"][s][p],
                            study.pred[s]["us"],
                            r[p]["winner"],
                            r[o]["winner"],
                            t["small"],
                            min(t[a] for a in study.pool("base", s)),
                            x["us"],
                            x["loss"],
                            x["coverage_loss"],
                            x["selection_loss"],
                            " ".join(r[o]["flags"]),
                        ]
                    )


if __name__ == "__main__":
    import sys
    from pathlib import Path

    repeat = sys.argv[-1] == "--repeat"
    root, *paths = map(Path, sys.argv[1:-1] if repeat else sys.argv[1:])
    study = exp.study(paths, repeat)
    z = report(root, study)
    save(root / "summary.json", z)
    export(root / "decisions.csv", z, study)
