"""Validate equal-position timing records and replay without outcome leakage."""

from statistics import mean

from optimizer import multi as m
from optimizer.profile_study import save
from optimizer.selective_report import read, same_json, validate_cost

ORDERS = ("forward", "reverse")


def load(root, n, s, phase):
    row = read(root / f"{s}-{phase}.json")
    same_json(sorted(row["checks"]), sorted(m.pool(n)))
    for a in m.pool(n):
        same_json(row["checks"][a]["errors"], [0] * 5)
    data = m.parse(row["events"], s, n, phase)
    cost = validate_cost(row["process_s"]) + validate_cost(row["check_s"])
    return data, cost


def replay(root, n, s):
    first, cost = load(root, n, s, "first")
    short_cost = cost
    initial = m.assess(first)
    retry = None
    if (root / f"{s}-retry.json").exists():
        retry, extra = load(root, n, s, "retry")
        cost += extra
    choice = m.choose(s, first, retry)
    same_json(choice, read(root / f"{s}-before.json"))
    if (root / f"{s}-third.json").exists() != choice["third"]:
        raise ValueError("unexpected third measurement")
    selected = None
    if choice["third"]:
        data, extra = load(root, n, s, "third")
        cost += extra
        outcome = m.assess(data)
        if outcome["clear"]:
            selected = outcome["winner"]
    record = read(root / f"{s}-selection.json")
    fixed, fixed_cost = load(root, n, s, "fixed")
    fixed_result = m.assess(fixed)
    same_json(record["fixed"], fixed_result["winner"])
    same_json(selected, record["third_winner"])
    rounds = plan_rounds(n, choice)
    return {
        "decision": choice,
        "rounds": rounds,
        "first_flags": initial["flags"],
        "retry_flags": m.assess(retry)["flags"] if retry else [],
        "fixed_flags": fixed_result["flags"],
        "choices": {
            "staged": selected or choice["choice"],
            "fixed": record["fixed"],
            "short": initial["winner"],
        },
        "cost": {
            "staged": cost + validate_cost(record["decision_s"]),
            "fixed": fixed_cost + validate_cost(record["fixed_s"]),
            "short": short_cost,
        },
    }


def plan_rounds(n, choice):
    width = n + 1
    return (
        2 * width * (1 + (choice["stage"] != "early") + (30 // width) * choice["third"])
    )


def regret(times, choice):
    best = min(t for a, t in times.items() if a != "cublas")
    return 100 * (times[choice] / best - 1)


def summarize(rows, build):
    scores = {}
    for policy in ("staged", "fixed", "short"):
        elapsed = sum(t["cost"][policy] for t in rows.values())
        orders = {}
        for phase in ORDERS:
            losses = []
            runtime = 0
            for t in rows.values():
                choice = t["choices"][policy]
                times = t["reference"][phase]["us"]
                losses.append(regret(times, choice))
                runtime += times[choice] * m.CALLS / 1e6
            orders[phase] = {
                "mean_loss": mean(losses),
                "max_loss": max(losses),
                "hits": losses.count(0),
                "within_one": sum(x <= 1 for x in losses),
                "total_s": build + elapsed + runtime,
            }
        scores[policy] = {
            "tuning_s": elapsed,
            "orders": orders,
            "mean_total_s": mean(t["total_s"] for t in orders.values()),
        }
    labels = [v for v in rows.values() if v["decision"]["label"] is not None]
    conflicts = sum(
        any(regret(v["reference"][p]["us"], v["decision"]["label"]) > 1 for p in ORDERS)
        for v in labels
    )
    passed = (
        bool(labels)
        and conflicts == 0
        and scores["staged"]["tuning_s"] < scores["fixed"]["tuning_s"]
        and all(v["mean_loss"] <= 1 for v in scores["staged"]["orders"].values())
    )
    return {
        "scores": scores,
        "labels": len(labels),
        "conflicts": conflicts,
        "passed": passed,
    }


def report(root, n, sizes=m.SIZES):
    same_json(m.plan(n, sizes), read(root / "plan.json"))
    build = validate_cost(read(root / "build.json")["wall_s"])
    rows = {s: replay(root, n, s) for s in sizes}
    for s, t in rows.items():
        t["reference"] = {p: m.assess(load(root, n, s, p)[0]) for p in ORDERS}
    return {**summarize(rows, build), "detail": rows}


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("n", type=int, choices=(4, 8))
    cli.add_argument("--thin", action="store_true")
    args = cli.parse_args()
    save(
        args.root / "summary.json",
        report(args.root, args.n, m.THIN if args.thin else m.SIZES),
    )
