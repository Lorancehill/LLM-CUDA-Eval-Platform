"""Replay frozen choices and separate pool coverage from screening error."""

from itertools import combinations
from statistics import mean

from optimizer import multi as m
from optimizer import shape_run as exp
from optimizer.multi_report import ORDERS, load, regret
from optimizer.profile_study import save
from optimizer.selective_report import read, same_json, validate_cost


def score(times, arms, winner):
    if winner not in arms:
        raise ValueError("winner outside shortlist")
    available = min(arms, key=times.get)
    loss = regret(times, winner)
    floor = regret(times, available)
    return {
        "loss": loss,
        "coverage_loss": floor,
        "selection_loss": loss - floor,
        "us": times[winner],
        "available": available,
    }


def static_floors(rows, width=5):
    """Post hoc static fixed-width oracles, never used to select live arms."""

    def floor(times, arms):
        return regret(times, min(arms, key=times.get))

    return {
        ",".join(arms): {
            order: mean(floor(row[order]["us"], arms) for row in rows.values())
            for order in ORDERS
        }
        for arms in combinations(m.ARMS, width)
    }


def evaluate(root, exp, *, shared=False):
    plan = exp.plan()
    same_json(plan, read(root / "plan.json"))
    build = read(root / "build.json")
    summary = {}
    rows = {}
    for p in exp.POLICIES:
        pools = {8} if shared else {exp.pool(p, s) for s in exp.SIZES}
        summary[p] = {
            "build": sum(validate_cost(build[str(n)]) for n in pools),
            "tuning": 0,
        }
        for s in exp.SIZES:
            n = exp.pool(p, s)
            data, cost = load(root / p, n, s, "first")
            result = m.assess(data)
            record = read(root / p / f"{s}-choice.json")
            same_json(result["winner"], record["winner"])
            summary[p]["tuning"] += cost + validate_cost(record["seconds"])
            rows.setdefault(s, {})[p] = {
                "winner": result["winner"],
                "flags": result["flags"],
            }
    for order in ORDERS:
        for s, row in rows.items():
            ref = m.assess(load(root, 8, s, order)[0])
            row[order] = ref
            for p in exp.POLICIES:
                row[p][order] = score(
                    ref["us"], m.pool(exp.pool(p, s)), row[p]["winner"]
                )
        for p, t in summary.items():
            results = [r[p][order] for r in rows.values()]
            t[order] = {
                "mean": mean(x["loss"] for x in results),
                "worst": max(x["loss"] for x in results),
                "above_one": sum(x["loss"] > 1 for x in results),
                "hits": sum(x["loss"] == 0 for x in results),
                "floor": mean(x["coverage_loss"] for x in results),
                "selection": mean(x["selection_loss"] for x in results),
                "runtime_us": sum(x["us"] for x in results),
            }
    for t in summary.values():
        t["total"] = {
            str(c): t["build"]
            + t["tuning"]
            + c * mean(t[o]["runtime_us"] for o in ORDERS) / 1e6
            for c in plan["calls"]
        }
    return summary, rows


def report(root):
    summary, rows = evaluate(root, exp)
    passed = summary["shape"]["tuning"] < summary["full"]["tuning"] and all(
        summary["shape"][o]["mean"] <= 1 for o in ORDERS
    )
    return {
        "passed": passed,
        "summary": summary,
        "static_floors": static_floors(rows),
        "rows": rows,
    }


if __name__ == "__main__":
    import sys
    from pathlib import Path

    root = Path(sys.argv[1])
    save(root / "summary.json", report(root))
