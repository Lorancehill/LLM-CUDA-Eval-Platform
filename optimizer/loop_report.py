"""Verify every online transition before scoring against the held-out orders."""

from statistics import mean

from optimizer import arbitrate as arb
from optimizer import closed_loop as cl
from optimizer.arbitration_report import conflicts
from optimizer.profile_study import save
from optimizer.selective_report import read, same_json, validate_cost


def verify(row, s, phase):
    same_json(row["phase"], phase)
    arms = [phase] if phase in cl.ARMS else cl.ARMS
    same_json(sorted(row["checks"]), sorted(arms))
    for a in arms:
        same_json(row["checks"][a]["errors"], [0] * 5)
    if phase in cl.ARMS:
        same_json(row["events"], [])
        same_json(row["decision"], None)
    else:
        same_json(row["decision"], arb.parse(row["events"], s, phase))
    return validate_cost(row["process_s"]) + validate_cost(row["check_s"])


def replay(root, plan):
    histories = {m: dict(plan["history"]) for m in cl.METHODS}
    detail = {}
    for s in plan["order"]:
        predictions = read(root / f"{s}-before.json")
        detail[s] = {}
        for m, h in histories.items():
            p = cl.decide(m, s, plan, h)
            same_json(predictions[m], p)
            row = read(root / f"{s}-{m}.json")
            first, extra = row["first"], row["retry"]
            cost = verify(first, s, p["phase"]) + validate_cost(row["policy_s"])
            need = p["phase"] == "early" and arb.retry(first["decision"])
            if need != (extra is not None):
                raise ValueError("retry mismatch")
            if need:
                cost += verify(extra, s, "retry")
            out = cl.update(m, s, p, first, extra, h)
            same_json(row["outcome"], out)
            detail[s][m] = {
                **out,
                **p,
                "cost_s": cost,
                "retry": need,
                "triplets": sum(
                    r["decision"]["n"] for r in (first, extra) if r and r["decision"]
                ),
            }
    same_json(read(root / "histories.json"), histories)
    return detail


def report(previous, training, calibration, arb_root, root, *, reverse=False):
    plan = cl.freeze(previous, training, calibration, arb_root, reverse=reverse)
    same_json(read(root / "plan.json"), plan)
    build = validate_cost(read(root / "build.json")["wall_s"])
    detail = replay(root, plan)
    refs = {}
    for s in cl.SIZES:
        refs[s] = {}
        for phase in ("forward", "reverse"):
            r = read(root / f"{s}-{phase}.json")
            verify(r, s, phase)
            refs[s][phase] = {"times": cl.times(r["events"]), **r["decision"]}
    summary = {}
    for m in cl.METHODS:
        rows = [r[m] for r in detail.values()]
        tune = sum(r["cost_s"] for r in rows)
        totals = {
            phase: build
            + tune
            + sum(
                plan["requests"][s] * refs[s][phase]["times"][row[m]["choice"]] / 1e6
                for s, row in detail.items()
            )
            for phase in ("forward", "reverse")
        }
        summary[m] = {
            "comparisons": sum(t["state"] != "single" for t in rows),
            "retries": sum(t["retry"] for t in rows),
            "rounds": sum(t["triplets"] for t in rows),
            "learned": sum(t["learned"] for t in rows),
            "switched": sum(t["choice"] != t["base"] for t in rows),
            "tune_s": tune,
            "total_s": mean(totals.values()),
            "orders": totals,
            "conflicts": sum(
                row[m]["learned"]
                and conflicts(row[m]["state"], [p["gain"] for p in refs[s].values()])
                for s, row in detail.items()
            ),
        }
    passed = not summary["loop"]["conflicts"] and all(
        t < summary[baseline]["orders"][phase]
        for phase, t in summary["loop"]["orders"].items()
        for baseline in ("wave", "always")
    )
    return {
        "passed": passed,
        "build_s": build,
        "summary": summary,
        "references": refs,
        "detail": detail,
    }


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    cli = argparse.ArgumentParser()
    cli.add_argument("paths", nargs=5, type=Path)
    cli.add_argument("--reverse", action="store_true")
    args = cli.parse_args()
    save(args.paths[-1] / "summary.json", report(*args.paths, reverse=args.reverse))
