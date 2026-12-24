"""Reconstruct choices before scoring. Historical diagnostics stay separate."""

from statistics import mean

from optimizer import closed_loop as cl
from optimizer import deployment as exp
from optimizer.loop_report import read, replay, same_json, verify
from optimizer.profile_study import save

ORDERS = ("forward", "reverse")
POLICIES = ("strict", "provisional", "third")


def validate_label(t):
    label = t["state"] if t["state"] in cl.ARMS and not t["flagged"] else None
    same_json(t["label"], label)
    if t["label"] is not None and any(t[m] != t["label"] for m in POLICIES):
        raise ValueError("deployment changed a training label")


def reconstruct(root, sizes=exp.SIZES):
    same_json(read(root / "plan.json"), exp.plan(sizes))
    rows = {}
    for s in sizes:
        first = read(root / f"{s}-early.json")
        retry = root / f"{s}-retry.json"
        second = read(retry) if retry.exists() else None
        before = exp.decide(s, first, second)
        same_json(before, read(root / f"{s}-before.json"))
        third = root / f"{s}-fixed.json"
        if third.exists() != before["third_needed"]:
            raise ValueError("third trial mismatch")
        extra = read(third) if third.exists() else None
        out = exp.decide(s, first, second, extra)
        same_json(out, read(root / f"{s}-choices.json"))
        cost = verify(first, s, "early") + (verify(second, s, "retry") if second else 0)
        rows[s] = {
            **out,
            "flagged": bool(first["decision"]["flags"]),
            "retry": second is not None,
            "common_s": cost,
            "extra_s": verify(extra, s, "fixed") if extra else 0,
        }
        validate_label(rows[s])
    return rows


def references(root, s):
    result = {}
    for phase in ORDERS:
        r = read(root / f"{s}-{phase}.json")
        verify(r, s, phase)
        result[phase] = {"us": cl.times(r["events"]), "flags": r["decision"]["flags"]}
    return result


def evaluate(rows, calls):
    scores = {}
    for m in POLICIES:
        changes = [t for t in rows.values() if t[m] != t["strict"]]
        extra = sum(t["extra_s"] for t in rows.values()) if m == "third" else 0
        per_order = {}
        regressions = 0
        for phase in ORDERS:
            delta = 0
            for t in changes:
                times = t["ref"][phase]["us"]
                base = times[t["strict"]]
                new = times[t[m]]
                delta += base - new
                regressions += int(new > base * 1.01)
            per_order[phase] = delta * calls / 1e6 - extra
        scores[m] = {
            "changed": len(changes),
            "regression_orders": regressions,
            "extra_s": extra,
            "net_s": per_order,
            "mean_net_s": mean(per_order.values()),
        }
    p = scores["provisional"]
    return {
        "passed": p["changed"] > 0
        and p["regression_orders"] == 0
        and min(p["net_s"].values()) > 0,
        "scores": scores,
    }


def history(root):
    plan = read(root / "plan.json")
    rows = replay(root, plan)
    diff = {}
    for s, r in rows.items():
        if r["loop"]["phase"] != "early":
            continue
        raw = read(root / f"{s}-loop.json")
        out = exp.decide(s, raw["first"], raw["retry"])
        same_json(out["strict"], r["loop"]["choice"])
        same_json(out["label"] is not None, r["loop"]["learned"])
        if out["strict"] != out["provisional"]:
            refs = references(root, s)
            diff[s] = [
                plan["requests"][s]
                * (v["us"][out["strict"]] - v["us"][out["provisional"]])
                / 1e6
                for v in refs.values()
            ]
    return diff


def report(root, previous, sizes=exp.SIZES):
    rows = reconstruct(root, sizes)
    for s, r in rows.items():
        r["ref"] = references(root, s)
    return {
        **evaluate(rows, exp.plan(sizes)["calls"]),
        "detail": rows,
        "development": [history(previous), history(previous / "repeat")],
    }


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("previous", type=Path)
    cli.add_argument("--stress", action="store_true")
    args = cli.parse_args()
    save(
        args.root / "summary.json",
        report(args.root, args.previous, exp.STRESS if args.stress else exp.SIZES),
    )
