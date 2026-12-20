"""Decompose hardware shortlist quality and inspect residency crossings."""

import csv
import sys
from pathlib import Path
from statistics import mean

from optimizer import hardware as h
from optimizer.multi_report import ORDERS, load, regret
from optimizer.profile_study import save
from optimizer.selective_report import read
from optimizer.shape_report import evaluate


def passes(summary):
    return all(
        summary["hardware"][o]["worst"] <= 2
        and summary["hardware"][o]["mean"]
        < min(summary[p][o]["mean"] for p in ("direction", "tile"))
        for o in ORDERS
    )


def crossings(cap):
    for a in h.m.ARMS:
        for x, y in zip(h.SIZES[:-1], h.SIZES[1:], strict=True):
            g0, g1 = (h.geometry(s, a, cap[a]) for s in (x, y))
            if g1["waves"] > g0["waves"]:
                yield a, x, y


def report(root, paths):
    cap = read(root / "capacity.json")
    study = h.Study(h.history(paths), cap)
    summary, rows = evaluate(root, study, shared=True)
    load(root / "warmup", 8, h.SIZES[0], "first")
    predictions = {}
    for mode in h.MODELS:
        predictions[mode] = {}
        for o in ORDERS:
            losses = []
            floors = []
            for s, row in rows.items():
                times = row[o]["us"]
                order = study.models[mode][s]["ranking"]
                losses.append(regret(times, order[0]))
                floors.append(min(regret(times, a) for a in order[:3]))
            predictions[mode][o] = {
                "mean": mean(losses),
                "hits": losses.count(0),
                "worst": max(losses),
                "floor": mean(floors),
            }
    edges = []
    for a, x, y in crossings(cap):
        edge = {"arm": a, "left": x, "right": y}
        for o in ORDERS:
            ratio = rows[y][o]["us"][a] / rows[x][o]["us"][a]
            edge[o] = {
                "change_pct": 100 * (ratio - 1),
                "per_row_pct": 100
                * (ratio * h.dimensions(x)[0] / h.dimensions(y)[0] - 1),
            }
        edges.append(edge)
    return {
        "passed": passes(summary),
        "summary": summary,
        "predicted": predictions,
        "crossings": edges,
        "rows": rows,
    }


def export(root, z):
    save(root / "summary.json", z)
    plan = read(root / "plan.json")
    with (root / "choices.csv").open("x", encoding="utf-8-sig", newline="") as out:
        w = csv.writer(out)
        w.writerow(
            ["size", "order", "policy", "pool", "top1", "chosen", "best8", "loss_pct", "coverage_pct", "selection_pct", "us", "flags"]
        )
        for i, s in enumerate(h.SIZES):
            row = z["rows"][s]
            for o in ORDERS:
                for p in h.POLICIES:
                    r = row[p][o]
                    first = (
                        "" if p == "direction" else plan["models"][p][s]["ranking"][0]
                    )
                    w.writerow(
                        [
                            s,
                            o,
                            p,
                            " ".join(plan["pools"][p][i]),
                            first,
                            row[p]["winner"],
                            row[o]["winner"],
                            r["loss"],
                            r["coverage_loss"],
                            r["selection_loss"],
                            r["us"],
                            " ".join(row[o]["flags"]),
                        ]
                    )
    with (root / "geometry.csv").open("x", encoding="utf-8-sig", newline="") as out:
        w = csv.writer(out)
        w.writerow(
            ["size", "arm", "blocks", "slots", "waves", "tile", "fill", "occupancy_limit", "forward_us", "reverse_us"]
        )
        for s in h.SIZES:
            for a in h.m.ARMS:
                g = h.geometry(s, a, plan["capacity"][a])
                w.writerow(
                    [s, a, *g.values(), *[z["rows"][s][o]["us"][a] for o in ORDERS]]
                )


if __name__ == "__main__":
    root, *paths = map(Path, sys.argv[1:])
    export(root, report(root, paths))
