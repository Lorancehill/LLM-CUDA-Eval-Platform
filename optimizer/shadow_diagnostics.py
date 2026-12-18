"""Secondary analysis. Compare matched queue choices and count missed opportunities."""

import sys
from collections import Counter
from pathlib import Path

import numpy as np

from optimizer.forecast import paired_bootstrap
from optimizer.profile_study import save
from optimizer.report import read


def selected(result, rule):
    return {
        (session, g["step"]) for g in result[rule]["groups"] for session in g["ids"]
    }


def compare(rows, result):
    truth = {(r["id"], r["step"]): r for r in rows}
    if len(truth) != len(rows):
        raise ValueError("duplicate session/step")
    hits = {k for k, v in truth.items() if v["hit"]}
    reasons = dict(Counter(r["reason"] for r in rows))
    y = np.array([r["hit"] for r in rows])
    bounds = {}
    if {r["arm"] for r in rows} == {"B", "C"}:
        for mode in ("parent", "candidate"):
            bounds[mode] = paired_bootstrap(
                rows,
                y,
                np.array([r[mode] for r in rows]),
                np.array([r["timing"] for r in rows]),
            )
    ranking = result["ranking"]
    queues = {}
    if ranking:
        baseline = selected(ranking, "slowest")
        for rule in ("slowest", "timing", "parent", "candidate"):
            picks = selected(ranking, rule)
            if len(picks) != ranking[rule]["budget"] or not picks <= truth.keys():
                raise ValueError("invalid queue")
            missed = hits - picks
            queues[rule] = {
                "captured": len(hits & picks),
                "missed": len(missed),
                "missed_ids": sorted(missed),
                "shared_with_slowest": len(picks & baseline),
                "new_hits": len((picks - baseline) & hits),
                "lost_hits": len((baseline - picks) & hits),
            }
    return {"reasons": reasons, "brier_delta_vs_timing_ci": bounds, "queues": queues}


def diagnostics(root):
    rows = read(root / "scores.json")
    results = read(root / "summary.json")
    return {
        key: compare(
            [r for r in rows if key == "all" or r["id"] not in results["excluded"]],
            results[key],
        )
        for key in ("all", "disjoint")
    }


if __name__ == "__main__":
    root = Path(sys.argv[1])
    save(root / "diagnostics.json", diagnostics(root))
