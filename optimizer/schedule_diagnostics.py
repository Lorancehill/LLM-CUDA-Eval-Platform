"""Secondary round-first controls and time to a fixed mean quality target."""

import sys
from pathlib import Path
from statistics import mean, median

from optimizer.profile_study import save
from optimizer.report import read
from optimizer.schedule_study import SEEDS, TrialCost, checkpoints, simulate
from optimizer.scheduler import EXTRA_RULES, RULES


def diagnose(batch):
    summary = {}
    for rule in (*RULES, *EXTRA_RULES):
        times = []
        counts = []
        equal_count = []
        snapshots = []
        for seed in SEEDS:
            trace = simulate(batch, rule, seed)
            if len(trace) != 2 * len(batch):
                raise ValueError("missing decisions")
            reached = next(
                ((i, v[0]) for i, v in enumerate(trace, 1) if v[1] >= 0.4), None
            )
            if reached:
                counts.append(reached[0])
                times.append(reached[1])
            equal_count.append(trace[len(batch) - 1][1])
            snapshots.append(checkpoints(batch, trace))
        summary[rule] = {
            "time_to_mean40": median(times) if times else None,
            "probes_to_mean40": median(counts) if counts else None,
            "ratio_half_count": mean(equal_count),
            "ratio_half_time": mean(r["0.5"]["ratio"] for r in snapshots),
            "ratio_quarter_time": mean(r["0.25"]["ratio"] for r in snapshots),
            "ratio_three_quarters": mean(r["0.75"]["ratio"] for r in snapshots),
            "probes_exploring": mean(r["0.5"]["explore"] for r in snapshots),
            "improved_exploring": mean(
                r["0.5"]["explore_improvements"] for r in snapshots
            ),
        }
    return summary


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for name in ("live", "disjoint", "historical"):
        batch = {
            sid: [TrialCost(**x) for x in steps]
            for sid, steps in read(root / f"{name}_inputs.json").items()
        }
        results = diagnose(batch)
        save(root / f"{name}_diagnostics.json", results)
        for rule, v in results.items():
            print(name, rule, [round(n, 4) for n in v.values()])
