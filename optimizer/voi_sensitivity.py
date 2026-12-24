"""Post-hoc controls on measured VOI outcomes, never used for decisions."""

from itertools import combinations
from math import comb
from statistics import mean

from optimizer.voi import HORIZONS


def analyze(result):
    rows = {s: r for s, r in result["detail"].items() if r["third_needed"]}
    eligible = len(rows)
    results = {}
    for n in HORIZONS:
        scores = result["summary"][str(n)]
        k = scores["voi"]["probes"]
        actual = scores["voi"]["mean_net_s"]
        values = {}
        for s, t in rows.items():
            gain = mean(
                r["us"][t["strict"]] - r["us"][t["third"]] for r in t["ref"].values()
            )
            values[s] = gain * n / 1e6 - t["extra_s"]
        results[str(n)] = {
            "matched_random_s": sum(values.values()) * k / eligible if eligible else 0,
            "random_at_least_as_good": sum(
                sum(batch) >= actual for batch in combinations(values.values(), k)
            )
            / comb(eligible, k),
            "oracle_s": sum(max(v, 0) for v in values.values()),
            "net_by_size": values,
            "without_best_request_s": actual
            - max(
                [0]
                + [v for s, v in values.items() if n in rows[s]["policy"]["probe_at"]]
            ),
        }
    return results


if __name__ == "__main__":
    import sys
    from pathlib import Path

    from optimizer.profile_study import save
    from optimizer.report import read

    root = Path(sys.argv[1])
    save(root / "sensitivity.json", analyze(read(root / "summary.json")))
