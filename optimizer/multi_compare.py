"""Distinguish extra search space from timing changes across GPU runs."""

from statistics import mean

from optimizer import multi as m
from optimizer.multi_report import ORDERS, read, report, same_json, save


def compare(root):
    runs = {}
    for n in (4, 8):
        runs[n] = report(root / str(n), n)
        same_json(runs[n], read(root / str(n) / "summary.json"))
    detail = {}
    for s, t in runs[8]["detail"].items():
        paired = {}
        for phase in ORDERS:
            times = t["reference"][phase]["us"]
            four = min(m.pool(4), key=times.get)
            eight = min(m.pool(8), key=times.get)
            paired[phase] = {
                "four": four,
                "eight": eight,
                "gain_pct": 100 * (1 - times[eight] / times[four]),
                "gain_us": times[four] - times[eight],
            }
        detail[s] = paired
    return {
        "detail": detail,
        "extra_winner_both_orders": sum(
            all(t[p]["eight"] not in m.pool(4) for p in ORDERS) for t in detail.values()
        ),
        "mean_best_gain_pct": mean(
            r["gain_pct"] for t in detail.values() for r in t.values()
        ),
        "upper_savings_s": sum(
            r["gain_us"] for t in detail.values() for r in t.values()
        )
        * m.CALLS
        / 2e6,
        "extra_tuning_s": runs[8]["scores"]["staged"]["tuning_s"]
        - runs[4]["scores"]["staged"]["tuning_s"],
    }


if __name__ == "__main__":
    import sys
    from pathlib import Path

    root = Path(sys.argv[1])
    save(root / "comparison.json", compare(root))
