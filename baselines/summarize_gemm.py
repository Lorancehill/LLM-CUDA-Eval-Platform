"""Pick tile on rounds 0..6 and evaluate on 7..20. Never tune on held-out timings."""

import csv
import statistics
import sys
from collections import defaultdict


def summarize(stream):
    times = defaultdict(lambda: defaultdict(dict))
    checks = defaultdict(dict)
    for row in csv.DictReader(stream):
        shape = "x".join(row[k] for k in ("M", "N", "K"))
        name = row["method"]
        r = int(row["round"])
        if row["phase"] == "check":
            checks[shape, name][r] = int(row["errors"])
        elif row["phase"] == "time":
            if r in times[shape][name]:
                raise ValueError("Duplicate timing")
            times[shape][name][r] = float(row["us"])
    if not times:
        raise ValueError("Missing timing data")
    for shape, group in times.items():
        for name, values in group.items():
            if checks[shape, name] != {0: 0, 1: 0, 2: 0} or set(values) != set(
                range(21)
            ):
                raise ValueError(f"Incomplete results for {shape} {name}")

        def median(name, rounds):
            return statistics.median(group[name][i] for i in rounds)

        winner = min(
            ("tile8", "tile16", "tile32"), key=lambda name: median(name, range(7))
        )
        holdout = range(7, 21)
        base = median("cuBLAS", holdout)
        for name in group:
            t = median(name, holdout)
            yield [
                shape,
                name,
                round(t, 4),
                round(100 * base / t, 2),
                int(name == winner),
            ]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout)
    writer.writerow(["MxNxK", "method", "median_us", "pct_cublas", "selected_tile"])
    with open(sys.argv[1], encoding="utf8") as stream:
        writer.writerows(summarize(stream))
