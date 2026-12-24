"""Replay long measurements without filtering noisy orders or pooling times."""

import csv
import sys
from pathlib import Path
from statistics import median

from optimizer import boundary as b
from optimizer import grid_control as grid
from optimizer import multi as m
from optimizer.multi_report import ORDERS, load
from optimizer.profile_study import save
from optimizer.selective_report import read, same_json


def measure(root, n, s, o):
    data, _ = load(root, n, s, o)
    r = m.assess(data)
    r["mad_pct"] = {
        a: 100 * median(abs(v - r["us"][a]) for v in values) / r["us"][a]
        for a, values in data.items()
    }
    return r


def contrast(x, y, a, control):
    return 100 * ((y[a] / y[control]) / (x[a] / x[control]) - 1)


def report(root):
    same_json(b.plan(), read(root / "plan.json"))
    rows = {}
    contrasts = []
    for r in b.ROWS:
        path = root / str(r)
        sweep = b.Sweep(r)
        same_json(sweep.plan(), read(path / "plan.json"))
        load(path / "warmup", 8, sweep.SIZES[0], "first")
        for s in sweep.SIZES:
            rows[s] = {o: measure(path, 8, s, o) for o in ORDERS}
        for k in b.INNER:
            for o in ORDERS:
                for n in (97, 100):
                    x = rows[f"{r}x96x{k}"][o]["us"]
                    y = rows[f"{r}x{n}x{k}"][o]["us"]
                    contrasts.append(
                        {
                            "m": r,
                            "k": k,
                            "order": o,
                            "n": n,
                            "small_vs_half_m": contrast(x, y, "small", "half_m"),
                            "half_n_vs_keep": contrast(x, y, "half_n", "keep"),
                            "raw_pct": {
                                a: 100 * (y[a] / x[a] - 1) for a in b.PROBE_ARMS
                            },
                        }
                    )
    path = root / "grid"
    same_json(grid.plan(), read(path / "plan.json"))
    load(path / "warmup", grid.ARMS, grid.SIZES[0], "first")
    control = {}
    for s in grid.SIZES:
        control[s] = {}
        for o in ORDERS:
            point = measure(path, grid.ARMS, s, o)
            t = point["us"]
            point["slowdown_pct"] = {
                a: 100 * (t["extra_" + a] / t[a] - 1) for a in grid.ARMS[:2]
            }
            control[s][o] = point
    return {
        "rows": rows,
        "contrasts": contrasts,
        "grid": control,
        "primary": all(x["small_vs_half_m"] > 0 for x in contrasts if x["n"] == 97),
        "grid_pass": all(
            v > 0
            for r in control.values()
            for p in r.values()
            for v in p["slowdown_pct"].values()
        ),
    }


def export(root, z):
    save(root / "summary.json", z)
    with (root / "sweep.csv").open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "M",
                "N",
                "K",
                "order",
                "winner",
                "flags",
                *m.ARMS,
                "cublas",
                "small_mad_pct",
            ]
        )
        for s, r in sorted(z["rows"].items(), key=lambda item: m.dimensions(item[0])):
            for o, p in r.items():
                w.writerow(
                    [
                        *m.dimensions(s),
                        o,
                        p["winner"],
                        " ".join(p["flags"]),
                        *[p["us"][a] for a in (*m.ARMS, "cublas")],
                        p["mad_pct"]["small"],
                    ]
                )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    export(root, report(root))
