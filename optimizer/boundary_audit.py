"""Replay independent orders, trim sensitivity and raw hardware measurements."""

import sys
from hashlib import sha256
from pathlib import Path
from statistics import median

from optimizer import boundary as b
from optimizer import boundary_profile as bp
from optimizer import boundary_recheck as check
from optimizer import grid_control as grid
from optimizer import ncu
from optimizer.boundary_report import contrast, measure, report
from optimizer.multi_report import ORDERS, load
from optimizer.profile_study import save
from optimizer.selective_report import read, same_json


def middle(root, arms, s, o):
    data, _ = load(root, arms, s, o)
    # Retain the central mirrored cycle(s) only.
    skip = 2 * len(data)
    if len(next(iter(data.values()))) <= 2 * skip:
        raise ValueError("insufficient rounds")
    return {a: median(v[skip:-skip]) for a, v in data.items()}


def audit(root):
    same_json(report(root), read(root / "summary.json"))
    path = root / "recheck"
    same_json(check.plan(), read(path / "plan.json"))
    load(path / "warmup", 8, check.SIZES[0], "first")
    bridge = {s: {o: measure(path, 8, s, o) for o in ORDERS} for s in check.SIZES}
    cfg = b.plan()["ncu"]
    path = root / "ncu"
    results = read(path / "summary.json")
    for n in cfg["n"]:
        for a in cfg["arms"]:
            key = f"{cfg['m']}x{n}x{cfg['k']}-{a}"
            raw = (path / (key + ".csv")).read_text()
            entry = results[key]
            same_json(entry, read(path / (key + ".json")))
            same_json(entry["sha"], sha256(b.m.source(a).encode()).hexdigest())
            same_json(entry["metrics"], ncu.parse(raw))
            same_json(entry["counters"], bp.counters(raw, bp.blocks(cfg["m"], n, a)))
    trimmed = []
    for s in grid.SIZES:
        r, _, k = b.m.dimensions(s)
        for o in ORDERS:
            x = middle(root / str(r), 8, s, o)
            y = middle(root / str(r), 8, f"{r}x97x{k}", o)
            t = middle(root / "grid", grid.ARMS, s, o)
            trimmed.append(
                {
                    "size": s,
                    "order": o,
                    "contrast": contrast(x, y, "small", "half_m"),
                    "grid_pct": {
                        a: 100 * (t["extra_" + a] / t[a] - 1) for a in grid.ARMS[:2]
                    },
                }
            )
    return {"middle_cycles": trimmed, "recheck": bridge}


if __name__ == "__main__":
    target = Path(sys.argv[1])
    save(target / "audit.json", audit(target))
