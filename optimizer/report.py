"""Audit the pilot queue and classify evidence for the 2x4 -> 4x4 change."""

import json
import sys
from hashlib import sha256
from pathlib import Path
from statistics import mean, median

from optimizer.executor import Layout, realize
from optimizer.pilot import GRID, rank, variant
from optimizer.policy import Trial, choose, credit


def read(path):
    return json.loads(path.read_text())


def validate(row, params, n):
    k, s, _m, _t = params
    if (
        row["params"] != list(params)
        or row["id"] != "-".join(map(str, params))
        or row["session"] != f"{k}-{s}"
        or row["sha"] != sha256(variant(params).encode()).hexdigest()
        or row["errors"] != [0] * 5
        or row["guard"] != "pass"
        or any(len(row[x]) != n for x in ("kernel", "reference"))
    ):
        raise ValueError("inconsistent measurement")
    if type(row["calls"]) is not int or not 2 <= row["calls"] <= 50:
        raise ValueError("invalid batch size")
    for start in range(0, n, 5):
        Trial(
            row["id"],
            row["session"],
            row["sha"],
            kernel=row["kernel"][start : start + 5],
            reference=row["reference"][start : start + 5],
        )


def ratio(r):
    return median(r["reference"]) / median(r["kernel"])


def trial(row):
    return Trial(
        row["id"],
        row["session"],
        row["sha"],
        kernel=row["kernel"][:5],
        reference=row["reference"][:5],
        shared="True",
    )


def propose(a, decision, tried=()):
    if len(a["resources"]) != 1:
        return None
    f = a["features"]["tile"]
    res = a["resources"][0]
    limits = {
        "block_m": f["BM"],
        "block_n": f["BN"],
        "tile_k": f["BK"],
        "thread_m": f["TM"],
        "thread_n": f["TN"],
        "threads_limit": 1024,
        "smem_limit": 49152,
        "smem_bytes": res["smem_bytes"],
        "register_limit": 255,
        "spills": bool(res["spill_loads"] or res["spill_stores"]),
    }
    return realize(decision, Layout(512, 512, 512, 512, 0, 0), limits, tried)


def replay_grid(rows, adaptive):
    # Access a measured candidate only after choosing its tile.
    tiles = [(2, 4), (4, 4)]
    prefix = [trial(rows[t]) for t in tiles]
    if adaptive:
        d = choose(prefix)
        parent = next(rows[t] for t in tiles if rows[t]["id"] == d["parent"])
        plan = propose(parent, d, tiles)
        if not plan:
            raise ValueError("no supported tile")
        third = plan["thread_m"], plan["thread_n"]
    else:
        third = (8, 4)
    if third in tiles:
        raise ValueError("repeated tile")
    prefix.append(trial(rows[third]))
    return choose(prefix)["best"]


def audit(path):
    screen, confirm = [read(path / f"{phase}.json") for phase in ("screen", "confirm")]
    orders = read(path / "plan.json")["orders"]
    for rows, n, order in zip((screen, confirm), (5, 30), orders, strict=True):
        if sorted(map(tuple, order)) != sorted(GRID):
            raise ValueError("incomplete grid")
        for row, params in zip(rows, order, strict=True):
            validate(row, tuple(params), n)
    queue = read(path / "queue.json")
    if rank(screen) != queue:
        raise ValueError("queue mismatch")
    labels = {r["id"]: ratio(r) for r in confirm}
    print(
        "confirmed",
        sum(x >= 0.8 for x in labels.values()),
        "of",
        len(labels),
        "best",
        max(labels.values()),
    )
    for adaptive in (False, True):
        picks = []
        for session in sorted({r["session"] for r in screen}):
            table = {
                tuple(r["params"][2:]): r for r in screen if r["session"] == session
            }
            picks.append(replay_grid(table, adaptive))
        print(
            "adaptive" if adaptive else "fixed", picks, mean(labels[x] for x in picks)
        )
    for method, choices in queue.items():
        selected = [labels[x["id"]] for x in choices]
        print(method, mean(selected), sum(x >= 0.8 for x in selected))


def review(path, spec):
    k, s, *_ = spec["repair"]
    data = read(path / f"{k}-{s}.json")
    windows = []
    for pair, order in zip(data["windows"], spec["orders"], strict=True):
        if list(pair) != order or set(order) != {"repair", "rollback"}:
            raise ValueError("pair order")
        by_m = {}
        for key, r in pair.items():
            validate(r, tuple(spec[key]), 30)
            by_m[r["params"][2]] = r
        windows.append((by_m[2], by_m[4]))
    if len(windows) != 3:
        raise ValueError("incomplete windows")
    print(
        "repair gains",
        [
            round(
                1
                - median(pair["repair"]["kernel"]) / median(pair["rollback"]["kernel"]),
                4,
            )
            for pair in data["windows"]
        ],
    )
    a, b = windows[0]

    # Reconstruct a separate tile proposal, not credit for fixing syntax.
    parent, child = trial(a), trial(b)
    decision = choose([parent])
    plan = propose(a, decision)
    if not plan or (plan["thread_m"], plan["thread_n"]) != (4, 4):
        return "abstain"
    rows = [r for pair in windows for r in pair]
    proof = {
        "identify_current_tile": all(
            r["features"]["tile"]["TM"] == r["params"][2] for r in rows
        ),
        "register_budget": all(
            len(r["resources"]) == 1
            and 0 < (r["resources"][0]["registers"] or 0) <= 255
            and r["resources"][0]["spill_loads"]
            == r["resources"][0]["spill_stores"]
            == 0
            for r in rows
        ),
        "tile_bounds": all(
            r["features"]["block"] == [16, 64 // r["params"][2], 1] for r in rows
        ),
        "smem_limit": all(
            r["resources"][0]["smem_bytes"] == 512 * k <= 49152 for r in rows
        ),
        "full_validation": all(
            r["guard"] == "pass" and not any(r["errors"]) for r in rows
        ),
    }

    def clean(x, y):
        return abs(median(x["reference"]) / median(y["reference"]) - 1) <= 0.10 and all(
            max(r[field]) / min(r[field]) <= 1.2
            for r in (x, y)
            for field in ("kernel", "reference")
        )

    times = [
        (median(x["kernel"]), median(y["kernel"]), clean(x, y)) for x, y in windows
    ]
    single = all(
        x["params"] == [k, s, 2, 4] and y["params"] == [k, s, 4, 4] for x, y in windows
    )
    return credit(parent, child, decision, proof, single, times)


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
    pairs = Path(sys.argv[2])
    for spec in read(pairs / "plan.json"):
        print(spec["repair"], review(pairs, spec))
