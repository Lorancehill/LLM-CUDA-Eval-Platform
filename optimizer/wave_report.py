"""Join replay-checked NCU counters with separate, order-balanced event timings."""

from hashlib import sha256
from pathlib import Path
from statistics import median

from gemm_shape import dimensions
from optimizer import ncu
from optimizer import wave_study as study
from optimizer.action_report import load, read, same_json
from optimizer.interaction import grid_choice, source
from optimizer.profile_study import save


def geometry(size, cap):
    m, n, _ = dimensions(size)
    blocks = ((m + 63) // 64) * ((n + 63) // 64)
    slots = cap["sms"] * cap["blocks_per_sm"]
    return {
        "blocks": blocks,
        "slots": slots,
        "waves": blocks / slots,
        "theoretical_pct": 100
        * cap["threads"]
        * cap["blocks_per_sm"]
        / cap["max_threads_per_sm"],
    }


def counters(root, size, a):
    samples = []
    for phase in ("forward", "reverse"):
        d = root / "ncu" / phase
        row = read(d / f"{size}-{a}.json")
        metrics = ncu.parse((d / f"{size}-{a}.csv").read_text())
        same_json(
            [row[k] for k in ("size", "params", "sha", "metrics")],
            [size, study.PARAMS[a], sha256(source(a).encode()).hexdigest(), metrics],
        )
        samples.append(metrics)
    return {k: median(r[k] for r in samples) for k in ncu.METRICS}


def summarize(root, *, check=False):
    d = root / ("check" if check else "events")
    suite = "wave_check" if check else "waves"
    schedule = study.check_plan() if check else study.plan()
    same_json(read(d / "plan.json"), schedule)
    times = [load(d, p, suite=suite) for p in study.PHASES]
    caps = {}
    result = {}
    for size in study.CHECK if check else study.SIZES:
        gains = [100 * (1 - t[size]["both"] / t[size]["deep_k"]) for t in times]
        entry = {
            "gains": gains,
            "gain_pct": median(gains),
            "wins": sum(g > 0 for g in gains),
        }
        for a in study.PARAMS:
            for p in study.PHASES:
                cap = read(d / p / f"{size}-{a}.json")["capacity"]
                same_json(cap, caps.setdefault(a, cap))
            entry[a] = dict(
                us=median(t[size][a] for t in times),
                metrics=None if check else counters(root, size, a),
                **geometry(size, cap),
            )
        if check:
            if entry["both"]["slots"] != schedule["slots"]:
                raise ValueError("device capacity mismatch")
            action = schedule["choices"][size]
            entry["action"] = action
            entry["vs_grid_pct"] = median(
                100 * (1 - t[size][action] / t[size][grid_choice(size)]) for t in times
            )
        result[size] = entry
    return {"capacity": caps, "detail": result}


if __name__ == "__main__":
    import sys

    root = Path(sys.argv[1])
    check = sys.argv[2:] == ["--check"]
    if sys.argv[2:] and not check:
        raise SystemExit("expected ROOT [--check]")
    save(
        root / ("validation.json" if check else "summary.json"),
        summarize(root, check=check),
    )
