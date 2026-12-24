"""Audit launch order, associate telemetry and retain anomalies in comparisons."""

import csv
from datetime import datetime, timedelta, timezone
from itertools import permutations
from math import isfinite, prod
from statistics import median

from gemm_shape import dimensions
from optimizer.interleave import ARMS, LIMITS, MODES, PHASES, SIZES, plan
from optimizer.profile_report import same_json
from optimizer.profile_study import save
from optimizer.report import read

ORDERS = tuple(permutations(range(3)))


def expected_arm(mode, j, rev):
    i = 179 - j if rev else j
    if mode:
        return ORDERS[i // 3 % 6][i % 3]
    return 2 if i % 3 == 1 else i // 90


def telemetry(path, offset):
    zone = timezone(timedelta(seconds=offset))
    with path.open() as f:
        for row in csv.reader(f, skipinitialspace=True):
            if len(row) != 6:
                raise ValueError("incomplete GPU sample")
            stamp = datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f").replace(
                tzinfo=zone
            )
            values = [float(x) for x in row[1:]]
            if not all(map(isfinite, values)):
                raise ValueError("invalid GPU sample")
            yield round(stamp.timestamp() * 1e6), values


def diagnostics(series):
    mid = median(series)
    windows = [median(series[i : i + 10]) for i in range(0, 60, 10)]
    ratio = max(windows) / min(windows)
    spikes = sum(abs(x / mid - 1) > LIMITS["outlier_ratio"] - 1 + 1e-12 for x in series)
    return {
        "us": mid,
        "window_ratio": ratio,
        "spikes": spikes,
        "mad_pct": median(abs(x - mid) for x in series) * 100 / mid,
    }


def parse(row, size, rev, gpu):
    for a in ARMS[:2]:
        same_json(row["checks"][a]["errors"], [0] * 5)
    events = row["events"]
    if len(events) != 360:
        raise ValueError("incomplete launch sequence")
    result = {}
    last = 0
    for stage in range(2):
        mode = stage ^ rev
        series = [[], [], []]
        for j, line in enumerate(events[stage * 180 : stage * 180 + 180]):
            m, index, a, calls, t, start, stop = line.split()
            start, stop = int(start), int(stop)
            t = float(t)
            arm = expected_arm(mode, j, rev)
            expected = max(2, min(50, int(50 * 512**3 / prod(dimensions(size)))))
            if (int(m), int(index), int(a), int(calls)) != (mode, j, arm, expected):
                raise ValueError("wrong launch order or batch")
            if not isfinite(t) or t <= 0 or start < last or stop <= start:
                raise ValueError("invalid timing")
            if j == 0:
                begin = start
            last = stop
            series[arm].append(t)
        metrics = {a: diagnostics(v) for a, v in zip(ARMS, series, strict=True)}
        samples = [v for ts, v in gpu if begin <= ts <= last]
        flags = [
            a + " drift"
            for a, r in metrics.items()
            if r["window_ratio"] > LIMITS["window_ratio"]
        ]
        flags.extend(a + " spike" for a, r in metrics.items() if r["spikes"])
        result[MODES[mode]] = {
            "metrics": metrics,
            "flags": flags,
            "gain": 100 * (1 - median(series[1]) / median(series[0])),
            "samples": len(samples),
            "gpu_ranges": [[min(v), max(v)] for v in zip(*samples, strict=True)],
        }
    return result


def report(root):
    same_json(read(root / "plan.json"), plan())
    gpu = list(telemetry(root / "gpu.csv", read(root / "env.json")["utc_offset"]))
    detail = {}
    for s in SIZES:
        runs = [
            parse(read(root / p / f"{s}.json"), s, i, gpu) for i, p in enumerate(PHASES)
        ]
        detail[s] = {}
        for mode in MODES:
            pair = [v[mode] for v in runs]
            refs = [v["metrics"]["cublas"]["us"] for v in pair]
            gains = [v["gain"] for v in pair]
            flags = [
                f"{p} {f}"
                for p, v in zip(PHASES, pair, strict=True)
                for f in v["flags"]
            ]
            if max(refs) / min(refs) > LIMITS["reference_ratio"]:
                flags.append("reference drift")
            flip = gains[0] * gains[1] < 0
            detail[s][mode] = {
                "runs": pair,
                "delta": abs(gains[0] - gains[1]),
                "flip": flip,
                "flags": flags,
                "review": bool(
                    flags or flip or min(map(abs, gains)) < LIMITS["tie_pct"]
                ),
            }
    summary = {}
    for mode in MODES:
        rows = [v[mode] for v in detail.values()]
        counts = [r["samples"] for v in rows for r in v["runs"]]
        if not sum(counts):
            raise ValueError("no matching GPU telemetry")
        summary[mode] = {
            "median_delta": median(v["delta"] for v in rows),
            "max_delta": max(v["delta"] for v in rows),
            "flips": sum(v["flip"] for v in rows),
            "flagged": sum(bool(v["flags"]) for v in rows),
            "review": sum(v["review"] for v in rows),
            "samples": sum(counts),
            "missing_windows": counts.count(0),
        }
    return {"summary": summary, "detail": detail}


if __name__ == "__main__":
    import sys
    from pathlib import Path

    root = Path(sys.argv[1])
    save(root / "summary.json", report(root))
