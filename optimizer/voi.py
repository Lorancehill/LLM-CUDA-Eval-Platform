"""Value of an optional third arbitration pass, conditional on strict fallback."""

import random
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import median

from optimizer import arbitrate as arb
from optimizer import deployment as dep
from optimizer.deployment_report import reconstruct

SIZES = tuple(
    f"{m}x{n}x{k}"
    for m, n in (
        (768, 1024),
        (1024, 768),
        (1008, 768),
        (768, 1008),
        (1088, 1088),
        (1152, 1088),
    )
    for k in (1312, 1440, 1568, 1696)
)
HORIZONS = (50000, 250000, 500000, 1000000)
PRIMARY = 500000
DRAWS = 1000


def resample(row, alternative, seed):
    """Preserve each balanced six-triplet block and common-mode drift within it."""
    data = [[], [], []]
    for line in row["events"]:
        _, arm, _, v = line.split()
        data[int(arm)].append(float(v))
    n = len(data[0])
    if n not in (12, 24, 30) or any(len(x) != n for x in data):
        raise ValueError("incomplete probe")
    rng = random.Random(seed)
    wins = 0
    for _ in range(DRAWS):
        starts = [6 * rng.randrange(n // 6) for _ in range(10)]
        trial = [[v for start in starts for v in x[start : start + 6]] for x in data]
        wins += arb.assess(trial)["state"] == alternative
    return wins / DRAWS


def value(probs, gaps, cost, calls):
    if (
        len(probs) != 2
        or len(gaps) != 2
        or type(calls) is not int
        or calls < 1
        or not isfinite(cost)
        or cost <= 0
        or not all(0 <= p <= 1 for p in probs)
        or not all(map(isfinite, gaps))
    ):
        raise ValueError("invalid expected value inputs")
    return (probs[0] * gaps[1] + probs[1] * gaps[0]) * calls / 2e6 - cost


class Policy:
    def __init__(self, previous):
        costs = []
        for folder, pool in [(previous, dep.SIZES), (previous / "stress", dep.STRESS)]:
            rows = reconstruct(folder, pool)
            costs.extend(t["extra_s"] for t in rows.values() if t["third_needed"])
        if len(costs) != 3:
            raise ValueError("historical cost set changed")
        self.cost = median(costs)

    def config(self):
        return {
            "cost_s": self.cost,
            "calls": HORIZONS,
            "primary": PRIMARY,
            "draws": DRAWS,
            "source_sha": sha256(Path(__file__).read_bytes()).hexdigest(),
            "criterion": "At 500k projected uses, exceed both never and always in both timing orders, with at least one accepted and one skipped third pass and unchanged labels.",
        }

    def predict(self, s, first, second):
        before = dep.decide(s, first, second)
        base = before["strict"]
        if not before["third_needed"]:
            return {"eligible": False, "base": base}
        alt = next(a for a in dep.ARMS if a != base)
        rows = (first, second)
        clean = not any(r["decision"]["flags"] for r in rows)
        gaps = []
        for r in rows:
            times = dep.closed_loop.times(r["events"])
            gaps.append(times[base] - times[alt])
        probs = (
            [resample(row, alt, f"voi-1-{s}-{i}") for i, row in enumerate(rows)]
            if clean
            else None
        )
        estimates = (
            {str(n): value(probs, gaps, self.cost, n) for n in HORIZONS}
            if clean
            else {}
        )
        return {
            "eligible": True,
            "base": base,
            "alternative": alt,
            "clean": clean,
            "switch_rates": probs,
            "savings_us": gaps,
            "estimate_s": estimates,
            "probe_at": [n for n in HORIZONS if clean and estimates[str(n)] > 0],
            "direct": alt if clean and min(gaps) > 0 else base,
        }


if __name__ == "__main__":
    import asyncio
    import sys

    previous, root = map(Path, sys.argv[1:])
    asyncio.run(dep.run(root, SIZES, policy=Policy(previous)))
