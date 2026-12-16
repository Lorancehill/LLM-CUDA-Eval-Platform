"""Paired repeat-block inference and observed prefix costs, no network or GPU."""

import math

import numpy as np

SEED = 20261216
DRAWS = 10000
COSTS = ("tokens", "calls", "wall")
LEVELS = (50, 80, 90, 100)


def interval(samples):
    # Empirical quantiles, including probability mass at +infinity.
    ordered = np.sort(samples)
    return [
        float(ordered[i]) if np.isfinite(ordered[i]) else "inf"
        for i in (
            math.ceil(len(samples) * 0.025) - 1,
            math.ceil(len(samples) * 0.975) - 1,
        )
    ]


def weights(n):
    if n < 1:
        raise ValueError("No blocks")
    counts = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=DRAWS)
    counts.setflags(write=False)
    return counts


def matched(groups, expected=None):
    """Fail closed before sampling. Detect missing whole blocks with a frozen plan."""
    if set(groups) != set("ABC"):
        raise ValueError("Expected exactly A/B/C")
    n = len(groups["A"]) if expected is None else expected
    if type(n) is not int or n < 1:
        raise ValueError("Invalid planned repeats")
    result = {}
    for name, rows in groups.items():
        ids = [r["block"] for r in rows]
        if (
            len(ids) != n
            or any(type(i) is not int for i in ids)
            or sorted(ids) != list(range(1, n + 1))
        ):
            raise ValueError(f"{name}: missing, duplicate or unplanned repeat block")
        result[name] = sorted(rows, key=lambda r: r["block"])
    return result, weights(n)


def uncertainty(rows, counts=None):
    n = len(rows)
    if counts is None:
        counts = weights(n)
    elif counts.shape != (DRAWS, n) or [r["block"] for r in rows] != list(
        range(1, n + 1)
    ):
        raise ValueError("Misaligned bootstrap columns")
    best = np.array([r["best"] for r in rows])
    result = {"Q_ci95": interval(counts @ np.minimum(best, 1.0) / n)}
    costs = {}
    for key in COSTS:
        known = [r[key] for r in rows if r[key] is not None]
        result["known_" + key + "_n"] = len(known)
        result["known_mean_" + key] = sum(known) / len(known) if known else None
        if len(known) == n:
            costs[key] = (sum(known), counts @ np.array(known, dtype=float))
    for level in LEVELS:
        hit = (best >= level / 100).astype(int)
        nb = counts @ hit
        point = {}
        for key in COSTS:
            name = key + "_per_success"
            point[name] = point[name + "_ci95"] = None
            if key in costs:
                s, bs = costs[key]
                point[name] = float(s / hit.sum()) if hit.sum() else "inf"
                # A zero-hit pilot cannot estimate the sampling distribution.
                if hit.sum():
                    point[name + "_ci95"] = interval(
                        np.divide(bs, nb, out=np.full(DRAWS, np.inf), where=nb > 0)
                    )
        result[f"P{level}"] = point
    return result


def prefix_curve(rows, key, limits):
    """Restrict to completed attempts at each observed cumulative cost."""
    if any(not r["path"] or any(p[key] is None for p in r["path"]) for r in rows):
        return None
    points = []
    for c in limits:
        scores = [
            max((p["best"] for p in r["path"] if p[key] <= c), default=0) for r in rows
        ]
        points.append(
            {
                "limit": c,
                "Q": sum(min(x, 1) for x in scores) / len(rows),
                **{
                    f"P{t}": sum(x >= t / 100 for x in scores) / len(rows)
                    for t in LEVELS
                },
            }
        )
    return points


def lower(h, n):
    """One-sided Clopper-Pearson bound with tail probability .0125."""
    if not h:
        return 0.0
    lo, hi = 0.0, 1.0
    logs = [
        math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
        for k in range(h, n + 1)
    ]
    for _ in range(50):
        p = (lo + hi) / 2
        a, b = math.log(p), math.log1p(-p)
        tail = math.fsum(
            math.exp(v + k * a + (n - k) * b) for k, v in enumerate(logs, h)
        )
        if tail < 0.0125:
            lo = p
        else:
            hi = p
    return lo


def exact_p(plus, minus):
    # Keep numerator and denominator as Python integers up to the final division.
    m = plus + minus
    return min(
        1.0, 2 * sum(math.comb(m, k) for k in range(min(plus, minus) + 1)) / (1 << m)
    )


def contrast(left, right, level):
    if (
        not left
        or len(left) != len(right)
        or [x["block"] for x in left] != [x["block"] for x in right]
    ):
        raise ValueError("Unmatched repeat blocks")
    d = [
        int(x["best"] >= level / 100) - int(y["best"] >= level / 100)
        for x, y in zip(left, right, strict=True)
    ]
    n = len(d)
    plus, minus = d.count(1), d.count(-1)
    # Bonferroni rectangle for two discordant-cell probabilities.
    ci = [
        lower(plus, n) + lower(n - minus, n) - 1,
        1 - lower(n - plus, n) - lower(minus, n),
    ]
    p = exact_p(plus, minus)
    return {
        "n": n,
        "left_only": plus,
        "right_only": minus,
        "difference": sum(d) / n,
        "conservative_ci95": ci,
        "exact_mcnemar_p": p,
    }
