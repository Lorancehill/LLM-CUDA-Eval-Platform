"""Exact unconditional power for two-sided exact McNemar at alpha=.05."""

import json
from functools import cache

import numpy as np


@cache
def critical(m):
    """Largest lower-tail count rejected by 2*BinomCDF(k;m,.5) <= 1/20."""
    if m == 0:
        return -1
    # Iterate independently so this also works for isolated large m.
    mass = 1
    cumulative = 0
    threshold = (1 << m) // 40
    for k in range(m // 2 + 1):
        cumulative += mass
        if cumulative > threshold:
            return k - 1
        mass = mass * (m - k) // (k + 1)
    raise ArithmeticError("Invalid rejection boundary")


def step(pmf, prob):
    result = np.zeros(len(pmf) + 1)
    result[:-1] = pmf * (1 - prob)
    result[1:] += pmf * prob
    return result


def powers(delta, discordance, limit=500):
    """Return power indexed by number of complete repeat blocks, including zero."""
    if not (0 <= abs(delta) <= discordance <= 1) or limit < 0:
        raise ValueError("Need |delta| <= discordance <= 1 and nonnegative limit")
    theta = 0.5 + 0.5 * delta / discordance if discordance else 0.5
    m_dist = direction = np.ones(1)
    cond = np.zeros(limit + 1)
    result = np.zeros(limit + 1)
    for n in range(1, limit + 1):
        direction = step(direction, theta)
        k = critical(n)
        if k >= 0:
            cond[n] = direction[: k + 1].sum() + direction[n - k :].sum()
        m_dist = step(m_dist, discordance)
        result[n] = m_dist @ cond[: n + 1]
    return result


def design(delta, q):
    values = powers(delta, q)
    hits = np.flatnonzero(values >= 0.8)
    return {
        "delta": delta,
        "discordance": q,
        "first_n_80": int(hits[0]) if len(hits) else None,
        "power": {str(n): float(values[n]) for n in (20, 100, 200, 250, 300, 350, 400)},
    }


if __name__ == "__main__":
    print(
        json.dumps(
            [
                design(delta, q)
                for delta, q in (
                    (0.1, 0.1),
                    (0.1, 0.2),
                    (0.1, 0.3),
                    (0.1, 0.4),
                    (0.1, 0.5),
                    (0.05, 0.2),
                    (0.15, 0.3),
                )
            ],
            indent=2,
        )
    )
