"""Estimate positive improvement, its magnitude, service cost and model dispersion."""

from dataclasses import dataclass
from math import isfinite, log1p

import numpy as np

from optimizer.features import inspect_source
from optimizer.forecast import fit, matrix, predict, static
from optimizer.replay import from_record


@dataclass(frozen=True)
class Example:
    session: str
    step: int
    x: tuple
    gain: float
    cost: float


def inputs(arm, prefix, code):
    """Only use measured predecessors and the current uncompiled source."""
    if arm not in ("B", "C") or len(prefix) not in (1, 2) or not code.strip():
        raise ValueError("unsupported input")
    prev = prefix[-1]
    best = max((t.ratio for t in prefix if not t.error), default=0.0)
    return (
        float(arm == "C"),
        len(prefix) - 1,
        best,
        float(bool(prev.error)),
        prev.ratio if not prev.error else 0.0,
        log1p(prev.us) if not prev.error else 0.0,
        float(prev.label == "memory"),
        log1p(len(code)),
        *static(inspect_source(code)),
    )


def examples(data, arm):
    sid = data["run_id"]
    prefix = []
    rows = []
    if (
        data["matrix_size"] != 512
        or data["feedback_enabled"] is not True
        or len(data["attempts"]) != 3
    ):
        raise ValueError(sid)
    for i, a in enumerate(data["attempts"], 1):
        if a["attempt"] != i:
            raise ValueError("attempt order")
        if i == 3 and a.get("infra_error") == "api" and not a.get("code"):
            break
        x = inputs(arm, prefix, a["code"]) if prefix else ()
        t = from_record(sid, a)
        if t.error not in ("", "candidate"):
            raise ValueError((sid, i, t.error))
        if prefix:
            cost = a["eval_wall_sec"] - a["gpu_queue_sec"]
            if not isfinite(cost) or cost <= 0 or a["gpu_queue_sec"] < 0:
                raise ValueError("bad cost")
            gain = max(0.0, t.ratio - x[2]) if not t.error else 0.0
            rows.append(Example(sid, i, x, gain, cost))
        prefix.append(t)
    return rows


def ridge(z, y, penalty):
    reg = np.eye(z.shape[1]) * penalty
    reg[0, 0] = 0.0
    return np.linalg.solve(z.T @ z + reg, z.T @ y).tolist()


def train(rows, penalty):
    x = np.asarray([r.x for r in rows])
    gain = np.array([r.gain for r in rows])
    cost = np.array([r.cost for r in rows])
    positive = gain > 0
    if not positive.any() or positive.all():
        raise ValueError("need both outcomes")
    classifier = fit(x, positive.astype(float), penalty)
    z = matrix(x, np.array(classifier["center"]), np.array(classifier["scale"]))
    return {
        "classifier": classifier,
        "magnitude": ridge(z[positive], gain[positive], penalty),
        "cost": ridge(z, cost, penalty),
    }


def estimates(model, x):
    m = model["classifier"]
    z = matrix(x, np.array(m["center"]), np.array(m["scale"]))
    return (
        predict(m, x),
        np.maximum(z @ model["magnitude"], 0.0),
        np.maximum(z @ model["cost"], 0.05),
    )


def errors(model, rows):
    y = np.array([r.gain for r in rows])
    c = np.array([r.cost for r in rows])
    p, m, t = estimates(model, [r.x for r in rows])
    return {
        "brier": float(np.mean((p - (y > 0)) ** 2)),
        "gain_mse": float(np.mean((p * m - y) ** 2)),
        "magnitude_mae": float(np.mean(abs(m[y > 0] - y[y > 0]))),
        "cost_mae": float(np.mean(abs(t - c))),
    }


def calibrate(rows, val):
    grid = {k: train(rows, k) for k in (0.1, 1.0, 10.0, 100.0)}
    losses = {k: errors(m, val) for k, m in grid.items()}
    g = min(grid, key=lambda k: losses[k]["gain_mse"])
    c = min(grid, key=lambda k: losses[k]["cost_mae"])
    # The cost regression uses the same design matrix, irrespective of penalty.
    model = dict(grid[g], cost=grid[c]["cost"])
    return model, {"gain_penalty": g, "cost_penalty": c, "validation": losses}


def ensemble(rows, penalty, count=64):
    groups = {}
    for row in rows:
        groups.setdefault(row.session, []).append(row)
    sessions = list(groups)
    rng = np.random.default_rng(121806)
    return [
        train(
            [
                r
                for i in rng.integers(len(sessions), size=len(sessions))
                for r in groups[sessions[i]]
            ],
            penalty,
        )
        for _ in range(count)
    ]


def predictions(model, replicas, rows):
    x = [r.x for r in rows]
    p, m, c = estimates(model, x)
    gains = []
    for replica in replicas:
        prob, mag, _ = estimates(replica, x)
        gains.append(prob * mag)
    uncertainty = np.std(gains, axis=0, ddof=1)
    return {
        (row.session, row.step): {
            "p": float(p[i]),
            "magnitude": float(m[i]),
            "cost": float(c[i]),
            "uncertainty": float(uncertainty[i]),
        }
        for i, row in enumerate(rows)
    }
