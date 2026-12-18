"""Offline success forecasts for v2.1 B/C sessions. No generated code execution."""

import json
import math
import sqlite3
import sys
from pathlib import Path

import numpy as np

from optimizer.profile_study import save

MODES = ("timing", "parent", "candidate")
SQL = """
SELECT s.id,s.split,s.arm,t.step,t.hit,t.reward,p.us,p.ref,p.ratio,p.label,
       b.us AS fastest,src.features AS parent,nxt.features AS candidate
FROM transitions t JOIN sessions s ON t.session=s.id
JOIN attempts p ON p.session=s.id AND p.step=t.step
JOIN attempts b ON b.session=s.id AND b.step=t.incumbent_step
JOIN sources src ON src.sha=p.sha
JOIN attempts c ON c.session=s.id AND c.step=t.step+1
JOIN sources nxt ON nxt.sha=c.sha
WHERE s.arm IN ('B','C') AND t.hit IS NOT NULL AND s.split!='purged'
ORDER BY s.rep,s.arm,t.step
"""


def static(f):
    return [
        float(f.get(k) or 0)
        for k in ("has_shared_mem", "has_vectorized_load", "has_restrict", "barriers")
    ] + [
        math.log1p(x or 0)
        for x in [
            f.get("threads"),
            *(f.get("tile", {}).get(k) for k in ("BM", "BN", "BK", "TM", "TN")),
        ]
    ]


def features(
    mode, *, arm, step, us, ref, fastest, label=None, parent=None, candidate=None
):
    """Use the last argument only once the next source has been generated."""
    if (
        mode not in MODES
        or arm not in ("B", "C")
        or step not in (1, 2)
        or not all(math.isfinite(v) and v > 0 for v in (us, ref, fastest))
        or fastest > us
    ):
        raise ValueError("unexpected context")
    x = [
        float(arm == "C"),
        step - 1,
        math.log(us),
        math.log(ref),
        ref / us,
        math.log(us / fastest),
    ]
    if mode != "timing":
        x += [float(label == "memory"), *static(parent)]
    if mode == "candidate":
        x += static(candidate)
    return x


def inputs(row, mode):
    return features(
        mode,
        arm=row["arm"],
        step=row["step"],
        us=row["us"],
        ref=row["ref"],
        fastest=row["fastest"],
        label=row["label"],
        parent=json.loads(row["parent"]) if mode != "timing" else None,
        candidate=json.loads(row["candidate"]) if mode == "candidate" else None,
    )


def logistic(x):
    return 1 / (1 + np.exp(-np.clip(x, -35, 35)))


def matrix(x, center, scale):
    return np.column_stack(
        [np.ones(len(x)), np.clip((np.asarray(x) - center) / scale, -5, 5)]
    )


def fit(x, y, penalty):
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-6)
    z = matrix(x, center, scale)
    w = np.zeros(z.shape[1])
    ridge = np.eye(len(w)) * penalty
    ridge[0, 0] = 0
    for _ in range(60):
        p = logistic(z @ w)
        grad = z.T @ (p - y) + ridge @ w
        delta = np.linalg.solve((z.T * (p * (1 - p))) @ z + ridge, grad)
        w -= delta
        if np.max(abs(delta)) < 1e-8:
            break
    else:
        raise ValueError("solver failed to converge")
    return {
        "penalty": penalty,
        "center": center.tolist(),
        "scale": scale.tolist(),
        "weights": w.tolist(),
    }


def predict(model, x):
    return logistic(
        matrix(x, np.array(model["center"]), np.array(model["scale"]))
        @ model["weights"]
    )


def probability(model, **context):
    return float(predict(model, [features(model["mode"], **context)])[0])


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def metrics(rows, p, y):
    pos = p[y == 1][:, None]
    neg = p[y == 0]
    auc = float(np.mean((pos > neg) + 0.5 * (pos == neg)))
    return {
        "brier": brier(p, y),
        "auc": auc,
        "predicted": float(p.mean()),
        "actual": float(y.mean()),
    }


def paired_bootstrap(rows, y, p, q):
    """Brier difference, resampling whole sessions separately within each arm."""
    rng = np.random.default_rng(121803)
    totals = np.zeros((4000, 2))
    for arm in ("B", "C"):
        sessions = {}
        for r, t, v, w in zip(rows, y, p, q, strict=True):
            if r["arm"] == arm:
                a = sessions.setdefault(r["id"], [0.0, 0])
                a[0] += (v - t) ** 2 - (w - t) ** 2
                a[1] += 1
        pairs = np.asarray(list(sessions.values()))
        totals += pairs[rng.integers(len(pairs), size=(4000, len(pairs)))].sum(axis=1)
    return np.quantile(totals[:, 0] / totals[:, 1], [0.025, 0.975]).tolist()


def run(dbfile, dest):
    db = sqlite3.connect(dbfile.resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    try:
        overlap = db.execute("""select fingerprint from sources join attempts using(sha)
        join sessions on sessions.id=attempts.session where fingerprint!='' and split!='purged'
        group by fingerprint having count(distinct split)>1 limit 1""").fetchone()
        if overlap:
            raise ValueError("source overlap")
        records = list(db.execute(SQL))
    finally:
        db.close()
    parts = [
        [r for r in records if r["split"] == s] for s in ("train", "validation", "test")
    ]
    train, val, test = parts
    yt, yv, y = [np.array([r["hit"] for r in rows]) for rows in parts]
    dest.mkdir(parents=True, exist_ok=False)
    models = {}
    for mode in MODES:
        xt, xv = [np.asarray([inputs(r, mode) for r in rows]) for rows in (train, val)]
        grid = [fit(xt, yt, penalty) for penalty in (0.1, 1, 10, 100)]
        model = min(grid, key=lambda m: brier(predict(m, xv), yv))
        models[mode] = dict(
            model, mode=mode, validation_brier=brier(predict(model, xv), yv)
        )
    save(dest / "models.json", models)
    preds = {"constant": np.full(len(y), yt.mean())}
    for mode, m in models.items():
        preds[mode] = predict(m, [inputs(r, mode) for r in test])
    result = {
        "counts": list(map(len, parts)),
        "sessions": [len({r["id"] for r in part}) for part in parts],
        "metrics": {k: metrics(test, p, y) for k, p in preds.items()},
        "brier_delta_ci": {
            f"{a}-{b}": paired_bootstrap(test, y, preds[a], preds[b])
            for a, b in [
                ("parent", "timing"),
                ("candidate", "parent"),
                ("candidate", "timing"),
            ]
        },
    }
    save(
        dest / "test.json",
        [
            dict(
                id=r["id"],
                step=r["step"],
                hit=r["hit"],
                reward=r["reward"],
                **{k: float(p[i]) for k, p in preds.items()},
            )
            for i, r in enumerate(test)
        ],
    )
    save(dest / "summary.json", result)
    print(result)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
