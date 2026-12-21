"""Protect the direction shortlist and allocate extras by predicted missed time."""

import asyncio
import random
import sys
from hashlib import sha256
from pathlib import Path
from statistics import mean

from optimizer import hardware as h
from optimizer import risk
from optimizer.multi_report import ORDERS
from optimizer.profile_study import save
from optimizer.selective_report import read, same_json
from optimizer.shape_run import benchmark

PAIRS = (
    (1760, 91),
    (1888, 95),
    (2016, 99),
    (3328, 93),
    (3392, 93),
    (4160, 95),
    (4224, 95),
    (4416, 91),
    (4480, 91),
    (3264, 158),
    (752, 797),
    (816, 841),
)
SIZES = tuple(f"{a}x{b}x{k}" for a, b in PAIRS for k in (352, 736))
POLICIES = ("base", "grow", "small")
BUDGET = 12


def history(paths):
    rows = h.history(paths[:-1])
    data = read(paths[-1] / "summary.json")["rows"]
    same_json(sorted(data), sorted(h.SIZES))
    rows.update(data)
    if len(rows) != 198 or set(rows) & set(SIZES):
        raise ValueError("invalid training cohort")
    return rows


def benefit(row, s, extra):
    def gain(t):
        best = min(t[a] for a in risk.base(s))
        return max(0, 100 * (best / t[extra] - 1))

    return mean(gain(row[o]["us"]) for o in ORDERS)


def forecast(rows, cap, mode, sizes=SIZES):
    train = {s: h.vector(s, cap, mode) for s in rows}
    targets = {
        s: {a: benefit(row, s, a) for a in POLICIES[1:]} for s, row in rows.items()
    }
    out = {}
    for s in sizes:
        x = h.vector(s, cap, mode)
        dist = {
            t: sum((i - j) ** 2 for i, j in zip(x, y, strict=True))
            for t, y in train.items()
        }
        near = sorted(train, key=lambda t: (dist[t], t))[:5]
        weights = {t: 1 / (dist[t] + 0.01) for t in near}
        scores = {
            a: sum(weights[t] * targets[t][a] for t in near) / sum(weights.values())
            for a in POLICIES[1:]
        }
        out[s] = {
            "extra": max(scores, key=scores.get),
            "gain": max(scores.values()),
            "scores": scores,
            "near": near,
        }
    return out


def allocate(pred, budget=BUDGET):
    if not 0 <= budget <= len(pred):
        raise ValueError("invalid budget")
    order = sorted(pred)
    random.Random(198).shuffle(order)
    top = set(sorted(order, key=lambda s: -pred[s]["gain"])[:budget])
    return {s: v["extra"] if s in top else "base" for s, v in pred.items()}


class Study:
    SIZES = SIZES
    POLICIES = POLICIES

    def __init__(self, rows, cap):
        self.cap = cap
        self.pred = {
            mode: forecast(rows, cap, mode, self.SIZES) for mode in ("tile", "hardware")
        }
        self.choices = {mode: allocate(pred) for mode, pred in self.pred.items()}
        self.choices["fixed"] = {
            s: "grow" if i % 2 == i // 2 % 2 else "base"
            for i, s in enumerate(self.SIZES)
        }
        self.choices["same_grow"] = {
            s: "grow" if p != "base" else p for s, p in self.choices["hardware"].items()
        }

    def pool(self, p, s):
        if p not in POLICIES:
            raise ValueError("invalid branch")
        return risk.base(s) + (() if p == "base" else (p,))

    def schedule(self):
        for i in range(0, len(self.SIZES), 4):
            j = i // 4 % 3
            for p in POLICIES[j:] + POLICIES[:j]:
                yield p, self.SIZES[i : i + 4]

    def drivers(self):
        return {8: h.dev.program(self.SIZES)}

    async def verify(self, w, root):
        actual = await h.dev.read_device(w)
        same_json(self.cap, actual)
        save(root / "capacity.json", actual)

    def plan(self):
        return {
            "sizes": self.SIZES,
            "capacity": self.cap,
            "schedule": list(self.schedule()),
            "budget": BUDGET,
            "predictions": self.pred,
            "choices": self.choices,
            "sha": sha256(self.drivers()[8].encode()).hexdigest(),
            "calls": [10000, 100000, 500000],
            "primary": "In each order hardware must lower mean loss vs fixed grow and reduce >1% losses vs base without increasing worst loss vs base.",
            "secondary": "Compare against tile-only and same placements with grow; report selected time plus tuning.",
        }


async def run(root, paths):
    study = Study(history(paths), await h.dev.probe())
    await benchmark(root, study, runtime=True, warmup=True, verify_device=study.verify)


if __name__ == "__main__":
    root, *paths = map(Path, sys.argv[1:])
    asyncio.run(run(root, paths))
