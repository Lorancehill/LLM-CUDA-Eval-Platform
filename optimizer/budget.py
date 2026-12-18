"""Finite-action GEMM study. Budget counts distinct nonbaseline probes."""

import random
from hashlib import sha256
from itertools import combinations
from statistics import mean, median, pstdev

from optimizer.pilot import PIN, ROOT, variant

PINS = {
    "scalar": PIN,
    "vector": "7a345fc7cf3447d9423086c622a6854933bf406ae61004a5d9a0ea57d6072f17",
}
ACTIONS = ("flip_x", "flip_y", "padding", "unroll4")
TRAIN = (256, 512, 1024)
TEST = (320, 768, "641x449x321", "384x896x512")
RULES = ("random", "gain", "uncertainty", "adaptive")
THRESHOLD = 0.03


def source(family, action):
    if action not in ("base", *ACTIONS) or family not in PINS:
        raise ValueError("unexpected variant")
    if family == "scalar":
        code = variant((16, 0, 4, 4))
        if action == "padding":
            code = code.replace("As[BM][BK]", "As[BM][BK + 1]").replace(
                "Bs[BK][BN]", "Bs[BK][BN + 1]"
            )
        if action == "flip_x":
            code = code.replace("threadIdx.x * TN + j", "threadIdx.x + j * blockDim.x")
        if action == "flip_y":
            code = code.replace("threadIdx.y * TM + i", "threadIdx.y + i * blockDim.y")
    else:
        raw = (ROOT / "protocols/v2.1/kernels/08B3.cuh").read_bytes()
        if sha256(raw).hexdigest() != PINS[family]:
            raise ValueError("fixture changed")
        code = raw.decode()
        # Vector accesses require row alignment in addition to bounds.
        for dim in ("K", "N"):
            code = code.replace(
                f"gc + 3 < {dim})", f"gc + 3 < {dim} && {dim} % 4 == 0)"
            )
        if action == "padding":
            code = code.replace("[TILE + 1]", "[TILE]")
        if action in ("flip_x", "flip_y"):
            axis = action[-1]
            base, index = ("col", "j") if axis == "x" else ("row", "i")
            for i in range(4):
                code = code.replace(
                    f"t{axis} * 4 + {i}", f"t{axis} + blockDim.{axis} * {i}"
                )
            code = code.replace(
                f"{base}Base + {index};", f"{base}Base + {index} * blockDim.{axis};"
            ).replace(f"+ t{axis} * 4;", f"+ t{axis};")
    if action == "unroll4":
        code = code.replace(
            "#pragma unroll\n        for (int k =",
            "#pragma unroll 4\n        for (int k =",
        )
    return code


def plan():
    rng = random.Random(121802)

    def order(sizes):
        rows = [(s, f, a) for s in sizes for f in PINS for a in ("base", *ACTIONS)]
        rng.shuffle(rows)
        return rows

    screen = order(TEST)
    return {
        "train": order(TRAIN),
        "screen": screen,
        "confirm": screen[::-1],
        "primary_budget": 2,
        "threshold": THRESHOLD,
        "methods": RULES,
        "pins": PINS,
    }


def history(rows, family):
    out = []
    for size in TRAIN:
        base = median(rows[size, family, "base"]["kernel"])
        gains = {}
        costs = {}
        for a in ACTIONS:
            r = rows[size, family, a]
            us = median(r["kernel"])
            gains[a] = 1 - us / base
            costs[a] = (us + median(r["reference"])) / base
        out.append((gains, costs))
    return out


def choose(history, rule, budget, probe):
    """probe is the only source of current-shape gains. Never request a fifth option."""
    if type(budget) != int or not 1 <= budget <= len(ACTIONS) or rule not in RULES:
        raise ValueError("study parameters")

    def run(options):
        seen = {}
        for _ in range(budget):
            weights = [
                1 / (1 + sum(((g[a] - v) / 0.10) ** 2 for a, v in seen.items()))
                if rule == "adaptive"
                else 1
                for g, _ in history
            ]

            def score(a, weights=weights):
                gains = [g[a] for g, _ in history]
                if rule == "gain":
                    return mean(gains)
                if rule == "uncertainty":
                    return pstdev(gains)
                # Expected improvement over the best observed gain, per predicted event cost.
                best = max(THRESHOLD, *seen.values()) if seen else THRESHOLD
                excess = [max(0, v - best) for v in gains]
                cost = sum(w * c[a] for w, (_, c) in zip(weights, history, strict=True))
                return sum(w * x for w, x in zip(weights, excess, strict=True)) / cost

            a = (
                options[len(seen)]
                if options
                else max((a for a in ACTIONS if a not in seen), key=score)
            )
            seen[a] = probe(a)
        best = max(seen, key=seen.get)
        return {
            "probes": list(seen),
            "selected": best if seen[best] >= THRESHOLD else "base",
        }

    if rule == "random":
        return [run(subset) for subset in combinations(ACTIONS, budget)]
    return [run(None)]
