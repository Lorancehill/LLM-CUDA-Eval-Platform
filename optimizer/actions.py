"""One-step FP32 GEMM tile decisions. No target timings needed at inference."""

import random
from math import ceil, log2, prod
from statistics import mean

from gemm_shape import dimensions
from optimizer.pilot import variant

# BM, BN, BK, TM. TN stays at four.
TILES = {
    "keep": (64, 64, 16, 4),
    "half_m": (32, 64, 16, 4),
    "half_n": (64, 32, 16, 4),
    "small": (32, 32, 16, 4),
    "deep_k": (64, 64, 32, 4),
    "grow": (64, 64, 16, 8),
}
TRAIN = (
    "256",
    "512",
    "1024",
    "32x1024x512",
    "1024x32x512",
    "96x768x256",
    "768x96x256",
    "192x640x768",
    "640x192x768",
    "448x448x128",
    "225x481x257",
    "481x225x257",
)
TEST = (
    "352",
    "704",
    "48x960x384",
    "960x48x384",
    "80x832x576",
    "832x80x576",
    "160x736x640",
    "736x160x640",
    "416x416x96",
    "289x545x353",
    "545x289x353",
    "385x769x513",
)
RULES = ("keep", "fixed", "global", "neighbors", "padding")
MARGIN = 0.03


def source(action):
    bm, bn, bk, tm = TILES[action]
    code = variant((16, 0, 4, 4))
    if code.count("BM = 64, BN = 64") != 2:
        raise ValueError("unexpected fixture")
    return (
        code.replace("BM = 64, BN = 64", f"BM = {bm}, BN = {bn}")
        .replace("BK = 16", f"BK = {bk}")
        .replace("TM = 4", f"TM = {tm}")
        .replace("block(16, 16)", f"block({bn // 4}, {bm // tm})")
    )


def overhead(size, action):
    dims = dimensions(size)
    return prod(
        ceil(d / t) * t for d, t in zip(dims, TILES[action][:3], strict=True)
    ) / prod(dims)


def relative_work(size, action):
    return overhead(size, action) / overhead(size, "keep")


def distance(s, t):
    return sum(
        log2(a / b) ** 2 for a, b in zip(dimensions(s), dimensions(t), strict=True)
    )


def decide(size, train):
    if set(train) != set(TRAIN) or dimensions(size) in {dimensions(s) for s in TRAIN}:
        raise ValueError("expected the fixed training split and a new shape")
    nearest = sorted(TRAIN, key=lambda s: distance(size, s))[:3]
    estimates = {}
    choices = {"keep": "keep", "fixed": "grow"}
    for strategy in ("global", "neighbors", "padding"):
        pool = TRAIN if strategy == "global" else nearest
        ratios = {}
        for a in TILES:
            ratios[a] = mean(
                train[s][a]
                / train[s]["keep"]
                * (
                    relative_work(size, a) / relative_work(s, a)
                    if strategy == "padding"
                    else 1.0
                )
                for s in pool
            )
        winner = min(TILES, key=ratios.get)
        choices[strategy] = winner if ratios[winner] <= 1 - MARGIN else "keep"
        estimates[strategy] = ratios
    return {"nearest": nearest, "choices": choices, "estimated_relative_us": estimates}


def plan():
    rng = random.Random(121901)

    def order(sizes):
        pairs = [(s, a) for s in sizes for a in TILES]
        rng.shuffle(pairs)
        return pairs

    test = order(TEST)
    return {
        "tiles": TILES,
        "primary": "padding versus global; equal-weight mean time saving per shape",
        "margin": MARGIN,
        "train": order(TRAIN),
        "test": test,
        "reverse": test[::-1],
    }
