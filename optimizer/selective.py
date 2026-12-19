"""Frozen two-action experiment. Predict before probing, then score on new runs."""

import random
from math import isfinite
from statistics import median

from gemm_shape import dimensions
from optimizer import wave_study as wave

# Include the first capacity boundary, the disputed 180-208 region and extrapolation.
SIZES = (
    "640x960x320",
    "960x640x1024",
    "640x1024x640",
    "1057x565x1057",
    "384x960x256",
    "640x704x1024",
    "1024x512x384",
    "640x832x1280",
    "768x704x512",
    "832x768x1152",
    "637x1147x513",
    "1152x640x1280",
    "704x1088x256",
    "1088x704x1024",
    "1024x768x384",
    "761x1019x1153",
    "832x960x512",
    "960x832x1280",
    "576x1408x640",
    "1024x832x1024",
    "512x1664x320",
    "960x960x1152",
    "1024x1024x512",
    "1280x896x1024",
)
PHASES = ("probe", "test", "reverse")


def plan():
    rng = random.Random(121905)

    def order():
        return [
            (s, a)
            for s in rng.sample(SIZES, len(SIZES))
            for a in rng.sample(list(wave.PARAMS), 2)
        ]

    probe, test = order(), order()
    return {"probe": probe, "test": test, "reverse": test[::-1]}


def blocks(size):
    m, n, _ = dimensions(size)
    return ((m + 63) // 64) * ((n + 63) // 64)


def predict(size, history):
    """Use three distinct grid counts, so repeated shapes cannot dominate a vote."""
    grouped = {}
    for s, gain in history.items():
        if s == size or not isfinite(gain):
            raise ValueError("invalid training sample")
        grouped.setdefault(blocks(s), []).append(gain)
    if len(grouped) < 3:
        raise ValueError("insufficient grids")
    b = blocks(size)
    near = sorted(grouped, key=lambda n: (abs(n - b), n))[:3]
    gains = [median(grouped[n]) for n in near]
    weights = [1 / (1 + abs(n - b)) for n in near]
    estimate = sum(g * w for g, w in zip(gains, weights, strict=True)) / sum(weights)
    model = "both" if estimate > 0 else "deep_k"
    prior = wave.recommend(size, wave.SLOTS)
    reasons = []
    if b < min(grouped) or b > max(grouped):
        reasons.append("extrapolation")
    if abs(estimate) < 2:
        reasons.append("small_margin")
    if min(gains) <= 0 <= max(gains):
        reasons.append("split_vote")
    if prior != model:
        reasons.append("disagreement")
    return {
        "near": near,
        "estimate_pct": estimate,
        "model": model,
        "wave": prior,
        "reasons": reasons,
    }


def choose(prediction, times):
    if prediction["reasons"]:
        return min(wave.PARAMS, key=times.__getitem__)
    return prediction["model"]


def freeze(previous):
    from optimizer.wave_report import summarize

    history = {}
    for check in (False, True):
        data = summarize(previous, check=check)
        cap = data["capacity"]["both"]
        if cap["sms"] * cap["blocks_per_sm"] != wave.SLOTS:
            raise ValueError("training device mismatch")
        history.update({s: t["gain_pct"] for s, t in data["detail"].items()})
    return {"history": history, "predictions": {s: predict(s, history) for s in SIZES}}


if __name__ == "__main__":
    import asyncio
    import sys
    from pathlib import Path

    from optimizer.action_run import run
    from optimizer.profile_study import save

    previous, root = map(Path, sys.argv[1:])
    root.mkdir(parents=True, exist_ok=False)
    save(root / "frozen.json", freeze(previous))
    asyncio.run(run(root / "events", suite="selective"))
