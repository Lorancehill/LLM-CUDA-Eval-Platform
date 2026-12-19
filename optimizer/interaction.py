"""Exploratory 2x2 factorial study of K depth and per-thread output size."""

import random

from gemm_shape import dimensions
from optimizer.actions import source as single
from optimizer.pilot import variant

SIZES = tuple(
    f"{side}x{side}x{k}" for side in (384, 640, 896, 1152) for k in (128, 1024)
)
ACTIONS = ("keep", "deep_k", "grow", "both")


def source(action):
    if action not in ACTIONS:
        raise ValueError("unknown action")
    return variant((32, 0, 8, 4)) if action == "both" else single(action)


def choice(size):
    m, n, k = dimensions(size)
    return "grow" if m * n >= 640**2 and k >= 512 else "deep_k"


def plan():
    order = [(s, a) for s in SIZES for a in ACTIONS]
    random.Random(121902).shuffle(order)
    return {
        "test": order,
        "reverse": order[::-1],
        "choices": {s: choice(s) for s in SIZES},
    }


# Frozen after the exploratory factorial study. Include both sides of 100 blocks.
HOLDOUT = (
    "448x448x384",
    "512x512x960",
    "576x576x384",
    "608x608x960",
    "672x672x384",
    "800x800x960",
    "256x1344x384",
    "1344x256x960",
    "320x1280x384",
    "1280x320x960",
    "513x705x417",
    "705x513x417",
)


def grid_choice(size):
    m, n, _ = dimensions(size)
    return "both" if ((m + 63) // 64) * ((n + 63) // 64) >= 100 else "deep_k"


def holdout_plan():
    order = [(s, a) for s in HOLDOUT for a in ACTIONS]
    random.Random(121903).shuffle(order)
    return {
        "test": order,
        "reverse": order[::-1],
        "choices": {s: grid_choice(s) for s in HOLDOUT},
        "primary": "grid_choice vs deep_k at 100 output blocks",
    }


def propose(size, parent):
    """Return a reviewable edit for the known FP32 fixture only. Never auto-release."""
    if parent != source("keep"):
        return None
    m, n, k = dimensions(size)
    if (m + 63) // 64 > 65535 or max(m, n, k) > 2**31 - 65:
        return None
    action = grid_choice(size)
    return {
        "shape": [m, n, k],
        "blocks": ((m + 63) // 64) * ((n + 63) // 64),
        "action": action,
        "candidate": source(action),
        "comparison": "deep_k" if action == "both" else "both",
        "required_checks": [
            "compile",
            "guards",
            "numerical_validation",
            "paired_retest",
        ],
    }
