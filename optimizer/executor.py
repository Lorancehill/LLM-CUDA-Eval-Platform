"""Concretize a proposed transformation. Produces a plan, not CUDA source."""

from dataclasses import dataclass
from math import prod


@dataclass(frozen=True)
class Layout:
    m: int
    n: int
    k: int
    ldb: int
    b_offset_bytes: int
    base_mod16: int | None
    dtype: str = "fp32"

    def __post_init__(self):
        if (
            min(self.m, self.n, self.k) <= 0
            or self.ldb < self.n
            or self.b_offset_bytes < 0
        ):
            raise ValueError("invalid layout")
        if self.base_mod16 is not None and self.base_mod16 not in range(16):
            raise ValueError("invalid pointer alignment")
        if (
            self.dtype != "fp32"
            or self.b_offset_bytes % 4
            or (self.base_mod16 is not None and self.base_mod16 % 4)
        ):
            raise ValueError("requires scalar-aligned fp32")


def load_b(layout, row, col):
    """Return a single legal row-major load instruction width, in elements."""
    if not (0 <= row < layout.k and 0 <= col < layout.n):
        return 0
    if layout.base_mod16 is None:
        return 1
    offset = layout.base_mod16 + layout.b_offset_bytes + 4 * (row * layout.ldb + col)
    return 4 if col + 3 < layout.n and offset % 16 == 0 else 1


def realize(decision, layout, resources, tried=()):
    """Return one conditional proposal. None means inspect before proceeding."""
    action = decision["action"]
    if action == "vectorize_B_guarded":
        if layout.n < 4 or layout.base_mod16 is None:
            return None
        return {
            "action": action,
            "width": 4,
            "scope": "B",
            "guard": "load_b",
            "fallback": "scalar",
        }
    if action not in ("thread_tile_neighbor", "shared_tile"):
        return None
    required = {
        "block_m",
        "block_n",
        "tile_k",
        "threads_limit",
        "smem_limit",
        "smem_bytes",
        "thread_m",
        "thread_n",
        "register_limit",
    }
    if not required <= resources.keys() or any(
        type(resources[k]) != int or resources[k] <= 0 for k in required
    ):
        return None
    r = resources
    bm, bn = r["block_m"], r["block_n"]
    if r["smem_bytes"] > r["smem_limit"]:
        return None
    if r["smem_bytes"] < 4 * (bm + bn) * r["tile_k"]:
        return None
    tm, tn = r["thread_m"], r["thread_n"]
    candidates = (
        [(tm, tn)]
        if action == "shared_tile"
        else [(tm * 2, tn), (tm, tn * 2), (tm // 2, tn), (tm, tn // 2)]
    )
    if r.get("spills", False):
        candidates.sort(key=prod)
    for m, n in candidates:
        if not m or not n or bm % m or bn % n or (m, n) in tried:
            continue
        threads = bm // m * (bn // n)
        if threads % 32 or threads > r["threads_limit"] or m * n > r["register_limit"]:
            continue
        return {
            "action": action,
            "thread_m": m,
            "thread_n": n,
            "threads": threads,
            "requires": [
                "compiler_resource_check",
                "edge_masks",
                "launch_dimensions",
                "validation",
            ],
        }
    return None


def rank_supported(options, budget):
    """Select among externally verified actions, with no learned claims."""
    allowed = []
    for opt in options:
        if opt.get("safe") is not True or opt.get("tried") is not False:
            continue
        if not (0 < opt["cost"] <= budget):
            continue
        if opt["source"] not in ("profile", "static", "unknown"):
            continue
        if not 0 <= opt["confirmed_wins"] <= opt["observations"]:
            continue
        allowed.append(opt)
    return min(
        allowed,
        key=lambda o: (
            ["profile", "static", "unknown"].index(o["source"]),
            -(o["confirmed_wins"] + 1) / (o["observations"] + 2),
            o["cost"],
            o["id"],
        ),
        default=None,
    )
