"""Offline decision rules. No model calls, code execution or persistent learning."""

from dataclasses import dataclass
from math import isfinite
from statistics import median


@dataclass(frozen=True)
class Config:
    target: float = 0.8
    drift: float = 0.1
    margin: float = 0.03
    spread: float = 0.2
    history: int = 30


@dataclass(frozen=True)
class Trial:
    id: str
    session: str
    sha: str
    error: str = ""
    kernel: tuple = ()
    reference: tuple = ()
    shared: str = ""
    vector: str = ""
    label: str = ""
    repair: str = ""  # only filled after independent localization

    def __post_init__(self):
        if not self.id or not self.sha or not self.session:
            raise ValueError("missing provenance")
        if not self.error:
            for times in (self.kernel, self.reference):
                if len(times) != 5 or not all(isfinite(t) and t > 0 for t in times):
                    raise ValueError("incomplete timing")

    @property
    def us(self):
        return median(self.kernel)

    @property
    def base(self):
        return median(self.reference)

    @property
    def ratio(self):
        return self.base / self.us


def evidence(x, prior, config=Config()):
    """prior must contain only previous valid reference medians in this environment."""
    if x.error:
        raise ValueError("invalid trial")
    b = prior[-config.history :]
    if not all(isfinite(t) and t > 0 for t in b):
        raise ValueError("reference")
    center = median(b) if len(b) >= 5 else x.base
    lower = sorted(x.reference)[1]
    upper = sorted(x.kernel)[3]
    flags = []
    if len(b) < 5:
        flags.append("cold_start")
    if abs(x.base / center - 1) > config.drift:
        flags.append("drift")
    if any(max(y) / min(y) > 1 + config.spread for y in (x.reference, x.kernel)):
        flags.append("spread")
    if abs(x.ratio - config.target) <= config.margin:
        flags.append("boundary")
    # Rank only. Never used as a replacement performance measurement.
    return {"priority": min(lower, center) / upper, "flags": flags, "center": center}


def choose(prefix, cards_tried=(), config=Config()):
    if not 1 <= len(prefix) <= 3 or len({x.session for x in prefix}) != 1:
        raise ValueError("expected one nonempty session")
    if len({x.id for x in prefix}) != len(prefix):
        raise ValueError("duplicate ID")
    last = prefix[-1]
    ok = [x for x in prefix if not x.error]
    best = max(ok, key=lambda x: x.ratio, default=None)

    def emit(parent, action, why, checks=()):
        return {
            "best": best.id if best else "",
            "parent": parent.id if parent else "",
            "parent_sha": parent.sha if parent else "",
            "action": action,
            "reason": why,
            "required_checks": "|".join(checks),
        }

    if len(prefix) == 3:
        return emit(None, "finish", "budget")
    if last.error in ("api", "infra", "timeout", "unverified"):
        return emit(None, "hold", "infrastructure")
    if last.error:
        if (last.error, last.repair) in {
            ("misaligned", "guarded_scalar_tail"),
            ("compile", "local_syntax_fix"),
        } and not any(t.error == last.error for t in prefix[:-1]):
            return emit(
                last,
                last.repair,
                "verified_local_fault",
                ("verify_patch", "full_validation"),
            )
        if not best:
            return emit(
                None,
                "safe_baseline",
                "no_valid_parent",
                ("trusted_template", "full_validation"),
            )
    parent = best
    why = "screen_winner"
    if len(ok) == 2:
        prev, cur = ok
        # Never prefer a score increase when the new kernel itself took longer.
        if cur.ratio > prev.ratio and cur.us >= prev.us:
            parent = prev
            why = "conflicting_signs"
        elif cur.ratio > prev.ratio and cur.ratio - prev.ratio < config.margin:
            parent = prev
            why = "small_change"
    if last.error:
        why = "unlocalized_failure"
    if not last.error and len(ok) > 1 and last.sha == ok[-2].sha:
        why = "duplicate"
    # Suggestions only. No action may bypass a downstream safety check.
    actions = []
    if parent.shared == "False":
        actions.append(
            ("shared_tile", ("tile_bounds", "barrier_participation", "smem_limit"))
        )
    if parent.shared == "True":
        actions.append(
            (
                "thread_tile_neighbor",
                (
                    "identify_current_tile",
                    "register_budget",
                    "tile_bounds",
                    "smem_limit",
                ),
            )
        )
    if parent.vector == "False":
        v = (
            "vectorize_B_guarded",
            (
                "actual_B_address",
                "row_stride",
                "lane_offset",
                "bounds",
                "scalar_fallback",
            ),
        )
        if parent.label == "memory":
            actions.insert(0, v)
        else:
            actions.append(v)
    for action, checks in actions:
        if (parent.sha, action) not in cards_tried:
            return emit(parent, action, why, checks + ("full_validation",))
    return emit(parent, "inspect", "no_untried_supported_action")


def release(decision, proof):
    checks = decision["required_checks"].split("|")
    return bool(checks[0]) and all(proof.get(k) is True for k in checks)


def select(pool, budget, field="priority"):
    """Batch review queue, one candidate per unconfirmed session per pass."""
    if type(budget) != int or budget < 0:
        raise ValueError("budget")
    if len({x["id"] for x in pool}) != len(pool):
        raise ValueError("duplicate")
    if any(not isfinite(x[field]) for x in pool):
        raise ValueError("score")
    ranked = sorted(pool, key=lambda x: (-x[field], x["id"]))
    selected = []
    seen = set()
    reserve = []
    for row in ranked:
        if row["session"] in seen:
            reserve.append(row)
        else:
            selected.append(row)
            seen.add(row["session"])
    return (selected + reserve)[:budget]


def credit(parent, child, decision, proof, single_change, windows, min_gain=0.03):
    """Gate evidence for human review, never modify a production card."""
    if (
        not 0 < min_gain < 1
        or decision["parent"] != parent.id
        or parent.id == child.id
        or parent.error
        or child.error
        or parent.sha == child.sha
        or parent.session != child.session
        or decision["parent_sha"] != parent.sha
        or not release(decision, proof)
        or single_change is not True
        or len(windows) < 3
    ):
        return "abstain"
    gains = []
    for old, new, clean in windows:
        if clean is not True or not all(isfinite(t) and t > 0 for t in (old, new)):
            return "abstain"
        gains.append(1 - new / old)
    if min(gains) >= min_gain:
        return "positive_review"
    if max(gains) <= -min_gain:
        return "negative_review"
    return "abstain"
