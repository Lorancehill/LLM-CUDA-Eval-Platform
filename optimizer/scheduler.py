"""Schedule ready candidates. No access to future trial outcomes or runtimes."""

from dataclasses import dataclass
from math import isfinite
from random import Random

RULES = ("fifo", "random", "slowest", "score", "explore", "adaptive")


@dataclass(frozen=True)
class Ready:
    session: str
    step: int
    best: float
    probability: float | None

    def __post_init__(self):
        if (
            not self.session
            or self.step not in (2, 3)
            or not isfinite(self.best)
            or self.best < 0
        ):
            raise ValueError("invalid prefix")
        p = self.probability
        if p is not None and not 0 <= p <= 1:
            raise ValueError("invalid score")

    @property
    def p(self):
        return self.probability if self.probability is not None else 0.5

    @property
    def bucket(self):
        return self.step, -1 if self.probability is None else min(3, int(4 * self.p))


EXTRA_RULES = ("round_score", "round_explore")


class Scheduler:
    def __init__(self, rule, seed):
        if rule not in (*RULES, *EXTRA_RULES):
            raise ValueError("unknown rule")
        self.rule = rule
        self.rng = Random(seed)
        self.count = 0
        self.history = {}

    def priority(self, item):
        if self.rule == "slowest":
            return -item.best
        if self.rule != "adaptive":
            return item.p
        # Four pseudo-observations: 2 seconds per evaluation, frozen success prior.
        n, elapsed, successes = self.history.get(item.bucket, (0, 0.0, 0))
        p = (4 * item.p + successes) / (4 + n)
        seconds = (8 + elapsed) / (4 + n)
        return p * max(0.8 - item.best, 0) / seconds

    def pick(self, queue):
        """Queue order breaks ties. Every fifth exploration probes the lower score half."""
        if not queue:
            raise ValueError("empty queue")
        if self.rule in EXTRA_RULES:
            step = min(x.step for x in queue)
            queue = [x for x in queue if x.step == step]
        if self.rule == "fifo":
            return queue[0], False
        if self.rule == "random":
            return self.rng.choice(queue), False
        if (
            self.rule in ("explore", "adaptive", "round_explore")
            and self.count % 5 == 4
            and len(queue) > 1
        ):
            low = sorted(queue, key=lambda x: x.p)[: len(queue) // 2]
            return self.rng.choice(low), True
        return max(queue, key=self.priority), False

    def observe(self, item, seconds, new_best):
        if (
            not isfinite(seconds)
            or seconds <= 0
            or not isfinite(new_best)
            or new_best < item.best
        ):
            raise ValueError("invalid observation")
        n, total, wins = self.history.get(item.bucket, (0, 0.0, 0))
        improved = new_best > item.best and (
            item.best == 0 or new_best >= item.best / 0.97
        )
        self.history[item.bucket] = n + 1, total + seconds, wins + int(improved)
        self.count += 1
