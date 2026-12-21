"""Audit the six-probe contest against all 190 conditional random allocations."""

import sys
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from statistics import mean

from optimizer import generalization_report as rep
from optimizer import guarded_report as gr
from optimizer import residency_report as rr
from optimizer import upside_study as exp
from optimizer.multi_report import ORDERS
from optimizer.selective_report import read, same_json

STRATEGIES = ("hardware", "explore", "pure")


def comparison(losses, choices, core):
    """Exact expectations conditional on measured branches, preserving the top four."""
    if (
        len(core) != exp.CORE
        or len(set(core)) != exp.CORE
        or not set(core) <= set(losses)
    ):
        raise ValueError("invalid core")
    rest = [s for s in losses if s not in core]
    if len(rest) < exp.BUDGET - exp.CORE:
        raise ValueError("too few candidates")

    def evaluate(picks):
        values = [
            v["grow" if s in core or s in picks else "base"] for s, v in losses.items()
        ]
        return (
            sum(map(Fraction, values)) / len(values),
            max(values),
            sum(v > 1 for v in values),
        )

    trials = [evaluate(pair) for pair in combinations(rest, exp.BUDGET - exp.CORE)]
    random_mean = mean(t[0] for t in trials)
    result = {
        "count": len(trials),
        "random_mean": float(random_mean),
        "random_worst": mean(t[1] for t in trials),
        "random_above_one": mean(t[2] for t in trials),
    }
    baseline = evaluate({s for s, p in choices["hardware"].items() if p == "grow"})
    for name in STRATEGIES:
        branch = choices[name]
        picks = {s for s, p in branch.items() if p == "grow"}
        if (
            set(branch) != set(losses)
            or set(branch.values()) - {"base", "grow"}
            or len(picks) != exp.BUDGET
            or not set(core) <= picks
        ):
            raise ValueError("invalid reserved allocation")
        score, worst, above = evaluate(picks)
        result[name] = {
            "mean": float(score),
            "worst": worst,
            "above_one": above,
            "better_random_draws": sum(t[0] < score for t in trials),
            "tied_random_draws": sum(t[0] == score for t in trials),
            "saved_vs_random_pp": float(random_mean - score),
            "saved_vs_top_pp": float(baseline[0] - score),
            "passed": score < min(baseline[0], random_mean)
            and worst <= baseline[1]
            and above <= baseline[2],
        }
    return result


def audit(path, study, pure):
    same_json(study.cap, read(path / "capacity.json"))
    result = gr.report(path, study, supplement={"pure": pure})
    # Supplementary allocation was frozen separately before long measurements.
    branches = study.choices | {"pure": pure}
    checks = {}
    for o in ORDERS:
        losses = {
            s: {p: row[p][o]["loss"] for p in ("base", "grow")}
            for s, row in result["rows"].items()
        }
        checks[o] = comparison(losses, branches, study.core)
    result.pop("curve")
    result.pop("matched")
    result["comparison"] = checks
    result["passed"] = all(c["explore"]["passed"] for c in checks.values())
    return result


def hindsight(losses, core):
    """Descriptive lower bounds for this measured table, never fed to allocation."""
    ranked = sorted(losses, key=lambda s: losses[s]["grow"] - losses[s]["base"])
    free = ranked[: exp.BUDGET]
    locked = [*core, *[s for s in ranked if s not in core][: exp.BUDGET - len(core)]]

    def score(selected):
        return mean(v["grow" if s in selected else "base"] for s, v in losses.items())

    return {
        "free": free,
        "locked": locked,
        "free_mean": score(free),
        "locked_mean": score(locked),
        "lock_cost_pp": score(locked) - score(free),
    }


def aggregate(study, results, pure):
    if len(results) != 2:
        raise ValueError("both runs required")
    choices = (
        {p: dict.fromkeys(study.SIZES, p) for p in study.POLICIES}
        | study.choices
        | {"pure": pure}
    )
    data = rep.policy_metrics(results, choices)
    losses = {
        s: {p: data[p]["per_shape"][s]["mean"] for p in ("base", "grow")}
        for s in study.SIZES
    }
    pooled = comparison(losses, choices, study.core)
    pooled["rank_scope"] = (
        "Rank on per-shape means only. Gate uses individual readings."
    )
    return {
        "passed": all(r["passed"] for r in results),
        "pure_passed": all(
            r["comparison"][o]["pure"]["passed"] for r in results for o in ORDERS
        ),
        "policies": data,
        "comparison": pooled,
        "hindsight": hindsight(losses, study.core),
        "vs_top": {p: rr.compare(data, choices, p) for p in ("explore", "pure")},
        "reference_flags": sum(
            bool(row[o]["flags"])
            for r in results
            for row in r["rows"].values()
            for o in ORDERS
        ),
        "stable_reference": sum(
            len({r["rows"][s][o]["winner"] for r in results for o in ORDERS}) == 1
            for s in study.SIZES
        ),
    }


def replay(root, paths):
    cap = read(root / "run1" / "capacity.json")
    batches = [exp.studies(paths, cap, cls) for cls in (exp.Study, exp.Replicate)]
    extra = exp.supplement([b[0] for b in batches])
    same_json(extra, read(root / "supplement.json"))
    output = []
    for path, runs, pure in zip(
        (root, root / "replicate"), batches, extra["pure"], strict=True
    ):
        same_json(exp.freeze(runs), read(path / "frozen.json"))
        results = [
            audit(path / f"run{i}", study, pure) for i, study in enumerate(runs, 1)
        ]
        z = aggregate(runs[0], results, pure)
        output.append((path, runs, results, z, pure))
    return output


if __name__ == "__main__":
    root, *paths = map(Path, sys.argv[1:])
    for path, runs, results, z, pure in replay(root, paths):
        rep.export(path, runs, results, z, supplement={"pure": pure})
