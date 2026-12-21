"""Exact uniform counterfactuals on shared shortlists and independent long timings."""

import sys
from fractions import Fraction
from pathlib import Path
from statistics import mean

from optimizer import generalization_report as rep
from optimizer import guarded_report as gr
from optimizer import residency_report as rr
from optimizer import window_contest as wc
from optimizer.multi_report import ORDERS
from optimizer.selective_report import read, same_json


def routing(choices, inside, budget):
    """Separate forced, competing and excluded slots under the capacity rule."""
    sizes = set(choices)
    inside = set(inside)
    if not inside <= sizes or not 0 <= budget <= len(sizes):
        raise ValueError("invalid window or budget")
    if set(choices.values()) - {"base", "grow"}:
        raise ValueError("ranking ablation requires grow only")
    chosen = {s for s, v in choices.items() if v == "grow"}
    if len(chosen) != budget or len(chosen & inside) != min(budget, len(inside)):
        raise ValueError("choice violates window priority")
    forced = inside if len(inside) <= budget else set()
    eligible = sizes - inside if len(inside) <= budget else inside
    slots = budget - len(forced)
    probability = Fraction(slots, len(eligible)) if eligible else 0
    return {
        s: 1 if s in forced else probability if s in eligible else 0 for s in choices
    }


def ablation(losses, choices, inside, budget):
    prob = routing(choices, inside, budget)
    if set(losses) != set(choices):
        raise ValueError("loss table does not match cohort")
    # Exact arithmetic on the measured floats prevents roundoff from winning a tie.
    gains = {s: Fraction(r["base"]) - Fraction(r["grow"]) for s, r in losses.items()}
    free = {s: p for s, p in choices.items() if 0 < prob[s] < 1}
    n = len(losses)
    delta = {s: (int(choices[s] == "grow") - prob[s]) * gains[s] for s in choices}
    actual = mean(losses[s][p] for s, p in choices.items())
    # Common fixed branches cancel exactly. Positive differences favor ranking.
    advantage = float(mean(delta.values()))
    return {
        "model": actual,
        "uniform_window": float(
            mean(Fraction(losses[s]["base"]) - prob[s] * gains[s] for s in choices)
        ),
        "uniform_window_above_one": float(
            sum(
                (1 - prob[s]) * (losses[s]["base"] > 1)
                + prob[s] * (losses[s]["grow"] > 1)
                for s in choices
            )
        ),
        "uniform": mean(losses[s]["base"] - budget / n * gains[s] for s in choices),
        "advantage_pp": advantage,
        "pair_effect": rep.pair_effect([float(x) for x in delta.values()]),
        "competing": len(free),
        "slots": sum(p == "grow" for p in free.values()),
        "rank": gr.matched_counts(losses, free),
        "contribution_pp": {s: float(v / n) for s, v in delta.items()},
    }


def audit_run(path, study):
    same_json(study.cap, read(path / "capacity.json"))
    result = gr.report(path, study)
    result["legacy_hardware_passed"] = result.pop("passed")
    result["passed"] = rr.passes(result["summary"], "window")
    result["ablation"] = {}
    for o in ORDERS:
        losses = {
            s: {p: row[p][o]["loss"] for p in study.POLICIES}
            for s, row in result["rows"].items()
        }
        result["ablation"][o] = ablation(
            losses, study.choices["window_grow"], study.inside, wc.rg.g.BUDGET
        )
    result["ranking_passed"] = all(
        d["advantage_pp"] > 0 for d in result["ablation"].values()
    )
    return result


def budget_curve(study, losses):
    """Exploratory replay only. Never select the primary budget from this table."""
    curve = []
    for budget in range(0, len(study.SIZES) + 1, 2):
        actions = wc.rg.allocate(study.pred["hardware"], study.cap, budget)["window"]
        grow = {s: "base" if v == "base" else "grow" for s, v in actions.items()}
        metrics = ablation(losses, grow, study.inside, budget)
        curve.append(
            {
                "budget": budget,
                "full": mean(losses[s][p] for s, p in actions.items()),
                **{
                    k: metrics[k]
                    for k in ("uniform", "uniform_window", "model", "advantage_pp")
                },
            }
        )
    return curve


def aggregate(runs, results):
    if len(results) != 2 or len(runs) != 2:
        raise ValueError("both screenings required")
    study = runs[0]
    same_json(study.choices, runs[1].choices)
    sizes = study.SIZES
    choices = {p: dict.fromkeys(sizes, p) for p in study.POLICIES} | study.choices
    data = rep.policy_metrics(results, choices)
    losses = {
        s: {p: data[p]["per_shape"][s]["mean"] for p in study.POLICIES} for s in sizes
    }
    return {
        "passed": all(r["passed"] for r in results),
        "ranking_passed": all(r["ranking_passed"] for r in results),
        "policies": data,
        "inside": study.inside,
        "exploratory_budgets": budget_curve(study, losses),
        "ablation": ablation(
            losses, choices["window_grow"], study.inside, wc.rg.g.BUDGET
        ),
        "vs_hardware": rr.compare(data, choices, "window"),
        "template_gain_pp": data["window_grow"]["mean"] - data["window"]["mean"],
        "reference_flags": sum(
            bool(row[o]["flags"])
            for r in results
            for row in r["rows"].values()
            for o in ORDERS
        ),
        "stable_reference": sum(
            len({r["rows"][s][o]["winner"] for r in results for o in ORDERS}) == 1
            for s in sizes
        ),
    }


def replay(root, paths):
    runs = wc.studies(paths, read(root / "random" / "run1" / "capacity.json"))
    same_json(wc.freeze(runs), read(root / "frozen.json"))
    output = {}
    for c in wc.SEEDS:
        studies = [runs[c, i] for i in (1, 2)]
        results = [audit_run(root / c / f"run{i}", s) for i, s in enumerate(studies, 1)]
        output[c] = (studies, results, aggregate(studies, results))
    return output


if __name__ == "__main__":
    root, *paths = map(Path, sys.argv[1:])
    for c, records in replay(root, paths).items():
        rep.export(root / c, *records)
