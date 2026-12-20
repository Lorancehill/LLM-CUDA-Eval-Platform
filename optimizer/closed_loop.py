"""Online replayable GEMM decisions. No generated code or API access at runtime."""

from hashlib import sha256
from pathlib import Path
from statistics import median

from optimizer import arbitrate, interleave, reuse, selective, uncertainty, wave_study

METHODS = ("loop", "static", "point", "always", "fixed", "wave")
# Ordered requests, with a declared expected reuse count per shape.
REQUESTS = {
    "448x704x1088": 500000,
    "704x448x896": 125000,
    "576x704x896": 500000,
    "704x576x448": 50000,
    "640x768x512": 50000,
    "768x640x1088": 500000,
    "672x896x736": 125000,
    "896x672x1248": 1500000,
    "768x1008x896": 500000,
    "1008x768x416": 50000,
    "1088x1088x640": 500000,
    "1152x1216x896": 500000,
}
SIZES = tuple(REQUESTS)
ARMS = interleave.ARMS[:2]
BONUS = 0.25


def program():
    benchmark = Path(arbitrate.__file__).with_suffix(".cuh").read_text()
    text = interleave.program(sizes=SIZES, benchmark=benchmark)
    loop = "for(int arm=0;arm<2;++arm) {"
    timing = "if (pass==2 && arm==0)"
    if text.count(loop) != 1 or text.count(timing) != 1:
        raise ValueError("unexpected driver")
    return text.replace(
        loop,
        loop
        + """
            const char *only = std::getenv("ONLY_ARM");
            if (only && only[0]-'0' != arm) continue;""",
    ).replace(timing, 'if (pass==2 && arm==0 && !std::getenv("ONLY_ARM"))')


def freeze(previous, training, calibration, arb, *, reverse=False):
    from optimizer import live_reuse, selective_report
    from optimizer.report import read

    history = selective_report.replay(previous, training)["detail"]
    q = uncertainty.freeze(previous, training, calibration)["q"]
    excluded = set(history) | set(
        reuse.SIZES
        + live_reuse.SIZES
        + uncertainty.SIZES
        + arbitrate.SIZES
        + wave_study.SIZES
        + wave_study.CHECK
    )
    if excluded.intersection(SIZES):
        raise ValueError("overlapping requests")
    # Conservative proxy: charge the entire historical comparison even though
    # the wave-only fallback also incurs single-candidate validation.
    old = read(arb / "summary.json")
    cost = old["all"]["seconds"] / old["all"]["n"]
    return {
        "requests": REQUESTS,
        "order": SIZES[::-1] if reverse else SIZES,
        "methods": METHODS,
        "q": q,
        "bonus": BONUS,
        "cost": cost,
        "history": history,
        "sha": sha256(program().encode()).hexdigest(),
        "criterion": "Lower projected total vs wave and always in BOTH long orders, with zero opposite material wins among accepted labels. Report ablations separately.",
    }


def decide(method, s, plan, history):
    if method not in METHODS or s in history:
        raise ValueError("unknown method or reused request")
    base = wave_study.recommend(s, wave_study.SLOTS)
    gain = reuse.estimate(s, history)
    scale, ood = uncertainty.scale(s, {selective.blocks(t) for t in plan["history"]})
    radius = plan["q"] * scale
    score = gain + (0 if method == "point" else plan["bonus"] * radius)
    compare = reuse.should_probe(score, plan["cost"], plan["requests"][s])
    if method == "wave":
        compare = False
    if method == "always":
        compare = True
    return {
        "base": base,
        "gain_us": gain,
        "radius_us": radius,
        "ood": ood,
        "score_us": score,
        "history_n": len(history),
        "phase": ("fixed" if method == "fixed" else "early") if compare else base,
    }


def times(events):
    by_arm = [[], []]
    for line in events:
        _, arm, _, v = line.split()
        if int(arm) < 2:
            by_arm[int(arm)].append(float(v))
    return {a: median(v) for a, v in zip(ARMS, by_arm, strict=True)}


def route(base, first, second=None):
    if base not in ARMS:
        raise ValueError("invalid fallback")
    state = arbitrate.resolve(first, second)
    strict = state if state in ARMS else base
    label = state if state in ARMS and not first["flags"] else None
    deploy = strict
    if state == "uncertain" and second and not first["flags"] and not second["flags"]:
        (lo, hi), (lo2, hi2) = first["bounds"], second["bounds"]
        if min(lo, lo2) > 0 and max(lo, lo2) > 1:
            deploy = "both"
        elif max(hi, hi2) < 0 and min(hi, hi2) < -1:
            deploy = "deep_k"
    return {
        "state": state,
        "strict": strict,
        "label": label,
        "provisional": deploy,
        "third_needed": state == "uncertain",
    }


def update(method, s, decision, first, second, history, *, provisional=False):
    base = decision["base"]
    if decision["phase"] in ARMS:
        return {"choice": base, "state": "single", "learned": False}
    if decision["phase"] == "fixed":
        result = first["decision"]
        usable = result["state"] in ARMS
        choice = result["state"] if usable else base
        label = choice if usable and not result["flags"] else None
    else:
        result = route(base, first["decision"], second["decision"] if second else None)
        choice = result["provisional" if provisional else "strict"]
        label = result["label"]
    learned = label is not None and method != "static"
    if learned:
        history[s] = {
            "times": times((second or first)["events"]),
            "choices": {"wave": base, "full": label},
        }
    return {"choice": choice, "state": result["state"], "learned": learned}
