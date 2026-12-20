"""Score on common held-out traces; charge measured inference even for skips."""

from statistics import mean

from optimizer import voi
from optimizer.deployment_report import ORDERS, reconstruct, references
from optimizer.profile_study import save
from optimizer.selective_report import read, same_json, validate_cost

METHODS = ("never", "always", "voi", "direction")


def action(t, method, calls):
    p = t["policy"]
    if method not in METHODS:
        raise ValueError("unknown policy")
    if method == "never" or not p["eligible"]:
        return t["strict"], False
    if method == "direction":
        return p["direct"], False
    probe = method == "always" or calls in p["probe_at"]
    return (t["third"] if probe else t["strict"]), probe


def score(rows, method, calls):
    inference = sum(t["policy_s"] for t in rows.values()) if method == "voi" else 0
    extra = 0
    orders = {k: 0.0 for k in ORDERS}
    probes = changes = regressions = 0
    for t in rows.values():
        choice, probe = action(t, method, calls)
        if t["label"] is not None and choice != t["label"]:
            raise ValueError("training label changed")
        probes += probe
        changes += choice != t["strict"]
        extra += t["extra_s"] if probe else 0
        for order in ORDERS:
            times = t["ref"][order]["us"]
            base = times[t["strict"]]
            orders[order] += (base - times[choice]) * calls / 1e6
            regressions += times[choice] > base * 1.01
    net = {k: v - extra - inference for k, v in orders.items()}
    return {
        "probes": probes,
        "changes": changes,
        "third_s": extra,
        "inference_s": inference,
        "gross_s": mean(orders.values()),
        "net_s": net,
        "mean_net_s": mean(net.values()),
        "regression_orders": regressions,
    }


def passed(scores):
    model = scores["voi"]
    return 0 < model["probes"] < scores["always"]["probes"] and all(
        model["net_s"][k] > max(0, scores["always"]["net_s"][k]) for k in ORDERS
    )


def report(previous, root):
    policy = voi.Policy(previous)
    same_json(read(root / "policy.json"), policy.config())
    rows = reconstruct(root, voi.SIZES)
    for s, row in rows.items():
        retry = read(root / f"{s}-retry.json") if row["retry"] else None
        prediction = policy.predict(s, read(root / f"{s}-early.json"), retry)
        log = read(root / f"{s}-policy.json")
        same_json(log["decision"], prediction)
        same_json(prediction["eligible"], row["third_needed"])
        row.update(policy=prediction, policy_s=validate_cost(log["seconds"]))
    for s, row in rows.items():
        row["ref"] = references(root, s)
    summary = {str(n): {m: score(rows, m, n) for m in METHODS} for n in voi.HORIZONS}
    return {
        "passed": passed(summary[str(voi.PRIMARY)]),
        "summary": summary,
        "detail": rows,
    }


if __name__ == "__main__":
    import sys
    from pathlib import Path

    prev, root = map(Path, sys.argv[1:])
    save(root / "summary.json", report(prev, root))
