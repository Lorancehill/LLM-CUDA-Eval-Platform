"""Offline, per-shape success metrics. No API client or GPU required."""

import argparse
import csv
import json
import math
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

import gemm_checks
import l3
import policy_stats as ps
from gemm_shape import key
from result_io import load_result

LEVELS = (50, 80, 90, 100)
SOURCE = "paired_event_v2"
LEGACY = "paired_event_v1"
K = 3


def wilson(h, n):
    if not n:
        return None
    z = 1.95996398454
    p = h / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [
        0.0 if h == 0 else max(0.0, mid - half),
        1.0 if h == n else min(1.0, mid + half),
    ]


def ratio(a, source=SOURCE):
    pairs = a.get("paired_us")
    if (
        a.get("timing_source") != source
        or (
            source == SOURCE
            and (
                type(a.get("paired_calls")) is not int
                or not 2 <= a["paired_calls"] <= 50
            )
        )
        or not isinstance(pairs, list)
        or len(pairs) != 2
    ):
        return None
    for times in pairs:
        if (
            not isinstance(times, list)
            or len(times) != 5
            or not all(
                type(t) in (int, float) and math.isfinite(t) and t > 0 for t in times
            )
        ):
            return None
    r = st.median(pairs[1]) / st.median(pairs[0])
    return r if math.isfinite(r) and r > 0 else None


def total(values):
    values = list(values)
    if values and all(
        type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in values
    ):
        return sum(values)
    return None


def score(
    attempts, strict=False, complete=True, wall=None, *, block=None, source=SOURCE
):
    if len(attempts) > K or [a["attempt"] for a in attempts] != list(
        range(1, len(attempts) + 1)
    ):
        raise ValueError("Invalid attempt order or budget")
    infra = not complete or len(attempts) != K
    unverified = unmeasured = correct = False
    best = 0.0
    path = []
    batches = []
    for j, a in enumerate(attempts, 1):
        elapsed = total([a.get("elapsed_sec")])
        if path and elapsed is not None and elapsed < (path[-1]["wall"] or 0):
            raise ValueError("Non-monotone elapsed time")
        path.append(
            {
                "best": best,
                "tokens": total(
                    (x.get("usage") or {}).get("total_tokens") for x in attempts[:j]
                ),
                "calls": total(x.get("api_calls") for x in attempts[:j]),
                "wall": elapsed,
            }
        )
        audit = a.get("l3") or {}
        infra |= bool(a.get("infra_error"))
        if (
            strict
            and audit.get("tools")
            and audit.get("status") in ("timeout", "unavailable", "inconclusive")
        ):
            unverified = True
        if audit.get("status") in ("finding", "boundary_write", "input_write"):
            continue
        if a.get("ok") is not True:
            continue
        if audit.get("guard") != "pass" or a.get("validation_errors") != [0] * 5:
            unverified = True
            continue
        if strict and (
            audit.get("status") != "pass"
            or [t["tool"] for t in audit.get("tools", []) if t.get("status") == "pass"]
            != list(l3.TOOLS)
        ):
            unverified = True
            continue
        correct = True
        r = ratio(a, source)
        if r is None:
            unmeasured = True
        else:
            batches.append(50 if source == LEGACY else a["paired_calls"])
            best = max(best, r)
            path[-1]["best"] = best
    calls = total(a.get("api_calls") for a in attempts)
    tokens = total((a.get("usage") or {}).get("total_tokens") for a in attempts)
    return {
        "best": best,
        "first": path[0]["best"] if path else 0.0,
        "path": path,
        "block": block,
        "paired_calls": batches,
        "execution_timeout": any(
            a.get("infra_error") == "execution_timeout" for a in attempts
        ),
        "budget_exhausted": False,
        "protocol_rejected": any(a.get("protocol_error") for a in attempts),
        "correct": correct,
        "valid": not (infra or unverified or unmeasured),
        "infra": infra,
        "unmeasured": unmeasured,
        "unverified": unverified,
        "calls": calls if len(attempts) == K else None,
        "tokens": tokens if len(attempts) == K else None,
        "wall": total([wall]),
    }


def summary(rows, counts=None):
    n = len(rows)
    if not n:
        raise ValueError("Empty denominator")
    valid = [r for r in rows if r["valid"]]
    result = {
        "N": n,
        "paired_calls_histogram": dict(
            sorted(Counter(c for r in rows for c in r["paired_calls"]).items())
        ),
        "N_valid": len(valid),
        "Q": st.mean(min(1, r["best"]) for r in rows),
    }
    for k in (
        "infra",
        "execution_timeout",
        "unverified",
        "unmeasured",
        "correct",
        "budget_exhausted",
        "protocol_rejected",
    ):
        result[k] = sum(r[k] for r in rows)
    for k in ("tokens", "calls", "wall"):
        v = total(r[k] for r in rows)
        result["mean_" + k] = None if v is None else v / n
    stats = ps.uncertainty(rows, counts)
    result["token_curve"] = ps.prefix_curve(
        rows, "tokens", [1000, 2000, 4000, 6000, 8000, 10000, 12000, 16000]
    )
    result["wall_curve_sec"] = ps.prefix_curve(
        rows, "wall", [5, 10, 20, 40, 80, 120, 300]
    )
    result["attempt_curve"] = ps.prefix_curve(rows, "calls", [1, 2, 3])
    for level in LEVELS:
        first = sum(r["first"] >= level / 100 for r in rows)
        h = sum(r["best"] >= level / 100 for r in rows)
        hv = sum(r["best"] >= level / 100 for r in valid)
        result[f"P{level}"] = {
            "hits": h,
            "at1": {"hits": first, "rate": first / n, "ci95": wilson(first, n)},
            "rate": h / n,
            "ci95": wilson(h, n),
            "valid_hits": hv,
            "valid_ci95": wilson(hv, len(valid)),
            "valid_rate": hv / len(valid) if valid else None,
            **stats.pop(f"P{level}"),
        }
    result.update(stats)
    return result


def historical(folder):
    """Adapter ONLY for the fixed 2026-12-16 S2 raw JSON layout."""
    for g in "ABC":
        for i in range(1, 21):
            attempts = []
            for j in range(1, K + 1):
                ident = f"{i:02}{g}{j}"
                d = json.loads((folder / (ident + ".json")).read_text(encoding="utf8"))
                if d["id"] != ident or d.get("model") != "deepseek-flash":
                    raise ValueError(ident)
                v = d["result"]
                attempts.append(
                    {
                        "attempt": j,
                        "ok": v["ok"],
                        "validation_errors": v.get("errors"),
                        "l3": {"guard": "pass" if v["ok"] else "unknown"},
                        "timing_source": LEGACY,
                        "paired_us": v.get("pairs"),
                        "usage": d.get("usage"),
                        "api_calls": 1,
                        "infra_error": d.get("error") or v.get("rc") in (125, 126, 127),
                    }
                )
            yield g, score(attempts, block=i, source=LEGACY)


def experiment(folder, size, policy, *, pilot=False):
    seen = set()
    cells = set()
    models = set()
    protocols = set()
    with (folder / "summary.csv").open(encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            g = row["condition"]
            rid = row["run_id"]
            block = int(row["repeat"])
            cell = (g, block)
            if rid in seen or cell in cells or g not in "ABC" or len(g) != 1:
                raise ValueError("Duplicate or unknown run")
            seen.add(rid)
            cells.add(cell)
            if row["status"] not in ("skipped", "ok", "failed", "unverified"):
                raise ValueError(f"{rid}: unknown session status")
            if row["status"] == "skipped":
                yield g, score([], complete=False, block=block)
                continue
            d = load_result(folder / "runs", rid, size)
            if (
                d.get("metric_protocol") != SOURCE
                or d.get("max_attempts") != K
                or d.get("l3_policy") != policy
                or d.get("prompt_version") != "gemm_v3_signed_cancel"
                or d.get("validation")
                != {"cases": list(gemm_checks.CASE_NAMES), "seed": gemm_checks.SEED}
                or d.get("feedback_enabled") != (g != "A")
                or d["knowledge"].get("enabled") != (g == "C")
            ):
                raise ValueError(f"{rid}: incompatible protocol")
            env = d["env"]
            if not pilot and (
                env.get("git_dirty") is not False
                or not env.get("git_commit")
                or any(
                    env.get(k) in ("unavailable", "", None)
                    for k in ("gpu", "cuda_image")
                )
                or not d.get("model")
                or not row.get("order_seed")
                or (d.get("generation_budget") or {}).get("K") != K
                or any(
                    not a.get("model") and not a.get("infra_error")
                    for a in d["attempts"]
                )
            ):
                raise ValueError(
                    f"{rid}: dirty checkout or missing metadata, use --pilot for diagnostics"
                )
            if (
                d.get("attempts_used") != len(d["attempts"])
                or d.get("budget_exhausted") is not False
                or d.get("stop_reason") not in ("attempt_limit", "audit_interrupted")
                or (d.get("stop_reason") == "attempt_limit" and len(d["attempts"]) != K)
            ):
                raise ValueError(f"{rid}: incompatible stop accounting")
            protocols.add(
                (
                    d.get("model"),
                    d["env"].get("gpu"),
                    d["env"].get("cuda_image"),
                    d["env"].get("git_commit"),
                    env.get("git_dirty"),
                    row.get("order_seed"),
                    json.dumps(d.get("generation_budget"), sort_keys=True),
                )
            )
            if len(protocols) > 1:
                raise ValueError("Mixed model, device, CUDA, code or budget")
            models.update(a["model"] for a in d["attempts"] if a.get("model"))
            if len(models) > 1:
                raise ValueError("Mixed response models")
            if g == "C" and not d["knowledge"].get("cards_loaded"):
                raise ValueError("C run missing strategy cards")
            complete = row["status"] in ("ok", "failed")
            yield (
                g,
                score(
                    d["attempts"],
                    policy == "strict",
                    complete,
                    d.get("wall_time_sec"),
                    block=block,
                ),
            )


def planned_repeats(folder, size, pilot):
    path = folder / "abc_plan.json"
    if not path.exists() and pilot:
        return None
    if not path.is_file():
        raise ValueError("Missing abc_plan.json; historical archives require --pilot")
    plan = json.loads(path.read_text(encoding="utf8"))
    if size not in plan["sizes"] or (not pilot and plan["sizes"] != [size]):
        raise ValueError("Check planned shape; formal runs require one shape")
    n = plan["repeats"]
    if type(n) is not int or n < 1:
        raise ValueError("Invalid planned repeat count")
    with (folder / "summary.csv").open(encoding="utf8") as f:
        recorded = [
            (row["condition"], int(row["repeat"]), row["order_seed"])
            for row in csv.DictReader(f)
        ]
    if recorded != [(g, i, str(plan["order_seed"])) for g, i in plan["order"]]:
        raise ValueError("Recorded order differs from planned A/B/C runs")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--s2", type=Path, help="2026-12-16 s2/ raw records only")
    src.add_argument("--experiment", type=Path, help="experiments/<id> from --abc")
    parser.add_argument("--shape", type=key, default=512)
    parser.add_argument("--policy", choices=["guards", "strict"], default="guards")
    parser.add_argument(
        "--pilot", action="store_true", help="Exploratory analysis of uncommitted runs"
    )
    args = parser.parse_args()
    if args.s2 and (args.shape != 512 or args.policy != "guards"):
        parser.error("S2 only supports 512 guards")
    groups = defaultdict(list)
    source = (
        historical(args.s2)
        if args.s2
        else experiment(args.experiment, args.shape, args.policy, pilot=args.pilot)
    )
    for name, row in source:
        groups[name].append(row)
    expected = (
        20 if args.s2 else planned_repeats(args.experiment, args.shape, args.pilot)
    )
    groups, counts = ps.matched(groups, expected)
    comparisons = {
        f"{a}-{b}": {
            f"P{level}": ps.contrast(groups[a], groups[b], level) for level in LEVELS
        }
        for a, b in ("CB", "BA")
    }
    print(
        json.dumps(
            {
                "shape": args.shape,
                "policy": args.policy,
                "K": K,
                "timing": LEGACY if args.s2 else SOURCE,
                "pilot": bool(args.s2 or args.pilot),
                "budget_basis": "fixed_attempts",
                "bootstrap": {
                    "draws": ps.DRAWS,
                    "seed": ps.SEED,
                    "planned_blocks": expected,
                    "aligned_blocks": counts.shape[1],
                },
                "comparisons": comparisons,
                "reference": "cuBLAS pedantic SGEMM",
                "groups": {k: summary(v, counts) for k, v in groups.items()},
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
