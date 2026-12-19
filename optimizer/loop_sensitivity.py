"""Post-hoc demand sensitivity with decisions held fixed. No policy refitting."""

from statistics import mean


def decompose(result, requests, baseline):
    """Positive means the loop saved time vs the named control."""
    detail = {}
    for s, row in result["detail"].items():
        ref = result["references"][s]

        def gain(r, row=row, s=s):
            return (
                (
                    r["times"][row[baseline]["choice"]]
                    - r["times"][row["loop"]["choice"]]
                )
                * requests[s]
                / 1e6
            )

        kernel = mean(gain(v) for v in ref.values())
        tuning = row[baseline]["cost_s"] - row["loop"]["cost_s"]
        detail[s] = {
            "kernel_s": kernel,
            "tuning_s": tuning,
            "net_s": tuning + kernel,
            "flagged": any(r["flags"] for r in ref.values()),
        }
    delta = sum(v["net_s"] for v in detail.values())
    return {
        "detail": detail,
        "total_s": delta,
        "fixed_choices_demand_s": {
            str(k): sum(v["tuning_s"] + k * v["kernel_s"] for v in detail.values())
            for k in (0.5, 1, 1.5)
        },
        "clean_subset_s": sum(v["net_s"] for v in detail.values() if not v["flagged"]),
        "positive_without_one": sum(delta - v["net_s"] > 0 for v in detail.values()),
    }


def analyze(result, requests):
    rows = result["detail"].values()
    return {
        "changed_predictions": sum(
            r["loop"]["gain_us"] != r["static"]["gain_us"] for r in rows
        ),
        "changed_probes": sum(r["loop"]["phase"] != r["static"]["phase"] for r in rows),
        "changed_choices": sum(
            r["loop"]["choice"] != r["static"]["choice"] for r in rows
        ),
        "controls": {
            m: decompose(result, requests, m) for m in result["summary"] if m != "loop"
        },
    }


if __name__ == "__main__":
    import sys
    from pathlib import Path

    from optimizer.profile_study import save
    from optimizer.report import read

    root = Path(sys.argv[1])
    save(
        root / "sensitivity.json",
        analyze(read(root / "summary.json"), read(root / "plan.json")["requests"]),
    )
