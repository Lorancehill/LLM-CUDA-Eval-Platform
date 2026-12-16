"""Check the v2.1 freeze and reconstruct pilot statistics without GPU or API calls."""

import hashlib
import json
import math
import statistics
import tempfile
from pathlib import Path
from types import SimpleNamespace

import paired_power
import policy_stats
import run_experiment
import summarize

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "protocols/v2.1"


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify():
    manifest = (DATA / "SHA256SUMS.txt").read_text().splitlines()
    for entry in manifest:
        digest, name = entry.split("  ", 1)
        require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name)
    design = load("design.json")
    params = SimpleNamespace(**design["planner"])
    cells = run_experiment.build_cells(params)
    require(
        len(cells) == 750
        and [[c["condition"], c["repeat"]] for c in cells] == load("order.json"),
        "A/B/C schedule",
    )
    for case in load("power.json"):
        actual = paired_power.design(case["delta"], case["discordance"])
        require(
            actual["first_n_80"] == case["first_n_80"]
            and all(
                math.isclose(actual["power"][n], p, abs_tol=1e-12)
                for n, p in case["power"].items()
            ),
            "power",
        )
    power = paired_power.powers(design["delta"], design["q"], params.repeats)[-1]
    require(0.803 < power < 0.804, "planned power")
    rows = {g: [] for g in "ABC"}
    with tempfile.TemporaryDirectory() as tmp:
        for item in load("s2_scores.json"):
            name = item["id"]
            require(
                name
                in {
                    f"{i:02}{g}{j}"
                    for i in range(1, 21)
                    for g in "ABC"
                    for j in range(1, 4)
                },
                "S2 identifier",
            )
            with (Path(tmp) / (name + ".json")).open("x") as stream:
                json.dump(item, stream)
        for g, row in summarize.historical(Path(tmp)):
            rows[g].append(row)
    groups, counts = policy_stats.matched(rows, 20)
    pilot = load("pilot.json")
    for g, group in groups.items():
        rebuilt = json.loads(json.dumps(summarize.summary(group, counts)))
        require(rebuilt == pilot["groups"][g], f"pilot {g}")
    for label, stats in pilot["comparisons"].items():
        a, b = label.split("-")
        for level in policy_stats.LEVELS:
            result = policy_stats.contrast(groups[a], groups[b], level)
            require(result == stats[f"P{level}"], label)
    records = load("sensitivity.json")
    expected = {
        (s, k, i, b)
        for s in (512, 640)
        for k in ("20A1", "08B3", "19C2")
        for i in range(1, 5)
        for b in (True, False)
    }
    require(len(records) == len(expected), "sensitivity count")
    for item in records:
        key = item["kernel"]
        expected.remove((item["size"], key, item["repeat"], item["fixed"]))
        source = (DATA / "kernels" / (key + ".cuh")).read_text()
        require(hashlib.sha256(source.encode()).hexdigest() == item["sha256"], key)
        samples = item["paired_us"]
        require(
            item["validation_errors"] == [0] * 5
            and len(samples) == 2
            and all(
                len(v) == 5 and all(math.isfinite(t) and t > 0 for t in v)
                for v in samples
            ),
            "samples",
        )
        require(
            math.isclose(
                statistics.median(samples[1]) / statistics.median(samples[0]),
                item["paired_ratio"],
            ),
            "throughput",
        )
    print(
        f"Verified {len(manifest)} SHA-256 entries, 750 sessions, power={power:.6f}, 180 pilot attempts and 48 timing records."
    )


if __name__ == "__main__":
    verify()
