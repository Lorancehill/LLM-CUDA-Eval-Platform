"""Read v2.1 logs in attempt order. Never compile archived model output."""

import json
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

from optimizer.features import inspect_source
from optimizer.policy import Trial, choose


def from_record(session, record):
    a = record
    code = a.get("code") or ""
    key = (str(a["attempt"]), session, sha256(code.encode()).hexdigest())
    if a.get("timed_out"):
        return Trial(*key, error="timeout")
    if a.get("infra_error") or a.get("returncode") in (
        None,
        125,
        126,
        127,
        81,
        82,
        83,
        84,
    ):
        return Trial(*key, error="infra")
    if a.get("ok") is False:
        return Trial(*key, error="candidate")
    if (
        a.get("ok") is not True
        or not code.strip()
        or a["returncode"] != 0
        or a.get("validation_errors") != [0] * 5
        or (a.get("l3") or {}).get("guard") != "pass"
        or a.get("timing_source") != "paired_event_v2"
        or type(a.get("paired_calls")) is not int
        or not 2 <= a["paired_calls"] <= 50
    ):
        return Trial(*key, error="unverified")
    f = inspect_source(code)
    try:
        kernel, reference = a["paired_us"]
        return Trial(
            *key,
            kernel=tuple(kernel),
            reference=tuple(reference),
            shared=str(f["has_shared_mem"]),
            vector=str(f["has_vectorized_load"]),
            label=a.get("bottleneck"),
        )
    except (KeyError, ValueError, TypeError):
        return Trial(*key, error="unverified")


def replay(session, attempts):
    prefix = []
    for i, a in enumerate(attempts, 1):
        if a["attempt"] != i:
            raise ValueError("attempt order")
        t = from_record(session, a)
        prefix.append(t)
        yield {"session": session, "attempt": i, "error": t.error, **choose(prefix)}


def main(root, dest):
    counts = Counter()
    files = sorted((root / "runs").glob("*/512.json"))
    if not files:
        raise ValueError("no runs")
    with dest.open("x") as out:
        for path in files:
            data = json.loads(path.read_text())
            if data["run_id"] != path.parent.name or not data["attempts"]:
                raise ValueError(path)
            for row in replay(data["run_id"], data["attempts"]):
                counts[row["action"]] += 1
                out.write(json.dumps(row) + "\n")
    print(len(files), counts)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
