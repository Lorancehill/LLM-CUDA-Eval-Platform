"""Historical transport check using the S2 archive. Never execute a logged program."""

import json
import sqlite3
import sys
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from optimizer.forecast import MODES, metrics
from optimizer.forecast_rank import allocate
from optimizer.policy import Trial
from optimizer.profile_study import save
from optimizer.shadow import after, before, context, load_models
from optimizer.trajectories import fingerprint, outcome

PILOT_SHA = "02f901dc2038ee9e718d64b6776bfefb4c8c3940d6bd7bdf9642c3f7ac4ce790"


def parse(record, session, i):
    from async_eval import _extract_code

    code = _extract_code(record["raw"])
    if (
        record["id"] != session + str(i)
        or sha256(code.encode()).hexdigest() != record["sha"]
    ):
        raise ValueError("source mismatch")
    result = record["result"]
    args = (str(i), session, record["sha"])
    if result["ok"] is False:
        return code, Trial(*args, error="candidate")
    if result["ok"] is not True or result["errors"] != [0] * 5:
        raise ValueError("invalid result")
    k, r = result["pairs"]
    trial = Trial(*args, kernel=tuple(k), reference=tuple(r), label=result["label"])
    if (trial.us, trial.base) != (result["us"], result["base"]):
        raise ValueError("timing mismatch")
    return code, trial


def replay(session, entries, models):
    arm = session[-1]
    prefix = []
    hashes = set()
    results = []
    for i, (code, t) in enumerate(entries, 1):
        ident = fingerprint(code)
        if prefix and arm in ("B", "C"):
            ctx = context(arm, prefix, entries[i - 2][0])
            if ctx:
                scores = before(models, ctx)
                scores["candidate"] = after(models, ctx, code)
                _, _, _, reward, hit, reason = outcome(prefix, t, ident in hashes)
                results.append(
                    dict(
                        id=session,
                        step=i - 1,
                        arm=arm,
                        slowest=ctx["us"],
                        reward=reward,
                        hit=hit,
                        reason=reason,
                        **scores,
                    )
                )
        hashes.add(ident)
        prefix.append(t)
    return hashes, results


def summarize(rows):
    y = np.array([r["hit"] for r in rows])
    groups = [
        sum(r["step"] == s and r["arm"] == a for r in rows)
        for s in (1, 2)
        for a in ("B", "C")
    ]
    return {
        "n": len(rows),
        "sessions": len({r["id"] for r in rows}),
        "hits": int(y.sum()),
        "groups": groups,
        "metrics": {m: metrics(rows, np.array([r[m] for r in rows]), y) for m in MODES}
        if len(set(y)) == 2
        else None,
        "ranking": allocate(rows) if min(groups) >= 4 else None,
    }


def main(archive, training, dest):
    if sha256(archive.read_bytes()).hexdigest() != PILOT_SHA:
        raise ValueError("unexpected S2 archive")
    models = load_models(training / "forecast/models.json")
    db = sqlite3.connect(
        (training / "trajectories.sqlite").resolve().as_uri() + "?mode=ro", uri=True
    )
    try:
        known = {
            r[0]
            for r in db.execute("select fingerprint from sources where fingerprint!=''")
        }
    finally:
        db.close()
    rows = []
    excluded = []
    with ZipFile(archive) as z:
        for rep in range(1, 21):
            for arm in "ABC":
                session = f"{rep:02}{arm}"
                entries = [
                    parse(json.loads(z.read(f"s2/{session}{i}.json")), session, i)
                    for i in (1, 2, 3)
                ]
                hashes, events = replay(session, entries, models)
                if hashes & known and arm != "A":
                    excluded.append(session)
                rows.extend(events)
    dest.mkdir(parents=True, exist_ok=False)
    save(dest / "scores.json", rows)
    save(
        dest / "summary.json",
        {
            "excluded": excluded,
            "all": summarize(rows),
            "disjoint": summarize([r for r in rows if r["id"] not in excluded]),
        },
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
