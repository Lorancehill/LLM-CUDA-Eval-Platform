"""Recompute predictions from live logs, check request receipts, then score outcomes."""

import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

from optimizer.profile_report import same_json
from optimizer.profile_study import save
from optimizer.replay import from_record
from optimizer.report import read
from optimizer.shadow import MODEL_SHA, after, before, context, load_models
from optimizer.shadow_batch import schedule
from optimizer.shadow_replay import summarize
from optimizer.trajectories import fingerprint, outcome


def check_session(root, session, arm, models):
    work = root / session
    data = read(work / "512.json")
    attempts = data["attempts"]
    kb = data["knowledge"]
    budget = data["generation_budget"]
    if (
        data["run_id"] != session
        or data["matrix_size"] != 512
        or data["metric_protocol"] != "paired_event_v2"
        or data["feedback_enabled"] is not True
        or data["l3_policy"] != "guards"
        or kb["enabled"] != (arm == "C")
        or kb["cards_loaded"] != (6 if arm == "C" else 0)
        or budget["K"] != 3
        or budget["max_output_per_call"] != 2048
        or budget["retries"] != 0
        or [a["attempt"] for a in attempts] != [1, 2, 3]
    ):
        raise ValueError(session)
    prefix = []
    fingerprints = set()
    expected = []
    rows = []
    counts = Counter()
    for i, a in enumerate(attempts, 1):
        ticket = root / "requests" / f"{session}-{i}"
        receipt = read(ticket.with_suffix(".json"))
        if (
            not ticket.is_file()
            or receipt["failed"]
            or receipt["model"] != "deepseek-flash"
            or a["model"] != receipt["model"]
            or a["api_calls"] != 1
            or receipt["usage"] != a["usage"]
            or not 0 <= a["usage"]["completion_tokens"] <= 2048
        ):
            raise ValueError(ticket)
        counts.update(a["usage"])
        t = from_record(session, a)
        counts["requests"] += 1
        counts[t.error or "ok"] += 1
        code = a.get("code") or ""
        ident = fingerprint(code)
        if prefix:
            prev = attempts[i - 2]
            ctx = context(arm, prefix, prev.get("code") or "")
            if ctx:
                common = {"session": session, "arm": arm, "step": i - 1}
                scores = before(models, ctx)
                expected.append(
                    dict(
                        stage="before_generation",
                        **common,
                        parent_sha=prefix[-1].sha,
                        **scores,
                    )
                )
                if code:
                    scores["candidate"] = after(models, ctx, code)
                    expected.append(
                        dict(
                            stage="before_evaluation",
                            **common,
                            sha=t.sha,
                            candidate=scores["candidate"],
                        )
                    )
                    _, _, _, reward, hit, reason = outcome(
                        prefix, t, ident in fingerprints
                    )
                    if hit is not None:
                        rows.append(
                            dict(
                                id=session,
                                step=i - 1,
                                arm=arm,
                                slowest=ctx["us"],
                                hit=hit,
                                reward=reward,
                                reason=reason,
                                **scores,
                            )
                        )
        prefix.append(t)
        if ident:
            fingerprints.add(ident)
    path = work / "shadow.jsonl"
    observed = (
        [json.loads(line) for line in path.read_text().splitlines()]
        if path.exists()
        else []
    )
    same_json(expected, observed)
    counts["log_events"] = len(expected)
    return fingerprints, rows, counts


def audit(root, training):
    plan = read(root / "plan.json")
    order = plan["order"]
    if (
        not 2 <= len(order) <= 40
        or plan["model_sha"] != MODEL_SHA
        or plan["requests"] != len(order) * 3
    ):
        raise ValueError("unexpected plan")
    same_json(schedule(len(order) // 2), order)
    models = load_models(training / "forecast/models.json")
    db = sqlite3.connect(
        (training / "trajectories.sqlite").resolve().as_uri() + "?mode=ro", uri=True
    )
    try:
        known = {
            r[0]
            for r in db.execute("SELECT fingerprint FROM sources WHERE fingerprint!=''")
        }
    finally:
        db.close()
    all_rows = []
    excluded = []
    counts = Counter()
    for session, arm in order:
        ids, rows, c = check_session(root, session, arm, models)
        if ids & known:
            excluded.append(session)
        counts.update(c)
        all_rows.extend(rows)
    if len(list((root / "requests").iterdir())) != 2 * counts["requests"]:
        raise ValueError("unexpected request ledger")
    clean = [row for row in all_rows if row["id"] not in excluded]
    return {
        "counts": dict(counts),
        "excluded": excluded,
        "all": summarize(all_rows),
        "disjoint": summarize(clean),
    }, all_rows


if __name__ == "__main__":
    root, training = map(Path, sys.argv[1:])
    result, rows = audit(root, training)
    save(root / "scores.json", rows)
    save(root / "summary.json", result)
    print(result["counts"])
