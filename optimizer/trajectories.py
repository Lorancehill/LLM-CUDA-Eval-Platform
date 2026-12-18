"""Build an inert SQLite archive from v2.1 logs. No CUDA source is executed."""

import csv
import json
import re
import sqlite3
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

import roofline
from optimizer.features import inspect_source
from optimizer.replay import from_record


def fingerprint(code):
    # Conservative grouping, also merges some non-equivalent snippets.
    text = re.sub(r"\s+", "", roofline._strip_comments_and_strings(code))
    return sha256(text.encode()).hexdigest() if text else ""


def assign(groups):
    """Reserve later splits first. A match removes the entire earlier session."""
    held = set()
    result = {}
    for name, lo, hi in (
        ("test", 201, 250),
        ("validation", 151, 200),
        ("train", 1, 150),
    ):
        current = set()
        for session, (rep, hashes) in groups.items():
            if lo <= rep <= hi:
                if held.intersection(hashes):
                    result[session] = "purged"
                else:
                    result[session] = name
                    current.update(hashes)
        held.update(current)
    if len(result) != len(groups):
        raise ValueError("repeat range")
    return result


SCHEMA = """
CREATE TABLE sessions(id TEXT PRIMARY KEY,arm TEXT,rep INTEGER,split TEXT,log_sha TEXT, UNIQUE(arm,rep));
CREATE TABLE sources(sha TEXT PRIMARY KEY,fingerprint TEXT,code TEXT,features TEXT);
CREATE TABLE attempts(session TEXT,step INTEGER,sha TEXT,status TEXT,us REAL,ref REAL,ratio REAL,
    profile TEXT,label TEXT,retrieved TEXT,inferred TEXT,events TEXT,PRIMARY KEY(session,step));
CREATE TABLE transitions(session TEXT,step INTEGER,changes TEXT,adjacent_gain REAL,reference_drift REAL,
    incumbent_step INTEGER,reward REAL,hit INTEGER,reason TEXT,PRIMARY KEY(session,step));
CREATE INDEX by_source ON attempts(sha);
CREATE INDEX normalized ON sources(fingerprint);
"""


def changes(left, right):
    if not left or not right:
        return None
    keys = (
        "has_shared_mem",
        "has_vectorized_load",
        "has_restrict",
        "barriers",
        "threads",
    )
    result = {k: [left[k], right[k]] for k in keys if left[k] != right[k]}
    for k, v in left["tile"].items():
        if v != right["tile"][k]:
            result[k] = [v, right["tile"][k]]
    return result


def outcome(prefix, child, duplicate):
    parent = prefix[-1]
    if parent.error:
        return (None,) * 5 + ("invalid_parent",)
    best = min((t for t in prefix if not t.error), key=lambda t: t.us)
    if child.error:
        if child.error == "candidate":
            return None, None, int(best.id), 0.0, 0, "failed_candidate"
        return None, None, int(best.id), None, None, "unverified_child"
    gain = 1 - child.us / parent.us
    drift = child.base / best.base - 1
    improvement = 1 - child.us / best.us
    if duplicate:
        reason = "repeat"
    elif abs(drift) > 0.10:
        reason = "reference_drift"
    elif improvement >= 0.03 and child.ratio > best.ratio:
        reason = "hit"
    else:
        reason = "below_gate"
    return (
        gain,
        drift,
        int(best.id),
        improvement if reason == "hit" else 0.0,
        int(reason == "hit"),
        reason,
    )


def insert(db, root, row, seen):
    session = row["run_id"]
    arm, rep = row["condition"], int(row["repeat"])
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", session) or arm not in ("A", "B", "C"):
        raise ValueError("session identity")
    raw = (root / "runs" / session / "512.json").read_bytes()
    data = json.loads(raw)
    records = data["attempts"]
    if (
        data["run_id"] != session
        or data["matrix_size"] != 512
        or data["metric_protocol"] != "paired_event_v2"
        or data["feedback_enabled"] is not (arm != "A")
        or row["kb"] != str(int(arm == "C"))
        or [a["attempt"] for a in records] != [1, 2, 3]
        or f"-{arm}-r{rep}-" not in session
    ):
        raise ValueError(session)
    db.execute(
        "INSERT INTO sessions VALUES(?,?,?,?,?)",
        (session, arm, rep, None, sha256(raw).hexdigest()),
    )
    prefix = []
    hashes = set()
    previous = None
    for a in records:
        step = a["attempt"]
        code = a.get("code") or ""
        trial = from_record(session, a)
        ident = fingerprint(code)
        feats = inspect_source(code) if ident else None
        if not trial.error and not ident:
            raise ValueError("empty valid candidate")
        if trial.sha not in seen:
            db.execute(
                "INSERT INTO sources VALUES(?,?,?,?)",
                (trial.sha, ident, code, json.dumps(feats)),
            )
            seen.add(trial.sha)
        numbers = (None,) * 3 if trial.error else (trial.us, trial.base, trial.ratio)
        db.execute(
            "INSERT INTO attempts VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                session,
                step,
                trial.sha,
                trial.error or "ok",
                *numbers,
                a.get("profile_source"),
                a.get("bottleneck"),
                json.dumps(a.get("retrieved_card_ids") or []),
                json.dumps(a.get("applied_cards") or []),
                json.dumps(a.get("paired_us"), allow_nan=False),
            ),
        )
        if prefix:
            db.execute(
                "INSERT INTO transitions VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    session,
                    step - 1,
                    json.dumps(changes(previous, feats)),
                    *outcome(prefix, trial, ident in hashes),
                ),
            )
        if ident:
            hashes.add(ident)
        previous = feats
        prefix.append(trial)
    return rep, hashes


def build(root, dest):
    with (root / "summary.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 750 or len({r["run_id"] for r in rows}) != 750:
        raise ValueError("expected 750 sessions")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.touch(exist_ok=False)
    db = sqlite3.connect(dest)
    try:
        db.executescript(SCHEMA)
        seen = set()
        with db:
            groups = {r["run_id"]: insert(db, root, r, seen) for r in rows}
            split = assign(groups)
            db.executemany(
                "UPDATE sessions SET split=? WHERE id=?",
                [(v, k) for k, v in split.items()],
            )
        print(Counter(split.values()))
        print(
            db.execute(
                "select reason,count(*) from transitions group by reason"
            ).fetchall()
        )
    finally:
        db.close()


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
