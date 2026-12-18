"""Passive scoring for one 512 paired evaluation. No changes to prompts or selection."""

import json
from hashlib import sha256
from types import FunctionType

from optimizer.features import inspect_source
from optimizer.forecast import probability
from optimizer.replay import from_record

MODEL_SHA = "3f0692ee50d5138714636afa8e99129b083bf2801d46b48b8d0bbd0c01065909"


def load_models(path):
    data = path.read_bytes()
    if sha256(data).hexdigest() != MODEL_SHA:
        raise ValueError("unexpected model snapshot")
    return json.loads(data)


def context(arm, prefix, code):
    if (
        arm not in ("B", "C")
        or not 1 <= len(prefix) <= 2
        or len({t.session for t in prefix}) != 1
    ):
        raise ValueError("unsupported context")
    parent = prefix[-1]
    if parent.error:
        return None
    if sha256(code.encode()).hexdigest() != parent.sha:
        raise ValueError("parent source mismatch")
    return {
        "arm": arm,
        "step": len(prefix),
        "us": parent.us,
        "ref": parent.base,
        "fastest": min(t.us for t in prefix if not t.error),
        "label": parent.label,
        "parent": inspect_source(code),
    }


def before(models, ctx):
    return {m: probability(models[m], **ctx) for m in ("timing", "parent")}


def after(models, ctx, code):
    return probability(models["candidate"], candidate=inspect_source(code), **ctx)


async def observe(evaluator, session, env, models, dest, *, arm=None, completion=None):
    """Wrap exactly one evaluator invocation, leaving the imported module untouched."""
    if not evaluator.PAIRED or evaluator.os.getenv("FEEDBACK_ENABLED", "1") == "0":
        raise ValueError("requires paired feedback")
    evaluator.eval_logic.validate_id(session)
    if arm not in ("B", "C"):
        raise ValueError("expected arm B or C")
    complete = completion or evaluator._chat_completion
    work = dest / session
    work.mkdir(parents=True, exist_ok=False)
    records = []
    ctx = None

    def log(stage, **data):
        with (work / "shadow.jsonl").open("a", encoding="utf8") as f:
            f.write(
                json.dumps(
                    dict(
                        stage=stage,
                        session=session,
                        arm=arm,
                        step=len(records)
                        if stage == "before_generation"
                        else len(records) - 1,
                        **data,
                    ),
                    allow_nan=False,
                )
                + "\n"
            )

    async def chat(messages):
        nonlocal ctx
        ctx = None
        if records and records[-1] is not None:
            prefix = [
                from_record(session, r or {"attempt": i})
                for i, r in enumerate(records, 1)
            ]
            ctx = context(arm, prefix, records[-1]["code"])
            if ctx:
                log(
                    "before_generation",
                    parent_sha=prefix[-1].sha,
                    **before(models, ctx),
                )
        records.append(None)
        return await complete(messages)

    async def run(size, refs, record):
        if len(records) != record["attempt"]:
            raise ValueError("attempt alignment")
        if ctx:
            log(
                "before_evaluation",
                sha=sha256(record["code"].encode()).hexdigest(),
                candidate=after(models, ctx, record["code"]),
            )
        records[-1] = record
        return await evaluator._run_candidate(size, refs, record)

    # Private globals per invocation avoid patching other sessions or the frozen file.
    fn = evaluator.evaluate_matrix
    namespace = dict(
        fn.__globals__,
        _knowledge_config=lambda: {"enabled": arm == "C", "top_k": 3, "mode": "cards"},
        _chat_completion=chat,
        _run_candidate=run,
        RESULTS_DIR=str(dest),
        CANDIDATES_DIR=str(work / "cards"),
    )
    shadow = FunctionType(
        fn.__code__, namespace, fn.__name__, fn.__defaults__, fn.__closure__
    )
    return await shadow(512, session, env)
