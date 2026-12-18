"""Opt-in paid batch. Run once in an isolated process with a new destination."""

import argparse
import asyncio
import os
import random
from pathlib import Path

from optimizer.profile_study import save
from optimizer.shadow import MODEL_SHA, load_models, observe


def schedule(n):
    rng = random.Random(121804)
    return [
        (f"shadow-{arm}-{i:02}", arm)
        for i in range(1, n + 1)
        for arm in rng.sample("BC", 2)
    ]


class Ledger:
    def __init__(self, root, order):
        self.root = root
        self.used = dict.fromkeys((session for session, _ in order), 0)
        self.stopped = False
        (root / "requests").mkdir()

    def reserve(self, session):
        if self.stopped or self.used[session] >= 3:
            raise RuntimeError("request budget closed")
        self.used[session] += 1
        ticket = f"{session}-{self.used[session]}"
        (self.root / "requests" / ticket).touch(exist_ok=False)
        return ticket


async def run(training, root, n):
    if not 1 <= n <= 20:
        raise ValueError("session count")
    os.environ.update(
        PAIRED_EVENTS="1",
        HOST_NCU="0",
        L3_SANITIZER="0",
        FEEDBACK_ENABLED="1",
        MODEL="deepseek-flash",
        TIMEOUT_SECONDS="20",
        API_TIMEOUT_SECONDS="60",
    )
    import async_eval as ae

    if (
        not ae.PAIRED
        or ae.MODEL_NAME != "deepseek-flash"
        or ae._get_client().max_retries != 0
    ):
        raise RuntimeError("invalid client")
    models = load_models(training / "forecast/models.json")
    if len(ae.rag.load_cards(ae.STRATEGY_DIR)) != 6 or not await ae.ensure_image():
        raise RuntimeError("check cards or image")
    order = schedule(n)
    root.mkdir(parents=True, exist_ok=False)
    ledger = Ledger(root, order)
    env = ae.collect_env_snapshot()
    save(
        root / "plan.json",
        {
            "order": order,
            "model": ae.MODEL_NAME,
            "model_sha": MODEL_SHA,
            "requests": 6 * n,
            "max_tokens": 2048,
            "retries": 0,
            "env": env,
            "ranking": "within arm and step, floor(n/4)",
            "primary": "disjoint from v2.1 by full-session fingerprint",
            "controls": ["random", "slowest", "timing", "parent", "candidate"],
        },
    )

    async def one(session, arm):
        async def complete(messages):
            ticket = ledger.reserve(session)
            response, usage, error = await ae._chat_completion(messages)
            returned = getattr(response, "model", None)
            save(
                root / "requests" / f"{ticket}.json",
                {"model": returned, "usage": usage, "failed": response is None},
            )
            if returned != ae.MODEL_NAME or error or ae._api_calls.get() != 1:
                ledger.stopped = True
                raise RuntimeError("model mismatch or failed request")
            return response, usage, error

        await observe(ae, session, env, models, root, arm=arm, completion=complete)
        print("finished", session, flush=True)

    await one(*order[0])
    for i in range(1, len(order), 4):
        await asyncio.gather(*(one(*pair) for pair in order[i : i + 4]))
    print("reserved", sum(ledger.used.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("training", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--paid-sessions-per-arm", required=True, type=int)
    args = parser.parse_args()
    asyncio.run(run(args.training, args.root, args.paid_sessions_per_arm))
