"""Replay fixed vs adaptive batches in local GPU containers. No model calls."""

import asyncio
import hashlib
import json
import os
import random
import tempfile
from pathlib import Path
from unittest.mock import patch

os.environ.update(PAIRED_EVENTS="1", L3_SANITIZER="0", OPENBLAS_NUM_THREADS="1")

import async_eval as ae
import gemm_checks

kernels = Path(__file__).resolve().parent / "protocols/v2.1/kernels"
original = Path.read_text


async def main():
    out = kernels.parents[2] / "results"
    out.mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="sensitivity-", dir=out))
    print(root)
    rng = random.Random(20261216)
    data = []
    names = ["20A1", "08B3", "19C2"]
    refs = {s: gemm_checks.prepare(s) for s in [512, 640]}
    for repeat in range(1, 5):
        cases = [(s, k) for s in refs for k in names]
        rng.shuffle(cases)
        for s, k in cases:
            code = (kernels / (k + ".cuh")).read_text()
            for fixed in [repeat % 2 == 1, repeat % 2 == 0]:

                def read(p, *args, force=fixed, **kwargs):
                    text = original(p, *args, **kwargs)
                    if force and p.name == "paired.cuh":
                        marker = "cublasHandle_t paired_handle;"
                        assert text.count(marker) == 1
                        return text.replace(marker, "paired_calls=50; " + marker)
                    return text

                record = ae._empty_record("out.bin")
                record.update(code=code, attempt=1)
                with patch.object(Path, "read_text", read):
                    await ae._run_candidate(s, refs[s], record)
                assert record["ok"] and record.get("paired_ratio"), record.get(
                    "error_feedback"
                )
                if fixed:
                    assert record["paired_calls"] == 50
                data.append(
                    dict(
                        size=s,
                        kernel=k,
                        repeat=repeat,
                        fixed=fixed,
                        sha256=hashlib.sha256(code.encode()).hexdigest(),
                        **{
                            t: record[t]
                            for t in [
                                "paired_calls",
                                "paired_us",
                                "paired_ratio",
                                "validation_errors",
                            ]
                        },
                    )
                )
                (root / "sensitivity.json").write_text(json.dumps(data, indent=2))
                print(
                    len(data),
                    s,
                    k,
                    fixed,
                    record["paired_calls"],
                    record["paired_ratio"],
                    flush=True,
                )


if __name__ == "__main__":
    asyncio.run(main())
