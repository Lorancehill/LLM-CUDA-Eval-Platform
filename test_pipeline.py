"""评测与跑批回归。只使用临时目录，不调用模型、Docker 或 GPU。"""

import asyncio
import csv
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np

import async_eval as ae
import dashboard
import eval_logic
import gemm_checks
import run_experiment as batch
from result_io import atomic_text


def _args(**values):
    args = {
        "exp": "demo",
        "kb": "0,1",
        "sizes": "16,16",
        "repeats": 2,
        "cond": "kb",
        "order_seed": 17,
        "model": None,
        "topk": None,
        "run_timeout": 30,
    }
    return SimpleNamespace(**(args | values))


def _write(root, run_id, ok=True):
    data = {
        "run_id": run_id,
        "matrix_size": 16,
        "success": ok,
        "model": "alias",
        "best": {"effective_time": 0.5, "ncu_time_sec": 0.5} if ok else {},
        "attempts": [{"ok": ok, "model": "actual", "time_sec": 0.7}],
    }
    eval_logic.persist_result(data, root)


def test_invalid_configs():
    for values in (
        {"exp": "../exp"},
        {"cond": "a/"},
        {"kb": "maybe"},
        {"kb": "yes,1"},
        {"sizes": "-1,16"},
        {"run_timeout": 0},
        {"topk": -1},
    ):
        try:
            batch.build_cells(_args(**values))
        except ValueError:
            continue
        raise AssertionError(values)


def test_order_reproduces_complete_blocks():
    cells = batch.build_cells(_args())
    assert cells == batch.build_cells(_args())
    assert all(c["sizes"] == [16] for c in cells)
    for i in (0, 2):
        assert {c["kb"] for c in cells[i : i + 2]} == {"0", "1"}
        assert cells[i]["repeat"] == cells[i + 1]["repeat"]


def test_failed_outcome_is_not_resampled():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "results"

        def fail(args, cell, run_id):
            _write(root, run_id, False)
            return 1, ""

        with (
            patch.multiple(batch, HERE=tmp, RESULTS_DIR=root),
            patch.object(batch, "run_one", side_effect=fail) as run,
        ):
            assert batch.run_batch(_args(), batch.build_cells(_args())[:1]) == 1
            run.assert_called_once()
            path = Path(tmp) / "experiments/demo/summary.csv"
            with path.open() as stream:
                row = next(csv.DictReader(stream))
            assert row["status"] == "failed" and row["n_ok"] == "0"
            assert (path.parent / "runs" / row["run_id"] / "16.json").exists()


def test_incomplete_result_retried_without_index_loss():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "results"
        _write(root, "other")
        ids = []

        def run(args, cell, run_id):
            ids.append(run_id)
            _write(root, run_id)
            if len(ids) == 1:
                (root / run_id / "16.json").write_text("[]")
            return 0, ""

        with patch.multiple(batch, HERE=tmp, RESULTS_DIR=root, run_one=run):
            row = batch.run_cell(_args(), batch.build_cells(_args())[0])
        assert row["status"] == "ok" and len(ids) == 2
        assert row["model"] == "alias" and row["response_models"] == "actual"
        assert row["16_first_source"] == "self" and row["16_timing_source"] == "ncu"
        assert (Path(tmp) / "experiments/demo/failed" / ids[0]).is_dir()
        lines = (root / "index.jsonl").read_text().splitlines()
        assert [json.loads(line)["run_id"] for line in lines] == ["other", ids[1]]


def test_summary_survives_abort_and_reuse():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "results"

        def run(args, cell, run_id):
            if cell["repeat"] == 2:
                raise KeyboardInterrupt
            _write(root, run_id)
            return 0, ""

        with patch.multiple(batch, HERE=tmp, RESULTS_DIR=root, run_one=run):
            args = _args(kb="0")
            try:
                batch.run_batch(args, batch.build_cells(args))
            except KeyboardInterrupt:
                pass
            path = Path(tmp) / "experiments/demo/summary.csv"
            original = path.read_text()
            assert len(original.splitlines()) == 2
            try:
                batch.run_batch(args, batch.build_cells(args))
            except FileExistsError:
                pass
            else:
                raise AssertionError("覆盖已有汇总")
            try:
                with atomic_text(path) as stream:
                    stream.write("partial")
                    raise OSError
            except OSError:
                pass
            assert path.read_text() == original


def test_stale_index_and_corrupt_json():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write(root, "r")
        (root / "index.jsonl").write_text('[]\n{"run_id": "../x"}\n')
        (root / "r/32.json").write_bytes(b"\xff")
        result = dashboard.collect_results(root)
        run = result["runs"][0]
        assert len(run["sizes"]) == 2 and not run["success"]
        with patch.object(batch, "RESULTS_DIR", root):
            assert len(batch.read_run_metrics("r", [16, 32])["errors"]) == 1


def test_cross_clock_ranking():
    measured = {"ok": True, "ncu_time_sec": 0.3, "effective_time": 0.3}
    assert not eval_logic.prefer_measurement(measured, None, 0.0001)
    assert eval_logic.prefer_measurement({"ok": True, "effective_time": 0.01}, 0.3, None)
    assert eval_logic.parse_time_seconds_median("Time: 0 seconds\nTime: 1e400 seconds") is None


def test_failed_container_cannot_pass_with_valid_output():
    ref = np.stack(gemm_checks.prepare(16))
    folders = []

    async def fake(cmd, name):
        work = Path(cmd[cmd.index("-v") + 1].removesuffix(":/app"))
        folders.append(work)
        assert "--user" in cmd and work != Path.cwd()
        ref.astype("float32").tofile(work / "cuda_output_16.bin")
        return (None if len(folders) == 1 else 1), b"Time: 0.1 seconds", b"", len(folders) == 1

    with (
        patch.object(ae, "_docker_run", fake),
        patch.object(ae, "_profile_kernel", new_callable=AsyncMock) as profile,
    ):
        for _ in range(2):
            record = ae._empty_record("cuda_output_16.bin")
            record.update(code="// test", attempt=1)
            asyncio.run(ae._run_candidate(16, ref, record))
            assert not record["ok"] and record["error_feedback"]
        profile.assert_not_awaited()
    assert folders[0] != folders[1] and not any(p.exists() for p in folders)


def test_incomplete_ncu_output_ignored():
    with (
        patch.object(ae, "_run_host", return_value=(1, b"partial", b"", False)),
        patch.object(ae, "get_ncu_bin", return_value="ncu"),
        patch.object(ae.profiler, "parse_ncu_csv") as parse,
    ):
        assert asyncio.run(ae._profile_kernel(16, "test")) is None
        parse.assert_not_called()


def test_api_failures_keep_attempt_alignment():
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.object(ae, "RESULTS_DIR", tmp),
        patch.object(ae, "_chat_completion", return_value=(None, None, "offline")),
        patch.dict("os.environ", KNOWLEDGE_ENABLED="0"),
    ):
        ok, times, ncu = asyncio.run(ae.evaluate_matrix(16, "offline", {}))
        assert not ok and times == ncu == [None] * 3
        assert len(json.loads((Path(tmp) / "offline/16.json").read_text())["attempts"]) == 3


def test_disable_host_ncu_skips_executable():
    with patch.dict("os.environ", HOST_NCU="0"), patch.object(ae, "_run_host") as run:
        assert asyncio.run(ae._profile_kernel(16, "test")) is None
        run.assert_not_called()


def test_validated_matrix_is_not_replaced_by_profile_replay():
    ref = np.stack(gemm_checks.prepare(16))

    async def fake(cmd, name):
        work = Path(cmd[cmd.index("-v") + 1].removesuffix(":/app"))
        ref.astype("float32").tofile(work / "cuda_output_16.bin")
        return 0, b"Time: 0.5 seconds", b"", False

    async def profile(size, binary, regex):
        Path(binary).with_name("cuda_output_16.bin").write_bytes(b"replay")

    with patch.multiple(ae, _docker_run=fake, _profile_kernel=profile):
        record = ae._empty_record("cuda_output_16.bin")
        record.update(code="// test", attempt=1)
        got, _ = asyncio.run(ae._run_candidate(16, ref, record))
        assert record["ok"] and (got == ref[0].astype("float32")).all()


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
