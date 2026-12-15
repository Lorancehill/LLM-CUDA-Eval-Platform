import tempfile
from pathlib import Path

import numpy as np

import dashboard
import eval_logic
import gemm_checks
import roofline
from gemm_shape import parse_sizes


def test_shape_keys():
    assert parse_sizes("512,512x512x512,17X13X7") == [512, "17x13x7"]
    for value in ("1x0x1", "3x5", "1x2x3x4", "2x3x-8", "../1"):
        try:
            parse_sizes(value)
        except ValueError:
            continue
        raise AssertionError(value)


def test_transposed_a_false_positive():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "wrong.bin"
        np.stack([a.T @ b for a, b in gemm_checks.cases(16)]).tofile(path)
        _, errors, _ = gemm_checks.check(path, 16, gemm_checks.prepare(16))
        assert errors[0] == 0 and all(errors[1:])


def test_rectangular_results():
    with tempfile.TemporaryDirectory() as tmp:
        size = "17x13x7"
        refs = gemm_checks.prepare(size)
        path = Path(tmp) / "out.bin"
        np.stack(refs).astype("f").tofile(path)
        got, errors, _ = gemm_checks.check(path, size, refs)
        assert got.shape == (17, 13) and not any(errors)
        for sz in (16, size):
            eval_logic.persist_result(
                {"matrix_size": sz, "success": True, "run_id": "mixed"}, tmp
            )
        sizes = dashboard.collect_results(tmp)["runs"][0]["sizes"]
        assert [s["matrix_size"] for s in sizes] == [16, size]
        metrics = roofline.roofline_classify(size, 0.001)[2]
        assert metrics["flops"] == 2 * 17 * 13 * 7


def test_signed_and_cancel_probes():
    refs = gemm_checks.prepare("17x13x7")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "wrong.bin"
        np.abs(np.stack(refs)).astype("f").tofile(path)
        _, errors, _ = gemm_checks.check(path, "17x13x7", refs)
        assert not any(errors[:3]) and all(errors[3:])
        bad = np.stack(refs).astype("f")
        bad[-1, 0, 0] = np.nan
        bad.tofile(path)
        _, errors, _ = gemm_checks.check(path, "17x13x7", refs)
        assert errors[-1] == 1


def test_single_row_signed_probe():
    for size in ("1x7x3", 1):
        a, b = list(gemm_checks.cases(size))[3]
        assert (a @ b)[0, 0] < 0 and (np.abs(a) @ b)[0, 0] > 0


if __name__ == "__main__":
    test_single_row_signed_probe()
    test_signed_and_cancel_probes()
    test_shape_keys()
    test_transposed_a_false_positive()
    test_rectangular_results()
