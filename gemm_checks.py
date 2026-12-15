"""Generate deterministic, independent input cases outside the candidate."""

import numpy as np

from gemm_shape import dimensions
from validate import default_tolerance


def cases(size):
    m, n, k = dimensions(size)
    rng = np.random.default_rng(20261215)
    i = np.arange(m)[:, None]
    p = np.arange(k)
    j = np.arange(n)
    yield (
        ((i + p) % 10).astype("f") * 0.1,
        ((3 * p[:, None] + j) % 10).astype("f") * 0.1,
    )
    for _ in range(2):
        yield rng.random((m, k), dtype=np.float32), rng.random((k, n), dtype=np.float32)


def prepare(size):
    return [a.astype("d") @ b.astype("d") for a, b in cases(size)]


def write_inputs(path, size):
    with path.open("wb") as stream:
        for a, b in cases(size):
            a.tofile(stream)
            b.tofile(stream)


def check(path, size, refs):
    m, n, k = dimensions(size)
    if len(refs) != 3 or path.stat().st_size != 3 * m * n * 4:
        raise ValueError("需要三个完整的矩阵结果")
    outputs = np.fromfile(path, dtype="f").reshape(3, m, n)
    rtol, atol = default_tolerance(k)
    errors = []
    for out, ref in zip(outputs, refs, strict=True):
        mask = np.isclose(out, ref, rtol=min(rtol, 1e-3), atol=atol)
        errors.append(int(mask.size - mask.sum()))
    diff = max(
        float(np.max(np.abs(out - ref))) for out, ref in zip(outputs, refs, strict=True)
    )
    return outputs[0], errors, diff
