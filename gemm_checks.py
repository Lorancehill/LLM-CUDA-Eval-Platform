"""Generate deterministic, independent input cases outside the candidate."""

import numpy as np

from gemm_shape import dimensions
from validate import default_tolerance


CASE_NAMES = ("legacy", "random1", "random2", "signed", "cancel")
SEED = 20261215


def cases(size, seed=SEED):
    m, n, k = dimensions(size)
    rng = np.random.default_rng(seed)
    i = np.arange(m)[:, None]
    p = np.arange(k)
    j = np.arange(n)
    yield (
        ((i + p) % 10).astype("f") * 0.1,
        ((3 * p[:, None] + j) % 10).astype("f") * 0.1,
    )
    for _ in range(2):
        yield rng.random((m, k), dtype=np.float32), rng.random((k, n), dtype=np.float32)

    # Dyadic multiples of 1/8: exact FP32 products and sums for K <= 2**18.
    a = rng.integers(-8, 9, (m, k), dtype=np.int16).astype("f") / 8
    b = rng.integers(-8, 9, (k, n), dtype=np.int16).astype("f") / 8
    a[0, :] = -1
    b[:, 0] = 1
    yield a, b

    # Exact cancellation plus a single last-coordinate signal. Keep the
    # all-zero row/column wherever dimensions permit, including singleton K.
    a = np.zeros((m, k), dtype="f")
    b = np.zeros((k, n), dtype="f")
    if k >= 3:
        a[:, 0:2] = 1
        b[0, :] = 1
        b[1, :] = -1
    a[::2, -1] = 0.5
    b[-1, ::2] = -0.5
    yield a, b


def prepare(size, seed=SEED):
    return [a.astype("d") @ b.astype("d") for a, b in cases(size, seed)]


def write_inputs(path, size, seed=SEED):
    with path.open("wb") as stream:
        for a, b in cases(size, seed):
            a.tofile(stream)
            b.tofile(stream)


def check(path, size, refs):
    m, n, k = dimensions(size)
    count = len(CASE_NAMES)
    if len(refs) != count or path.stat().st_size != count * m * n * 4:
        raise ValueError(f"需要 {count} 个完整的矩阵结果")
    outputs = np.memmap(path, mode="r", dtype="f", shape=(count, m, n))
    rtol, atol = default_tolerance(k)
    errors = []
    diff = 0.0
    for index, (out, ref) in enumerate(zip(outputs, refs, strict=True)):
        if ref.shape != (m, n) or not np.isfinite(ref).all():
            raise ValueError("参考矩阵形状或数值无效")
        # Signed probes have integral scaled partial sums bounded by 64*K.
        if index == 4 or (index == 3 and k <= 2**18):
            mask = out == ref
        else:
            mask = np.isclose(out, ref, rtol=min(rtol, 1e-3), atol=atol)
        errors.append(int(mask.size - mask.sum()))
        diff = (
            max(diff, float(np.max(np.abs(out - ref))))
            if np.isfinite(out).all()
            else float("inf")
        )
    return outputs[0].copy(), errors, diff
