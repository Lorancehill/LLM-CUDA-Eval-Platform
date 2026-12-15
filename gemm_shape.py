"""Shape keys: legacy int N or canonical 'MxNxK' (A[M,K], B[K,N])."""

import re


def dimensions(value):
    text = str(value).lower().strip()
    if not re.fullmatch(r"[0-9]+(?:x[0-9]+x[0-9]+)?", text):
        raise ValueError(f"Expected N or MxNxK, got {value!r}")
    parts = tuple(map(int, text.split("x")))
    m, n, k = parts * 3 if len(parts) == 1 else parts
    if min(m, n, k) < 1 or max(m * n, n * k, k * m) > 2147483647:
        raise ValueError("Invalid dimensions or 32-bit index overflow")
    return m, n, k


def key(value):
    m, n, k = dimensions(value)
    return m if m == n == k else f"{m}x{n}x{k}"


def parse_sizes(text):
    return list(dict.fromkeys(key(item) for item in text.split(",")))
