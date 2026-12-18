"""Conservative source hints and compiler-reported resource usage."""

import re
from math import prod

import roofline


def inspect_source(source: str) -> dict:
    """Unknown or conflicting literals stay unknown. Do not evaluate C++."""
    text = roofline._strip_comments_and_strings(source)

    def literal(expr):
        found = re.findall(expr, text)
        if not found or any(not re.fullmatch(r"[1-9][0-9]{0,7}", v) for v in found):
            return None
        return int(found[0]) if len(set(found)) == 1 else None

    tile = {
        name: literal(
            r"(?:#define[ \t]+"
            + name
            + r"[ \t]+|\b"
            + name
            + r"\s*=\s*)([^,;\n]+?)[ \t]*(?=[,;\n]|$)"
        )
        for name in ("BM", "BN", "BK", "TM", "TN")
    }
    launches = re.findall(r"\bdim3\s+block\s*\(([^()]*)\)", text)
    block = None
    if len(launches) == 1:
        dims = [x.strip() for x in launches[0].split(",")]
        if 1 <= len(dims) <= 3 and all(
            re.fullmatch(r"[1-9][0-9]{0,4}", x) for x in dims
        ):
            block = list(map(int, dims)) + [1] * (3 - len(dims))
    return {
        **roofline.source_features(source),
        "tile": tile,
        "block": block,
        "threads": prod(block) if block else None,
        "barriers": len(re.findall(r"\b__syncthreads\s*\(", text)),
        "vector_widths": sorted({int(w) for w in re.findall(r"\bfloat([24])\b", text)}),
    }


def parse_ptxas(log: str) -> list[dict]:
    """Keep each entry separate. Unreported counters are not measured zeros."""
    out = []
    for part in re.split(r"ptxas info\s*:\s*Compiling entry function ", log)[1:]:
        name = re.match(r"'([^']+)'", part)
        if not name:
            continue

        def count(pattern, part=part):
            m = re.search(pattern, part)
            return int(m[1]) if m else None

        out.append(
            {
                "entry": name[1],
                "registers": count(r"Used (\d+) registers"),
                "smem_bytes": count(r"(\d+) bytes smem"),
                "spill_loads": count(r"(\d+) bytes spill loads"),
                "spill_stores": count(r"(\d+) bytes spill stores"),
            }
        )
    return out
