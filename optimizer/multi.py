"""Fixed four/eight-arm GEMM pools and staged, training-safe deployment rules."""

import random
from hashlib import sha256
from math import isfinite, prod
from pathlib import Path
from statistics import median

from gemm_shape import dimensions
from optimizer import actions, interaction, interleave, pilot, wave_study

SIZES = (
    "256x896x352",
    "896x256x736",
    "448x736x992",
    "736x448x544",
    "512x576x672",
    "640x800x928",
    "799x767x641",
    "767x799x1057",
    "768x1024x1184",
    "1024x768x1184",
    "960x1088x864",
    "1088x960x1312",
)
THIN = tuple(s for d in (16, 32, 65, 96) for s in (f"{d}x3072x768", f"3072x{d}x768"))
ARMS = interaction.ACTIONS + ("half_m", "half_n", "small", "strided")
GRID_CONTROL = ("small", "half_n", "extra_small", "extra_half_n")
ROW_PARENTS = ("deep_k", "both", "half_n", "small")
ROW_CONTROL = ROW_PARENTS + tuple("rows_" + a for a in ROW_PARENTS)
CALLS = 500000
DRAWS = 256
COST = 0.817278512


def pool(n):
    if n == GRID_CONTROL or n == ROW_CONTROL:
        return n
    if isinstance(n, tuple):
        if len(n) not in (3, 4, 5) or len(set(n)) != len(n) or not set(n) <= set(ARMS):
            raise ValueError("unsupported shortlist")
        return n
    if n not in (4, 8):
        raise ValueError("unsupported pool")
    return ARMS[:n]


def source(a):
    if a in GRID_CONTROL[2:] or a in ROW_CONTROL[4:]:
        # Use the same compiled device function, changing only the grid on the host.
        parent = a.split("_", 1)[1]
        change = (
            (" / BM);", " / BM + 64 / BM);")
            if a.startswith("rows_")
            else (" / BN,", " / BN + 1,")
        )
        launch = "void launch_gemm" + source(parent).split("void launch_gemm")[1]
        for old, new in (
            change,
            ("matmul<<<", parent + "::matmul<<<"),
        ):
            if launch.count(old) != 1:
                raise ValueError("unexpected tile launcher")
            launch = launch.replace(old, new)
        return launch
    if a == "strided":
        return pilot.variant((32, 1, 4, 4))
    return interaction.source(a) if a in interaction.ACTIONS else actions.source(a)


def program(n, sizes=SIZES, *, runtime=False):
    arms = pool(n)
    n = len(arms)
    body = "\n".join("namespace " + a + " {\n" + source(a) + "\n}" for a in arms)
    if runtime and arms != ARMS:
        raise ValueError("runtime selector requires all arms")
    if not runtime:
        body += f"\nconstexpr int ARM_COUNT={n};\n"
    table = "all_outputs" if runtime else "outputs"
    files = ",".join(f'"{a}.bin"' for a in arms)
    body += f"static const char *{table}[]={{" + files + "};\n"
    if runtime:
        body += Path(__file__).with_name("runtime.cuh").read_text()
    index = "selected[arm]" if runtime else "arm"
    body += (
        "void launch_arm(int arm,float *a,float *b,float *c,int m,int n,int k){switch("
        + index
        + "){\n"
    )
    body += "\n".join(
        f"case {i}: {a}::launch_gemm(a,b,c,m,n,k);break;" for i, a in enumerate(arms)
    )
    return interleave.program(
        runtime=runtime,
        sizes=sizes,
        benchmark=Path(__file__).with_suffix(".cuh").read_text(),
        candidates=body + "\n}}\n",
    )


def plan(n, sizes=SIZES):
    return {
        "arms": pool(n),
        "sizes": sizes,
        "sha": sha256(program(n, sizes).encode()).hexdigest(),
        "calls": CALLS,
        "cost_proxy_s": COST,
        "draws": DRAWS,
        "screen": 2 * (n + 1),
        "long": 2 * (n + 1) * (30 // (n + 1)),
        "primary": "Within each pool: less measured tuning time than fixed long, mean regret <=1% in each independent order, no >1% loss for training labels.",
    }


def order(n, r, reverse):
    width = n + 1
    row = [(r + ((j + 1) // 2 if j % 2 else -j // 2)) % width for j in range(width)]
    return row[::-1] if bool(r // width % 2) != reverse else row


def parse(lines, s, n, phase):
    names = pool(n) + ("cublas",)
    n = len(names) - 1
    width = n + 1
    rounds = 2 * width if phase in ("first", "retry") else 2 * width * (30 // width)
    if len(lines) != rounds * width:
        raise ValueError("wrong round count")
    calls = max(2, min(50, int(50 * 512**3 / prod(dimensions(s)))))
    data = {a: [] for a in names}
    for r in range(rounds):
        for j, i in enumerate(order(n, r, phase in ("retry", "reverse"))):
            a, b, c, t = lines[r * width + j].split()
            if (
                (int(a), int(b), int(c)) != (r, i, calls)
                or not isfinite(float(t))
                or float(t) <= 0
            ):
                raise ValueError("invalid timing")
            data[names[i]].append(float(t))
    return data


def assess(data):
    times = {a: median(v) for a, v in data.items()}
    arms = [a for a in data if a != "cublas"]
    winner = min(arms, key=times.get)
    flags = []
    for a, v in data.items():
        w = len(data)
        blocks = [median(v[i : i + w]) for i in range(0, len(v), w)]
        if max(blocks) > 1.10 * min(blocks) or any(
            abs(x / times[a] - 1) > 0.20 for x in v
        ):
            flags.append(a)
    lower = min(
        sorted(100 * (b - x) / b for x, b in zip(data[winner], data[a], strict=True))[
            len(data[a]) // 10
        ]
        for a in arms
        if a != winner
    )
    return {
        "us": times,
        "winner": winner,
        "flags": flags,
        "lower_pct": lower,
        "clear": not flags and lower > 1,
    }


def choose(s, first, second=None):
    a = assess(first)
    if a["clear"]:
        if second is not None:
            raise ValueError("unplanned retry")
        return {
            "stage": "early",
            "choice": a["winner"],
            "label": a["winner"],
            "third": False,
        }
    if second is None:
        raise ValueError("retry missing")
    b = assess(second)
    if not a["flags"] and not b["flags"] and a["winner"] == b["winner"]:
        return {
            "stage": "agreement",
            "choice": a["winner"],
            "label": None,
            "third": False,
        }
    base = wave_study.recommend(s, wave_study.SLOTS)
    # Cross-fit the probability of selecting each arm and its time benefit.
    rng = random.Random(s)
    estimates = []
    for data, other in [(first, b), (second, a)]:
        width = len(data)
        counts = {k: 0 for k in data if k != "cublas"}
        for _ in range(DRAWS):
            starts = [rng.choice([0, width]) for _ in range(2 * (30 // width))]
            trial = assess(
                {
                    k: [x for i in starts for x in v[i : i + width]]
                    for k, v in data.items()
                }
            )
            if trial["clear"]:
                counts[trial["winner"]] += 1
        estimates.append(
            sum(c * (other["us"][base] - other["us"][k]) for k, c in counts.items())
            / DRAWS
        )
    value = sum(estimates) * CALLS / 2e6 - COST
    return {
        "stage": "value",
        "choice": base,
        "label": None,
        "third": value > 0,
        "value_s": value,
    }
