"""Matched grid and boundary probes for the pinned 20A1 FP32 GEMM."""

import asyncio
import random
from pathlib import Path

from gemm_shape import dimensions
from optimizer import interaction, ncu
from optimizer.pilot import variant
from optimizer.profile_study import save

PARAMS = {"deep_k": (32, 0, 4, 4), "both": (32, 0, 8, 4)}
SIDES = (704, 768, 784, 800, 816, 832, 896, 960)
SIZES = tuple(f"{s}x{s}x960" for s in SIDES) + ("800x832x960", "832x800x960")

PHASES = tuple(f"pass{i}" for i in range(6))


CHECK = tuple(
    f"{m * 64}x{n * 64}x768"
    for m, n in ((8, 16), (11, 12), (12, 13), (12, 15), (12, 16), (13, 16))
)
SUITES = ("waves", "wave_check")
# Fixed from the first sweep on the 26-SM device, validated again during replay.
SLOTS = 130


def recommend(size, slots):
    if type(slots) is not int or slots < 1:
        raise ValueError("invalid slots")
    m, n, _ = dimensions(size)
    blocks = ((m + 63) // 64) * ((n + 63) // 64)
    if slots < blocks and 2 * blocks < 3 * slots:
        return "deep_k"
    return interaction.grid_choice(size)


def check_plan():
    return {
        **plan(CHECK),
        "slots": SLOTS,
        "choices": {s: recommend(s, SLOTS) for s in CHECK},
    }


def plan(pool=SIZES):
    rng = random.Random(121904)
    schedule = {}
    for forward, reverse in zip(PHASES[::2], PHASES[1::2], strict=True):
        sizes = list(pool)
        rng.shuffle(sizes)
        order = [(s, a) for s in sizes for a in rng.sample(list(PARAMS), 2)]
        schedule[forward] = order
        schedule[reverse] = order[::-1]
    return schedule


async def profile(root):
    import async_eval as ae
    import gemm_checks as gc

    root.mkdir(parents=True, exist_ok=False)
    save(root / "env.json", {"ncu": ae.get_ncu_bin(), "env": ae.collect_env_snapshot()})
    for a, p in PARAMS.items():
        if variant(p) != interaction.source(a):
            raise ValueError("source mismatch")
    jobs = [(s, a) for s in SIZES for a in PARAMS]
    for phase, order in [("forward", jobs), ("reverse", jobs[::-1])]:
        d = root / phase
        d.mkdir()
        for s, a in order:
            record = await ncu.collect(
                PARAMS[a], gc.prepare(s), d / f"{s}-{a}.csv", size=s
            )
            save(d / f"{s}-{a}.json", record)
            print(phase, s, a, flush=True)


def instrument(program, action):
    """Query residency in the actual timed binary, outside the event region."""
    anchor = "const int rows=dims[0],cols=dims[1],inner=dims[2];"
    if program.count(anchor) != 1:
        raise ValueError("driver changed")
    threads = 4096 // (PARAMS[action][2] * PARAMS[action][3])
    query = """
    cudaDeviceProp prop;
    cudaFuncAttributes attrs;
    int resident;
    GEMM_CHECK(cudaGetDeviceProperties(&prop, 0));
    GEMM_CHECK(cudaFuncGetAttributes(&attrs, matmul));
    GEMM_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, matmul, THREAD_COUNT, 0));
    auto info=fopen("capacity.txt","w");
    if (!info) return 91;
    fprintf(info,"%d %d %d %d %d %zu",prop.multiProcessorCount, resident,
            THREAD_COUNT, prop.maxThreadsPerMultiProcessor, attrs.numRegs, attrs.sharedSizeBytes);
    if (fclose(info)) return 92;
    """
    return program.replace(anchor, anchor + query.replace("THREAD_COUNT", str(threads)))


def capacity(text):
    keys = (
        "sms",
        "blocks_per_sm",
        "threads",
        "max_threads_per_sm",
        "registers",
        "smem",
    )
    result = dict(zip(keys, map(int, text.split()), strict=True))
    if (
        min(result.values()) <= 0
        or result["blocks_per_sm"] * result["threads"] > result["max_threads_per_sm"]
    ):
        raise ValueError("invalid residency")
    return result


if __name__ == "__main__":
    import sys

    asyncio.run(profile(Path(sys.argv[1])))
