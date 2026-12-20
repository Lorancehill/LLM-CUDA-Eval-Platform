"""Isolated Nsight Compute pass for pinned fixtures only. Never profile archive binaries."""

import csv
import io
import shlex
import tempfile
import uuid
from hashlib import sha256
from math import isfinite
from pathlib import Path

import profiler
from optimizer.pilot import ROOT, variant

DRIVER = "3bd5a8a005f5d1baad3ba2cad67d593f1108fea7e3524091c7e9502a270e614e"
BANK = "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum"
WAVES = "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum"
METRICS = (*profiler.METRICS, BANK, WAVES)
COUNTERS = ("sm__ctas_launched.sum", "smsp__inst_executed.sum")


def parse(raw):
    result = {}
    header = None
    for row in csv.reader(io.StringIO(raw)):
        if "Metric Name" in row and "Metric Value" in row:
            header = row
            continue
        if not header or len(row) != len(header):
            continue
        entry = dict(zip(header, row, strict=True))
        name = entry["Metric Name"]
        if name not in METRICS:
            continue
        if name in result or "matmul(" not in entry["Kernel Name"]:
            raise ValueError("unexpected kernel or duplicate metric")
        expected = (
            "ns"
            if name == profiler.METRICS[0]
            else ""
            if name in (BANK, WAVES)
            else "%"
        )
        if entry.get("Metric Unit") != expected or entry.get("ID") != "0":
            raise ValueError("unexpected unit or launch")
        v = float(entry["Metric Value"].replace(",", ""))
        if not isfinite(v) or v < 0 or (expected == "%" and v > 100):
            raise ValueError(name)
        result[name] = v
    if (
        set(result) != set(METRICS)
        or result[WAVES] <= 0
        or result[profiler.METRICS[0]] <= 0
    ):
        raise ValueError(f"incomplete NCU report: {set(METRICS) - result.keys()}")
    return result


async def collect(params, refs, dest, *, size=512, tile=None):
    import async_eval as ae
    import gemm_checks as gc
    from gemm_shape import dimensions

    m, n, k = dimensions(size)
    if tile is None:
        code = variant(params)
    else:
        from optimizer.actions import source

        if params is not None or tile not in ("small", "half_m", "half_n", "keep"):
            raise ValueError("invalid tile probe")
        code = source(tile)
    driver = (ROOT / "gemm_driver.cuh").read_bytes()
    if sha256(driver).hexdigest() != DRIVER:
        raise ValueError("driver changed")
    program = (
        "#include <cuda_runtime.h>\n"
        + code
        + f'\n#define GEMM_M {m}\n#define GEMM_N {n}\n#define GEMM_K {k}\n#define GEMM_CASES 5\n#define GEMM_OUTPUT "out.bin"\n'
        + driver.decode()
    )
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        gc.write_inputs(work / "inputs.bin", size)
        (work / "probe.cu").write_text(program)
        name = "profile-" + uuid.uuid4().hex[:12]
        cmd = ae._container(work, name, "nvcc -O3 -arch=sm_120 probe.cu -o probe")
        rc, _, err, timeout = await ae._docker_run(cmd, name, timeout=60)
        if rc != 0 or timeout:
            raise RuntimeError(err[-500:])
        args = shlex.split(profiler.build_ncu_cmd("probe", "matmul", ae.get_ncu_bin()))
        args[args.index("--launch-skip") + 1] = "2"
        args[args.index("--metrics") + 1] = ",".join(
            METRICS if tile is None else (*METRICS, *COUNTERS)
        )
        args[1:1] = ["--print-units", "base"]
        rc, out, err, timeout = await ae._run_host(args, 120, cwd=tmp)
        raw = out.decode(errors="replace")
        with dest.open("x") as file:
            file.write(raw)
        if rc != 0 or timeout or "==ERROR==" in raw:
            raise RuntimeError((rc, timeout, raw[-500:], err[-500:]))
        _, errors, _ = gc.check(work / "out.bin", size, refs)
        if any(errors):
            raise ValueError(errors)
        metrics = parse(raw)
        return {
            **({"size": size} if size != 512 else {}),
            **({"params": params} if tile is None else {"tile": tile}),
            "sha": sha256(code.encode()).hexdigest(),
            "metrics": metrics,
            "label": profiler.classify_bottleneck(metrics)[0],
        }
