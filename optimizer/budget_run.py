"""Run pinned variants inside Docker. The same binaries serve all timing passes."""

import asyncio
import hashlib
import os
import sys
import tempfile
import uuid
from pathlib import Path
from statistics import median

from gemm_shape import dimensions
from optimizer.budget import (
    ACTIONS,
    PINS,
    RULES,
    TEST,
    TRAIN,
    choose,
    history,
    plan,
    source,
)
from optimizer.pilot import ROOT, samples
from optimizer.profile_study import save

SIZES = TRAIN + TEST


def program(f, a):
    return fixture_program(source(f, a), SIZES)


def fixture_program(code, sizes, *, offset="0"):
    if offset not in ("0", "A") or not 1 <= len(sizes) <= (10 if offset == "0" else 26):
        raise ValueError("invalid selector range")
    driver = (ROOT / "gemm_driver.cuh").read_text()
    bench = (ROOT / "paired.cuh").read_text()
    table = ",".join("{" + ",".join(map(str, dimensions(size))) + "}" for size in sizes)
    main = (
        """int main(int argc,char **argv){
    const int shapes[][3]={"""
        + table
        + """};
    if(argc!=2 || argv[1][0]<'0' || argv[1][0]>='0'+int(sizeof(shapes)/sizeof(shapes[0])) || argv[1][1]) return 90;
    auto dims=shapes[argv[1][0]-'0'];
    const int rows=dims[0],cols=dims[1],inner=dims[2];"""
    )
    main = main.replace("'0'", f"'{offset}'")
    # Fixed number of event launches within each shape, independent of variant speed.
    bench = bench.replace("paired_r < 5", "paired_r < 30").replace(
        "if (paired_target < paired_calls) paired_calls = int(paired_target);", ""
    )
    anchor = "if(fwrite(host,1,sc,output)!=sc)return 5;"
    if driver.count(anchor) != 1 or "paired_target < paired_calls" in bench:
        raise ValueError("driver changed")
    driver = (
        driver.replace(
            "int main(){\n    constexpr int rows=GEMM_M, cols=GEMM_N, inner=GEMM_K;",
            main,
        )
        .replace("constexpr size_t sa=", "const size_t sa=")
        .replace(anchor, anchor + "\n" + bench + "\n")
    )
    return (
        "#include <cublas_v2.h>\n#include <cuda_runtime.h>\n"
        + code
        + '\n#define GEMM_CASES 5\n#define GEMM_OUTPUT "out.bin"\n'
        + driver
    )


def decisions(train, screen):
    result = {}
    for size in TEST:
        for f in PINS:
            base = median(screen[size, f, "base"]["kernel"])

            def probe(a, size=size, f=f, base=base):
                return 1 - median(screen[size, f, a]["kernel"]) / base

            for budget in (1, 2, 3):
                for rule in RULES:
                    result[f"{size}/{f}/{budget}/{rule}"] = choose(
                        history(train, f), rule, budget, probe
                    )
    return result


async def docker(work, script):
    import async_eval as ae

    name = "budget-" + uuid.uuid4().hex[:12]
    rc, _, err, timeout = await ae._docker_run(
        ae._container(work, name, script), name, timeout=150
    )
    if rc != 0 or timeout:
        raise RuntimeError((rc, timeout, err[-700:]))


def digest(f, a):
    return hashlib.sha256(program(f, a).encode()).hexdigest()


async def run(root):
    import async_eval as ae
    import gemm_checks as gc

    root.mkdir(parents=True, exist_ok=False)
    schedule = plan()
    save(root / "plan.json", schedule)
    save(
        root / "env.json",
        {
            "env": ae.collect_env_snapshot(),
            "git": ae._git_snapshot(),
            "files": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in Path(__file__).parent.glob("*.py")
            },
        },
    )
    with tempfile.TemporaryDirectory() as tmp:
        w = Path(tmp)
        for f in PINS:
            for a in ("base", *ACTIONS):
                stem = f + "_" + a
                (w / f"{stem}.cu").write_text(program(f, a))
                await docker(w, f"nvcc -O3 -arch=sm_120 {stem}.cu -lcublas -o {stem}")
                print("compiled", stem, flush=True)
        refs = {}
        for size in SIZES:
            refs[size] = gc.prepare(size)
            gc.write_inputs(w / f"{size}.bin", size)
        rows = {}
        for phase, order in [
            ("train", schedule["train"]),
            ("screen", schedule["screen"]),
            ("confirm", schedule["confirm"]),
        ]:
            if phase == "confirm":
                save(root / "decisions.json", decisions(rows["train"], rows["screen"]))
            rows[phase] = {}
            (root / phase).mkdir()
            for start in range(0, len(order), 10):
                jobs = []
                batch = order[start : start + 10]
                for size, f, a in batch:
                    d = w / f"{phase}-{size}-{f}-{a}"
                    d.mkdir()
                    os.link(w / f"{size}.bin", d / "inputs.bin")
                    jobs.append(f"(cd {d.name} && ../{f}_{a} {SIZES.index(size)})")
                await docker(w, " && ".join(jobs))
                for size, f, a in batch:
                    d = w / f"{phase}-{size}-{f}-{a}"
                    _, errors, diff = gc.check(d / "out.bin", size, refs[size])
                    if any(errors):
                        raise ValueError((size, f, a, errors))
                    row = dict(
                        size=size,
                        family=f,
                        action=a,
                        phase=phase,
                        sha=digest(f, a),
                        errors=errors,
                        max_diff=diff,
                        guard="pass",
                        **samples((d / "paired.txt").read_text(), 30),
                    )
                    save(root / phase / f"{size}-{f}-{a}.json", row)
                    rows[phase][size, f, a] = row
                print(phase, len(rows[phase]), flush=True)


if __name__ == "__main__":
    asyncio.run(run(Path(sys.argv[1])))
