"""Compare balanced triplets and blocked measurements on identical GEMM inputs."""

import asyncio
import os
import tempfile
from hashlib import sha256
from pathlib import Path

from gemm_shape import dimensions
from optimizer.budget_run import docker
from optimizer.interaction import source
from optimizer.ncu import DRIVER
from optimizer.pilot import ROOT
from optimizer.profile_study import save
from optimizer.uncertainty import SIZES

ARMS = ("deep_k", "both", "cublas")
MODES = ("blocked", "interleaved")
PHASES = ("forward", "reverse")
FIELDS = "timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu"
LIMITS = {
    "window_ratio": 1.10,
    "reference_ratio": 1.10,
    "outlier_ratio": 1.20,
    "tie_pct": 1.0,
}


def program(*, sizes=SIZES, benchmark=None, candidates=None, runtime=False):
    if not 1 <= len(sizes) <= 26:
        raise ValueError("invalid selector range")
    if benchmark is None:
        benchmark = Path(__file__).with_suffix(".cuh").read_text()
    raw = (ROOT / "gemm_driver.cuh").read_bytes()
    if sha256(raw).hexdigest() != DRIVER:
        raise ValueError("guard driver changed")
    driver = raw.decode()
    before, body = driver.split("int main(){")
    table = ",".join("{" + ",".join(map(str, dimensions(s))) + "}" for s in sizes)
    head = """int run(int rows,int cols,int inner,int reverse,int arm){"""
    body = (
        body.replace("constexpr int rows=GEMM_M, cols=GEMM_N, inner=GEMM_K;", "")
        .replace("constexpr size_t sa=", "const size_t sa=")
        .replace("GEMM_OUTPUT", 'arm ? "both.bin" : "deep_k.bin"')
    )
    body = body.replace(
        "GEMM_CHECK(cudaEventRecord(start));",
        """
        if (pass==2 && arm==0) {
            int rc=compare_orders(a,b,c,rows,cols,inner,reverse,start,stop);
            if (rc) return rc;
            GEMM_CHECK(cudaMemset(c,255,sc));
        }
        GEMM_CHECK(cudaEventRecord(start));""",
    )
    body = body.replace(
        "launch_gemm(a,b,c,rows,cols,inner);",
        """if (arm) both::launch_gemm(a,b,c,rows,cols,inner);
        else deep_k::launch_gemm(a,b,c,rows,cols,inner);""",
    )
    main = """int main(int argc,char **argv) {
        const int dims[][3]={TABLE};
        if(argc!=3 || argv[1][0]<'A' || argv[1][0]>='A'+int(sizeof(dims)/sizeof(dims[0])) ||
           argv[1][1] || (strcmp(argv[2],"0") && strcmp(argv[2],"1"))) return 90;
        auto d=dims[argv[1][0]-'A'];
        for(int arm=0;arm<2;++arm) {
            int rc=run(d[0],d[1],d[2],argv[2][0]-'0',arm);
            if(rc) return rc;
        }
        return 0;
    }"""
    if candidates is None:
        kernels = "\n".join(
            "namespace " + a + " {\n" + source(a) + "\n}" for a in ARMS[:2]
        )
    else:
        # Only callers supplying the pinned expanded pool use this branch.
        kernels = candidates
        if runtime:
            main = main.replace(
                "auto d=dims", "if(!select_arms()) return 91; auto d=dims"
            )
        main = main.replace("arm<2;", "arm<ARM_COUNT;")
        body = body.replace('arm ? "both.bin" : "deep_k.bin"', "outputs[arm]")
        begin = body.index("if (arm) both::launch_gemm")
        end = body.index("GEMM_CHECK(cudaGetLastError());", begin)
        body = body[:begin] + "launch_arm(arm,a,b,c,rows,cols,inner);\n" + body[end:]
    return (
        "#include <cublas_v2.h>\n#include <cuda_runtime.h>\n#define GEMM_CASES 5\n"
        + before
        + kernels
        + "\n"
        + benchmark
        + head
        + body
        + main.replace("TABLE", table)
    )


def plan():
    return {
        "sizes": SIZES,
        "limits": LIMITS,
        "sha": sha256(program().encode()).hexdigest(),
        "primary": "Lower median absolute change of both vs deep_k percentage gain between orders over all shapes. Retain flagged rows.",
        "sample_ms": 50,
        "metrics": FIELDS,
    }


async def run(root):
    from datetime import datetime

    import async_eval as ae
    import gemm_checks as gc

    root.mkdir(parents=True, exist_ok=False)
    save(root / "plan.json", plan())
    save(
        root / "env.json",
        {
            "env": ae.collect_env_snapshot(),
            "git": ae._git_snapshot(),
            "utc_offset": int(datetime.now().astimezone().utcoffset().total_seconds()),
        },
    )
    with tempfile.TemporaryDirectory() as tmp:
        w = Path(tmp)
        (w / "driver.cu").write_text(program())
        await docker(w, "nvcc -O3 -arch=sm_120 driver.cu -lcublas -o compare")
        refs = {}
        for s in SIZES:
            refs[s] = gc.prepare(s)
            gc.write_inputs(w / f"{s}.bin", s)
        with (root / "gpu.csv").open("x") as out:
            proc = await asyncio.create_subprocess_exec(
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=" + FIELDS,
                "--format=csv,noheader,nounits",
                "-lms",
                "50",
                stdout=out,
            )
            try:
                for rev, phase in enumerate(PHASES):
                    (root / phase).mkdir()
                    order = SIZES[::-1] if rev else SIZES
                    for i in range(0, len(order), 4):
                        batch = order[i : i + 4]
                        cmds = []
                        for s in batch:
                            d = w / f"{phase}-{s}"
                            d.mkdir()
                            os.link(w / f"{s}.bin", d / "inputs.bin")
                            cmds.append(
                                f"(cd {d.name} && ../compare {chr(65 + SIZES.index(s))} {rev})"
                            )
                        await docker(w, " && ".join(cmds))
                        if proc.returncode is not None:
                            raise RuntimeError("GPU monitor exited")
                        for s in batch:
                            d = w / f"{phase}-{s}"
                            checks = {}
                            for a in ARMS[:2]:
                                _, errors, diff = gc.check(d / f"{a}.bin", s, refs[s])
                                if any(errors):
                                    raise ValueError((s, a, errors))
                                checks[a] = {"errors": errors, "max_diff": diff}
                            save(
                                root / phase / f"{s}.json",
                                {
                                    "checks": checks,
                                    "events": (d / "events.txt")
                                    .read_text()
                                    .splitlines(),
                                },
                            )
                        print(phase, i + len(batch), flush=True)
            finally:
                if proc.returncode is None:
                    proc.terminate()
                await asyncio.wait_for(proc.wait(), timeout=10)


if __name__ == "__main__":
    import sys

    asyncio.run(run(Path(sys.argv[1])))
