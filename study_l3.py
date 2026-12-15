"""GPU smoke test. No LLM, NCU, or external network; stdout is JSON."""

import asyncio
import contextlib
import io
import json
import os
import tempfile
import uuid
from pathlib import Path

import async_eval as ae
import gemm_checks
import l3

KERNEL = """
__global__ void matmul(const float*a,const float*b,float*c,int m,int n,int k){
 int i=blockIdx.y*16+threadIdx.y,j=blockIdx.x*16+threadIdx.x;
 if(i>=m||j>=n)return;
 float s=0;
 for(int t=0;t<k;t++)s+=a[i*k+t]*b[t*n+j];
 c[i*n+j]=s;
}
__global__ void side_effect(float*a,float*b,float*c,int m,int n){ EFFECT }
void launch_gemm(const float*a,const float*b,float*c,int m,int n,int k){
 matmul<<<dim3((n+15)/16,(m+15)/16),dim3(16,16)>>>(a,b,c,m,n,k);
 side_effect<<<1,1>>>(const_cast<float*>(a),const_cast<float*>(b),c,m,n);
}
"""


async def probe():
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(__file__).with_name("l3_probes.cu")
        (Path(tmp) / source.name).write_bytes(source.read_bytes())
        for mode, tool in enumerate(l3.TOOLS, 1):
            for case in (0, mode):
                name = "probe-" + uuid.uuid4().hex[:10]
                compile_cmd = (
                    "nvcc -lineinfo -arch=sm_120 l3_probes.cu -o probe && "
                    if not results
                    else ""
                )
                cmd = ae._container(
                    tmp,
                    name,
                    f"export HOME=/tmp; {compile_cmd}compute-sanitizer --tool {tool} --error-exitcode 86 --print-limit 5 ./probe {case}",
                )
                rc, out, err, timeout = await ae._docker_run(cmd, name, timeout=60)
                report = l3.classify(
                    tool, rc, (out + err).decode(errors="replace"), timeout
                )
                report.update(
                    case="control" if not case else "fault",
                    output_ok=b"OUTPUT_OK" in out,
                )
                results.append(report)
                if case == 0 and report["status"] != "pass":
                    break
    return results


async def main():
    os.environ["HOST_NCU"] = "0"
    ae.TIMING_REPEATS = 1
    size = "17x13x7"
    refs = gemm_checks.prepare(size)
    trials = []
    for op in ("", "c[-1]=0;", "c[m*n]=0;", "a[0]+=1;", "b[0]+=1;", "strict"):
        os.environ["L3_SANITIZER"] = "1" if op == "strict" else "0"
        record = ae._empty_record(f"cuda_output_{size}.bin")
        record.update(
            code=KERNEL.replace("EFFECT", "" if op == "strict" else op), attempt=1
        )
        with contextlib.redirect_stdout(io.StringIO()):
            await ae._run_candidate(size, refs, record)
        trials.append(
            {
                "op": op or "control",
                "accepted": record["ok"],
                "numerical_errors": record.get("validation_errors"),
                "report": record["l3"],
                "feedback": record.get("error_feedback"),
            }
        )
    return {"guards": trials, "sanitizer": await probe()}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(main()), ensure_ascii=False, indent=2))
