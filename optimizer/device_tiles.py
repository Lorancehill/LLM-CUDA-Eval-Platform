"""Read per-kernel residency without timing any GEMM inputs."""

import re
import tempfile
from functools import lru_cache
from pathlib import Path

from optimizer import multi as m
from optimizer.budget_run import docker
from optimizer.wave_study import capacity


@lru_cache(maxsize=8)
def layout(a):
    code = m.source(a)
    tile = re.search(r"BM = (\d+), BN = (\d+), BK = (\d+)", code)
    block = re.search(r"dim3 block\((\d+), (\d+)\)", code)
    if tile is None or block is None:
        raise ValueError("unexpected kernel geometry")
    bm, bn, bk = map(int, tile.groups())
    x, y = map(int, block.groups())
    return bm, bn, bk, x * y


def program(sizes):
    src = m.program(8, sizes, runtime=True)
    anchor = "int main(int argc,char **argv) {"
    if src.count(anchor) != 1:
        raise ValueError("unexpected entry point")
    query = """
    if(argc==2 && !strcmp(argv[1],"--capacity")){
        cudaDeviceProp prop;
        GEMM_CHECK(cudaGetDeviceProperties(&prop,0));
        auto fp=fopen("capacity.txt","w");
        if(!fp) return 93;
        cudaFuncAttributes attr;
        int count;
"""
    for a in m.ARMS:
        t = layout(a)[-1]
        query += f"""
        GEMM_CHECK(cudaFuncGetAttributes(&attr,{a}::matmul));
        GEMM_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&count,{a}::matmul,{t},0));
        fprintf(fp,"{a} %d %d {t} %d %d %zu\\n",prop.multiProcessorCount,count,prop.maxThreadsPerMultiProcessor,attr.numRegs,attr.sharedSizeBytes);
"""
    return src.replace(anchor, anchor + query + "return fclose(fp)?94:0; }\n")


def parse(raw):
    result = {}
    for a, line in zip(m.ARMS, raw.splitlines(), strict=True):
        tag, values = line.split(maxsplit=1)
        cap = capacity(values)
        if tag != a or cap["threads"] != layout(a)[-1]:
            raise ValueError("unexpected arm or block geometry")
        result[a] = cap
    for key in ("sms", "max_threads_per_sm"):
        if len({v[key] for v in result.values()}) != 1:
            raise ValueError("inconsistent device")
    return result


async def read_device(w):
    await docker(w, "./compare --capacity")
    return parse((w / "capacity.txt").read_text())


async def probe():
    with tempfile.TemporaryDirectory() as tmp:
        w = Path(tmp)
        (w / "driver.cu").write_text(program(("512",)))
        await docker(w, "nvcc -O3 -arch=sm_120 driver.cu -lcublas -o compare")
        return await read_device(w)


if __name__ == "__main__":
    import asyncio

    print(asyncio.run(probe()))
