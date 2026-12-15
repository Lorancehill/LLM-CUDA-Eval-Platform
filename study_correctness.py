"""Run from the project root: python study_correctness.py > validation.csv"""

import os
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

import gemm_checks as gc
from gemm_shape import dimensions

MODES = "forward reverse transpose_A transpose_B omit_last_k skip_edges abs_A abs_C relu_C zero_to_one nan bias_5e-7 abs_B".split()
SHAPES = (
    16,
    64,
    512,
    "17x13x7",
    "257x509x127",
    "1x7x3",
    "31x19x11",
    "33x65x17",
    "129x128x63",
)
SEEDS = (20261215, 1123, 67891)


def main():
    out = csv.writer(sys.stdout)
    out.writerow(
        ["shape", "seed", "mode", *gc.CASE_NAMES, "reject_v1", "reject_v2", "reject_v3"]
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "probe.cu").write_bytes(
            Path(__file__).with_name("check_mutants.cu").read_bytes()
        )
        for size in SHAPES:
            m, n, k = dimensions(size)
            for seed in SEEDS:
                gc.write_inputs(root / f"in{size}-{seed}", size, seed)
        cmd = "set -e; nvcc -O3 -arch=sm_120 probe.cu -o probe; "
        for size in SHAPES:
            m, n, k = dimensions(size)
            for seed in SEEDS:
                cmd += f"./probe {m} {n} {k} {len(gc.CASE_NAMES)} <in{size}-{seed} >out{size}-{seed}; "

        subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--network",
                "none",
                "--gpus",
                "all",
                "--user",
                f"{os.getuid()}:{os.getgid()}",
                "-v",
                f"{tmp}:/work",
                "-w",
                "/work",
                "--entrypoint",
                "bash",
                "nvidia/cuda:12.8.2-devel-ubuntu22.04",
                "-c",
                cmd,
            ],
            check=True,
            timeout=180,
        )
        for size in SHAPES:
            m, n, k = dimensions(size)
            for seed in SEEDS:
                refs = gc.prepare(size, seed)
                data = np.fromfile(root / f"out{size}-{seed}", dtype="f").reshape(
                    len(gc.CASE_NAMES), len(MODES), m, n
                )
                for idx, name in enumerate(MODES):
                    path = root / "candidate.bin"
                    data[:, idx].tofile(path)
                    _, errors, _ = gc.check(path, size, refs)
                    out.writerow(
                        [
                            size,
                            seed,
                            name,
                            *errors,
                            int(bool(errors[0])),
                            int(any(errors[:3])),
                            int(any(errors)),
                        ]
                    )


if __name__ == "__main__":
    main()
