#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [ "$#" -eq 0 ]; then set -- 256x256x256 512x512x512 1024x1024x1024 2048x2048x2048 257x509x127 1x7x3; fi
args=(--rm --network none --gpus all --user "$(id -u):$(id -g)" -v "$PWD:/src:ro" -w /tmp)
if [[ -n ${CUTLASS_ROOT:-} ]]; then
    test -f "$CUTLASS_ROOT/include/cutlass/cutlass.h" || { echo "Invalid CUTLASS_ROOT" >&2; exit 2; }
    args+=(-v "$CUTLASS_ROOT/include:/cutlass:ro")
fi
if [[ -n ${NCU_ROOT:-} ]]; then
    args+=(-v "$NCU_ROOT:/ncu:ro")
fi
docker run "${args[@]}" --entrypoint bash nvidia/cuda:12.8.2-devel-ubuntu22.04 -ec '
flags=()
if [[ -f /cutlass/cutlass/cutlass.h ]]; then flags+=(-DUSE_CUTLASS -I/cutlass); fi
nvcc -std=c++17 -O3 -arch=sm_120 "${flags[@]}" /src/gemm.cu -lcublas -o bench
if [[ -x /ncu/ncu ]]; then
    export HOME=/tmp
    /ncu/ncu --log-file /tmp/profile.csv --csv --page raw --print-units base --kernel-name-base demangled --kernel-name "regex:k[36]::mat" --launch-skip 4 --launch-count 2 --metrics gpu__time_duration.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread,launch__shared_mem_per_block_allocated,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum ./bench "$@" >/tmp/stdout || { cat /tmp/profile.csv /tmp/stdout >&2; exit 1; }
    cat /tmp/profile.csv
else
    ./bench "$@"
fi' bash "$@"
