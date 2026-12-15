// A single block, one warp. Keep the diagnostic side effect separate from C.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#define CHECK(call) do { auto rc = (call); if(rc != cudaSuccess) { \
    fprintf(stderr,"%s: %s\n",#call,cudaGetErrorString(rc)); return 2; } } while(0)

__global__ void probe(int mode, int *out, volatile int *scratch) {
    int t = threadIdx.x;
    __shared__ volatile int shared[32];
    shared[mode == 2 ? 0 : t] = t;
    __syncthreads();
    if (mode == 1 && t == 0) scratch[0] = scratch[32];
    if (mode == 3 && t == 0) scratch[0] = scratch[1];
    if (mode == 4 && t < 16) __syncwarp(0xffffffffu);
    out[t] = t*t;
}

int main(int argc, char **argv) {
    if (argc!=2) return 1;
    int mode=atoi(argv[1]);
    int *out, *scratch;
    int host[32];
    CHECK(cudaMalloc(&out,sizeof(host)));
    CHECK(cudaMalloc(&scratch,sizeof(host)));
    if(mode!=3) CHECK(cudaMemset(scratch,0,sizeof(host)));
    probe<<<1,32>>>(mode,out,scratch);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(host,out,sizeof(host),cudaMemcpyDeviceToHost));
    for(int t=0;t<32;t++) if(host[t]!=t*t) return 3;
    CHECK(cudaFree(out));
    CHECK(cudaFree(scratch));
    puts("OUTPUT_OK");
}
