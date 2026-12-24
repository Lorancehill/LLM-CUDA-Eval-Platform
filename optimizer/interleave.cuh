// Included after the two pinned kernels and before the guard driver.
#include <chrono>
#include <cstdio>

static long long epoch_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

static int compare_orders(float *a, float *b, float *c, int m, int n, int k,
                          int reverse, cudaEvent_t start, cudaEvent_t stop) {
    cublasHandle_t h;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS ||
        cublasSetMathMode(h, CUBLAS_PEDANTIC_MATH) != CUBLAS_STATUS_SUCCESS) return 81;
    FILE *log = fopen("events.txt","w");
    if (!log) return 82;
    float alpha=1, beta=0;
    const int count = int(50.0 * 512 * 512 * 512 / (double(m)*n*k));
    const int calls = count < 2 ? 2 : (count > 50 ? 50 : count);
    const int permutations[6][3]={{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
    for (int stage=0; stage<2; ++stage) {
        const int mode=stage^reverse;
        for (int j=-18; j<180; ++j) {
            const int i = j<0 ? j+18 : (reverse ? 179-j : j);
            // Control: two batches of one candidate per reference, then switch.
            const int arm = (mode || j<0) ? permutations[(i/3)%6][i%3]
                                         : (i%3==1 ? 2 : i/90);
            const auto begin=epoch_us();
            GEMM_CHECK(cudaEventRecord(start));
            for (int bidx=0; bidx<calls; ++bidx) {
                if (arm==0) deep_k::launch_gemm(a,b,c,m,n,k);
                else if (arm==1) both::launch_gemm(a,b,c,m,n,k);
                else if (cublasSgemm(h,CUBLAS_OP_N,CUBLAS_OP_N,n,m,k,
                                    &alpha,b,n,a,k,&beta,c,n)!=CUBLAS_STATUS_SUCCESS) return 83;
            }
            GEMM_CHECK(cudaGetLastError());
            GEMM_CHECK(cudaEventRecord(stop));
            GEMM_CHECK(cudaEventSynchronize(stop));
            float ms;
            GEMM_CHECK(cudaEventElapsedTime(&ms,start,stop));
            if (j>=0 && fprintf(log,"%d %d %d %d %.9g %lld %lld\n",
                mode,j,arm,calls,ms*1000.0/calls,begin,epoch_us())<0) return 84;
        }
    }
    if (fclose(log) || cublasDestroy(h)!=CUBLAS_STATUS_SUCCESS) return 85;
    return 0;
}
