// Included inside the trusted driver, after saving the random2 result.
// Default stream only. Store raw microseconds per call, not profiler paired_samples.
if (pass == 2) {
    // Bound the batch using random2 pilot time and shape. Use the same count on both sides.
    const double paired_volume = double(rows) * cols * inner;
    const double paired_limit = 50.0 * 512 * 512 * 512 / paired_volume;
    const double paired_target = ms > 0 ? 20.0 / ms : 50.0;
    int paired_calls = 50;
    if (paired_target < paired_calls) paired_calls = int(paired_target);
    if (paired_limit < paired_calls) paired_calls = int(paired_limit);
    if (paired_calls < 2) paired_calls = 2;
    cublasHandle_t paired_handle;
    if (cublasCreate(&paired_handle) != CUBLAS_STATUS_SUCCESS ||
        cublasSetMathMode(paired_handle, CUBLAS_PEDANTIC_MATH) != CUBLAS_STATUS_SUCCESS)
        return 81;
    auto paired_samples = fopen("paired.txt", "w");
    if (!paired_samples) return 82;
    float paired_alpha = 1, paired_beta = 0;
    for (int paired_r = -2; paired_r < 5; ++paired_r) {
        for (int paired_z = 0; paired_z < 2; ++paired_z) {
            int paired_ref = (paired_r + 2 + paired_z) % 2;
            GEMM_CHECK(cudaEventRecord(start));
            for (int paired_j = 0; paired_j < paired_calls; ++paired_j) {
                if (paired_ref) {
                    if (cublasSgemm(paired_handle, CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, inner,
                                    &paired_alpha, b, cols, a, inner, &paired_beta, c, cols)
                        != CUBLAS_STATUS_SUCCESS) return 83;
                } else {
                    launch_gemm(a,b,c,rows,cols,inner);
                }
            }
            GEMM_CHECK(cudaEventRecord(stop));
            GEMM_CHECK(cudaGetLastError());
            GEMM_CHECK(cudaEventSynchronize(stop));
            GEMM_CHECK(cudaEventElapsedTime(&ms,start,stop));
            if (paired_r >= 0) fprintf(paired_samples,"%d %d %.9g\n",paired_ref,paired_calls,ms*1000.0/paired_calls);
        }
    }
    if (fclose(paired_samples) || cublasDestroy(paired_handle) != CUBLAS_STATUS_SUCCESS) return 84;
}
