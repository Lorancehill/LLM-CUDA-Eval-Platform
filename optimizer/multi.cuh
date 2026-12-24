// A cyclic Latin square and its reflection balance positions and predecessors.
#include <cstdlib>
static int compare_orders(float *a,float *b,float *c,int m,int n,int k,
                          int reverse,cudaEvent_t start,cudaEvent_t stop) {
    const int width=ARM_COUNT+1;
    const int rounds=std::getenv("SCREEN") ? 2*width : 2*width*(30/width);
    const int count=int(50.0*512*512*512/(double(m)*n*k));
    const int calls=count<2?2:(count>50?50:count);
    FILE *log=fopen("events.txt","w");
    if(!log) return 82;
    cublasHandle_t h;
    if(cublasCreate(&h)!=CUBLAS_STATUS_SUCCESS ||
       cublasSetMathMode(h,CUBLAS_PEDANTIC_MATH)!=CUBLAS_STATUS_SUCCESS) return 81;
    float alpha=1,beta=0;
    for(int r=-width;r<rounds;++r) {
        for(int j=0;j<width;++j) {
            int row=r<0?r+width:r;
            const bool flip=((row/width)%2)!=reverse;
            int pos=flip?width-1-j:j;
            int offset=pos%2 ? (pos+1)/2 : width-pos/2;
            int arm=(row+offset)%width;
            GEMM_CHECK(cudaEventRecord(start));
            for(int q=0;q<calls;++q) {
                if(arm<ARM_COUNT) launch_arm(arm,a,b,c,m,n,k);
                else if(cublasSgemm(h,CUBLAS_OP_N,CUBLAS_OP_N,n,m,k,
                           &alpha,b,n,a,k,&beta,c,n)!=CUBLAS_STATUS_SUCCESS) return 83;
            }
            GEMM_CHECK(cudaGetLastError());
            GEMM_CHECK(cudaEventRecord(stop));
            GEMM_CHECK(cudaEventSynchronize(stop));
            float ms;
            GEMM_CHECK(cudaEventElapsedTime(&ms,start,stop));
            if(r>=0 && fprintf(log,"%d %d %d %.17g\n",r,arm,calls,double(ms)*1000/calls)<0) return 84;
        }
    }
    if(fclose(log) || cublasDestroy(h)!=CUBLAS_STATUS_SUCCESS) return 85;
    return 0;
}
