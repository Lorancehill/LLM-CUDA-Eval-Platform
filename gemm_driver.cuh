// Compiled after the candidate. Input file holds GEMM_CASES consecutive FP32 A,B pairs.
#include <cstdio>
#define GEMM_CHECK(x) do { auto rc_=(x); if(rc_!=cudaSuccess){fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(rc_));return 2;} }while(0)
int main(){
    constexpr int rows=GEMM_M, cols=GEMM_N, inner=GEMM_K;
    constexpr size_t sa=size_t(rows)*inner*4, sb=size_t(inner)*cols*4, sc=size_t(rows)*cols*4;
    float *a,*b,*c;
    GEMM_CHECK(cudaMalloc(&a,sa));
    GEMM_CHECK(cudaMalloc(&b,sb));
    GEMM_CHECK(cudaMalloc(&c,sc));
    auto input=fopen("inputs.bin","rb");
    auto output=fopen(GEMM_OUTPUT,"wb");
    if(!input || !output)return 3;
    auto host=new float[(sa+sb+sc)/4];
    cudaEvent_t start,stop;
    GEMM_CHECK(cudaEventCreate(&start));
    GEMM_CHECK(cudaEventCreate(&stop));
    for(int pass=0;pass<GEMM_CASES;++pass){
        if(fread(host,1,sa+sb,input)!=sa+sb)return 4;
        GEMM_CHECK(cudaMemcpy(a,host,sa,cudaMemcpyHostToDevice));
        GEMM_CHECK(cudaMemcpy(b,host+sa/4,sb,cudaMemcpyHostToDevice));
        GEMM_CHECK(cudaMemset(c,255,sc));
        GEMM_CHECK(cudaEventRecord(start));
        launch_gemm(a,b,c,rows,cols,inner);
        GEMM_CHECK(cudaGetLastError());
        GEMM_CHECK(cudaEventRecord(stop));
        GEMM_CHECK(cudaEventSynchronize(stop));
        float ms;
        GEMM_CHECK(cudaEventElapsedTime(&ms,start,stop));
        if(pass==2)printf("Time: %.9g seconds\n",ms/1000.f);
        GEMM_CHECK(cudaMemcpy(host,c,sc,cudaMemcpyDeviceToHost));
        if(fwrite(host,1,sc,output)!=sc)return 5;
    }
    delete[] host;
    fclose(input);
    return fclose(output)!=0;
}
