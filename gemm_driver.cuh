// Compiled after the candidate. Input file holds GEMM_CASES consecutive FP32 A,B pairs.
#include <cstdio>
#include <cstring>
#ifdef GEMM_DIRECT
// Exact allocations let Compute Sanitizer observe the actual matrix boundaries.
constexpr size_t guard_bytes=0;
#else
constexpr size_t guard_bytes=256;
#endif
#define GEMM_CHECK(x) do { auto rc_=(x); if(rc_!=cudaSuccess){fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(rc_));return 2;} }while(0)
int main(){
    constexpr int rows=GEMM_M, cols=GEMM_N, inner=GEMM_K;
    constexpr size_t sa=size_t(rows)*inner*4, sb=size_t(inner)*cols*4, sc=size_t(rows)*cols*4;
    float *a,*b,*c;
    size_t lengths[]={sa,sb,sc};
    float* raw[3];
    for(int i=0;i<3;i++)
        GEMM_CHECK(cudaMalloc(&raw[i],lengths[i]+2*guard_bytes));
    a=raw[0]+guard_bytes/sizeof(float);
    b=raw[1]+guard_bytes/sizeof(float);
    c=raw[2]+guard_bytes/sizeof(float);
    auto input=fopen("inputs.bin","rb");
    auto output=fopen(GEMM_OUTPUT,"wb");
    if(!input || !output)return 3;
    auto host=new float[(sa+sb+sc)/4];
    auto copy=new unsigned char[(sa>sb?sa:sb)+2*guard_bytes];
    cudaEvent_t start,stop;
    GEMM_CHECK(cudaEventCreate(&start));
    GEMM_CHECK(cudaEventCreate(&stop));
    for(int pass=0;pass<GEMM_CASES;++pass){
        if(fread(host,1,sa+sb,input)!=sa+sb)return 4;
        if(guard_bytes){
            for(int i=0;i<3;i++)
                GEMM_CHECK(cudaMemset(raw[i],0xa5,lengths[i]+2*guard_bytes));
        }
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
        // Checks run outside the timed region, before overwriting the input snapshot.
        for(int i=0;i<3;i++){
            if(guard_bytes){
                unsigned char edge[256];
                for(int side=0;side<2;side++){
                    size_t offset=side?(lengths[i]+guard_bytes):0;
                    GEMM_CHECK(cudaMemcpy(edge,(unsigned char*)raw[i]+offset,guard_bytes,cudaMemcpyDeviceToHost));
                    for(size_t j=0;j<guard_bytes;j++) if(edge[j]!=0xa5){
                        fprintf(stderr,"L3_GUARD case=%d matrix=%c side=%s byte=%zu\n",pass,'A'+i,side?"right":"left",j);
                        return 71;
                    }
                }
            }
            if(i<2){
                GEMM_CHECK(cudaMemcpy(copy,raw[i]+guard_bytes/4,lengths[i],cudaMemcpyDeviceToHost));
                if(memcmp(copy,host+(i?sa/4:0),lengths[i])){
                    fprintf(stderr,"L3_INPUT_WRITE case=%d matrix=%c\n",pass,'A'+i);
                    return 72;
                }
            }
        }
        GEMM_CHECK(cudaMemcpy(host,c,sc,cudaMemcpyDeviceToHost));
        if(fwrite(host,1,sc,output)!=sc)return 5;
    }
    delete[] copy;
    delete[] host;
    for(auto ptr:raw) GEMM_CHECK(cudaFree(ptr));
    GEMM_CHECK(cudaEventDestroy(start));
    GEMM_CHECK(cudaEventDestroy(stop));
    fclose(input);
    return fclose(output)!=0;
}
