// Controlled faults in otherwise identical row-major FP32 GEMM implementations.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CHECK(expr) do { if ((expr)!=cudaSuccess) return 2; } while(0)
__global__ void probe(const float*a,const float*b,float*c,int m,int n,int k,int mode) {
    int i=blockIdx.y*16+threadIdx.y, j=blockIdx.x*16+threadIdx.x;
    if(i>=m||j>=n)return;
    if(mode==5 && (i==m-1 || j==n-1))return;
    float s=0;
    for(int p=0;p<k;p++){
        int t=mode==1?k-1-p:p;
        if(mode==4 && t==k-1)continue;
        float x=a[mode==2?t*m+i:i*k+t];
        float y=b[mode==3?j*k+t:t*n+j];
        s=fmaf(mode==6?fabsf(x):x,mode==12?fabsf(y):y,s);
    }
    if(mode==7)s=fabsf(s);
    if(mode==8)s=fmaxf(0.f,s);
    if(mode==9 && s==0)s=1;
    if(mode==10 && i==0 && j==0)s=__int_as_float(0x7fc00000);
    if(mode==11)s+=0.0000005f;
    c[i*n+j]=s;
}
int main(int argc,char**argv){
    if(argc!=5)return 1;
    int m=atoi(argv[1]),n=atoi(argv[2]),k=atoi(argv[3]),cases=atoi(argv[4]);
    size_t sa=m*k*sizeof(float),sb=k*n*sizeof(float),sc=m*n*sizeof(float);
    float *a,*b,*c;
    CHECK(cudaMalloc(&a,sa));CHECK(cudaMalloc(&b,sb));CHECK(cudaMalloc(&c,sc));
    std::vector<float> buf(m*k+k*n+m*n);
    for(int x=0;x<cases;x++){
        if(fread(buf.data(),1,sa+sb,stdin)!=sa+sb)return 3;
        CHECK(cudaMemcpy(a,buf.data(),sa,cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(b,buf.data()+m*k,sb,cudaMemcpyHostToDevice));
        for(int mode=0;mode<13;mode++){
            CHECK(cudaMemset(c,255,sc));
            probe<<<dim3((n+15)/16,(m+15)/16),dim3(16,16)>>>(a,b,c,m,n,k,mode);
            CHECK(cudaGetLastError());
            CHECK(cudaMemcpy(buf.data(),c,sc,cudaMemcpyDeviceToHost));
            if(fwrite(buf.data(),1,sc,stdout)!=sc)return 4;
        }
    }
}
