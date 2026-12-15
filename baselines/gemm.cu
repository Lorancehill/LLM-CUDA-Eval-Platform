// Row-major A[M,K] @ B[K,N]. Run via gemm.sh.
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <vector>
#include <random>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <climits>
#include "exp1b.cuh"
#ifdef USE_CUTLASS
#include <cutlass/gemm/device/gemm.h>
using Row = cutlass::layout::RowMajor;
using Simt = cutlass::gemm::device::Gemm<float,Row,float,Row,float,Row,float>;
#endif
#define CHECK(call) do { int err=int(call); if(err){fprintf(stderr,"%d: %s failed (%d)\n",__LINE__,#call,err);exit(1);} } while(0)

template<int T>
__global__ void bounded(const float*a,const float*b,float*c,int m,int n,int k){
    int x=threadIdx.x,y=threadIdx.y, i=blockIdx.y*T+y,j=blockIdx.x*T+x;
    __shared__ float A[T][T],B[T][T];
    float sum=0;
    for(int p=0;p<k;p+=T){
        A[y][x]=(i<m && p+x<k)?a[i*k+p+x]:0;
        B[y][x]=(p+y<k && j<n)?b[(p+y)*n+j]:0;
        __syncthreads();
        #pragma unroll
        for(int q=0;q<T;q++) sum+=A[y][q]*B[q][x];
        __syncthreads();
    }
    if(i<m && j<n)c[i*n+j]=sum;
}
__global__ void naive(const float*a,const float*b,float*c,int m,int n,int k){
    int i=blockIdx.y*16+threadIdx.y,j=blockIdx.x*16+threadIdx.x;
    if(i>=m || j>=n)return;
    float s=0;
    for(int p=0;p<k;p++)s+=a[i*k+p]*b[p*n+j];
    c[i*n+j]=s;
}
template<class T> T* alloc(size_t len){
    T* ptr;
    CHECK(cudaMalloc(&ptr,len*sizeof(T)));
    return ptr;
}
void bench(int m,int n,int k,cublasHandle_t h){
    // Limit products for 32-bit indexing and grid.y. Fail rather than silently truncate.
    if(m<1||n<1||k<1||m>65535*8||1LL*m*n>INT_MAX||1LL*m*k>INT_MAX||1LL*k*n>INT_MAX)exit(2);
    int na=m*k,nb=k*n,nc=m*n;
    float *a=alloc<float>(na),*b=alloc<float>(nb),*c=alloc<float>(nc);
    double *da=alloc<double>(na),*db=alloc<double>(nb),*dc=alloc<double>(nc);
    float one=1,zero=0;
    double d1=1,d0=0;
    const char* names[]={"cuBLAS","naive","tile8","tile16","tile32","kb0-r4","kb1-r2","CUTLASS"};
    std::vector<int> ids={0,1,2,3,4};
    if(m==n && n==k && (m==256||m==512||m==1024||m==2048)){
        ids.push_back(5);ids.push_back(6);
    }
#ifdef USE_CUTLASS
    ids.push_back(7);
    Simt op;
    CHECK(op.initialize({{m,n,k},{a,k},{b,n},{c,n},{c,n},{1.f,0.f}}));
#endif
    auto run=[&](int id){
        switch(id){
        case 0: CHECK(cublasSgemm(h,CUBLAS_OP_N,CUBLAS_OP_N,n,m,k,&one,b,n,a,k,&zero,c,n));break;
        case 1: naive<<<dim3((n+15)/16,(m+15)/16),dim3(16,16)>>>(a,b,c,m,n,k);break;
#define TILE_CASE(I,T) case I: bounded<T><<<dim3((n+T-1)/T,(m+T-1)/T),dim3(T,T)>>>(a,b,c,m,n,k);break
        TILE_CASE(2,8); TILE_CASE(3,16); TILE_CASE(4,32);
#define SQUARE(D) case D: if(id==5)k3::launch<D>(a,b,c);else k6::launch<D>(a,b,c); break
        case 5: case 6: switch(m){SQUARE(256);SQUARE(512);SQUARE(1024);SQUARE(2048);} break;
#ifdef USE_CUTLASS
        case 7: CHECK(op.run());break;
#endif
        default: exit(3);
        }
    };
    std::mt19937 rng(20261215);
    std::vector<float>A(na),B(nb),C(nc);
    std::vector<double>ref(nc);
    for(int pass=0;pass<3;pass++){
        for(int i=0;i<na;i++)A[i]=pass?(rng()%10000)*.0001f:((i/k+i%k)%10)*.1f;
        for(int i=0;i<nb;i++)B[i]=pass?(rng()%10000)*.0001f:((3*(i/n)+i%n)%10)*.1f;
        CHECK(cudaMemcpy(a,A.data(),na*sizeof(float),cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(b,B.data(),nb*sizeof(float),cudaMemcpyHostToDevice));
        std::vector<double>fa(A.begin(),A.end()),fb(B.begin(),B.end());
        CHECK(cudaMemcpy(da,fa.data(),na*sizeof(double),cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(db,fb.data(),nb*sizeof(double),cudaMemcpyHostToDevice));
        CHECK(cublasDgemm(h,CUBLAS_OP_N,CUBLAS_OP_N,n,m,k,&d1,db,n,da,k,&d0,dc,n));
        CHECK(cudaMemcpy(ref.data(),dc,nc*sizeof(double),cudaMemcpyDeviceToHost));
        std::vector<int> keep;
        for(int id:ids){
            CHECK(cudaMemset(c,255,nc*sizeof(float)));
            run(id);CHECK(cudaGetLastError());
            CHECK(cudaMemcpy(C.data(),c,nc*sizeof(float),cudaMemcpyDeviceToHost));
            int bad=0;double mx=0;
            for(int i=0;i<nc;i++){
                double diff=fabs(C[i]-ref[i]);mx=std::max(mx,diff);
                if(!(diff<=1e-6+std::min(1e-3,std::max(1e-6,2.*k*0x1p-23))*fabs(ref[i])))bad++;
            }
            printf("%d,%d,%d,%s,check,%d,%d,%.9g,,\n",m,n,k,names[id],pass,bad,mx);
            if(!bad)keep.push_back(id);
        }
        ids=keep;
    }
    cudaEvent_t start,stop;
    CHECK(cudaEventCreate(&start));CHECK(cudaEventCreate(&stop));
    int repeats=std::max(2,int(std::min(100.,1.35e10/(1.*m*n*k))));
    for(int r=-4;r<21;r++){
        std::shuffle(ids.begin(),ids.end(),rng);
        for(int id:ids){
            CHECK(cudaEventRecord(start));
            for(int it=0;it<repeats;it++)run(id);
            CHECK(cudaEventRecord(stop));CHECK(cudaEventSynchronize(stop));CHECK(cudaGetLastError());
            float ms;CHECK(cudaEventElapsedTime(&ms,start,stop));
            if(r>=0)printf("%d,%d,%d,%s,time,%d,,,%d,%.6f\n",m,n,k,names[id],r,repeats,ms*1000/repeats);
        }
    }
    CHECK(cudaEventDestroy(start));CHECK(cudaEventDestroy(stop));
    for(void* ptr:std::vector<void*>{a,b,c,da,db,dc})CHECK(cudaFree(ptr));
}
int main(int argc,char**argv){
    cublasHandle_t h;CHECK(cublasCreate(&h));CHECK(cublasSetMathMode(h,CUBLAS_PEDANTIC_MATH));
    puts("M,N,K,method,phase,round,errors,max_abs,repeats,us");
    for(int i=1;i<argc;i++){
        int m,n,k;char tail;
        if(sscanf(argv[i],"%dx%dx%d%c",&m,&n,&k,&tail)!=3)return 2;
        bench(m,n,k,h);
    }
    CHECK(cublasDestroy(h));
}
