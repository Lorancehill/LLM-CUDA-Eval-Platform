// Same balanced six permutations as interleave.cuh, with bounded sequential looks.
#include <algorithm>
#include <cmath>
#include <cstdlib>

static double middle(double *values, int n) {
    double tmp[60];
    std::copy(values, values+n, tmp);
    std::sort(tmp,tmp+n);
    return (tmp[n/2-1]+tmp[n/2])/2;
}

static int assess(double x[][60],int n) {
    for (int a=0;a<3;++a) {
        double mid=middle(x[a],n);
        double lo=mid,hi=mid;
        for (int i=0;i<n;++i)
            if (std::abs(x[a][i]/mid-1)>0.20) return -1;
        for (int i=0;i<n;i+=6) {
            double win=middle(x[a]+i,6);
            lo=std::min(lo,win);
            hi=std::max(hi,win);
        }
        if(hi/lo>1.10) return -1;
    }
    double gains[60];
    for(int i=0;i<n;++i) gains[i]=100*(x[0][i]-x[1][i])/x[0][i];
    std::sort(gains,gains+n);
    const int q=n==12 ? 1 : (n==24 ? 5 : 7);
    return gains[q]>1 || gains[n-1-q]<-1;
}

static int compare_orders(float *a,float *b,float *c,int m,int n,int k,
                          int reverse,cudaEvent_t start,cudaEvent_t stop) {
    cublasHandle_t h;
    if(cublasCreate(&h)!=CUBLAS_STATUS_SUCCESS ||
       cublasSetMathMode(h,CUBLAS_PEDANTIC_MATH)!=CUBLAS_STATUS_SUCCESS) return 81;
    FILE *log=fopen("events.txt","w");
    if(!log) return 82;
    const bool adaptive=std::getenv("EARLY_STOP")!=nullptr;
    const int limit=adaptive || std::getenv("RECHECK") ? 30 : 60;
    const int calls=std::max(2,std::min(50,int(50.0*512*512*512/(double(m)*n*k))));
    const int perm[6][3]={{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
    double x[3][60];
    float alpha=1,beta=0;
    for(int r=-6;r<limit;++r) {
        for(int j=0;j<3;++j) {
            const int arm=reverse ? perm[5-(r+6)%6][2-j] : perm[(r+6)%6][j];
            GEMM_CHECK(cudaEventRecord(start));
            for(int i=0;i<calls;++i) {
                if(!arm) deep_k::launch_gemm(a,b,c,m,n,k);
                else if(arm==1) both::launch_gemm(a,b,c,m,n,k);
                else if(cublasSgemm(h,CUBLAS_OP_N,CUBLAS_OP_N,n,m,k,
                          &alpha,b,n,a,k,&beta,c,n)!=CUBLAS_STATUS_SUCCESS) return 83;
            }
            GEMM_CHECK(cudaGetLastError());
            GEMM_CHECK(cudaEventRecord(stop));
            GEMM_CHECK(cudaEventSynchronize(stop));
            float ms;
            GEMM_CHECK(cudaEventElapsedTime(&ms,start,stop));
            if(!(ms>0) || !std::isfinite(ms)) return 84;
            if(r>=0) {
                x[arm][r]=double(ms)*1000/calls;
                if(fprintf(log,"%d %d %d %.17g\n",r,arm,calls,x[arm][r])<0) return 85;
            }
        }
        if(adaptive && (r==11 || r==23) && assess(x,r+1)!=0) break;
    }
    if(fclose(log) || cublasDestroy(h)!=CUBLAS_STATUS_SUCCESS) return 86;
    return 0;
}
