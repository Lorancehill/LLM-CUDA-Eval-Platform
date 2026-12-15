// exp1b kb0 r4 attempt 3. Only N and grid scaling changed.
namespace k3 {

#define TS 32
#define TH 8
template<int N>
__global__ void matmul_tiled(const float* __restrict__ A,
                             const float* __restrict__ B,
                             float* __restrict__ C) {
    __shared__ float As[TS][TS];
    __shared__ float Bs[TS][TS];

    int tx = threadIdx.x;   // 0..7
    int ty = threadIdx.y;   // 0..7
    int tid = ty * TH + tx; // 0..63

    // Top-left of the C tile handled by this block
    int rowBase = blockIdx.y * TS;
    int colBase = blockIdx.x * TS;

    // Each thread's 4x4 sub-tile origin within the block tile
    int tRow = ty * 4;
    int tCol = tx * 4;

    // Per-thread accumulators
    float c[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            c[i][j] = 0.0f;

    const float4* A4 = reinterpret_cast<const float4*>(A);
    const float4* B4 = reinterpret_cast<const float4*>(B);
    const int N4 = N / 4;
    const int TS4 = TS / 4; // 8

    // Loop over K in tiles of TS
    #pragma unroll 1
    for (int kBase = 0; kBase < N; kBase += TS) {
        // Cooperative load: 64 threads load 32x32 = 1024 floats -> 16 float4 loads each.
        // Row-major float4 loads: total rows = 32, cols/4 = 8 -> 32*8 = 256 float4 chunks.
        // 256 chunks / 64 threads = 4 chunks per thread.
        const int k4 = kBase >> 2;

        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            int chunk = tid + l * 64;            // 0..255
            int r = chunk >> 3;                  // 0..31
            int cc4 = chunk & 7;                 // 0..7

            float4 va = A4[(rowBase + r) * N4 + (k4 + cc4)];
            As[r][cc4 * 4 + 0] = va.x;
            As[r][cc4 * 4 + 1] = va.y;
            As[r][cc4 * 4 + 2] = va.z;
            As[r][cc4 * 4 + 3] = va.w;

            float4 vb = B4[(kBase + r) * N4 + ((colBase >> 2) + cc4)];
            Bs[r][cc4 * 4 + 0] = vb.x;
            Bs[r][cc4 * 4 + 1] = vb.y;
            Bs[r][cc4 * 4 + 2] = vb.z;
            Bs[r][cc4 * 4 + 3] = vb.w;
        }

        __syncthreads();

        // Compute: 4x4 register block, fully unrolled -> FMA chains
        #pragma unroll
        for (int kk = 0; kk < TS; ++kk) {
            float a0 = As[tRow + 0][kk];
            float a1 = As[tRow + 1][kk];
            float a2 = As[tRow + 2][kk];
            float a3 = As[tRow + 3][kk];
            float b0 = Bs[kk][tCol + 0];
            float b1 = Bs[kk][tCol + 1];
            float b2 = Bs[kk][tCol + 2];
            float b3 = Bs[kk][tCol + 3];
            c[0][0] = fmaf(a0, b0, c[0][0]);
            c[0][1] = fmaf(a0, b1, c[0][1]);
            c[0][2] = fmaf(a0, b2, c[0][2]);
            c[0][3] = fmaf(a0, b3, c[0][3]);
            c[1][0] = fmaf(a1, b0, c[1][0]);
            c[1][1] = fmaf(a1, b1, c[1][1]);
            c[1][2] = fmaf(a1, b2, c[1][2]);
            c[1][3] = fmaf(a1, b3, c[1][3]);
            c[2][0] = fmaf(a2, b0, c[2][0]);
            c[2][1] = fmaf(a2, b1, c[2][1]);
            c[2][2] = fmaf(a2, b2, c[2][2]);
            c[2][3] = fmaf(a2, b3, c[2][3]);
            c[3][0] = fmaf(a3, b0, c[3][0]);
            c[3][1] = fmaf(a3, b1, c[3][1]);
            c[3][2] = fmaf(a3, b2, c[3][2]);
            c[3][3] = fmaf(a3, b3, c[3][3]);
        }

        __syncthreads();
    }

    // Store 4x4 tile using float4 writes
    float4* C4 = reinterpret_cast<float4*>(C);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float4 v;
        v.x = c[i][0]; v.y = c[i][1]; v.z = c[i][2]; v.w = c[i][3];
        C4[(rowBase + tRow + i) * N4 + ((colBase + tCol) >> 2)] = v;
    }
}


template<int N> void launch(float*a,float*b,float*c){
    matmul_tiled<N><<<dim3(N/32,N/32),dim3(8,8)>>>(a,b,c);
}
#undef TS
#undef TH
}

// exp1b kb1 r2 attempt 3. Only N and grid scaling changed.
namespace k6 {

#define TILE 64
template<int N>
__global__ void matMul(const float* __restrict__ A,
                       const float* __restrict__ B,
                       float* __restrict__ C) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int tx = threadIdx.x;   // 0..15
    int ty = threadIdx.y;   // 0..15
    int row0 = blockIdx.y * TILE + ty * 4;   // base row for this thread's 4x4 tile
    int col0 = blockIdx.x * TILE + tx * 4;   // base col for this thread's 4x4 tile

    float acc[4][4] = {{0.f}};

    // 256 threads, TILE=64 -> need 64*64 = 4096 floats per matrix
    // each thread loads 16 floats => 256*16 = 4096. Load as float4: 4 float4 per thread.
    // Layout: linear tid in [0,256), each iteration loads one float4 per thread.
    int tid = ty * 16 + tx;          // 0..255
    int lr = tid / 16;               // 0..15 (row group index within 16x16 float4 grid)
    int lc = (tid % 16) * 4;         // 0..60 (col, multiple of 4)

    for (int t = 0; t < N / TILE; ++t) {
        // Load A tile: rows [blockIdx.y*TILE ... +TILE), cols [t*TILE ... +TILE)
        // We load 16 rows of 64 floats = 16 * 16 float4 = 256 float4. Use 4 passes.
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            int r = lr + p * 16;  // 0..63
            *reinterpret_cast<float4*>(&As[r][lc]) =
                *reinterpret_cast<const float4*>(
                    &A[(blockIdx.y * TILE + r) * N + t * TILE + lc]);
            *reinterpret_cast<float4*>(&Bs[r][lc]) =
                *reinterpret_cast<const float4*>(
                    &B[(t * TILE + r) * N + blockIdx.x * TILE + lc]);
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < TILE; ++k) {
            float a[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                a[i] = As[ty * 4 + i][k];
            float b[4];
#pragma unroll
            for (int j = 0; j < 4; ++j)
                b[j] = Bs[k][tx * 4 + j];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            C[(row0 + i) * N + col0 + j] = acc[i][j];
}


template<int N> void launch(float*a,float*b,float*c){
    matMul<N><<<dim3(N/64,N/64),dim3(16,16)>>>(a,b,c);
}
#undef TILE
}
