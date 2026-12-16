__global__ void matmul(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
                       int M, int N, int K) {
    const int TILE = 32;
    const int THREAD_TILE = 8; // each thread computes THREAD_TILE x THREAD_TILE = 8x8? no: 32/8 = 4? 
    // block 32x8 threads => 256 threads; each thread computes 4x4? Let's do 32x8 threads, each 4x4 output
    // Actually use 16x16 threads, each computes 2x2 => 32x32 tile. Better: 32x32 tile, 256 threads (16x16), each 2x2.
    // For higher FMA density use 32x32 tile with 8x8 threads? That's 64 threads, each 4x4=16 outputs.
    // Standard: TILE=32, block 16x16=256 threads, each computes 2x2. Let's do TILE=64 with 16x16 threads, each 4x4.
    // Keep shared mem: 64x64 x2 x4B = 32KB. OK.
    (void)THREAD_TILE;
    __shared__ float As[64][64];
    __shared__ float Bs[64][64];

    const int T = 64;
    const int tx = threadIdx.x; // 0..15
    const int ty = threadIdx.y; // 0..15
    const int bx = blockIdx.x * T;
    const int by = blockIdx.y * T;

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j] = 0.0f;

    // load indices: 256 threads load 64x64 = 4096 elements => 16 per thread
    // Use float4: 64 floats per row = 16 float4 per row. 64 rows * 16 = 1024 float4 loads. 256 threads => 4 each.
    const int tid = ty * 16 + tx; // 0..255

    for (int k0 = 0; k0 < K; k0 += T) {
        // Load A tile: 64x64, using float4 when aligned
        // Each thread loads 4 float4s (16 floats)
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            int idx = tid + l * 256; // 0..1023
            int r = idx >> 4;        // 0..63
            int c4 = idx & 15;       // 0..15 (float4 index)
            int gcol = k0 + c4 * 4;
            int grow = by + r;
            float4 v;
            if (grow < M && gcol + 3 < K) {
                v = *reinterpret_cast<const float4*>(&A[grow * K + gcol]);
            } else {
                v.x = v.y = v.z = v.w = 0.0f;
                if (grow < M) {
                    if (gcol + 0 < K) v.x = A[grow * K + gcol + 0];
                    if (gcol + 1 < K) v.y = A[grow * K + gcol + 1];
                    if (gcol + 2 < K) v.z = A[grow * K + gcol + 2];
                    if (gcol + 3 < K) v.w = A[grow * K + gcol + 3];
                }
            }
            As[r][c4 * 4 + 0] = v.x;
            As[r][c4 * 4 + 1] = v.y;
            As[r][c4 * 4 + 2] = v.z;
            As[r][c4 * 4 + 3] = v.w;
        }

        // Load B tile: 64x64
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            int idx = tid + l * 256;
            int r = idx >> 4;
            int c4 = idx & 15;
            int gcol = bx + c4 * 4;
            int grow = k0 + r;
            float4 v;
            if (grow < K && gcol + 3 < N) {
                v = *reinterpret_cast<const float4*>(&B[grow * N + gcol]);
            } else {
                v.x = v.y = v.z = v.w = 0.0f;
                if (grow < K) {
                    if (gcol + 0 < N) v.x = B[grow * N + gcol + 0];
                    if (gcol + 1 < N) v.y = B[grow * N + gcol + 1];
                    if (gcol + 2 < N) v.z = B[grow * N + gcol + 2];
                    if (gcol + 3 < N) v.w = B[grow * N + gcol + 3];
                }
            }
            Bs[r][c4 * 4 + 0] = v.x;
            Bs[r][c4 * 4 + 1] = v.y;
            Bs[r][c4 * 4 + 2] = v.z;
            Bs[r][c4 * 4 + 3] = v.w;
        }

        __syncthreads();

        // Compute: thread (tx,ty) computes 4x4 block at rows [ty*4 .. ty*4+3], cols [tx*4 .. tx*4+3]
        int ar = ty * 4;
        int bc = tx * 4;
        #pragma unroll
        for (int k = 0; k < T; ++k) {
            float a0 = As[ar + 0][k];
            float a1 = As[ar + 1][k];
            float a2 = As[ar + 2][k];
            float a3 = As[ar + 3][k];
            float b0 = Bs[k][bc + 0];
            float b1 = Bs[k][bc + 1];
            float b2 = Bs[k][bc + 2];
            float b3 = Bs[k][bc + 3];
            acc[0][0] += a0 * b0; acc[0][1] += a0 * b1; acc[0][2] += a0 * b2; acc[0][3] += a0 * b3;
            acc[1][0] += a1 * b0; acc[1][1] += a1 * b1; acc[1][2] += a1 * b2; acc[1][3] += a1 * b3;
            acc[2][0] += a2 * b0; acc[2][1] += a2 * b1; acc[2][2] += a2 * b2; acc[2][3] += a2 * b3;
            acc[3][0] += a3 * b0; acc[3][1] += a3 * b1; acc[3][2] += a3 * b2; acc[3][3] += a3 * b3;
        }

        __syncthreads();
    }

    int row0 = by + ty * 4;
    int col0 = bx + tx * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int gr = row0 + i;
        if (gr < M) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int gc = col0 + j;
                if (gc < N) {
                    C[gr * N + gc] = acc[i][j];
                }
            }
        }
    }
}

void launch_gemm(const float* A, const float* B, float* C, int M, int N, int K) {
    const int T = 64;
    dim3 block(16, 16);
    dim3 grid((N + T - 1) / T, (M + T - 1) / T);
    matmul<<<grid, block>>>(A, B, C, M, N, K);
}
