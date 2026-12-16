#define TILE 32
#define THREAD_TILE 8

__global__ void matmul(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int M, int N, int K) {
    __shared__ float As[TILE][TILE + 1];
    __shared__ float Bs[TILE][TILE + 1];

    int blockRow = blockIdx.y * TILE;
    int blockCol = blockIdx.x * TILE;

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Each thread computes THREAD_TILE x THREAD_TILE outputs
    // Block is (TILE/THREAD_TILE) x (TILE/THREAD_TILE) = 4x4 = 16 threads... too small.
    // Use block of 64 threads (8x8) each computing 4x4 -> TILE=32
    int rowBase = blockRow + ty * 4;
    int colBase = blockCol + tx * 4;

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j] = 0.0f;

    int numTiles = (K + TILE - 1) / TILE;
    for (int t = 0; t < numTiles; ++t) {
        int kBase = t * TILE;

        // Load A tile with float4: 32x32 = 1024 floats = 256 float4 loads, 64 threads -> 4 float4 each
        // Simpler: each of 64 threads loads 4 float4 from A and 4 float4 from B
        // A tile: rows [blockRow, blockRow+TILE), cols [kBase, kBase+TILE)
        // Linear index over 256 float4 slots
        int tid = ty * blockDim.x + tx;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx = tid + s * 64; // 0..255
            int r = idx / 8;        // 0..31 row
            int c4 = idx % 8;       // 0..7 float4 col
            int gr = blockRow + r;
            int gc = kBase + c4 * 4;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (gr < M && gc + 3 < K) {
                v = *reinterpret_cast<const float4*>(&A[(size_t)gr * K + gc]);
            } else if (gr < M) {
                float tmp[4] = {0.f, 0.f, 0.f, 0.f};
                for (int q = 0; q < 4; ++q)
                    if (gc + q < K) tmp[q] = A[(size_t)gr * K + gc + q];
                v = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
            }
            As[r][c4 * 4 + 0] = v.x;
            As[r][c4 * 4 + 1] = v.y;
            As[r][c4 * 4 + 2] = v.z;
            As[r][c4 * 4 + 3] = v.w;
        }

        // Load B tile: rows [kBase, kBase+TILE), cols [blockCol, blockCol+TILE)
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx = tid + s * 64;
            int r = idx / 8;        // 0..31 row (k)
            int c4 = idx % 8;       // 0..7 float4 col
            int gr = kBase + r;
            int gc = blockCol + c4 * 4;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (gr < K && gc + 3 < N) {
                v = *reinterpret_cast<const float4*>(&B[(size_t)gr * N + gc]);
            } else if (gr < K) {
                float tmp[4] = {0.f, 0.f, 0.f, 0.f};
                for (int q = 0; q < 4; ++q)
                    if (gc + q < N) tmp[q] = B[(size_t)gr * N + gc + q];
                v = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
            }
            Bs[r][c4 * 4 + 0] = v.x;
            Bs[r][c4 * 4 + 1] = v.y;
            Bs[r][c4 * 4 + 2] = v.z;
            Bs[r][c4 * 4 + 3] = v.w;
        }

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            float a0 = As[ty * 4 + 0][k];
            float a1 = As[ty * 4 + 1][k];
            float a2 = As[ty * 4 + 2][k];
            float a3 = As[ty * 4 + 3][k];
            float b0 = Bs[k][tx * 4 + 0];
            float b1 = Bs[k][tx * 4 + 1];
            float b2 = Bs[k][tx * 4 + 2];
            float b3 = Bs[k][tx * 4 + 3];
            acc[0][0] = fmaf(a0, b0, acc[0][0]);
            acc[0][1] = fmaf(a0, b1, acc[0][1]);
            acc[0][2] = fmaf(a0, b2, acc[0][2]);
            acc[0][3] = fmaf(a0, b3, acc[0][3]);
            acc[1][0] = fmaf(a1, b0, acc[1][0]);
            acc[1][1] = fmaf(a1, b1, acc[1][1]);
            acc[1][2] = fmaf(a1, b2, acc[1][2]);
            acc[1][3] = fmaf(a1, b3, acc[1][3]);
            acc[2][0] = fmaf(a2, b0, acc[2][0]);
            acc[2][1] = fmaf(a2, b1, acc[2][1]);
            acc[2][2] = fmaf(a2, b2, acc[2][2]);
            acc[2][3] = fmaf(a2, b3, acc[2][3]);
            acc[3][0] = fmaf(a3, b0, acc[3][0]);
            acc[3][1] = fmaf(a3, b1, acc[3][1]);
            acc[3][2] = fmaf(a3, b2, acc[3][2]);
            acc[3][3] = fmaf(a3, b3, acc[3][3]);
        }

        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int gr = rowBase + i;
        if (gr >= M) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int gc = colBase + j;
            if (gc < N)
                C[(size_t)gr * N + gc] = acc[i][j];
        }
    }
}

void launch_gemm(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 block(8, 8);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    matmul<<<grid, block>>>(A, B, C, M, N, K);
}
