/*
 * int8_gemm.cu — Fused W8A8 int8 GEMM using Ampere DP4A
 *
 * Implements: Y = (X_int8 @ W_int8.T) rescaled to bf16
 *
 * Why this is faster than bitsandbytes W8A16:
 *   1. No dequantization before GEMM — int8 weights are consumed directly
 *   2. DP4A (int8 dot product accumulate) gives 4x throughput vs fp32
 *   3. No CPU-GPU sync barriers
 *   4. Scales applied once at the end, not per-element
 *
 * DP4A: __dp4a(int a, int b, int c)
 *   Treats 'a' and 'b' as 4 packed int8 values
 *   Returns c + dot(a_bytes, b_bytes) as int32
 *   One instruction → 4 int8 MACs → 4x throughput vs int32 scalar
 *
 * Layout:
 *   A: [M, K]  — activations, quantized per-token (each row has a scale)
 *   B: [N, K]  — weights, quantized per-channel (each row/output-channel has a scale)
 *   C: [M, N]  — outputs in bfloat16
 *   scales_a: [M]  — per-token activation scales (float32)
 *   scales_b: [N]  — per-channel weight scales (float32)
 *
 * Compile:
 *   nvcc -O3 -arch=sm_86 -shared -Xcompiler -fPIC int8_gemm.cu -o int8_gemm.so
 */

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stdio.h>

// ── Tile dimensions ──────────────────────────────────────────────────────────
// TILE_K must be a multiple of 4 for DP4A packing
// Thread block is (TILE_N, TILE_M) = 16x16 = 256 threads
#define TILE_M 16
#define TILE_N 16
#define TILE_K 32

// ── Kernel: per-token int8 quantization ─────────────────────────────────────
// Quantizes each row of fp32/bf16 input to int8 with per-row absmax scale.
// scale[i] = max(abs(X[i,:])) / 127.0
// X_int8[i,j] = round(X[i,j] / scale[i])
__global__ void quantize_per_token_bf16(
    const __nv_bfloat16* __restrict__ X,   // [M, K] input
    int8_t* __restrict__ X_int8,            // [M, K] output
    float* __restrict__ scales,             // [M] output scales
    int M, int K
) {
    int row = blockIdx.x;
    if (row >= M) return;

    const __nv_bfloat16* row_ptr = X + row * K;
    int8_t* out_ptr = X_int8 + row * K;

    // Find absmax across the row (one thread per row for simplicity)
    // In a production kernel you'd parallel-reduce across threads
    float absmax = 0.0f;
    for (int j = threadIdx.x; j < K; j += blockDim.x) {
        float val = __bfloat162float(row_ptr[j]);
        absmax = fmaxf(absmax, fabsf(val));
    }

    // Reduce across threads in the block via shared memory
    __shared__ float smem[256];
    smem[threadIdx.x] = absmax;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] = fmaxf(smem[threadIdx.x], smem[threadIdx.x + s]);
        __syncthreads();
    }
    absmax = smem[0];

    float scale = (absmax < 1e-8f) ? 1.0f : absmax / 127.0f;
    float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0) scales[row] = scale;
    __syncthreads();

    // Quantize
    for (int j = threadIdx.x; j < K; j += blockDim.x) {
        float val = __bfloat162float(row_ptr[j]);
        int q = __float2int_rn(val * inv_scale);
        q = max(-127, min(127, q));
        out_ptr[j] = (int8_t)q;
    }
}

// ── Kernel: int8 GEMM with DP4A → bf16 output ───────────────────────────────
// Computes C = (A @ B.T) * outer(scales_a, scales_b)
//
// Thread block: (TILE_N, TILE_M) each thread computes one C[row, col]
// Grid: ((N + TILE_N - 1) / TILE_N, (M + TILE_M - 1) / TILE_M)
__global__ void int8_gemm_dp4a(
    const int8_t* __restrict__ A,          // [M, K] quantized activations
    const int8_t* __restrict__ B,          // [N, K] quantized weights (W.T stored as [N,K])
    __nv_bfloat16* __restrict__ C,         // [M, N] output
    const float* __restrict__ scales_a,    // [M] per-token activation scales
    const float* __restrict__ scales_b,    // [N] per-channel weight scales
    int M, int N, int K
) {
    // Shared memory tiles: int8, so small footprint
    __shared__ int8_t tileA[TILE_M][TILE_K];  // 16 × 32 = 512 bytes
    __shared__ int8_t tileB[TILE_N][TILE_K];  // 16 × 32 = 512 bytes

    int row = blockIdx.y * TILE_M + threadIdx.y;
    int col = blockIdx.x * TILE_N + threadIdx.x;
    int32_t acc = 0;

    // Sweep across K in TILE_K-wide strips
    for (int k0 = 0; k0 < K; k0 += TILE_K) {

        // --- Load tile A: row=threadIdx.y, col_in_K=threadIdx.x ---
        // Each thread loads one element, collaboratively filling the tile
        #pragma unroll
        for (int load = 0; load < TILE_K; load += TILE_N) {
            int k = k0 + load + threadIdx.x;
            int m = blockIdx.y * TILE_M + threadIdx.y;
            tileA[threadIdx.y][load + threadIdx.x] = (m < M && k < K) ? A[m * K + k] : (int8_t)0;
        }

        // --- Load tile B: row=threadIdx.x (output channel), col_in_K=threadIdx.y ---
        #pragma unroll
        for (int load = 0; load < TILE_K; load += TILE_M) {
            int k = k0 + load + threadIdx.y;
            int n = blockIdx.x * TILE_N + threadIdx.x;
            tileB[threadIdx.x][load + threadIdx.y] = (n < N && k < K) ? B[n * K + k] : (int8_t)0;
        }

        __syncthreads();

        // --- DP4A accumulation: 4 int8 elements per instruction ---
        // TILE_K / 4 iterations, each processing 4 elements
        #pragma unroll
        for (int i = 0; i < TILE_K; i += 4) {
            // Pack 4 consecutive int8s into a 32-bit int for __dp4a
            int a4 = *reinterpret_cast<const int*>(&tileA[threadIdx.y][i]);
            int b4 = *reinterpret_cast<const int*>(&tileB[threadIdx.x][i]);
            acc = __dp4a(a4, b4, acc);
        }

        __syncthreads();
    }

    // --- Write output with scale rescaling ---
    if (row < M && col < N) {
        float scale = scales_a[row] * scales_b[col];
        C[row * N + col] = __float2bfloat16((float)acc * scale);
    }
}

// ── C interface for Python ctypes / torch.utils.cpp_extension ───────────────
extern "C" {

// Launch quantize_per_token kernel
// X_bf16: raw device pointer to [M, K] bf16 tensor
// X_int8: raw device pointer to [M, K] int8 output
// scales: raw device pointer to [M] float32 scales output
void launch_quantize_per_token(
    const void* X_bf16, void* X_int8, float* scales,
    int M, int K, cudaStream_t stream
) {
    dim3 grid(M);
    dim3 block(min(K, 256));
    quantize_per_token_bf16<<<grid, block, 0, stream>>>(
        (const __nv_bfloat16*)X_bf16,
        (int8_t*)X_int8,
        scales,
        M, K
    );
}

// Launch int8 GEMM kernel
// A: [M, K] int8 activations
// B: [N, K] int8 weights (row-major, each row = one output channel)
// C: [M, N] bf16 output
void launch_int8_gemm(
    const void* A, const void* B, void* C,
    const float* scales_a, const float* scales_b,
    int M, int N, int K, cudaStream_t stream
) {
    dim3 grid((N + TILE_N - 1) / TILE_N, (M + TILE_M - 1) / TILE_M);
    dim3 block(TILE_N, TILE_M);
    int8_gemm_dp4a<<<grid, block, 0, stream>>>(
        (const int8_t*)A,
        (const int8_t*)B,
        (__nv_bfloat16*)C,
        scales_a, scales_b,
        M, N, K
    );
}

} // extern "C"
