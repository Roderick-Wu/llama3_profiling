/*
 * bf16_gemm.cu — Tiled bfloat16 General Matrix Multiply (GEMM)
 *
 * Computes: C = A @ B^T   (all bfloat16)
 *
 * This is the foundational compute kernel — every Linear layer in the model
 * (q/k/v/o projections, gate/up/down in MLP, lm_head) calls this.
 *
 * Shapes (for Llama-3.2-1B, seq_len=S):
 *   q_proj:   A=[S, 2048]  B=[2048, 2048]  C=[S, 2048]
 *   k_proj:   A=[S, 2048]  B=[512,  2048]  C=[S, 512]
 *   v_proj:   A=[S, 2048]  B=[512,  2048]  C=[S, 512]
 *   o_proj:   A=[S, 2048]  B=[2048, 2048]  C=[S, 2048]
 *   gate/up:  A=[S, 2048]  B=[8192, 2048]  C=[S, 8192]
 *   down:     A=[S, 8192]  B=[2048, 8192]  C=[S, 2048]
 *   lm_head:  A=[S, 2048]  B=[128256,2048] C=[S, 128256]
 *
 * Tensor Core path (optional, advanced):
 *   Use wmma::fragment<> / mma.sync for 4x throughput on Ampere.
 *   Suggested tile: M=16, N=16, K=16 (the hardware warp-level shape).
 *
 * Simple tiled path (start here):
 *   TILE_M x TILE_N thread block, each thread computes one C[m, n].
 *   Load TILE_K strips of A and B^T into shared memory, accumulate in fp32,
 *   cast result back to bf16 before writing C.
 *
 * NOTE: B is stored row-major [out_features, in_features] so B^T[k, n]
 *        = B[n, k]. Access B as B[col * K + k] where col = blockIdx.x * TILE_N + threadIdx.x.
 */

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define BF16_TILE_M 16
#define BF16_TILE_N 16
#define BF16_TILE_K 16

//__global__ void bf16_gemm_tiled(
        //const __nv_bfloat16* __restrict__ A,
        //const __nv_bfloat16* __restrict__ B,
        //__nv_bfloat16*       __restrict__ C,
        //int M, int N, int K)
//{
    //__shared__ __nv_bfloat16 tileA[BF16_TILE_M][BF16_TILE_K];
    //__shared__ __nv_bfloat16 tileB[BF16_TILE_N][BF16_TILE_K];

    //int row = blockIdx.y * blockDim.y + threadIdx.y;
    //int col = blockIdx.x * blockDim.x + threadIdx.x;

    //float val = 0.0f;
    //for (int k = 0; k < K; k += BF16_TILE_K) {
        //// if (row < M && (k + threadIdx.x) < N) { // Don't need this since we know the dimensions for llama
        //tileA[threadIdx.y][threadIdx.x] = __bfloat162float(A[row * K + k + threadIdx.x]);
        //tileB[threadIdx.x][threadIdx.y] = __bfloat162float(B[(k + threadIdx.y) * N + col]);
        //// }
        //__syncthreads();

        //for (int i = 0; i < BF16_TILE_K; i++) {
            //val += tileA[threadIdx.y][i] * tileB[i][threadIdx.x];
        //}
        //__syncthreads();
    //}

    //C[row * N + col] = __float2bfloat16(val);
//}

// B transposed as standard convention
__global__ void bf16_gemm_tiled(
        const __nv_bfloat16* __restrict__ A,
        const __nv_bfloat16* __restrict__ BT,
        __nv_bfloat16*       __restrict__ C,
        int M, int N, int K)
{
    __shared__ __nv_bfloat16 tileA[BF16_TILE_M][BF16_TILE_K];
    __shared__ __nv_bfloat16 tileBT[BF16_TILE_N][BF16_TILE_K];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float val = 0.0f;
    for (int k = 0; k < K; k += BF16_TILE_K) {
        tileA[threadIdx.y][threadIdx.x] = __bfloat162float(A[row * K + k + threadIdx.x]);
        tileBT[threadIdx.x][threadIdx.y] = __bfloat162float(BT[col * K + k + threadIdx.y]);

        __syncthreads();

        for (int i = 0; i < BF16_TILE_K; i++) {
            val += tileA[threadIdx.y][i] * tileBT[i][threadIdx.x];
        }
        __syncthreads();
    }

    C[row * N + col] = __float2bfloat16(val);
}

extern "C"
void launch_bf16_gemm(
        const void* A, const void* B, void* C,
        int M, int N, int K,
        cudaStream_t stream)
{
    dim3 block(BF16_TILE_N, BF16_TILE_M);
    dim3 grid((N + BF16_TILE_N - 1) / BF16_TILE_N,
              (M + BF16_TILE_M - 1) / BF16_TILE_M);

    bf16_gemm_tiled<<<grid, block, 0, stream>>>(
        (const __nv_bfloat16*)A,
        (const __nv_bfloat16*)B,
        (__nv_bfloat16*)C,
        M, N, K
    );
}
