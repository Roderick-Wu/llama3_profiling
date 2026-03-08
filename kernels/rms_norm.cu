/*
 * rms_norm.cu — RMSNorm for bfloat16 tensors
 *
 * Llama uses RMSNorm instead of LayerNorm. It is applied at:
 *   - Input of every attention block   (16x per forward pass)
 *   - Input of every MLP block         (16x per forward pass)
 *   - After the final transformer block (1x)
 *   Total: 33 calls per forward pass
 *
 * Formula:
 *   rms  = sqrt(mean(x_i^2) + eps)      [scalar per token]
 *   y_i  = (x_i / rms) * gamma_i        [element-wise scale by learned weight]
 *
 * Shapes (Llama-3.2-1B):
 *   x     : [M, 2048]  bfloat16   (M = batch * seq_len)
 *   gamma : [2048]     bfloat16   (learnable weight, called "weight" in HF)
 *   y     : [M, 2048]  bfloat16   (output)
 *
 * Kernel design:
 *   One thread block per row (one token per block).
 *   Each thread handles multiple elements (stride = blockDim.x).
 *   Two passes over the row:
 *     Pass 1: compute sum-of-squares, reduce to scalar via shared memory
 *     Pass 2: normalize and scale each element
 *   Accumulate in float32 to avoid bf16 precision loss in the reduction.
 *
 * Thread block size: 256 or 512 threads (hidden_dim=2048 is divisible by both)
 */

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

#define RMS_BLOCK_SIZE 256

__global__ void rms_norm_bf16(
        const __nv_bfloat16* __restrict__ x,
        const __nv_bfloat16* __restrict__ gamma,
        __nv_bfloat16*       __restrict__ y,
        int H,              // hidden dim (2048)
        float eps)          // rms_norm_eps (1e-5)
{
    __shared__ float sdata[RMS_BLOCK_SIZE];
    uint idx = blockIdx.x*blockDim.x + threadIdx.x;
    uint lane = threadIdx.x % 32;
    uint warp = threadIdx.x / 32;

    int indices_per_thread = H/RMS_BLOCK_SIZE;

    // First each thread take partial sum from global memory
    float sq = 0;
    #pragma unroll
    for (uint i = 0; i < indices_per_thread; i++) {
        sq += __bfloat162float(pow(__bfloat162float(x[idx*indices_per_thread + i]), 2));
    }

    sdata[threadIdx.x] = sq;
    __syncthreads();
    for (uint offset = blockDim.x/2; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) {
            sdata[threadIdx.x] += sdata[offset + threadIdx.x];
        }
        __syncthreads();
    }
    //for (int active_warps = RMS_BLOCK_SIZE/32; active_warps > 0; active_warps >>= 5) {
        //if (warp < active_warps) {
            //for (int offset = 16; offset > 0; offset >>= 1) {
                //sq += __shfl_down_sync(0xffffffff, sq, offset);
            //}
        //}
        //if (lane == 0) sdata[warp] = sq;
    //}

    float norm_val = sqrtf(sdata[0]/H + eps);

    #pragma unroll
    for (uint i = 0; i < indices_per_thread; i++) {
        y[idx*indices_per_thread + i] = x[idx*indices_per_thread + i]
                                        *gamma[idx*indices_per_thread + i]
                                        /norm_val;
    }
}

extern "C"
void launch_rms_norm(
        const void* x,
        const void* gamma,
        void*       y,
        int M, int H,
        float eps,
        cudaStream_t stream)
{
    dim3 grid(M);
    dim3 block(RMS_BLOCK_SIZE);
    rms_norm_bf16<<<grid, block, RMS_BLOCK_SIZE * sizeof(float), stream>>>(
        (const __nv_bfloat16*)x,
        (const __nv_bfloat16*)gamma,
        (__nv_bfloat16*)y,
        H, eps
    );
}
