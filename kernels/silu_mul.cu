/*
 * silu_mul.cu — Fused SiLU activation + element-wise multiply (SwiGLU)
 *
 * Used in the MLP block of every Llama transformer layer:
 *   gate = gate_proj(x)   [seq, 8192]  bf16
 *   up   = up_proj(x)     [seq, 8192]  bf16
 *   out  = silu(gate) * up            ← THIS KERNEL
 *   y    = down_proj(out)
 *
 * SiLU (Sigmoid Linear Unit):
 *   silu(x) = x * sigmoid(x) = x / (1 + exp(-x))
 *   sigmoid: numerically stable via:  0.5f * tanhf(0.5f * x) + 0.5f
 *
 * Shapes (Llama-3.2-1B):
 *   gate : [M, 8192]  bfloat16   (M = batch * seq_len)
 *   up   : [M, 8192]  bfloat16
 *   out  : [M, 8192]  bfloat16
 *
 * This is a pure elementwise kernel — no reduction, no shared memory needed.
 * One thread per element.
 *   out[i] = silu(gate[i]) * up[i]
 *
 * Called 16x per forward pass (once per transformer block).
 */

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

// ---------------------------------------------------------------------------
// Kernel: silu_mul_bf16
//   gate : [N total elements]  bfloat16
//   up   : [N total elements]  bfloat16
//   out  : [N total elements]  bfloat16  (output)
// ---------------------------------------------------------------------------
__global__ void silu_mul_bf16(
        const __nv_bfloat16* __restrict__ gate,
        const __nv_bfloat16* __restrict__ up,
        __nv_bfloat16*       __restrict__ out,
        int N)
{
    // TODO: implement fused SiLU + multiply here.
    //
    // Suggested implementation:
    //   int idx = blockIdx.x * blockDim.x + threadIdx.x;
    //   if (idx >= N) return;
    //
    //   float g = __bfloat162float(gate[idx]);
    //   float u = __bfloat162float(up[idx]);
    //
    //   // SiLU: g * sigmoid(g)
    //   float silu_g = g * (1.0f / (1.0f + expf(-g)));
    //
    //   out[idx] = __float2bfloat16(silu_g * u);
    //
    // Vectorized variant (optional, 2x elements per thread):
    //   Use __nv_bfloat162 (packed 2x bf16) and __hfma2 / __hmul2.
    //   Load: __nv_bfloat162 g2 = ((__nv_bfloat162*)gate)[idx];
    //   This halves the instruction count for memory-bound workloads.
}

// ---------------------------------------------------------------------------
// Host launcher
// ---------------------------------------------------------------------------
extern "C"
void launch_silu_mul(
        const void* gate,
        const void* up,
        void*       out,
        int N,
        cudaStream_t stream)
{
    int block = 256;
    int grid  = (N + block - 1) / block;
    silu_mul_bf16<<<grid, block, 0, stream>>>(
        (const __nv_bfloat16*)gate,
        (const __nv_bfloat16*)up,
        (__nv_bfloat16*)out,
        N
    );
}
