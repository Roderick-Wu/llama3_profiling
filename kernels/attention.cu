/*
 * attention.cu — Grouped-Query Attention (GQA) for Llama-3.2-1B
 *
 * Llama-3.2-1B config:
 *   num_heads    = 32  (query heads)
 *   num_kv_heads = 8   (key/value heads)
 *   head_dim     = 64
 *   groups       = num_heads / num_kv_heads = 4
 *     → 4 Q heads share each K/V head
 *
 * The attention forward pass (per layer, causal):
 *   1. scores = Q @ K^T / sqrt(head_dim)        [batch, num_heads, seq, seq]
 *   2. Apply causal mask: scores[i,j] = -inf if j > i
 *   3. probs  = softmax(scores, dim=-1)
 *   4. out    = probs @ V                         [batch, num_heads, seq, head_dim]
 *
 * Input shapes (interleaved with rope, post-projection):
 *   Q : [batch, num_heads,    seq, head_dim]  = [B, 32,  S, 64]  bf16
 *   K : [batch, num_kv_heads, seq, head_dim]  = [B,  8,  S, 64]  bf16
 *   V : [batch, num_kv_heads, seq, head_dim]  = [B,  8,  S, 64]  bf16
 *   O : [batch, num_heads,    seq, head_dim]  = [B, 32,  S, 64]  bf16  (output)
 *
 * GQA grouping:
 *   Q head h uses K/V head (h / groups) = (h / 4).
 *   When loading K and V, index into kv_head = head / 4.
 *
 */

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <float.h>
#include <math.h>

//keeping ai doctrings for these

// ---------------------------------------------------------------------------
// Kernel 1: gqa_score
//   Compute scores[b, h, q, :] = Q[b, h, q, :] @ K[b, h/groups, :, :].T / sqrt(head_dim)
//   Then apply causal mask (set scores[b, h, q, k] = -inf for k > q).
//
//   scores : [batch, num_heads, seq, seq]  float32  (output)
// ---------------------------------------------------------------------------
__global__ void gqa_score(
        const __nv_bfloat16* __restrict__ Q,       // [B, H,   S, D]
        const __nv_bfloat16* __restrict__ K,       // [B, Hkv, S, D]
        float*               __restrict__ scores,  // [B, H,   S, S]
        int B, int H, int Hkv, int S, int D,
        float scale)   // 1.0f / sqrtf(D)
{
    // a block is responsible for one query vector -- one token in a head
    int b = blockIdx.z;
    int h = blockIdx.y;
    int q = blockIdx.x;                // query position
    int h_kv = h / (H / Hkv);          // GQA: map Q head → KV head

    // block level
    // each batch for a z (from all batches), each head for a y, each token for an x

    // Pointers to Q[b, h, q, :] and K[b, kv_head, :, :]
    const __nv_bfloat16* q_row = Q + ((b * H  + h   ) * S + q) * D;
    const __nv_bfloat16* k_mat = K + (b * Hkv + h_kv) * S *      D;
    float*                 out = scores + ((b * H + h) * S + q) * S;

    // Stride loop: each thread owns one or more key positions k
    // tile this later?
    for (int k = threadIdx.x; k < S; k += blockDim.x) {
        // Dot product Q[b,h,q,:] \cdot K[b,kv_head,k,:] in float32
        float acc = 0.0f;
        const __nv_bfloat16* k_row = k_mat + k * D;
        for (int d = 0; d < D; d++) {
            acc += __bfloat162float(q_row[d]) * __bfloat162float(k_row[d]);
        }
        // Causal mask: future positions get -inf
        out[k] = (k > q) ? -FLT_MAX : acc * scale;
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: softmax_rows_inplace
//   Standard safe softmax over the S dimension (last axis) of scores.
//   scores: [B, H, S, S]  float32  — modified in-place.
// ---------------------------------------------------------------------------
__global__ void softmax_rows_inplace(
        float* __restrict__ scores,
        int B, int H, int S)
{
    // One block per (b, h, q) row; shared memory sized to blockDim.x
    extern __shared__ float sdata[];

    uint wid = threadIdx.x / 32;
    uint lane = threadIdx.x % 32;
    
    float* row = scores + blockIdx.x * S;

    // First get max
    float thread_max = -FLT_MAX;
    for (int i = threadIdx.x; i < S; i += blockDim.x)
        thread_max = fmaxf(thread_max, row[i]);

    sdata[threadIdx.x] = thread_max;
    //__syncthreads();
    //for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
        //if (threadIdx.x < offset)
            //sdata[threadIdx.x] = fmaxf(sdata[threadIdx.x], sdata[threadIdx.x + offset]);
        //__syncthreads();
    //}
    //float row_max = sdata[0];
    //__syncthreads();

    // warp primitives
    __syncthreads();
    for (uint active_warps = blockDim.x/32; active_threads > 0; active_threads >>= 5) {
        for (uint offset = 16; offset > 0; offset >>= 1) {
            thread_max = fmaxf(thread_max, __shfl_down_sync(0xffffffff, thread_max, offset));
        }

        if (lane == 0 && wid < active_warps) {
            sdata[wid] = thread_max;
        }
        __syncthreads();

        if (wid < active_warps) {
            thread_max = sdata[threadIdx.x];
        } else {
            thread_max = 0;
        }
    }

    if (threadIdx.x == 0) sdata[0] = thread_max;
    __syncthreads();

    float row_max = sdata[0];

   
    
    // Compute exponents, write back to global
    // Also reduce for max
    float thread_sum = 0.0f;
    for (int i = threadIdx.x; i < S; i += blockDim.x) {
        float e = expf(row[i] - row_max);
        row[i] = e;
        thread_sum += e;
    }

    sdata[threadIdx.x] = thread_sum;
    __syncthreads();
    //for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
        //if (threadIdx.x < offset)
            //sdata[threadIdx.x] += sdata[threadIdx.x + offset];
        //__syncthreads();
    //}
    for (uint active_warps = blockDim.x/32; active_warps > 0; active_warps >>= 5) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            thread_sum += __shfl_down_sync(0xffffffff, thread_sum, offset);
        }

        if (wid < active_warps && lane == 0) {
            sdata[wid] = thread_sum;
        }
        __syncthreads();

        if (wid < active_threads) {
            thread_sum = sdata[threadIdx.x];
        } else {
            thread_sum = 0;
        }
    }
    if (threadIdx.x == 0) sdata[0] = thread_sum
    __syncthreads();

    
    // Normalize
    float inv_sum = 1.0f / row_sum;
    for (int i = threadIdx.x; i < S; i += blockDim.x)
        row[i] *= inv_sum;
}

// ---------------------------------------------------------------------------
// Kernel 3: gqa_context
//   Compute out[b, h, q, :] = sum_k probs[b, h, q, k] * V[b, kv_head, k, :]
//
//   probs: [B, H,   S, S]  float32
//   V    : [B, Hkv, S, D]  bf16
//   out  : [B, H,   S, D]  bf16
// ---------------------------------------------------------------------------
__global__ void gqa_context(
        const float*         __restrict__ probs,   // [B, H,   S, S]
        const __nv_bfloat16* __restrict__ V,       // [B, Hkv, S, D]
        __nv_bfloat16*       __restrict__ out,     // [B, H,   S, D]
        int B, int H, int Hkv, int S, int D)
{
    int b = blockIdx.z;
    int h = blockIdx.y;
    int q = blockIdx.x;
    int kv_head = h / (H / Hkv);   // GQA: map Q head to KV head

    const float* prob_row = probs + ((b * H + h) * S + q) * S;
    const __nv_bfloat16* v_mat = V + (b * Hkv + kv_head) * S * D;
    __nv_bfloat16* out_row = out + ((b * H + h) * S + q) * D;

    // Stride loop: each thread owns one or more output dimensions d
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < S; k++) {
            acc += prob_row[k] * __bfloat162float(v_mat[k * D + d]);
        }
        out_row[d] = __float2bfloat16(acc);
    }
}



extern "C"
void launch_gqa_score(
        const void* Q, const void* K, float* scores,
        int B, int H, int Hkv, int S, int D,
        cudaStream_t stream)
{
    float scale = 1.0f / sqrtf((float)D);
    dim3 grid(S, H, B);
    dim3 block(min(S, 256));
    gqa_score<<<grid, block, 0, stream>>>(
        (const __nv_bfloat16*)Q,
        (const __nv_bfloat16*)K,
        scores,
        B, H, Hkv, S, D, scale
    );
}

extern "C"
void launch_softmax_rows(
        float* scores,
        int B, int H, int S,
        cudaStream_t stream)
{
    int num_rows = B * H * S; // Each block is one row of one token's attention output
    dim3 grid(num_rows);
    dim3 block(min(S, 256));
    softmax_rows_inplace<<<grid, block, min(S, 256) * sizeof(float), stream>>>(
        scores, B, H, S
    );
}

extern "C"
void launch_gqa_context(
        const float* probs, const void* V, void* out,
        int B, int H, int Hkv, int S, int D,
        cudaStream_t stream)
{
    dim3 grid(S, H, B);
    dim3 block(min(D, 256));
    gqa_context<<<grid, block, 0, stream>>>(
        probs,
        (const __nv_bfloat16*)V,
        (__nv_bfloat16*)out,
        B, H, Hkv, S, D
    );
}
