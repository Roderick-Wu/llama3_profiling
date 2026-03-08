/*
 * rope.cu — Rotary Position Embedding (RoPE) for Llama-3.2
 *
 * Applied in-place to Q and K tensors after the linear projections,
 * before the attention dot product.
 *
 * Standard RoPE formula (pairs of elements in the head dimension):
 *   Given element pair (x_{2i}, x_{2i+1}) at position pos:
 *     theta_i  = pos / (rope_theta ^ (2i / head_dim))
 *     out_{2i}   = x_{2i}   * cos(theta_i) - x_{2i+1} * sin(theta_i)
 *     out_{2i+1} = x_{2i+1} * cos(theta_i) + x_{2i}   * sin(theta_i)
 *
 * Llama-3 uses a scaled variant ("llama3" rope_type):
 *   - rope_theta   = 500000.0
 *   - factor       = 32.0          (long-context scaling factor)
 *   - low_freq_factor  = 1.0
 *   - high_freq_factor = 4.0
 *   - original_max_position_embeddings = 8192
 *
 *   The scaling modifies theta per dimension:
 *     low_freq_wavelen  = original_max_pos / low_freq_factor
 *     high_freq_wavelen = original_max_pos / high_freq_factor
 *     wavelen_i = 2*pi / base_theta_i
 *     if wavelen_i > low_freq_wavelen:   scale by 1/factor
 *     if wavelen_i < high_freq_wavelen:  no scaling
 *     else: smooth interpolation between the two
 *
 * In practice, the easiest approach is to pre-compute a cos/sin table
 * [max_seq_len, head_dim/2] on the host and pass it in — then the kernel
 * is just a simple elementwise rotate. That is what this kernel does.
 *
 * Shapes (Llama-3.2-1B):
 *   q   : [batch, seq_len, num_heads,    head_dim]  = [B, S, 32, 64]  bf16
 *   k   : [batch, seq_len, num_kv_heads, head_dim]  = [B, S, 8,  64]  bf16
 *   cos : [seq_len, head_dim/2]  float32   (precomputed, sliced to [offset:offset+S])
 *   sin : [seq_len, head_dim/2]  float32
 *
 * Kernel design:
 *   One thread per (batch, seq, head, half-pair) element.
 *   Each thread reads x[..., 2i] and x[..., 2i+1], applies rotation, writes back.
 *   Launch the same kernel twice — once for Q, once for K (different num_heads).
 */

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

// ---------------------------------------------------------------------------
// Kernel: apply_rope_bf16
//   x   : [batch, seq, num_heads, head_dim]  bfloat16, row-major
//   cos : [seq, head_dim/2]                  float32
//   sin : [seq, head_dim/2]                  float32
// Modified in-place.
// ---------------------------------------------------------------------------
__global__ void apply_rope_bf16(
        __nv_bfloat16* __restrict__ x,
        const float*   __restrict__ cos_table,
        const float*   __restrict__ sin_table,
        int batch, int seq_len, int num_heads, int head_dim)
{
    // TODO: implement RoPE here.
    //
    // Global thread index layout (one thread per pair per head per position per batch):
    //   Each thread handles one (i) pair, i.e. elements [2i] and [2i+1].
    //   Total threads = batch * seq_len * num_heads * (head_dim / 2)
    //
    // Suggested indexing:
    //   int pair   = threadIdx.x + blockIdx.x * blockDim.x;  // which d/2 pair
    //   int head   = blockIdx.y;                              // which head
    //   int pos    = blockIdx.z % seq_len;                    // sequence position
    //   int batch  = blockIdx.z / seq_len;                    // batch
    //
    // Load:
    //   int base = ((b * seq_len + pos) * num_heads + head) * head_dim;
    //   float x0 = __bfloat162float(x[base + 2*pair]);
    //   float x1 = __bfloat162float(x[base + 2*pair + 1]);
    //   float c  = cos_table[pos * (head_dim/2) + pair];
    //   float s  = sin_table[pos * (head_dim/2) + pair];
    //
    // Rotate:
    //   x[base + 2*pair]     = __float2bfloat16(x0*c - x1*s);
    //   x[base + 2*pair + 1] = __float2bfloat16(x0*s + x1*c);
}

// ---------------------------------------------------------------------------
// Host launcher
// ---------------------------------------------------------------------------
extern "C"
void launch_rope(
        void*        x,           // bf16, modified in-place
        const float* cos_table,   // [seq_len, head_dim/2]
        const float* sin_table,   // [seq_len, head_dim/2]
        int batch, int seq_len, int num_heads, int head_dim,
        cudaStream_t stream)
{
    int half_dim  = head_dim / 2;
    // Grid: (ceil(half_dim/32), num_heads, batch*seq_len)
    dim3 block(32);
    dim3 grid((half_dim + 31) / 32, num_heads, batch * seq_len);

    apply_rope_bf16<<<grid, block, 0, stream>>>(
        (__nv_bfloat16*)x,
        cos_table, sin_table,
        batch, seq_len, num_heads, head_dim
    );
}
