/*
 * bf16_ext.cpp — PyTorch C++ extension bindings for custom bf16 kernels
 *
 * Exposes all custom CUDA kernels to Python via torch.utils.cpp_extension.
 * Compiled via JIT in bf16_model.py using torch.utils.cpp_extension.load().
 *
 * Bound functions:
 *   bf16_gemm       (A, B, C, M, N, K)
 *   rms_norm        (x, gamma, y, M, H, eps)
 *   rope            (x, cos, sin, batch, seq_len, num_heads, head_dim)
 *   gqa_score       (Q, K, scores, B, H, Hkv, S, D)
 *   softmax_rows    (scores, B, H, S)
 *   gqa_context     (probs, V, out, B, H, Hkv, S, D)
 *   silu_mul        (gate, up, out, N)
 */

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

// ── Forward declarations of CUDA launchers ───────────────────────────────────
extern "C" {
    void launch_bf16_gemm(const void* A, const void* B, void* C,
                          int M, int N, int K, cudaStream_t stream);

    void launch_rms_norm (const void* x, const void* gamma, void* y,
                          int M, int H, float eps, cudaStream_t stream);

    void launch_rope     (void* x, const float* cos_table, const float* sin_table,
                          int batch, int seq_len, int num_heads, int head_dim,
                          cudaStream_t stream);

    void launch_gqa_score(const void* Q, const void* K, float* scores,
                          int B, int H, int Hkv, int S, int D,
                          cudaStream_t stream);

    void launch_softmax_rows(float* scores, int B, int H, int S,
                             cudaStream_t stream);

    void launch_gqa_context(const float* probs, const void* V, void* out,
                            int B, int H, int Hkv, int S, int D,
                            cudaStream_t stream);

    void launch_silu_mul (const void* gate, const void* up, void* out,
                          int N, cudaStream_t stream);
}

// ── Helper: get current CUDA stream ─────────────────────────────────────────
static inline cudaStream_t current_stream() {
    return c10::cuda::getCurrentCUDAStream().stream();
}

// ── Bindings ─────────────────────────────────────────────────────────────────

// bf16_gemm(A, B, C, M, N, K)
//   A: [M, K] bf16,  B: [N, K] bf16,  C: [M, N] bf16
void py_bf16_gemm(torch::Tensor A, torch::Tensor B, torch::Tensor C,
                  int M, int N, int K) {
    launch_bf16_gemm(A.data_ptr(), B.data_ptr(), C.data_ptr(),
                     M, N, K, current_stream());
}

// rms_norm(x, gamma, y, M, H, eps)
//   x: [M, H] bf16,  gamma: [H] bf16,  y: [M, H] bf16
void py_rms_norm(torch::Tensor x, torch::Tensor gamma, torch::Tensor y,
                 int M, int H, float eps) {
    launch_rms_norm(x.data_ptr(), gamma.data_ptr(), y.data_ptr(),
                    M, H, eps, current_stream());
}

// rope(x, cos, sin, batch, seq_len, num_heads, head_dim)
//   x: [batch, seq_len, num_heads, head_dim] bf16, modified in-place
//   cos/sin: [seq_len, head_dim/2] float32
void py_rope(torch::Tensor x, torch::Tensor cos_t, torch::Tensor sin_t,
             int batch, int seq_len, int num_heads, int head_dim) {
    launch_rope(x.data_ptr(),
                cos_t.data_ptr<float>(), sin_t.data_ptr<float>(),
                batch, seq_len, num_heads, head_dim,
                current_stream());
}

// gqa_score(Q, K, scores, B, H, Hkv, S, D)
//   Q: [B, H, S, D] bf16,  K: [B, Hkv, S, D] bf16
//   scores: [B, H, S, S] float32  (pre-allocated output)
void py_gqa_score(torch::Tensor Q, torch::Tensor K, torch::Tensor scores,
                  int B, int H, int Hkv, int S, int D) {
    launch_gqa_score(Q.data_ptr(), K.data_ptr(), scores.data_ptr<float>(),
                     B, H, Hkv, S, D, current_stream());
}

// softmax_rows(scores, B, H, S)
//   scores: [B, H, S, S] float32, modified in-place
void py_softmax_rows(torch::Tensor scores, int B, int H, int S) {
    launch_softmax_rows(scores.data_ptr<float>(), B, H, S, current_stream());
}

// gqa_context(probs, V, out, B, H, Hkv, S, D)
//   probs: [B, H, S, S] float32,  V: [B, Hkv, S, D] bf16
//   out:   [B, H, S, D] bf16
void py_gqa_context(torch::Tensor probs, torch::Tensor V, torch::Tensor out,
                    int B, int H, int Hkv, int S, int D) {
    launch_gqa_context(probs.data_ptr<float>(), V.data_ptr(), out.data_ptr(),
                       B, H, Hkv, S, D, current_stream());
}

// silu_mul(gate, up, out, N)
//   gate: [N] bf16,  up: [N] bf16,  out: [N] bf16
void py_silu_mul(torch::Tensor gate, torch::Tensor up, torch::Tensor out, int N) {
    launch_silu_mul(gate.data_ptr(), up.data_ptr(), out.data_ptr(),
                    N, current_stream());
}

// ── Module registration ───────────────────────────────────────────────────────
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("bf16_gemm",     &py_bf16_gemm,     "Tiled bf16 GEMM (A @ B^T)");
    m.def("rms_norm",      &py_rms_norm,      "RMSNorm bf16");
    m.def("rope",          &py_rope,          "Apply RoPE in-place (bf16)");
    m.def("gqa_score",     &py_gqa_score,     "GQA QK^T scores + causal mask");
    m.def("softmax_rows",  &py_softmax_rows,  "In-place softmax over last dim");
    m.def("gqa_context",   &py_gqa_context,   "GQA context (probs @ V)");
    m.def("silu_mul",      &py_silu_mul,      "Fused SiLU(gate) * up  (SwiGLU)");
}
