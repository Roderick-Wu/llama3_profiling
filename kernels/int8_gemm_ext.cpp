#include <torch/extension.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>

// Forward declarations from int8_gemm.cu
extern "C" {
void launch_quantize_per_token(const void* X_bf16, void* X_int8, float* scales,
                                int M, int K, cudaStream_t stream);

void launch_int8_gemm(const void* A, const void* B, void* C,
                      const float* scales_a, const float* scales_b,
                      int M, int N, int K, cudaStream_t stream);
}

torch::Tensor quantize_and_gemm(
    const torch::Tensor& X,         // [M, K] bf16 activations
    const torch::Tensor& W_int8,    // [N, K] int8 weights
    torch::Tensor& Y,               // [M, N] bf16 output (pre-allocated)
    torch::Tensor& X_int8,          // [M, K] int8 temp (pre-allocated)
    torch::Tensor& scale_x,         // [M]    float32 temp (pre-allocated)
    const torch::Tensor& scale_w,   // [N]    float32 weight scales
    int M, int N, int K
)
{
    TORCH_CHECK(X.is_cuda(), "X must be on CUDA");
    TORCH_CHECK(W_int8.is_cuda(), "W_int8 must be on CUDA");
    TORCH_CHECK(X.dtype() == torch::kBFloat16, "X must be bfloat16");
    TORCH_CHECK(W_int8.dtype() == torch::kInt8, "W_int8 must be int8");

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

    // Step 1: quantize activations per-token
    launch_quantize_per_token(
        X.data_ptr(),
        X_int8.data_ptr(),
        scale_x.data_ptr<float>(),
        M, K, stream
    );

    // Step 2: int8 GEMM with DP4A
    launch_int8_gemm(
        X_int8.data_ptr(),
        W_int8.data_ptr(),
        Y.data_ptr(),
        scale_x.data_ptr<float>(),
        scale_w.data_ptr<float>(),
        M, N, K, stream
    );

    return Y;
}

// Direct access to quantize-only (useful for debugging)
void quantize_per_token(
    const torch::Tensor& X,
    torch::Tensor& X_int8,
    torch::Tensor& scales
)
{
    TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kBFloat16);
    int M = X.size(0), K = X.size(1);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    launch_quantize_per_token(X.data_ptr(), X_int8.data_ptr(),
                               scales.data_ptr<float>(), M, K, stream);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("quantize_and_gemm", &quantize_and_gemm,
          "Quantize activations + int8 GEMM (W8A8, DP4A)");
    m.def("quantize_per_token", &quantize_per_token,
          "Quantize bf16 tensor to int8 per-token with scales");
}
