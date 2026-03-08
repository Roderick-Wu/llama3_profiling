#include <cuda_runtime.h>
#include <float.h>
#define THREADS_PER_BLOCK 256

__global__ void max_kernel(const float* input, float* max, int N) {
    __shared__ float sdata[THREADS_PER_BLOCK];
    uint idx = blockIdx.x*blockDim.x + threadIdx.x;

    //float x = -std::numeric_limits<float>::infinity();
    float x = -FLT_MAX;
    if (idx < N) x = input[idx];

    sdata[threadIdx.x] = x;
    __syncthreads();

    for (int offset = blockDim.x/2; offset > 0; offset >>=1) {
        if (threadIdx.x < offset) {
            if (sdata[threadIdx.x] < sdata[offset + threadIdx.x]) {
                sdata[threadIdx.x] = sdata[offset + threadIdx.x];
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) max[blockIdx.x] = sdata[0];
}

__global__ void exp_sum_kernel(const float* input, float* output, float* partial_sums, int N, float* max) {
    __shared__ float sdata[THREADS_PER_BLOCK];
    uint idx = blockIdx.x*blockDim.x + threadIdx.x;

    //float x = -std::numeric_limits<float>::infinity();
    float x = -FLT_MAX;
    if (threadIdx.x == 0) sdata[0] = max[0];
    if (idx < N) x = input[idx] - sdata[0];

    float exp = expf(x); // held in register?
    sdata[threadIdx.x] = exp;
    
    if (idx < N) output[idx] = exp;
    __syncthreads();

    for (int offset = blockDim.x/2; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) {
            sdata[threadIdx.x] += sdata[offset + threadIdx.x];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) partial_sums[blockIdx.x] = sdata[0];
}

__global__ void sum_kernel(const float* input, float* sum, int N) {
    __shared__ float sdata[THREADS_PER_BLOCK];
    uint idx = blockIdx.x*blockDim.x + threadIdx.x;

    float x = 0.0f;
    if (idx < N) x = input[idx];

    sdata[threadIdx.x] = x;
    __syncthreads();

    for (int offset = blockDim.x/2; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) {
            sdata[threadIdx.x] += sdata[offset + threadIdx.x];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) sum[blockIdx.x] = sdata[0];
}

__global__ void normalize_kernel(float* output, float* norm, int N) {
    uint idx = blockIdx.x*blockDim.x + threadIdx.x;

    if (idx >= N) return;
    output[idx] = output[idx]/norm[0];
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int N) {
    int threadsPerBlock = THREADS_PER_BLOCK;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    float *partial_max_in, *partial_max_out;
    cudaMalloc((void**)&partial_max_in, blocksPerGrid * sizeof(float));
    cudaMalloc((void**)&partial_max_out, blocksPerGrid * sizeof(float));

    float *partial_exp_sums_in, *partial_exp_sums_out;
    cudaMalloc((void**)&partial_exp_sums_in, blocksPerGrid * sizeof(float));
    cudaMalloc((void**)&partial_exp_sums_out, blocksPerGrid * sizeof(float));

    
    int cur_n = blocksPerGrid;
    int blocks = blocksPerGrid;
    max_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, partial_max_in, N);

    while (cur_n > 1) {
        blocks = (cur_n + threadsPerBlock - 1)/threadsPerBlock;
        max_kernel<<<blocks, threadsPerBlock>>>(partial_max_in, partial_max_out, cur_n);

        std::swap(partial_max_in, partial_max_out);
        cur_n = blocks;
    }

    exp_sum_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, partial_exp_sums_in, N, partial_max_in);

    cur_n = blocksPerGrid;
    while (cur_n > 1) {
        blocks = (cur_n + threadsPerBlock - 1)/threadsPerBlock;
        sum_kernel<<<blocks, threadsPerBlock>>>(partial_exp_sums_in, partial_exp_sums_out, cur_n);

        std::swap(partial_exp_sums_in, partial_exp_sums_out);
        cur_n = blocks;
    }

    normalize_kernel<<<blocksPerGrid, threadsPerBlock>>>(output, partial_exp_sums_in, N);
    cudaDeviceSynchronize();

    cudaFree(partial_max_in);
    cudaFree(partial_max_out);
    cudaFree(partial_exp_sums_in);
    cudaFree(partial_exp_sums_out);
}
