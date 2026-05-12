#include "LayerNorm.cuh"
#include <cuda_bf16.h>
#include "../ErrorCheck.h"

__global__ void init_sq_sum_kernel(float *sq_sum) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *sq_sum = 0.0f;
    }
}

__global__ void compute_sq_sum_kernel(
    const __nv_bfloat16 *x,
    int32_t len,
    float *sq_sum
) {
    extern __shared__ float sdata[];

    int tid = threadIdx.x;
    int global_tid = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = blockDim.x * gridDim.x;

    float partial = 0.0f;

    // Each thread accumulates multiple elements from global memory
    for (int i = global_tid; i < len; i += stride) {
        float v = __bfloat162float(x[i]);
        partial += v * v;
    }

    // Store each thread's partial sum into shared memory
    sdata[tid] = partial;
    __syncthreads();

    // Parallel reduction inside the block
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            sdata[tid] += sdata[tid + offset];
        }
        __syncthreads();
    }

    // One atomicAdd per block
    if (tid == 0) {
        atomicAdd(sq_sum, sdata[0]);
    }
}

__global__ void apply_layernorm_kernel(
    const __nv_bfloat16 *x, const __nv_bfloat16 *weights, __nv_bfloat16 *out,
    int32_t len, const float *sq_sum, float eps
) {
    float inv_rms = rsqrtf(*sq_sum / (float)len + eps);
    for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < len; i += blockDim.x * gridDim.x) {
        float v = __bfloat162float(x[i]) * inv_rms * __bfloat162float(weights[i]);
        out[i] = __float2bfloat16(v);
    }
}

LayerNorm::LayerNorm(int32_t len)
    : temp_space(std::make_shared<CudaBuffer>(sizeof(float))) {}

void LayerNorm::normalize_hidden_state(const std::shared_ptr<CudaBuffer> &hidden_state, const std::shared_ptr<CudaBuffer> &output, cudaStream_t stream) {
    int32_t len = static_cast<int32_t>(hidden_state->size / sizeof(__nv_bfloat16));
    float *sq_sum = reinterpret_cast<float *>(temp_space->data);
    const __nv_bfloat16 *x = reinterpret_cast<const __nv_bfloat16 *>(hidden_state->data);
    const __nv_bfloat16 *w = reinterpret_cast<const __nv_bfloat16 *>(weights->data);
    __nv_bfloat16 *out = reinterpret_cast<__nv_bfloat16 *>(output->data);

    constexpr int threads = 256;
    int blocks = (len + threads - 1) / threads;

    init_sq_sum_kernel<<<1, 1, 0, stream>>>(sq_sum);
    compute_sq_sum_kernel<<<blocks, threads, 0, stream>>>(x, len, sq_sum);
    apply_layernorm_kernel<<<blocks, threads, 0, stream>>>(x, w, out, len, sq_sum, EPS);
}
