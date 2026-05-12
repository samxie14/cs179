#include "SiLUMult.cuh"
#include <cuda_bf16.h>
#include "../ErrorCheck.h"

__global__ void silu_mult_kernel(__nv_bfloat16 *x, const __nv_bfloat16 *y, int32_t len) {
    for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < len; i += blockDim.x * gridDim.x) {
        float xi = __bfloat162float(x[i]);
        float yi = __bfloat162float(y[i]);
        x[i] = __float2bfloat16(xi / (1.0f + expf(-xi)) * yi);
    }
}

void SiLUMult::silu_mult_in_place(const std::shared_ptr<CudaBuffer> &x, const std::shared_ptr<CudaBuffer> &y, cudaStream_t stream) {
    int32_t len = static_cast<int32_t>(x->size / sizeof(__nv_bfloat16));
    constexpr int threads = 256;
    int blocks = (len + threads - 1) / threads;
    silu_mult_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16 *>(x->data),
        reinterpret_cast<const __nv_bfloat16 *>(y->data),
        len
    );
}
