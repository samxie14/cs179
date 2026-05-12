#include "RoPE.cuh"
#include <cuda_bf16.h>
#include "../ErrorCheck.h"

// One block per head; shared memory holds the full head row as float32
// to avoid read-after-write races when rotating in-place.
__global__ void rope_kernel(
    __nv_bfloat16 *x, int32_t head_dim, int32_t position_idx, float theta_base
) {
    extern __shared__ float s_row[];
    int half = head_dim / 2;
    __nv_bfloat16 *row = x + blockIdx.x * head_dim;

    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        s_row[i] = __bfloat162float(row[i]);
    }
    __syncthreads();

    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        int theta_idx = i % half;
        float theta = powf(theta_base, -(float)theta_idx / (float)half);
        float angle = theta * (float)position_idx;
        float xi = s_row[i];
        float xr = (i < half) ? -s_row[i + half] : s_row[i - half];
        row[i] = __float2bfloat16(xi * cosf(angle) + xr * sinf(angle));
    }
}

void RoPE::apply_rope_to_qk(__nv_bfloat16 *x, int32_t num_heads, int32_t head_dim,
        int32_t position_idx, float theta_base, cudaStream_t stream) {
    constexpr int threads = 256;
    rope_kernel<<<num_heads, threads, head_dim * sizeof(float), stream>>>(
        x, head_dim, position_idx, theta_base
    );
}
