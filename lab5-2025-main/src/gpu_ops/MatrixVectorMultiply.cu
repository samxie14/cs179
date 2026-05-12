#include "MatrixVectorMultiply.cuh"
#include "../ErrorCheck.h"

template<typename input_float_t>
__global__ void bf16_matvec_kernel(
    int32_t m, int32_t k,
    const __nv_bfloat16 *mat, const __nv_bfloat16 *bias,
    const input_float_t *vec, __nv_bfloat16 *out
) {
    int row = blockIdx.x;
    if (row >= m) return;

    extern __shared__ float s_partial[];

    float sum = 0.0f;
    const __nv_bfloat16 *mat_row = mat + row * k;
    for (int j = threadIdx.x; j < k; j += blockDim.x) {
        sum += __bfloat162float(mat_row[j]) * (float)vec[j];
    }
    s_partial[threadIdx.x] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_partial[threadIdx.x] += s_partial[threadIdx.x + s];
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float result = s_partial[0];
        if (bias) result += __bfloat162float(bias[row]);
        out[row] = __float2bfloat16(result);
    }
}

template<typename input_float_t>
void MatrixVectorMultiply::bf16_matmul(int32_t m, int32_t k, __nv_bfloat16 *mat, __nv_bfloat16* bias, input_float_t *vec, __nv_bfloat16 *out, cudaStream_t stream) {
    constexpr int threads = 256;
    bf16_matvec_kernel<input_float_t><<<m, threads, threads * sizeof(float), stream>>>(m, k, mat, bias, vec, out);
}

// explicit instantiations
template void MatrixVectorMultiply::bf16_matmul<__nv_bfloat16>(int32_t m, int32_t k, __nv_bfloat16 *mat, __nv_bfloat16* bias, __nv_bfloat16 *vec, __nv_bfloat16 *out, cudaStream_t stream);
template void MatrixVectorMultiply::bf16_matmul<float>(int32_t m, int32_t k, __nv_bfloat16 *mat, __nv_bfloat16* bias, float *vec, __nv_bfloat16 *out, cudaStream_t stream);
