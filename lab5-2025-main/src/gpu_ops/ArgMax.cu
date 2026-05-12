#include "ArgMax.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <climits>
#include <cstdint>
#include <memory>

struct ValueIndex {
    float value;
    int32_t index;
};

__device__ ValueIndex max_value_index(ValueIndex a, ValueIndex b) {
    if (a.value == b.value) {
        return (a.index < b.index) ? a : b;
    }
    return (a.value > b.value) ? a : b;
}

__global__ void init_argmax_kernel(ValueIndex *global_best) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        global_best->value = -FLT_MAX;
        global_best->index = INT_MAX;
    }
}

__global__ void bf16_argmax_kernel(
    const __nv_bfloat16 *data,
    int32_t len,
    ValueIndex *global_best
) {
    extern __shared__ ValueIndex s_block_max[];

    ValueIndex thread_max{-FLT_MAX, INT_MAX};

    int i = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = blockDim.x * gridDim.x;

    while (i < len) {
        float val = __bfloat162float(data[i]);
        ValueIndex candidate{val, i};
        thread_max = max_value_index(thread_max, candidate);
        i += stride;
    }

    s_block_max[threadIdx.x] = thread_max;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_block_max[threadIdx.x] =
                max_value_index(
                    s_block_max[threadIdx.x],
                    s_block_max[threadIdx.x + s]
                );
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        *global_best = s_block_max[0];
    }
}

__global__ void write_index_kernel(
    ValueIndex *global_best,
    int32_t *out_index
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *out_index = global_best->index;
    }
}

ArgMax::ArgMax(int32_t len)
    : temp_space(std::make_shared<CudaBuffer>(
          sizeof(ValueIndex) + sizeof(int32_t)
      )) {}

int32_t *ArgMax::bf16_argmax(
    const std::shared_ptr<CudaBuffer> &bf16_data,
    cudaStream_t stream
) {
    char *temp = reinterpret_cast<char *>(temp_space->data);

    ValueIndex *global_best = reinterpret_cast<ValueIndex *>(temp);
    int32_t *out_index =
        reinterpret_cast<int32_t *>(temp + sizeof(ValueIndex));

    constexpr int threads = 256;
    constexpr int blocks = 1;

    int32_t length = static_cast<int32_t>(bf16_data->size);

    init_argmax_kernel<<<1, 1, 0, stream>>>(global_best);

    bf16_argmax_kernel<<<blocks, threads, threads * sizeof(ValueIndex), stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(bf16_data->data),
        length,
        global_best
    );

    write_index_kernel<<<1, 1, 0, stream>>>(global_best, out_index);

    return out_index;
}