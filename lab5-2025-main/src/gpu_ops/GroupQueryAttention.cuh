#pragma once

#include "../qwen2/Qwen2Config.h"
#include "../CudaBuffer.cuh"
#include <cuda_bf16.h>
#include <memory>
#include "../ErrorCheck.h"

// Template kernel so it gets a unique symbol per Qwen2Size instantiation (ODR-safe in headers).
template<Qwen2Size QWEN2_SIZE>
__global__ void gqa_sdpa_kernel(
    const __nv_bfloat16 *queries,
    const __nv_bfloat16 *k_cache,
    const __nv_bfloat16 *v_cache,
    float *out,
    int32_t layer_num,
    int32_t seq_len
) {
    using QC = Qwen2Config<QWEN2_SIZE>;
    constexpr int head_size       = (int)QC::head_size();
    constexpr int value_size      = (int)QC::value_size();
    constexpr int num_kv_heads    = (int)QC::num_kv_heads();
    constexpr int num_query_heads = (int)QC::num_query_heads();
    constexpr int num_layers      = (int)QC::num_layers();
    constexpr int keys_size       = (int)QC::keys_size();
    constexpr int values_size     = (int)QC::values_size();

    int head_idx    = blockIdx.x;
    int kv_head_idx = head_idx * num_kv_heads / num_query_heads;

    const __nv_bfloat16 *q = queries + head_idx * head_size;
    float *out_row = out + head_idx * value_size;

    extern __shared__ float smem[];

    // Online softmax running state (consistent across all threads - computed from same smem[0])
    float m = -INFINITY;
    float d = 0.0f;

    for (int i = threadIdx.x; i < value_size; i += blockDim.x)
        out_row[i] = 0.0f;
    __syncthreads();

    for (int pos = 0; pos < seq_len; pos++) {
        // k_cache layout: (seq_len, num_layers, num_kv_heads, head_size)
        const __nv_bfloat16 *k = k_cache
            + pos * (num_layers * keys_size)
            + layer_num * keys_size
            + kv_head_idx * head_size;

        // Parallel dot product with shared memory reduction
        float partial = 0.0f;
        for (int i = threadIdx.x; i < head_size; i += blockDim.x)
            partial += (float)q[i] * (float)k[i];
        smem[threadIdx.x] = partial;
        __syncthreads();

        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
            __syncthreads();
        }

        // All threads see same score, m_new, d_new (computed from broadcast smem[0])
        float score = smem[0] / sqrtf((float)head_size);
        float m_new = fmaxf(m, score);
        float d_new = d * expf(m - m_new) + expf(score - m_new);
        float s_old = d * expf(m - m_new) / d_new;
        float s_new = expf(score - m_new) / d_new;

        // v_cache layout: (seq_len, num_layers, num_kv_heads, value_size)
        const __nv_bfloat16 *v = v_cache
            + pos * (num_layers * values_size)
            + layer_num * values_size
            + kv_head_idx * value_size;

        for (int i = threadIdx.x; i < value_size; i += blockDim.x)
            out_row[i] = out_row[i] * s_old + (float)v[i] * s_new;
        __syncthreads();  // keep all threads at same iteration before smem is overwritten

        m = m_new;
        d = d_new;
    }
}

template<Qwen2Size QWEN2_SIZE>
class GroupQueryAttention {
public:
    using Qwen2Config = Qwen2Config<QWEN2_SIZE>;

    /**
     * Allocate temporary space
     */
    explicit GroupQueryAttention(int32_t max_seq_len) {
        // TODO
        // Online softmax needs no persistent scratch beyond shared memory
        (void)max_seq_len;
    }

    /**
     * Scaled dot product attention with grouped queries, see https://arxiv.org/abs/2305.13245.
     * Performs softmax((QK^T)/sqrt(d_k))*V for all queries Q and their associated K and V
     * - dot product each query with its target value throughout the sequence
     * - numerically stable softmax
     * - save a weighted sum of values
     * Does not perform the output projection.
     *
     * All inputs and outputs are row-major
     *
     * @param queries (num_query_heads, head_size)
     * @param k_cache (seq_len, num_layers, num_kv_heads, key_size)
     * @param v_cache (seq_len, num_layers, num_kv_heads, value_size)
     * @param weighted_values (num_query_heads, value_size) outputs
     * @param layer_num layer index, starting at 0
     * @param seq_len current sequence length
     * @param stream CUDA stream for asynchronous operation
     */
    void sdpa(__nv_bfloat16 *queries, __nv_bfloat16 *k_cache, __nv_bfloat16 *v_cache, float *weighted_values, int32_t layer_num, int32_t seq_len, cudaStream_t stream) {
        // TODO
        constexpr int threads = 128;
        gqa_sdpa_kernel<QWEN2_SIZE><<<
            Qwen2Config::num_query_heads(), threads, threads * sizeof(float), stream
        >>>(queries, k_cache, v_cache, weighted_values, layer_num, seq_len);
    }
};
