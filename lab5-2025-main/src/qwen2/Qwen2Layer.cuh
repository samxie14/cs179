#pragma once

#include <cuda_bf16.h>

#include "Qwen2Config.h"
#include "../CudaBuffer.cuh"
#include <memory>

#include "../gpu_ops/MatrixVectorMultiply.cuh"
#include "../gpu_ops/LayerNorm.cuh"
#include "../ErrorCheck.h"
#include "../gpu_ops/RoPE.cuh"
#include "../gpu_ops/GroupQueryAttention.cuh"
#include "../gpu_ops/SiLUMult.cuh"

// Template on QWEN2_SIZE so symbol is unique per instantiation (ODR-safe in this header).
template<Qwen2Size S>
__global__ void qwen2_add_bf16_inplace(__nv_bfloat16 *a, const __nv_bfloat16 *b, int32_t len) {
    for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < len; i += blockDim.x * gridDim.x)
        a[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
}

template<Qwen2Size QWEN2_SIZE>
class Qwen2Layer {
    // Scratch buffers pre-allocated in constructor (no allocations in forward)
    GroupQueryAttention<QWEN2_SIZE> gqa;
    std::shared_ptr<CudaBuffer> scratch_normed;       // bf16 (hidden_size)
    std::shared_ptr<CudaBuffer> scratch_queries;      // bf16 (queries_size)
    std::shared_ptr<CudaBuffer> scratch_keys;         // bf16 (keys_size)
    std::shared_ptr<CudaBuffer> scratch_values;       // bf16 (values_size)
    std::shared_ptr<CudaBuffer> scratch_attn_out;     // float (num_query_heads * value_size)
    std::shared_ptr<CudaBuffer> scratch_proj_out;     // bf16 (hidden_size), reused for FFN output
    std::shared_ptr<CudaBuffer> scratch_gate;         // bf16 (intermediate_size)
    std::shared_ptr<CudaBuffer> scratch_up;           // bf16 (intermediate_size)

public:
    using Qwen2Config = Qwen2Config<QWEN2_SIZE>;

    Qwen2Layer(uint32_t layer_num, uint32_t max_seq_len):
    layer_num(layer_num), input_layernorm(Qwen2Config::hidden_size()), post_attention_layernorm(Qwen2Config::hidden_size()),
    gqa(max_seq_len) {
        // TODO
        scratch_normed    = std::make_shared<CudaBuffer>(Qwen2Config::hidden_size()  * sizeof(__nv_bfloat16));
        scratch_queries   = std::make_shared<CudaBuffer>(Qwen2Config::queries_size() * sizeof(__nv_bfloat16));
        scratch_keys      = std::make_shared<CudaBuffer>(Qwen2Config::keys_size()    * sizeof(__nv_bfloat16));
        scratch_values    = std::make_shared<CudaBuffer>(Qwen2Config::values_size()  * sizeof(__nv_bfloat16));
        scratch_attn_out  = std::make_shared<CudaBuffer>(Qwen2Config::num_query_heads() * Qwen2Config::value_size() * sizeof(float));
        scratch_proj_out  = std::make_shared<CudaBuffer>(Qwen2Config::hidden_size()  * sizeof(__nv_bfloat16));
        scratch_gate      = std::make_shared<CudaBuffer>(Qwen2Config::intermediate_size() * sizeof(__nv_bfloat16));
        scratch_up        = std::make_shared<CudaBuffer>(Qwen2Config::intermediate_size() * sizeof(__nv_bfloat16));
    }

    uint32_t layer_num;
    LayerNorm input_layernorm;                              // (hidden_size,)
    std::shared_ptr<CudaBuffer> q_proj_weight;              // (queries_size, hidden_size)
    std::shared_ptr<CudaBuffer> q_proj_bias;                // (queries_size,)
    std::shared_ptr<CudaBuffer> k_proj_weight;              // (keys_size, hidden_size)
    std::shared_ptr<CudaBuffer> k_proj_bias;                // (keys_size,)
    std::shared_ptr<CudaBuffer> v_proj_weight;              // (values_size, hidden_size)
    std::shared_ptr<CudaBuffer> v_proj_bias;                // (values_size,)
    std::shared_ptr<CudaBuffer> o_proj_weight;              // (hidden_size, queries_size)
    LayerNorm post_attention_layernorm;                     // (hidden_size,)
    std::shared_ptr<CudaBuffer> up_proj_weight;             // (intermediate_size, intermediate_size)
    std::shared_ptr<CudaBuffer> gate_proj_weight;           // (intermediate_size, hidden_size)
    std::shared_ptr<CudaBuffer> down_proj_weight;           // (hidden_size, intermediate_size)

    /**
     * Pass the hidden state through this layer. Modifies the hidden state in-place.
     * @param k_cache bf16 keys (seq_len, num_layers, num_kv_heads, key_size)
     * @param v_cache bf16 values (seq_len, num_layers, num_kv_heads, value_size)
     * @param hidden_state current hidden state bf16 (hidden_size,)
     * @param seq_len current sequence length
     * @param stream CUDA stream for asynchronous operation
     */
    void forward(const std::shared_ptr<CudaBuffer>& k_cache, const std::shared_ptr<CudaBuffer> &v_cache, const std::shared_ptr<CudaBuffer> &hidden_state, int32_t seq_len, cudaStream_t stream) {
        // TODO
        constexpr int threads = 256;
        constexpr int hidden  = (int)Qwen2Config::hidden_size();

        auto *hs    = static_cast<__nv_bfloat16 *>(hidden_state->data);
        auto *nrm   = static_cast<__nv_bfloat16 *>(scratch_normed->data);
        auto *q     = static_cast<__nv_bfloat16 *>(scratch_queries->data);
        auto *k     = static_cast<__nv_bfloat16 *>(scratch_keys->data);
        auto *v     = static_cast<__nv_bfloat16 *>(scratch_values->data);
        auto *attn  = static_cast<float *>(scratch_attn_out->data);
        auto *pout  = static_cast<__nv_bfloat16 *>(scratch_proj_out->data);
        auto *gate  = static_cast<__nv_bfloat16 *>(scratch_gate->data);
        auto *up    = static_cast<__nv_bfloat16 *>(scratch_up->data);

        // --- Attention block ---
        // 1. RMSNorm
        input_layernorm.normalize_hidden_state(hidden_state, scratch_normed, stream);

        // 2. QKV projections
        MatrixVectorMultiply::bf16_matmul<__nv_bfloat16>(
            Qwen2Config::queries_size(), hidden,
            static_cast<__nv_bfloat16*>(q_proj_weight->data),
            static_cast<__nv_bfloat16*>(q_proj_bias->data),
            nrm, q, stream);

        MatrixVectorMultiply::bf16_matmul<__nv_bfloat16>(
            Qwen2Config::keys_size(), hidden,
            static_cast<__nv_bfloat16*>(k_proj_weight->data),
            static_cast<__nv_bfloat16*>(k_proj_bias->data),
            nrm, k, stream);

        MatrixVectorMultiply::bf16_matmul<__nv_bfloat16>(
            Qwen2Config::values_size(), hidden,
            static_cast<__nv_bfloat16*>(v_proj_weight->data),
            static_cast<__nv_bfloat16*>(v_proj_bias->data),
            nrm, v, stream);

        // 3. RoPE (position = seq_len - 1, 0-indexed)
        RoPE::apply_rope_to_qk(q, Qwen2Config::num_query_heads(), Qwen2Config::head_size(),
            seq_len - 1, Qwen2Config::rope_theta_base(), stream);
        RoPE::apply_rope_to_qk(k, Qwen2Config::num_kv_heads(), Qwen2Config::head_size(),
            seq_len - 1, Qwen2Config::rope_theta_base(), stream);

        // 4. Write K/V into the KV cache at current position
        size_t k_pos_offset = ((size_t)(seq_len - 1) * Qwen2Config::num_layers() * Qwen2Config::keys_size()
                               + layer_num * Qwen2Config::keys_size()) * sizeof(__nv_bfloat16);
        checkCuda(cudaMemcpyAsync(
            static_cast<uint8_t*>(k_cache->data) + k_pos_offset,
            k, Qwen2Config::keys_size() * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream));

        size_t v_pos_offset = ((size_t)(seq_len - 1) * Qwen2Config::num_layers() * Qwen2Config::values_size()
                               + layer_num * Qwen2Config::values_size()) * sizeof(__nv_bfloat16);
        checkCuda(cudaMemcpyAsync(
            static_cast<uint8_t*>(v_cache->data) + v_pos_offset,
            v, Qwen2Config::values_size() * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream));

        // 5. Grouped-query attention → float output
        gqa.sdpa(q,
            static_cast<__nv_bfloat16*>(k_cache->data),
            static_cast<__nv_bfloat16*>(v_cache->data),
            attn, layer_num, seq_len, stream);

        // 6. Output projection (float input → bf16 output, no bias)
        MatrixVectorMultiply::bf16_matmul<float>(
            hidden, Qwen2Config::queries_size(),
            static_cast<__nv_bfloat16*>(o_proj_weight->data),
            nullptr, attn, pout, stream);

        // 7. Residual add: hidden += attn_proj
        qwen2_add_bf16_inplace<QWEN2_SIZE><<<(hidden + threads - 1) / threads, threads, 0, stream>>>(hs, pout, hidden);

        // --- FFN block ---
        // 8. Post-attention RMSNorm (reuse scratch_normed)
        post_attention_layernorm.normalize_hidden_state(hidden_state, scratch_normed, stream);

        // 9. Gate and up projections
        MatrixVectorMultiply::bf16_matmul<__nv_bfloat16>(
            Qwen2Config::intermediate_size(), hidden,
            static_cast<__nv_bfloat16*>(gate_proj_weight->data),
            nullptr, nrm, gate, stream);

        MatrixVectorMultiply::bf16_matmul<__nv_bfloat16>(
            Qwen2Config::intermediate_size(), hidden,
            static_cast<__nv_bfloat16*>(up_proj_weight->data),
            nullptr, nrm, up, stream);

        // 10. SiLU(gate) * up → gate (in-place)
        SiLUMult::silu_mult_in_place(scratch_gate, scratch_up, stream);

        // 11. Down projection (reuse scratch_proj_out)
        MatrixVectorMultiply::bf16_matmul<__nv_bfloat16>(
            hidden, Qwen2Config::intermediate_size(),
            static_cast<__nv_bfloat16*>(down_proj_weight->data),
            nullptr, gate, pout, stream);

        // 12. Residual add: hidden += ffn_out
        qwen2_add_bf16_inplace<QWEN2_SIZE><<<(hidden + threads - 1) / threads, threads, 0, stream>>>(hs, pout, hidden);
    }
};
