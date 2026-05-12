#pragma once

#include <memory>

#include "Qwen2Layer.cuh"
#include "Qwen2Config.h"
#include "../ErrorCheck.h"
#include "../gpu_ops/LayerNorm.cuh"
#include "../gpu_ops/ArgMax.cuh"

template<Qwen2Size QWEN2_SIZE>
class Qwen2Model {
    cudaStream_t stream;

    // Scratch buffers (allocated once, reused every forward call)
    std::shared_ptr<CudaBuffer> hidden_state;   // bf16 (hidden_size)
    std::shared_ptr<CudaBuffer> normed;          // bf16 (hidden_size)
    std::shared_ptr<CudaBuffer> logits;          // bf16 (vocab_size)
    ArgMax argmax_op;

public:
    using Qwen2Config = Qwen2Config<QWEN2_SIZE>;
    using Qwen2Layer = Qwen2Layer<QWEN2_SIZE>;

    Qwen2Model() : argmax_op((int32_t)Qwen2Config::vocab_size()) {
        checkCuda(cudaStreamCreate(&stream));
        hidden_state = std::make_shared<CudaBuffer>(Qwen2Config::hidden_size() * sizeof(__nv_bfloat16));
        normed       = std::make_shared<CudaBuffer>(Qwen2Config::hidden_size() * sizeof(__nv_bfloat16));
        // ArgMax uses CudaBuffer::size as element count, so store vocab_size (not bytes).
        // Allocate the correct byte count manually and pass via the (void*, size) constructor.
        void *logits_ptr{};
        checkCuda(cudaMallocManaged(&logits_ptr, Qwen2Config::vocab_size() * sizeof(__nv_bfloat16)));
        logits = std::make_shared<CudaBuffer>(logits_ptr, Qwen2Config::vocab_size());
    }

    ~Qwen2Model() {
        checkCuda(cudaStreamDestroy(stream));
    }

    std::shared_ptr<CudaBuffer> embedding_weight; // (vocab_size, hidden_size)
    std::shared_ptr<Qwen2Layer> layers[Qwen2Config::num_layers()];
    LayerNorm final_layernorm{Qwen2Config::hidden_size()}; // (hidden_size,)

    /**
     *
     * @param k_cache bf16 keys (seq_len, num_layers, num_kv_heads, key_size)
     * @param v_cache bf16 values (seq_len, num_layers, num_kv_heads, value_size)
     * @param seq_len current sequence length
     * @param input_tok_id last token in the sequence
     * @param temperature Sampling parameter. Always set to 0, for deterministic (greedy) decoding, see https://www.ibm.com/docs/en/watsonx/saas?topic=lab-model-parameters-prompting.
     *                    You do not need to implement any other sampling methods.
     * @return
     */
    int32_t forward(const std::shared_ptr<CudaBuffer> &k_cache, const std::shared_ptr<CudaBuffer> &v_cache, int32_t seq_len, int32_t input_tok_id, float temperature) {
        // TODO

        // 1. Embedding lookup: copy row input_tok_id from embedding_weight into hidden_state
        size_t embed_offset = (size_t)input_tok_id * Qwen2Config::hidden_size() * sizeof(__nv_bfloat16);
        checkCuda(cudaMemcpyAsync(
            hidden_state->data,
            static_cast<uint8_t *>(embedding_weight->data) + embed_offset,
            Qwen2Config::hidden_size() * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream));

        // 2. Pass through all transformer layers
        for (size_t i = 0; i < Qwen2Config::num_layers(); i++) {
            layers[i]->forward(k_cache, v_cache, hidden_state, seq_len, stream);
        }

        // 3. Final RMSNorm
        final_layernorm.normalize_hidden_state(hidden_state, normed, stream);

        // 4. LM head (embedding tying): logits = embedding_weight @ normed
        MatrixVectorMultiply::bf16_matmul<__nv_bfloat16>(
            (int32_t)Qwen2Config::vocab_size(),
            (int32_t)Qwen2Config::hidden_size(),
            static_cast<__nv_bfloat16 *>(embedding_weight->data),
            nullptr,
            static_cast<__nv_bfloat16 *>(normed->data),
            static_cast<__nv_bfloat16 *>(logits->data),
            stream);

        // 5. Greedy decoding: argmax over logits
        int32_t *next_tok_ptr = argmax_op.bf16_argmax(logits, stream);
        checkCuda(cudaStreamSynchronize(stream));
        return *next_tok_ptr;
    }
};
