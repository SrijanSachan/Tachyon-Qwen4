#pragma once

#include "dflash2_format.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4 {

// ---------- DFlash2 Batch-8 CUDA Kernel Launchers (src/dflash2_kernels.cu) ----------

struct DFlash2Q8SoA {
    const int8_t* qs     = nullptr; // [out_dim * in_dim], 16-byte aligned
    const __half* scales = nullptr; // [out_dim * (in_dim / 32)], 16-byte aligned
};

void dflash2_fp32_to_fp16_batch(
    const float* d_x,
    __half*      d_x_fp16,
    uint32_t     elems,
    cudaStream_t stream
);

void dflash2_matmul_q8_0_soa_fp16_batch(
    const DFlash2Q8SoA& W,
    const __half*       d_x_fp16,
    float*              d_y,
    uint32_t            in_dim,
    uint32_t            out_dim,
    uint32_t            batch_b,
    cudaStream_t        stream
);

void dflash2_matmul_q8_0_batch(
    const void*  d_w_q8_0,
    const float* d_x,
    float*       d_y,
    uint32_t     in_dim,
    uint32_t     out_dim,
    uint32_t     batch_b,
    cudaStream_t stream
);

void dflash2_matmul_bf16_batch(
    const void*  d_w_bf16,
    const float* d_x,
    float*       d_y,
    uint32_t     in_dim,
    uint32_t     out_dim,
    uint32_t     batch_b,
    cudaStream_t stream
);

void dflash2_rmsnorm_batch(
    const float* d_x,
    const float* d_w,
    float*       d_y,
    uint32_t     dim,
    uint32_t     batch_b,
    float        eps,
    cudaStream_t stream
);

void dflash2_grouped_conv_batch(
    const float* d_x,
    const float* d_base_kernel, // [2, 2, hidden_dim] FP32
    const float* d_coeffs,      // [B, 512] FP32 reshaped [B, 2, 2, 128]
    const float* d_residual,    // optional residual when add_residual=true
    float*       d_y,
    uint32_t     hidden_dim,
    uint32_t     group_size,
    uint32_t     batch_b,
    int          side,          // 0 = prepare, 1 = finish
    bool         add_residual,
    cudaStream_t stream
);

void dflash2_qk_norm_rope_batch(
    float*       d_qk,          // [B, n_heads, head_dim] in-place
    const float* d_norm_w,      // [head_dim] FP32
    uint32_t     n_heads,
    uint32_t     head_dim,
    uint32_t     batch_b,
    uint32_t     pos0,
    float        rope_theta,
    float        eps,
    cudaStream_t stream
);

void dflash2_qk_norm_rope_batch_dpos(
    float*          d_qk,          // [B, n_heads, head_dim] in-place
    const float*    d_norm_w,      // [head_dim] FP32
    uint32_t        n_heads,
    uint32_t        head_dim,
    uint32_t        batch_b,
    const uint32_t* d_pos_ctx,     // [0] = pos_anchor
    float           rope_theta,
    float           eps,
    cudaStream_t    stream
);

void dflash2_write_ctx_kv_ring(
    const float* d_k_ctx,       // [T, n_kv, head_dim] post-norm/RoPE
    const float* d_v_ctx,       // [T, n_kv, head_dim]
    __half*      d_k_ring,      // [ring_size, n_kv, head_dim]
    __half*      d_v_ring,      // [ring_size, n_kv, head_dim]
    uint32_t*    d_pos_ring,    // [ring_size]
    uint32_t     n_kv,
    uint32_t     head_dim,
    uint32_t     ring_size,
    uint32_t     num_tokens,
    uint32_t     start_pos,
    cudaStream_t stream
);

void dflash2_swa_gqa_attend_batch(
    const float*    d_q_blk,       // [B, n_q, head_dim]
    const float*    d_k_blk,       // [B, n_kv, head_dim]
    const float*    d_v_blk,       // [B, n_kv, head_dim]
    const __half*   d_k_ring,      // [ring_size, n_kv, head_dim]
    const __half*   d_v_ring,      // [ring_size, n_kv, head_dim]
    const uint32_t* d_pos_ring,    // [ring_size]
    float*          d_out,         // [B, n_q, head_dim]
    uint32_t        n_q,
    uint32_t        n_kv,
    uint32_t        head_dim,
    uint32_t        batch_b,
    uint32_t        ctx_len,
    uint32_t        pos_anchor,
    uint32_t        sliding_window,
    bool            is_causal,
    cudaStream_t    stream
);

void dflash2_swa_gqa_attend_batch_dpos(
    const float*    d_q_blk,       // [B, n_q, head_dim]
    const float*    d_k_blk,       // [B, n_kv, head_dim]
    const float*    d_v_blk,       // [B, n_kv, head_dim]
    const __half*   d_k_ring,      // [ring_size, n_kv, head_dim]
    const __half*   d_v_ring,      // [ring_size, n_kv, head_dim]
    const uint32_t* d_pos_ring,    // [ring_size]
    float*          d_out,         // [B, n_q, head_dim]
    uint32_t        n_q,
    uint32_t        n_kv,
    uint32_t        head_dim,
    uint32_t        batch_b,
    const uint32_t* d_pos_ctx,     // [0] = pos_anchor, [1] = ctx_len
    uint32_t        sliding_window,
    bool            is_causal,
    cudaStream_t    stream
);

void dflash2_scatter_tap_batch(
    const float* d_branch_in,      // [N, 2048]
    float*       d_taps_out,       // [N, 10240]
    uint32_t     n_tokens,
    uint32_t     tap_idx,          // 0..4
    uint32_t     hidden_dim,       // 2048
    cudaStream_t stream
);

void dflash2_fill_block_mask_embd(
    const float* d_anchor_embd,    // [hidden_dim]
    const float* d_mask_embd,      // [hidden_dim]
    float*       d_blk_embd_out,   // [block_len, hidden_dim]
    uint32_t     hidden_dim,
    uint32_t     block_len,
    cudaStream_t stream
);

void gpu_q6k_indexed_matvec_batch(
    const void*    d_weight_q6_K,
    size_t         row_stride_bytes,
    const int32_t* d_active_ids,   // [v_active]
    const float*   d_x_batch,      // [num_slots, in_dim]
    float*         d_y_logits,     // [num_slots, v_active]
    uint32_t       in_dim,
    uint32_t       v_active,
    uint32_t       num_slots,      // 1..7
    cudaStream_t   stream
);

void dflash2_swiglu_batch(
    const float* d_gate,
    const float* d_up,
    float*       d_out,
    uint32_t     dim,
    uint32_t     batch_b,
    cudaStream_t stream
);

void dflash2_project_selector_hidden(
    const float* d_h_final_slots, // [num_slots, hidden_dim] FP32
    const float* d_hidden_proj,   // [selector_rank, hidden_dim] FP32
    float*       d_h_sel,         // [num_slots, selector_rank] FP32
    uint32_t     hidden_dim,
    uint32_t     selector_rank,
    uint32_t     num_slots,
    cudaStream_t stream
);

void dflash2_topk16_rows(
    const float*   d_logits,      // [num_rows, vocab_n]
    const int32_t* d_vocab_map,   // optional [vocab_n] -> global token ID (nullptr = identity)
    int32_t*       d_out_ids,     // [num_rows, 16]
    float*         d_out_vals,    // [num_rows, 16]
    uint32_t       vocab_n,
    uint32_t       num_rows,
    cudaStream_t   stream,
    int32_t*       d_stage_ids   = nullptr, // optional [num_rows, 64 * 16] scratch for 2-stage parallel top-16
    float*         d_stage_vals  = nullptr, // optional [num_rows, 64 * 16] scratch
    float*         d_stage_lse_m = nullptr, // optional [num_rows, 64] partial max scratch
    float*         d_stage_lse_s = nullptr, // optional [num_rows, 64] partial sum_exp scratch
    float*         d_out_row_lse = nullptr  // optional [num_rows] exact full-vocab logsumexp
);

// ---------- Standalone DFlash2 Drafter Runtime ----------

class DFlash2Drafter {
public:
    DFlash2Drafter() = default;
    ~DFlash2Drafter();

    DFlash2Drafter(const DFlash2Drafter&)            = delete;
    DFlash2Drafter& operator=(const DFlash2Drafter&) = delete;

    bool load(const std::string& bin_path, cudaStream_t stream);
    void unload() noexcept;
    void reset_state(cudaStream_t stream) noexcept;

    void ingest_context_taps(
        const float* d_taps_10240,
        uint32_t     num_tokens,
        uint32_t     start_pos,
        cudaStream_t stream
    );

    void forward_block(
        const float* d_block_embd_2048,
        uint32_t     block_len,
        uint32_t     pos_anchor,
        float*       d_out_h_final,
        float*       d_out_h_sel,
        cudaStream_t stream
    );

    void run_host_selector(
        int32_t        anchor_tok,
        uint32_t       num_slots,
        const float*   h_sel_256,
        const int32_t* cand_ids_16,
        const float*   unary_logits_16,
        int32_t*       out_tokens,
        float*         out_scores_16  = nullptr,
        float*         out_slot_probs = nullptr,
        float          temperature    = 0.0f,
        uint64_t*      rng_state      = nullptr,
        float*         out_q_probs_16 = nullptr,
        const float*   row_lse        = nullptr,
        float          top_p          = 1.0f
    ) const;

    bool run_oracle_selftest(const std::string& oracle_path, cudaStream_t stream);

    [[nodiscard]] bool                 is_loaded() const noexcept { return loaded_; }
    [[nodiscard]] const DFlash2Header& header() const noexcept { return hdr_; }
    [[nodiscard]] uint32_t             ctx_len() const noexcept { return ctx_len_; }

private:
    struct LayerPtrs {
        DFlash2Q8SoA q_proj{};
        DFlash2Q8SoA k_proj{};
        DFlash2Q8SoA v_proj{};
        DFlash2Q8SoA o_proj{};
        DFlash2Q8SoA gate_proj{};
        DFlash2Q8SoA up_proj{};
        DFlash2Q8SoA down_proj{};
        const void*  attn_conv_proj = nullptr;
        const void*  mlp_conv_proj  = nullptr;
        const float* attn_conv_base = nullptr;
        const float* mlp_conv_base  = nullptr;
        const float* input_ln       = nullptr;
        const float* post_attn_ln   = nullptr;
        const float* q_norm         = nullptr;
        const float* k_norm         = nullptr;
    };

    DFlash2Header hdr_{};
    bool          loaded_  = false;
    uint32_t      ctx_len_ = 0u;

    // Single contiguous VRAM weight slab (Q8_0 stored in aligned SoA layout)
    uint8_t* d_weight_slab_      = nullptr;
    size_t   weight_slab_bytes_  = 0u;

    // Resolved global weight pointers
    DFlash2Q8SoA d_fc_w_{};
    const float* d_hidden_norm_   = nullptr;
    const float* d_final_norm_    = nullptr;
    const float* d_sel_hproj_     = nullptr;
    std::vector<LayerPtrs> layers_;

    // Host-RAM BF16 selector codebooks (0 MiB VRAM)
    std::vector<uint16_t> h_pred_cb_;
    std::vector<uint16_t> h_succ_cb_;

    // 5-layer SWA-2048 FP16 KV ring buffers
    std::vector<__half*>   d_k_rings_;
    std::vector<__half*>   d_v_rings_;
    std::vector<uint32_t*> d_pos_rings_;
    size_t                 kv_ring_bytes_ = 0u;

    // Reusable FP32 scratch buffers (sized for max_b = block_size = 8)
    float* d_ctx_feat_   = nullptr; // [8, 2048]
    float* d_res_        = nullptr; // [8, 2048]
    float* d_x_norm_     = nullptr; // [8, 2048]
    float* d_conv_coeff_ = nullptr; // [8, 512]
    float* d_x_prep_     = nullptr; // [8, 2048]
    float* d_q_          = nullptr; // [8, 2048]
    float* d_k_          = nullptr; // [8, 256]
    float* d_v_          = nullptr; // [8, 256]
    float* d_attn_out_   = nullptr; // [8, 2048]
    float* d_proj_out_   = nullptr; // [8, 2048]
    float* d_gate_       = nullptr; // [8, 6144]
    float* d_up_         = nullptr; // [8, 6144]
    float*              d_swiglu_        = nullptr; // [8, 6144]
    __half*             d_x_fp16_        = nullptr; // [8, max(10240, 6144)] FP16 activation scratch
    float*              d_h_final_g_     = nullptr; // [8, 2048] persistent graph output
    float*          d_h_sel_g_       = nullptr; // [7, 256]  persistent graph output
    uint32_t*       d_pos_ctx_       = nullptr; // [2] = { pos_anchor, ctx_len }
    cudaGraphExec_t block_graph_     = nullptr;
    uint32_t        block_graph_len_ = 0u;
    size_t          scratch_bytes_   = 0u;
};

} // namespace qwen4
