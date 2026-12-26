#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <ggml.h>

#include <cstddef>
#include <cstdint>

namespace qwen4 {

constexpr uint32_t kMaxGpuTopK = 64;

// Strike E4.3: Invariant 16-byte device tree descriptor for lossless 2-branch speculative tree
// inside existing W = 1..6 CUDA Graphs.
struct VerifyTreeMeta {
    uint8_t depth[6];         // Linear: {0,1,2,3,4,5} | 2-Branch: depth 1 for b1, depth 2 for b2
    uint8_t ancestor_mask[6]; // Linear: (1<<(t+1))-1  | Branch B: b1 -> (1<<0)|(1<<b1), b2 -> (1<<0)|(1<<b1)|(1<<b2)
    int32_t branch_b_idx;     // 0 = linear chain (disabled) | first Branch B slot index
    int32_t branch_b_len;     // 0 = disabled | 1 or 2 tokens in Branch B starting at branch_b_idx
};

// Strike E5.1: 16B-aligned SoA Q8_1 activation buffer (replaces 36-byte AoS BlockQ8_1 to avoid misaligned int2/int4 loads).
struct Q8_1SoA {
    int8_t* qs = nullptr; // [batch_n * in_dim], 256B-aligned from cudaMalloc (every row/32B block is 16B-aligned)
    float*  d  = nullptr; // [batch_n * (in_dim / 32)], 4B-aligned
};

void gpu_matvec(
    const void*  d_weight,
    ggml_type    wtype,
    const float* d_x,
    float*       d_y,
    uint32_t     in_dim,
    uint32_t     out_dim,
    float        scale,
    bool         accumulate,
    cudaStream_t stream
);

void gpu_matvec_batch(
    const void*  d_weight,
    ggml_type    wtype,
    const float* d_x_batch,
    float*       d_y_batch,
    uint32_t     in_dim,
    uint32_t     out_dim,
    uint32_t     batch_n,
    float        scale,
    bool         accumulate,
    cudaStream_t stream,
    uint32_t     in_stride = 0
);

void gpu_matvec_q4_K_indexed(
    const void*    d_exps_base,
    size_t         expert_stride_bytes,
    const int32_t* d_topk_idx,
    const float*   d_topk_wt,
    uint32_t       k_slot,
    const float*   d_x,
    float*         d_y,
    uint32_t       in_dim,
    uint32_t       out_dim,
    bool           accumulate,
    cudaStream_t   stream
);

void gpu_mtp_concat_eh(
    const float* d_e_norm_2048,
    const float* d_h_norm_8192,
    float*       d_eh_4x4096,
    uint32_t     hidden_dim,
    bool         swap_eh,
    cudaStream_t stream
);

void gpu_vec_add_inplace(
    float*       d_dst,
    const float* d_src,
    uint32_t     count,
    cudaStream_t stream
);

void gpu_embed_lookup(
    const void*  d_embd_table,
    ggml_type    etype,
    int32_t      token_id,
    uint32_t     hidden_dim,
    float*       d_out,
    cudaStream_t stream
);

void gpu_hc_init_streams(
    const float* d_hidden,
    float*       d_streams_4x,
    uint32_t     hidden_dim,
    cudaStream_t stream
);

void gpu_grouped_rmsnorm(
    const float* d_x,
    const float* d_weight,
    float*       d_out,
    uint32_t     stream_dim,
    uint32_t     n_streams,
    float        eps,
    cudaStream_t stream
);

void gpu_silu_inplace(
    float*       d_x,
    uint32_t     dim,
    cudaStream_t stream
);

void gpu_hc_gated_mix(
    const float* d_xn_4x,
    const float* d_hc_up_4x,
    float*       d_branch_in,
    uint32_t     hidden_dim,
    float        mix_scale,
    cudaStream_t stream
);

void gpu_hc_post_scatter(
    float*       d_streams_4x,
    const float* d_branch_out,
    const float* d_inject_raw_4,
    uint32_t     hidden_dim,
    float        inject_scale,
    cudaStream_t stream
);

void gpu_ple_gate(
    const float* d_q_norm_4x,
    const float* d_k_norm_4x,
    const float* d_v_hidden,
    float*       d_gated_4x,
    uint32_t     hidden_dim,
    bool         sqrt_signed_gate,
    cudaStream_t stream
);

void gpu_ple_dilated_conv_add(
    const float* d_gated_4x,
    const float* d_gated_norm_4x,
    const half*  d_conv_w_f16,
    float*       d_conv_ring_10x,
    float*       d_streams_4x_inout,
    uint32_t     hc_dim,
    uint32_t     pos,
    bool         disable_conv,
    bool         rev_conv,
    cudaStream_t stream
);

void gpu_swiglu_inplace(
    float*       d_gate_inout,
    const float* d_up,
    uint32_t     dim,
    cudaStream_t stream
);

void gpu_scale_by_sigmoid_scalar(
    float*       d_vec,
    const float* d_gate_scalar,
    uint32_t     dim,
    cudaStream_t stream
);

void gpu_router_topk_softmax(
    const float* d_logits,
    uint32_t     num_experts,
    uint32_t     top_k,
    int32_t*     d_out_indices,
    float*       d_out_weights,
    bool         norm_topk_prob,
    cudaStream_t stream
);

void gpu_deltanet_step(
    const float* d_qkv_gate_12288,
    const float* d_beta_alpha_64,
    const float* d_conv_weight,
    const float* d_ssm_a_32,
    const float* d_ssm_dt_bias_32,
    const float* d_ssm_norm_128,
    float*       d_conv_state,
    float*       d_ssm_state,
    float*       d_qkv_conv_tmp,
    float*       d_out_4096,
    float        eps,
    bool         tiled_qk,
    bool         use_sigmoid_gate,
    bool         swap_ba,
    bool         rev_conv,
    cudaStream_t stream
);

void gpu_qsa_decode_step(
    const float* d_q_and_gate_8192,
    const float* d_k_512,
    const float* d_v_512,
    const float* d_q_norm_256,
    const float* d_k_norm_256,
    half*        d_k_cache,
    half*        d_v_cache,
    float*       d_q_tmp_4096,
    float*       d_out_4096,
    uint32_t     pos,
    uint32_t     max_seq,
    uint32_t     rope_dim,
    float        rope_freq_base,
    float        eps,
    bool         rope_interleaved,
    bool         kv_mod,
    cudaStream_t stream
);

void gpu_argmax(
    const float* d_logits,
    uint32_t     vocab_size,
    int32_t*     d_out_token_id,
    cudaStream_t stream
);

void gpu_topk_logits(
    const float* d_logits,
    uint32_t     vocab_size,
    uint32_t     k,
    float*       d_stage_vals,
    int32_t*     d_stage_ids,
    float*       d_out_vals,
    int32_t*     d_out_ids,
    cudaStream_t stream
);

// Strike E3.6: Exact 2-stage batched GPU top-k logit extraction (grid=(64, N) + (1, N))
void gpu_topk_logits_batch(
    const float* d_logits,      // [batch_n, vocab_size]
    uint32_t     batch_n,
    uint32_t     vocab_size,
    uint32_t     k,             // 1..kMaxGpuTopK (64)
    float*       d_stage_vals,  // [batch_n, 64 * k]
    int32_t*     d_stage_ids,   // [batch_n, 64 * k]
    float*       d_out_vals,    // [batch_n, k]
    int32_t*     d_out_ids,     // [batch_n, k]
    cudaStream_t stream
);

void gpu_init_iq3s_grid();

void gpu_gather_rows(
    const float* d_src,
    float*       d_dst,
    uint32_t     dim,
    uint32_t     m,
    uint32_t     t0,
    uint32_t     t1,
    uint32_t     t2,
    uint32_t     t3,
    cudaStream_t stream
);

void gpu_scatter_weighted_add(
    const float* d_src,
    float*       d_dst,
    uint32_t     dim,
    uint32_t     m,
    uint32_t     t0,
    uint32_t     t1,
    uint32_t     t2,
    uint32_t     t3,
    float        w0,
    float        w1,
    float        w2,
    float        w3,
    cudaStream_t stream
);

void gpu_grouped_rmsnorm_batch(
    const float* d_x,
    const float* d_weight,
    float*       d_out,
    uint32_t     stream_dim,
    uint32_t     n_streams,
    uint32_t     batch_n,
    float        eps,
    cudaStream_t stream
);

void gpu_silu_inplace_strided_batch(
    float*       d_x,
    uint32_t     dim,
    uint32_t     stride,
    uint32_t     batch_n,
    cudaStream_t stream
);

void gpu_hc_gated_mix_batch(
    const float* d_xn_4x,
    const float* d_hc_up_4x,
    float*       d_branch_in,
    uint32_t     hidden_dim,
    uint32_t     batch_n,
    float        mix_scale,
    cudaStream_t stream
);

void gpu_hc_post_scatter_batch(
    float*       d_streams_4x,
    const float* d_branch_out,
    const float* d_hc_down_strided,
    uint32_t     hidden_dim,
    uint32_t     inj_stride,
    uint32_t     inj_offset,
    uint32_t     batch_n,
    float        inject_scale,
    cudaStream_t stream
);

void gpu_hc_post_scatter_moe_batch(
    float*       d_streams_4x,
    const float* d_cpu_out,
    const float* d_gpu_moe_out,
    const float* d_hc_down_strided,
    uint32_t     hidden_dim,
    uint32_t     inj_stride,
    uint32_t     inj_offset,
    uint32_t     batch_n,
    float        inject_scale,
    cudaStream_t stream
);

void gpu_scale_by_sigmoid_scalar_batch(
    float*       d_vec,
    const float* d_gate_scalars,
    uint32_t     dim,
    uint32_t     batch_n,
    cudaStream_t stream
);

void gpu_stage_moe_batch(
    const float*   d_hidden_in,
    const int32_t* d_topk_idx,
    const float*   d_topk_wt,
    float*         d_mapped_hidden,
    int32_t*       d_mapped_idx,
    float*         d_mapped_wt,
    uint32_t       total_hidden,
    uint32_t       total_topk,
    cudaStream_t   stream
);

// System 0: Zero-extra-VRAM RTX 4050 read bandwidth probe (returns GB/s).
double gpu_probe_read_bandwidth_gbs(
    const void*  d_buf,
    size_t       n_bytes,
    cudaStream_t stream
);

// System 1A: Fused 8-expert blk.40 MTP MoE (replaces 32 sequential launches with 2)
void gpu_mtp_moe_q4_K_fused(
    const void*    d_gate_exps,
    const void*    d_up_exps,
    const void*    d_down_exps,
    size_t         gate_stride_bytes,
    size_t         up_stride_bytes,
    size_t         down_stride_bytes,
    const int32_t* d_topk_idx,
    const float*   d_topk_wt,
    const float*   d_x,
    float*         d_swiglu_scratch, // [top_k * ffn_dim] (reuses d_attn_tmp_4096_)
    float*         d_y_accum,
    uint32_t       hidden_dim,
    uint32_t       ffn_dim,
    uint32_t       top_k,
    cudaStream_t   stream
);

// Fixed 256-expert, top-8 path. Host outputs become readable at the stage event.
void gpu_router_top8_stage_batch(
    const float* logits, const float* hidden, uint32_t hidden_dim, uint32_t batch_n,
    int32_t* ids, float* weights, float* mapped_hidden, int32_t* mapped_ids,
    float* mapped_weights, bool norm_topk_prob, cudaStream_t stream
);

void gpu_router_topk_softmax_batch(
    const float* d_logits_batch,
    uint32_t     num_experts,
    uint32_t     top_k,
    uint32_t     batch_n,
    int32_t*     d_out_indices_batch,
    float*       d_out_weights_batch,
    bool         norm_topk_prob,
    cudaStream_t stream
);

void gpu_argmax_batch(
    const float* d_logits_batch,
    uint32_t     vocab_size,
    uint32_t     batch_n,
    int32_t*     d_out_tokens,
    cudaStream_t stream
);

// System 1B: Conv1d-only helper + fused register-resident multi-token DeltaNet recurrence
void gpu_deltanet_conv_only(
    const float* d_qkv_gate_12288,
    const float* d_conv_weight,
    float*       d_conv_state,
    float*       d_qkv_conv_out_8192,
    bool         rev_conv,
    cudaStream_t stream
);

// Captured by value in the rollback graph. No per-step pointer upload.
struct DeltaNetReplayPlan {
    static constexpr uint32_t capacity = 40;
    struct Layer {
        const float *pre_conv, *pre_ssm, *qkv, *ba, *conv_w, *a, *dt_bias;
        float *conv, *ssm;
    } layers[capacity];
    uint32_t count;
};
void gpu_deltanet_replay(const DeltaNetReplayPlan& plan, uint32_t kept, float eps,
                         bool rev_conv, bool tiled_qk, bool swap_ba, cudaStream_t stream);

void gpu_deltanet_recurrence_batch(
    const float* d_qkv_conv_batch,
    const float* d_qkv_gate_batch,
    const float* d_beta_alpha_batch,
    const float* d_ssm_a_32,
    const float* d_ssm_dt_bias_32,
    const float* d_ssm_norm_128,
    float*       d_ssm_state,
    float*       d_out_batch,
    float*       d_snap0_ssm,
    float*       d_snap1_ssm,
    float*       d_snap2_ssm,
    uint32_t     batch_n,
    float        eps,
    bool         tiled_qk,
    bool         use_sigmoid_gate,
    bool         swap_ba,
    cudaStream_t stream,
    float*       d_snap3_ssm = nullptr,
    float*       d_snap4_ssm = nullptr,
    float*       d_snap5_ssm = nullptr,
    float*       d_snap6_ssm = nullptr
);

// Phase 1C: In-place indexed Q6_K matvec for compact draft vocab + dynamic context rows
void gpu_matvec_q6_K_indexed_rows(
    const void*    d_weight_q6_K,
    size_t         row_stride_bytes,
    const int32_t* d_row_ids,
    const float*   d_x,
    float*         d_y,
    uint32_t       in_dim,
    uint32_t       n_rows,
    cudaStream_t   stream
);

// Strike #1B: Graph-capturable 2-kernel fused static hot MoE (IQ3_S gate/up + Q4_K down)
// Reads d_topk_idx / d_topk_wt directly on device, skips cold slots (d_layer_hot_slot[eid] < 0),
// and deterministically accumulates weighted outputs into d_gpu_moe_out_inout (on top of shexp).
void gpu_static_hot_moe_iq3s_q4k_fused(
    const void*    d_hot_gate_iq3s,
    const void*    d_hot_up_iq3s,
    const void*    d_hot_down_q4k,
    size_t         gate_expert_bytes,
    size_t         up_expert_bytes,
    size_t         down_expert_bytes,
    const int32_t* d_layer_hot_slot_256,
    const int32_t* d_topk_idx,          // [batch_n * top_k]
    const float*   d_topk_wt,           // [batch_n * top_k]
    const float*   d_branch_in,         // [batch_n * hidden_dim]
    float*         d_swiglu_tmp,        // [batch_n * top_k * ffn_dim]
    float*         d_gpu_moe_out_inout, // [batch_n * hidden_dim] (accumulates += onto shexp)
    uint32_t       hidden_dim,          // 2048
    uint32_t       ffn_dim,             // 512
    uint32_t       top_k,               // 8
    uint32_t       batch_n,             // 1..6
    cudaStream_t   stream
);

// Strike E3.5: Graph-capturable 2-kernel fused static hot MoE (IQ4_XS gate/up + Q4_K down) for blk.24..39
void gpu_static_hot_moe_iq4xs_q4k_fused(
    const void*    d_hot_gate_iq4xs,
    const void*    d_hot_up_iq4xs,
    const void*    d_hot_down_q4k,
    size_t         gate_expert_bytes,
    size_t         up_expert_bytes,
    size_t         down_expert_bytes,
    const int32_t* d_layer_hot_slot_256,
    const int32_t* d_topk_idx,          // [batch_n * top_k]
    const float*   d_topk_wt,           // [batch_n * top_k]
    const float*   d_branch_in,         // [batch_n * hidden_dim]
    float*         d_swiglu_tmp,        // [batch_n * top_k * ffn_dim]
    float*         d_gpu_moe_out_inout, // [batch_n * hidden_dim] (accumulates += onto shexp)
    uint32_t       hidden_dim,          // 2048
    uint32_t       ffn_dim,             // 512
    uint32_t       top_k,               // 8
    uint32_t       batch_n,             // 1..6
    cudaStream_t   stream
);

// Strike #2: Fused HC up + SiLU + gated mix (replaces 3-kernel chain)
void gpu_hc_up_gated_mix_batch(
    const void*  d_hc_up_weight,
    ggml_type    wtype,
    const float* d_hc_norm_4x,       // [batch_n * hc_count * hidden_dim]
    const float* d_hc_down_strided,  // [batch_n * down_stride], first 256 floats pre-SiLU
    float*       d_branch_in_out,    // [batch_n * hidden_dim]
    uint32_t     hidden_dim,         // 2048
    uint32_t     hc_count,           // 4
    uint32_t     down_stride,        // 260 (or 256 for output HC)
    uint32_t     batch_n,            // 1..4
    float        mix_scale,
    cudaStream_t stream
);

// Strike #2: Fused shared-expert gate + up + SwiGLU (replaces 3-kernel chain)
void gpu_fused_gate_up_swiglu_batch(
    const void*  d_gate_w, ggml_type gtype,
    const void*  d_up_w,   ggml_type utype,
    const float* d_x_batch,      // [batch_n * in_dim]
    float*       d_swiglu_out,   // [batch_n * out_dim]
    uint32_t     in_dim,         // 2048
    uint32_t     out_dim,        // 512
    uint32_t     batch_n,        // 1..4
    cudaStream_t stream
);

// Strike #2: Graphed QSA decode batch reading start_pos from a 4-byte device pointer
void gpu_qsa_decode_batch_dpos(
    const float*          d_q_and_gate_batch, // [batch_n * 8192]
    const float*          d_k_batch,          // [batch_n * 512]
    const float*          d_v_batch,          // [batch_n * 512]
    const float*          d_q_norm_256,
    const float*          d_k_norm_256,
    half*                 d_k_cache,
    half*                 d_v_cache,
    float*                d_q_tmp_4096,       // scratch [4096]
    float*                d_out_batch,        // [batch_n * 4096]
    const uint32_t*       d_start_pos,        // 4-byte device pointer holding start_pos
    uint32_t              batch_n,            // 1..6
    uint32_t              max_seq,
    uint32_t              rope_dim,
    float                 rope_freq_base,
    float                 eps,
    bool                  rope_interleaved,
    bool                  kv_mod,
    cudaStream_t          stream,
    const VerifyTreeMeta* d_tree_meta = nullptr
);

// Strike E4.1: Fused HC down (Q8_0 SoA) + SiLU(0..255) (keeps 256..259 raw for post_scatter)
// and zero-redundant-expf HC up + gated mix.
void gpu_hc_down_silu_batch(
    const void*  d_hc_down_weight,
    ggml_type    wtype,
    const float* d_hc_norm_4x,       // [batch_n * hc_count * hidden_dim]
    float*       d_hc_down_out,      // [batch_n * out_dim] (0..255 SiLU'd, 256.. raw)
    uint32_t     in_dim,             // 8192
    uint32_t     out_dim,            // 260 or 256
    uint32_t     batch_n,            // 1..6
    float        down_scale,
    cudaStream_t stream
);

void gpu_hc_up_gated_mix_presilu_batch(
    const void*  d_hc_up_weight,
    ggml_type    wtype,
    const float* d_hc_norm_4x,
    const float* d_hc_down_silued,   // first 256 floats already SiLU'd
    float*       d_branch_in_out,
    uint32_t     hidden_dim,
    uint32_t     hc_count,
    uint32_t     down_stride,
    uint32_t     batch_n,
    float        mix_scale,
    cudaStream_t stream,
    Q8_1SoA      d_branch_in_q8_out = {} // optional SoA Q8_1 emission (16B-aligned qs + float d)
);

void gpu_quantize_q8_1_batch(const float* input, Q8_1SoA output, uint32_t hidden, uint32_t n, cudaStream_t stream);

void gpu_matvec_q8_0_soa_dp4a_batch(
    const void*  d_weight_soa,
    Q8_1SoA      d_x_q8,
    float*       d_y_batch,
    uint32_t     in_dim,
    uint32_t     out_dim,
    uint32_t     batch_n,
    float        scale,
    bool         accumulate,
    cudaStream_t stream,
    uint32_t     warps = 4
);

// Strike E4.1: Vectorized uint16_t + float2 32-lane warp-per-row indexed Q6_K matvec (B=1..6)
void gpu_matvec_q6_K_indexed_rows_vec(
    const void*    d_weight_q6_K,
    size_t         row_stride_bytes,
    const int32_t* d_row_ids,
    const float*   d_x,
    float*         d_y,
    uint32_t       in_dim,
    uint32_t       n_rows,
    cudaStream_t   stream
);

void gpu_q6k_indexed_matvec_batch_vec(
    const void*    d_weight_q6_K,
    size_t         row_stride_bytes,
    const int32_t* d_row_ids,
    const float*   d_x_batch,
    float*         d_y_batch,
    uint32_t       in_dim,
    uint32_t       n_rows,
    uint32_t       batch_n,
    cudaStream_t   stream
);

// Strike E4.2: Basalt-Ada k8v4 quantized QSA KV cache (block-32 symmetric INT8 K + INT4 V)
void gpu_qsa_decode_step_k8v4(
    const float* d_q_and_gate_8192,
    const float* d_k_512,
    const float* d_v_512,
    const float* d_q_norm_256,
    const float* d_k_norm_256,
    int8_t*      d_k8_q,
    half*        d_k8_s,
    uint8_t*     d_v4_q,
    half*        d_v4_s,
    float*       d_q_tmp_4096,
    float*       d_out_4096,
    uint32_t     pos,
    uint32_t     max_seq,
    uint32_t     rope_dim,
    float        rope_freq_base,
    float        eps,
    bool         rope_interleaved,
    bool         kv_mod,
    cudaStream_t stream
);

void gpu_qsa_decode_batch_dpos_k8v4(
    const float*          d_q_and_gate_batch,
    const float*          d_k_batch,
    const float*          d_v_batch,
    const float*          d_q_norm_256,
    const float*          d_k_norm_256,
    int8_t*               d_k8_q,
    half*                 d_k8_s,
    uint8_t*              d_v4_q,
    half*                 d_v4_s,
    float*                d_q_tmp_4096,
    float*                d_out_batch,
    const uint32_t*       d_start_pos,
    uint32_t              batch_n,
    uint32_t              max_seq,
    uint32_t              rope_dim,
    float                 rope_freq_base,
    float                 eps,
    bool                  rope_interleaved,
    bool                  kv_mod,
    cudaStream_t          stream,
    const VerifyTreeMeta* d_tree_meta = nullptr
);

// Strike E4.3: Copy 1 KV slot (src_pos -> dst_pos) when Branch B is accepted
void gpu_qsa_copy_kv_slot_fp16(
    half* d_k_cache, half* d_v_cache,
    uint32_t src_pos, uint32_t dst_pos, cudaStream_t stream
);

void gpu_qsa_copy_kv_slot_k8v4(
    int8_t* d_k8_q, half* d_k8_s, uint8_t* d_v4_q, half* d_v4_s,
    uint32_t src_pos, uint32_t dst_pos, cudaStream_t stream
);

// Strike E4.3: Tree-aware DeltaNet conv1d + recurrence batch kernels (branch_b_idx==0 -> exact linear chain)
void gpu_deltanet_conv_tree_batch(
    const float*          d_qkv_gate_batch,
    const float*          d_conv_weight,
    float*                d_conv_state,
    float*                d_node0_conv_scratch,
    float*                d_qkv_conv_out_batch,
    uint32_t              batch_n,
    bool                  rev_conv,
    const VerifyTreeMeta* d_tree_meta,
    cudaStream_t          stream,
    float*                d_replay_qkv = nullptr
);

void gpu_deltanet_recurrence_tree_batch(
    const float*          d_qkv_conv_batch,
    const float*          d_qkv_gate_batch,
    const float*          d_beta_alpha_batch,
    const float*          d_ssm_a_32,
    const float*          d_ssm_dt_bias_32,
    const float*          d_ssm_norm_128,
    float*                d_ssm_state,
    float*                d_node0_ssm_scratch,
    float*                d_out_batch,
    uint32_t              batch_n,
    float                 eps,
    bool                  tiled_qk,
    bool                  use_sigmoid_gate,
    bool                  swap_ba,
    const VerifyTreeMeta* d_tree_meta,
    cudaStream_t          stream
);

// Strike #2: Reference Q8_0 / Q6_K launchers for startup self-tests
void gpu_selftest_q8_0_ref_batch(
    const void* d_weight, const float* d_x, float* d_y,
    uint32_t in_dim, uint32_t out_dim, uint32_t batch_n, float scale, cudaStream_t stream
);
void gpu_selftest_q6_K_ref_batch(
    const void* d_weight, const float* d_x, float* d_y,
    uint32_t in_dim, uint32_t out_dim, uint32_t batch_n, float scale, cudaStream_t stream
);

} // namespace qwen4