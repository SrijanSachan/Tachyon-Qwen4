#include "qwen4_model.hpp"
#include "gpu_ops.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>

namespace qwen4 {

namespace {

void check_cuda_m(cudaError_t err, const char* ctx) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error [") + ctx + "]: " + cudaGetErrorString(err));
    }
}

template <typename T>
void alloc_dev(T*& ptr, size_t count, const char* tag) {
    check_cuda_m(cudaMalloc(&ptr, count * sizeof(T)), tag);
}

template <typename T>
void free_dev(T*& ptr) noexcept {
    if (ptr) { cudaFree(ptr); ptr = nullptr; }
}

template <typename T>
void alloc_pinned(T*& ptr, size_t count, const char* tag) {
    check_cuda_m(cudaHostAlloc(&ptr, count * sizeof(T), cudaHostAllocDefault), tag);
}

template <typename T>
void free_pinned(T*& ptr) noexcept {
    if (ptr) { cudaFreeHost(ptr); ptr = nullptr; }
}

template <typename T>
void alloc_mapped(T*& h_ptr, T*& d_ptr, size_t count, const char* tag) {
    check_cuda_m(cudaHostAlloc(&h_ptr, count * sizeof(T), cudaHostAllocMapped), tag);
    check_cuda_m(cudaHostGetDevicePointer(&d_ptr, h_ptr, 0), tag);
}

template <typename Fn>
void capture_or_launch(cudaGraphExec_t& exec, cudaStream_t st, Fn&& fn) {
    if (!exec) {
        cudaGraph_t graph = nullptr;
        check_cuda_m(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin graph capture");
        fn();
        check_cuda_m(cudaStreamEndCapture(st, &graph), "end graph capture");
        check_cuda_m(cudaGraphInstantiateWithFlags(&exec, graph, 0), "instantiate graph");
        check_cuda_m(cudaGraphDestroy(graph), "destroy graph template");
    }
    check_cuda_m(cudaGraphLaunch(exec, st), "launch graph");
}

bool read_u64_arr(const gguf_context* ctx, const char* key, uint64_t* dst, size_t count) {
    if (!ctx) return false;
    const int64_t kid = gguf_find_key(ctx, key);
    if (kid < 0 || gguf_get_kv_type(ctx, kid) != GGUF_TYPE_ARRAY) return false;
    if (gguf_get_arr_n(ctx, kid) < count) return false;

    const void*     raw = gguf_get_arr_data(ctx, kid);
    const gguf_type at  = gguf_get_arr_type(ctx, kid);
    for (size_t i = 0; i < count; ++i) {
        if (at == GGUF_TYPE_UINT64)      dst[i] = static_cast<const uint64_t*>(raw)[i];
        else if (at == GGUF_TYPE_INT64)  dst[i] = static_cast<uint64_t>(static_cast<const int64_t*>(raw)[i]);
        else if (at == GGUF_TYPE_UINT32) dst[i] = static_cast<const uint32_t*>(raw)[i];
        else if (at == GGUF_TYPE_INT32)  dst[i] = static_cast<uint64_t>(static_cast<const int32_t*>(raw)[i]);
        else return false;
    }
    return true;
}

} // namespace

const TensorDescriptor* Qwen4Model::require_tensor(const TierLoader& loader, const std::string& name) {
    const auto* t = loader.find_tensor(name);
    if (!t || !t->data) throw std::runtime_error("Missing required Qwen4 tensor: " + name);
    return t;
}

Qwen4Model::Qwen4Model(const TierLoader& loader, PhysicalCorePool& pool, const ModelConfig& cfg)
    : cfg_(cfg),
      moe_(pool, cfg.hidden_dim, cfg.ffn_dim, cfg.top_k),
      hot_arena_(cfg.hot_cache_vram_bytes, cfg.hidden_dim, cfg.ffn_dim),
      ngram_prefetcher_(loader.get_ngram_table_view()) {
    check_cuda_m(cudaStreamCreate(&stream_), "cudaStreamCreate Qwen4Model");
    check_cuda_m(cudaEventCreateWithFlags(&batch_stage_event_, cudaEventDisableTiming), "cudaEventCreate batch_stage");
    check_cuda_m(cudaStreamCreateWithFlags(&snap_stream_, cudaStreamNonBlocking), "cudaStreamCreate snap_stream");
    check_cuda_m(cudaEventCreateWithFlags(&snap_start_event_, cudaEventDisableTiming), "cudaEventCreate snap_start");
    check_cuda_m(cudaEventCreateWithFlags(&snap_done_event_,  cudaEventDisableTiming), "cudaEventCreate snap_done");

    gpu_init_iq3s_grid();
    hot_cache_enabled_ = (hot_arena_.capacity_experts() > 0);

    token_embd_     = require_tensor(loader, "token_embd.weight");
    output_hc_norm_ = require_tensor(loader, "output_hc_norm.weight");
    output_hc_down_ = require_tensor(loader, "output_hc_down.weight");
    output_hc_up_   = require_tensor(loader, "output_hc_up.weight");
    output_weight_  = require_tensor(loader, "output.weight");

    cfg_.vocab_size = static_cast<uint32_t>(output_weight_->ne[1]);
    h_logits_.resize(cfg_.vocab_size, 0.0f);

    const gguf_context* gctx = loader.primary_gguf_ctx();
    if (gctx) {
        const int64_t eos_k = gguf_find_key(gctx, "qwen4exp.ple.eos_token_id");
        if (eos_k >= 0) {
            ple_eos_id_ = (gguf_get_kv_type(gctx, eos_k) == GGUF_TYPE_UINT32)
                              ? static_cast<int32_t>(gguf_get_val_u32(gctx, eos_k))
                              : gguf_get_val_i32(gctx, eos_k);
        }
    }

    ple_key_        = loader.find_tensor("blk.1.ple_key.weight");
    ple_value_      = loader.find_tensor("blk.1.ple_value.weight");
    ple_norm_query_ = loader.find_tensor("blk.1.ple_norm_query.weight");
    ple_norm_key_   = loader.find_tensor("blk.1.ple_norm_key.weight");
    ple_norm_conv_  = loader.find_tensor("blk.1.ple_norm_conv.weight");
    ple_conv1d_     = loader.find_tensor("blk.1.ple_conv1d.weight");

    const bool has_mult   = read_u64_arr(gctx, "qwen4exp.ple.layer_multipliers", ple_mult_.data(), 3);
    const bool has_vocab  = read_u64_arr(gctx, "qwen4exp.ple.head_vocab_sizes",  ple_head_vocab_.data(), 16);
    const bool has_offset = read_u64_arr(gctx, "qwen4exp.ple.head_offsets",      ple_head_offset_.data(), 16);

    ple_assets_ok_ = ngram_prefetcher_.valid() &&
                     ple_key_ && ple_value_ && ple_norm_query_ && ple_norm_key_ &&
                     ple_norm_conv_ && ple_conv1d_ && has_mult && has_vocab && has_offset;

    const uint32_t H      = cfg_.hidden_dim;
    const uint32_t hc_dim = cfg_.hc_count * H;

    if (ple_assets_ok_) {
        alloc_pinned(h_ple_embd_pinned_, kMaxVerifyBatch * H, "h_ple_embd_pinned");
        alloc_dev(d_ple_embd_,      H,           "d_ple_embd");
        alloc_dev(d_ple_k_8192_,    hc_dim,      "d_ple_k_8192");
        alloc_dev(d_ple_v_2048_,    H,           "d_ple_v_2048");
        alloc_dev(d_ple_q_norm_,    hc_dim,      "d_ple_q_norm");
        alloc_dev(d_ple_k_norm_,    hc_dim,      "d_ple_k_norm");
        alloc_dev(d_ple_gated_,     hc_dim,      "d_ple_gated");
        alloc_dev(d_ple_conv_in_,   hc_dim,      "d_ple_conv_in");
        alloc_dev(d_ple_conv_ring_, 10 * hc_dim, "d_ple_conv_ring");
        alloc_dev(d_ple_ring_tmp_,  10 * hc_dim, "d_ple_ring_tmp");
    }

    layers_.resize(cfg_.num_layers);
    d_conv_states_.assign(cfg_.num_layers, nullptr);
    d_ssm_states_.assign(cfg_.num_layers, nullptr);
    d_k_caches_.assign(cfg_.num_layers, nullptr);
    d_v_caches_.assign(cfg_.num_layers, nullptr);
    d_k8_q_.assign(cfg_.num_layers, nullptr);
    d_k8_s_.assign(cfg_.num_layers, nullptr);
    d_v4_q_.assign(cfg_.num_layers, nullptr);
    d_v4_s_.assign(cfg_.num_layers, nullptr);
    size_t qsa_layer_count = 0u;
    size_t qsa_kv_bytes    = 0u;

    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        LayerWeights& lw = layers_[l];
        const std::string p = "blk." + std::to_string(l) + ".";
        lw.is_qsa = ((l + 1) % cfg_.full_attn_interval) == 0;

        lw.hc_attn_norm        = require_tensor(loader, p + "hc_attn_norm.weight");
        lw.hc_attn_down_inject = require_tensor(loader, p + "hc_attn_down_inject.weight");
        lw.hc_attn_up          = require_tensor(loader, p + "hc_attn_up.weight");
        lw.hc_ffn_norm         = require_tensor(loader, p + "hc_ffn_norm.weight");
        lw.hc_ffn_down_inject  = require_tensor(loader, p + "hc_ffn_down_inject.weight");
        lw.hc_ffn_up           = require_tensor(loader, p + "hc_ffn_up.weight");

        if (lw.is_qsa) {
            lw.attn_q      = require_tensor(loader, p + "attn_q.weight");
            lw.attn_k      = require_tensor(loader, p + "attn_k.weight");
            lw.attn_v      = require_tensor(loader, p + "attn_v.weight");
            lw.attn_q_norm = require_tensor(loader, p + "attn_q_norm.weight");
            lw.attn_k_norm = require_tensor(loader, p + "attn_k_norm.weight");
            lw.attn_output = require_tensor(loader, p + "attn_output.weight");

            ++qsa_layer_count;
            if (cfg_.kv_mode == KvCacheMode::K8V4) {
                const size_t k_q_n = static_cast<size_t>(cfg_.max_seq_len) * 2u * 256u;
                const size_t k_s_n = static_cast<size_t>(cfg_.max_seq_len) * 2u * 8u;
                const size_t v_q_n = static_cast<size_t>(cfg_.max_seq_len) * 2u * 128u;
                const size_t v_s_n = static_cast<size_t>(cfg_.max_seq_len) * 2u * 8u;
                alloc_dev(d_k8_q_[l], k_q_n, "d_k8_q");
                alloc_dev(d_k8_s_[l], k_s_n, "d_k8_s");
                alloc_dev(d_v4_q_[l], v_q_n, "d_v4_q");
                alloc_dev(d_v4_s_[l], v_s_n, "d_v4_s");
                qsa_kv_bytes += k_q_n * sizeof(int8_t) + k_s_n * sizeof(half)
                              + v_q_n * sizeof(uint8_t) + v_s_n * sizeof(half);
            } else {
                const size_t kv_n = static_cast<size_t>(cfg_.max_seq_len) * 2u * 256u;
                alloc_dev(d_k_caches_[l], kv_n, "d_k_cache");
                alloc_dev(d_v_caches_[l], kv_n, "d_v_cache");
                qsa_kv_bytes += 2u * kv_n * sizeof(half);
            }
        } else {
            lw.attn_qkv_gate  = require_tensor(loader, p + "attn_qkv_gate.weight");
            lw.ssm_conv1d     = require_tensor(loader, p + "ssm_conv1d.weight");
            lw.ssm_beta_alpha = require_tensor(loader, p + "ssm_beta_alpha.weight");
            lw.ssm_a          = require_tensor(loader, p + "ssm_a");
            lw.ssm_dt_bias    = require_tensor(loader, p + "ssm_dt.bias");
            lw.ssm_norm       = require_tensor(loader, p + "ssm_norm.weight");
            lw.ssm_out        = require_tensor(loader, p + "ssm_out.weight");

            // Reserve slot in contiguous DeltaNet state slab (allocated after layer scan)
            d_conv_states_[l] = nullptr;
            d_ssm_states_[l]  = nullptr;
        }

        lw.ffn_gate_inp       = require_tensor(loader, p + "ffn_gate_inp.weight");
        lw.ffn_gate_inp_shexp = require_tensor(loader, p + "ffn_gate_inp_shexp.weight");
        lw.ffn_gate_shexp     = require_tensor(loader, p + "ffn_gate_shexp.weight");
        lw.ffn_up_shexp       = require_tensor(loader, p + "ffn_up_shexp.weight");
        lw.ffn_down_shexp     = require_tensor(loader, p + "ffn_down_shexp.weight");
        lw.moe_exps.gate_exps = require_tensor(loader, p + "ffn_gate_exps.weight");
        lw.moe_exps.up_exps   = require_tensor(loader, p + "ffn_up_exps.weight");
        lw.moe_exps.down_exps = require_tensor(loader, p + "ffn_down_exps.weight");
    }

    if (cfg_.drafter_mode == DrafterMode::DFlash2) {
        mtp_ready_ = false;
        dflash2_   = std::make_unique<DFlash2Drafter>();
        dflash2_ready_ = dflash2_->load(cfg_.dflash2_path, stream_);
        if (!dflash2_ready_) {
            dflash2_.reset();
            throw std::runtime_error("Failed to load DFlash2 drafter from: " + cfg_.dflash2_path);
        }
    } else {
        mtp_.nextn_enorm        = loader.find_tensor("blk.40.nextn.enorm.weight");
        mtp_.nextn_hnorm        = loader.find_tensor("blk.40.nextn.hnorm.weight");
        mtp_.nextn_eh_proj      = loader.find_tensor("blk.40.nextn.eh_proj.weight");
        mtp_.nextn_hc_head_norm = loader.find_tensor("blk.40.nextn.hc_head_norm.weight");
        mtp_.nextn_hc_head_down = loader.find_tensor("blk.40.nextn.hc_head_down.weight");
        mtp_.nextn_hc_head_up   = loader.find_tensor("blk.40.nextn.hc_head_up.weight");

        mtp_.hc_attn_norm        = loader.find_tensor("blk.40.hc_attn_norm.weight");
        mtp_.hc_attn_down_inject = loader.find_tensor("blk.40.hc_attn_down_inject.weight");
        mtp_.hc_attn_up          = loader.find_tensor("blk.40.hc_attn_up.weight");
        mtp_.hc_ffn_norm         = loader.find_tensor("blk.40.hc_ffn_norm.weight");
        mtp_.hc_ffn_down_inject  = loader.find_tensor("blk.40.hc_ffn_down_inject.weight");
        mtp_.hc_ffn_up           = loader.find_tensor("blk.40.hc_ffn_up.weight");

        mtp_.attn_q      = loader.find_tensor("blk.40.attn_q.weight");
        mtp_.attn_k      = loader.find_tensor("blk.40.attn_k.weight");
        mtp_.attn_v      = loader.find_tensor("blk.40.attn_v.weight");
        mtp_.attn_q_norm = loader.find_tensor("blk.40.attn_q_norm.weight");
        mtp_.attn_k_norm = loader.find_tensor("blk.40.attn_k_norm.weight");
        mtp_.attn_output = loader.find_tensor("blk.40.attn_output.weight");

        mtp_.ffn_gate_inp       = loader.find_tensor("blk.40.ffn_gate_inp.weight");
        mtp_.ffn_gate_inp_shexp = loader.find_tensor("blk.40.ffn_gate_inp_shexp.weight");
        mtp_.ffn_gate_shexp     = loader.find_tensor("blk.40.ffn_gate_shexp.weight");
        mtp_.ffn_up_shexp       = loader.find_tensor("blk.40.ffn_up_shexp.weight");
        mtp_.ffn_down_shexp     = loader.find_tensor("blk.40.ffn_down_shexp.weight");
        mtp_.ffn_gate_exps      = loader.find_tensor("blk.40.ffn_gate_exps.weight");
        mtp_.ffn_up_exps        = loader.find_tensor("blk.40.ffn_up_exps.weight");
        mtp_.ffn_down_exps      = loader.find_tensor("blk.40.ffn_down_exps.weight");

        mtp_ready_ = mtp_.nextn_enorm && mtp_.nextn_hnorm && mtp_.nextn_eh_proj &&
                     mtp_.nextn_hc_head_norm && mtp_.nextn_hc_head_down && mtp_.nextn_hc_head_up &&
                     mtp_.hc_attn_norm && mtp_.hc_attn_down_inject && mtp_.hc_attn_up &&
                     mtp_.hc_ffn_norm && mtp_.hc_ffn_down_inject && mtp_.hc_ffn_up &&
                     mtp_.attn_q && mtp_.attn_k && mtp_.attn_v &&
                     mtp_.attn_q_norm && mtp_.attn_k_norm && mtp_.attn_output &&
                     mtp_.ffn_gate_inp && mtp_.ffn_gate_inp_shexp &&
                     mtp_.ffn_gate_shexp && mtp_.ffn_up_shexp && mtp_.ffn_down_shexp &&
                     mtp_.ffn_gate_exps && mtp_.ffn_up_exps && mtp_.ffn_down_exps &&
                     mtp_.ffn_gate_exps->tier == MemoryTier::Tier1_VRAM &&
                     mtp_.ffn_gate_exps->dtype == GGML_TYPE_Q4_K &&
                     mtp_.ffn_up_exps->dtype == GGML_TYPE_Q4_K &&
                     mtp_.ffn_down_exps->dtype == GGML_TYPE_Q4_K;
    }

    alloc_dev(d_streams_4x_,    hc_dim,               "d_streams_4x");
    alloc_dev(d_hc_norm_,       hc_dim,               "d_hc_norm");
    alloc_dev(d_hc_down_260_,   cfg_.hc_low_rank + 4, "d_hc_down_260");
    alloc_dev(d_hc_up_4x_,      hc_dim,               "d_hc_up_4x");
    alloc_dev(d_branch_in_,     H,                    "d_branch_in");
    alloc_dev(d_branch_out_,    H,                    "d_branch_out");
    alloc_dev(d_qkv_gate_,      12288,                "d_qkv_gate");
    alloc_dev(d_qkv_conv_tmp_,  8192,                 "d_qkv_conv_tmp");
    alloc_dev(d_beta_alpha_,    64,                   "d_beta_alpha");
    alloc_dev(d_attn_tmp_4096_, 4096,                 "d_attn_tmp_4096");
    alloc_dev(d_q_tmp_4096_,    4096,                 "d_q_tmp_4096");
    alloc_dev(d_k_tmp_512_,     512,                  "d_k_tmp_512");
    alloc_dev(d_v_tmp_512_,     512,                  "d_v_tmp_512");
    alloc_dev(d_router_logits_, cfg_.num_experts,     "d_router_logits");
    alloc_dev(d_topk_idx_,      cfg_.top_k,           "d_topk_idx");
    alloc_dev(d_topk_wt_,       cfg_.top_k,           "d_topk_wt");
    alloc_dev(d_shexp_gate_s_,  1,                    "d_shexp_gate_s");
    alloc_dev(d_ffn_gate_,      cfg_.ffn_dim,         "d_ffn_gate");
    alloc_dev(d_ffn_up_,        cfg_.ffn_dim,         "d_ffn_up");
    alloc_dev(d_gpu_moe_out_,   H,                    "d_gpu_moe_out");
    alloc_dev(d_logits_,        cfg_.vocab_size,      "d_logits");
    alloc_dev(d_next_token_,    1,                    "d_next_token");
    alloc_dev(d_cur_pos_,       1,                    "d_cur_pos");

    topk_stage_blocks_ = (cfg_.vocab_size + 1023u) / 1024u;
    alloc_dev(d_topk_stage_vals_, static_cast<size_t>(topk_stage_blocks_) * kMaxGpuTopK, "d_topk_stage_vals");
    alloc_dev(d_topk_stage_ids_,  static_cast<size_t>(topk_stage_blocks_) * kMaxGpuTopK, "d_topk_stage_ids");
    alloc_dev(d_topk_batch_stage_vals_, static_cast<size_t>(kMaxVerifyBatch) * 64u * kMaxGpuTopK, "d_topk_batch_stage_vals");
    alloc_dev(d_topk_batch_stage_ids_,  static_cast<size_t>(kMaxVerifyBatch) * 64u * kMaxGpuTopK, "d_topk_batch_stage_ids");
    alloc_dev(d_topk_out_vals_,   static_cast<size_t>(kMaxVerifyBatch)    * kMaxGpuTopK, "d_topk_out_vals");
    alloc_dev(d_topk_out_ids_,    static_cast<size_t>(kMaxVerifyBatch)    * kMaxGpuTopK, "d_topk_out_ids");
    alloc_pinned(h_topk_out_vals_, static_cast<size_t>(kMaxVerifyBatch)   * kMaxGpuTopK, "h_topk_out_vals");
    alloc_pinned(h_topk_out_ids_,  static_cast<size_t>(kMaxVerifyBatch)   * kMaxGpuTopK, "h_topk_out_ids");

    if (mtp_ready_) {
        alloc_dev(d_mtp_k_cache_,    static_cast<size_t>(cfg_.max_seq_len) * 2 * 256, "d_mtp_k_cache");
        alloc_dev(d_mtp_v_cache_,    static_cast<size_t>(cfg_.max_seq_len) * 2 * 256, "d_mtp_v_cache");
        alloc_dev(d_mtp_prev_H_,     hc_dim,   "d_mtp_prev_H");
        alloc_dev(d_mtp_streams_4x_, hc_dim,   "d_mtp_streams_4x");
        alloc_dev(d_mtp_e_raw_,      H,        "d_mtp_e_raw");
        alloc_dev(d_mtp_e_norm_,     H,        "d_mtp_e_norm");
        alloc_dev(d_mtp_h_norm_,     hc_dim,   "d_mtp_h_norm");
        alloc_dev(d_mtp_eh_4x4096_,  4 * 4096, "d_mtp_eh_4x4096");
    }

    if (dflash2_ready_) {
        alloc_dev(d_dflash2_mask_embd_, H, "d_dflash2_mask_embd");
        alloc_dev(d_dflash2_taps_,      static_cast<size_t>(kMaxVerifyBatch) * 5u * H, "d_dflash2_taps");
        alloc_dev(d_dflash2_blk_embd_,  static_cast<size_t>(8u) * H, "d_dflash2_blk_embd");
        alloc_dev(d_dflash2_h_final_,   static_cast<size_t>(8u) * H, "d_dflash2_h_final");
        alloc_dev(d_dflash2_h_sel_,     static_cast<size_t>(7u) * dflash2_->header().selector_rank, "d_dflash2_h_sel");
        alloc_dev(d_dflash2_topk_ids_,   static_cast<size_t>(7u) * 16u, "d_dflash2_topk_ids");
        alloc_dev(d_dflash2_topk_vals_,  static_cast<size_t>(7u) * 16u, "d_dflash2_topk_vals");
        alloc_dev(d_dflash2_stage_ids_,   static_cast<size_t>(7u) * 64u * 16u, "d_dflash2_stage_ids");
        alloc_dev(d_dflash2_stage_vals_,  static_cast<size_t>(7u) * 64u * 16u, "d_dflash2_stage_vals");
        alloc_dev(d_dflash2_stage_lse_m_, static_cast<size_t>(7u) * 64u, "d_dflash2_stage_lse_m");
        alloc_dev(d_dflash2_stage_lse_s_, static_cast<size_t>(7u) * 64u, "d_dflash2_stage_lse_s");
        alloc_dev(d_dflash2_row_lse_,     static_cast<size_t>(7u), "d_dflash2_row_lse");
        alloc_pinned(h_dflash2_topk_ids_,  static_cast<size_t>(7u) * 16u, "h_dflash2_topk_ids");
        alloc_pinned(h_dflash2_row_lse_,   static_cast<size_t>(7u), "h_dflash2_row_lse");
        verify_cost_.flat_draft_cost = true;
        verify_cost_.draft_delta     = 0.08f;
        alloc_pinned(h_dflash2_topk_vals_, static_cast<size_t>(7u) * 16u, "h_dflash2_topk_vals");
        alloc_pinned(h_dflash2_h_sel_,     static_cast<size_t>(7u) * dflash2_->header().selector_rank, "h_dflash2_h_sel");
        gpu_embed_lookup(token_embd_->data, token_embd_->dtype,
                         static_cast<int32_t>(dflash2_->header().mask_token_id), H, d_dflash2_mask_embd_, stream_);
    }

    if (mtp_ready_ || dflash2_ready_) {

        alloc_dev(d_batch_streams_4x_,    kMaxVerifyBatch * hc_dim,               "d_batch_streams_4x");
        alloc_dev(d_batch_saved_H_,       kMaxVerifyBatch * hc_dim,               "d_batch_saved_H");
        alloc_dev(d_batch_hc_norm_,       kMaxVerifyBatch * hc_dim,               "d_batch_hc_norm");
        alloc_dev(d_batch_hc_down_260_,   kMaxVerifyBatch * (cfg_.hc_low_rank + 4), "d_batch_hc_down_260");
        alloc_dev(d_batch_hc_up_4x_,      kMaxVerifyBatch * hc_dim,               "d_batch_hc_up_4x");
        alloc_dev(d_batch_branch_in_,     kMaxVerifyBatch * H,                    "d_batch_branch_in");
        alloc_dev(d_batch_branch_in_q8_.qs, kMaxVerifyBatch * H,                  "d_batch_branch_in_q8_qs");
        alloc_dev(d_batch_branch_in_q8_.d,  kMaxVerifyBatch * (H / 32u),          "d_batch_branch_in_q8_d");
        alloc_dev(d_batch_branch_out_,    kMaxVerifyBatch * H,                    "d_batch_branch_out");
        alloc_dev(d_batch_qkv_gate_,      kMaxVerifyBatch * 12288,                "d_batch_qkv_gate");
        alloc_dev(d_batch_qkv_conv_,      kMaxVerifyBatch * 8192,                 "d_batch_qkv_conv");
        alloc_dev(d_batch_beta_alpha_,    kMaxVerifyBatch * 64,                   "d_batch_beta_alpha");
        alloc_dev(d_batch_k_tmp_512_,     kMaxVerifyBatch * 512,                  "d_batch_k_tmp_512");
        alloc_dev(d_batch_v_tmp_512_,     kMaxVerifyBatch * 512,                  "d_batch_v_tmp_512");
        alloc_dev(d_batch_attn_tmp_4096_, kMaxVerifyBatch * 4096,                 "d_batch_attn_tmp_4096");
        alloc_dev(d_batch_router_logits_, kMaxVerifyBatch * cfg_.num_experts,     "d_batch_router_logits");
        alloc_dev(d_batch_shexp_gate_s_,  kMaxVerifyBatch,                        "d_batch_shexp_gate_s");
        alloc_dev(d_batch_ffn_gate_,      kMaxVerifyBatch * cfg_.ffn_dim,         "d_batch_ffn_gate");
        alloc_dev(d_batch_ffn_up_,        kMaxVerifyBatch * cfg_.ffn_dim,         "d_batch_ffn_up");
        alloc_dev(d_batch_gpu_moe_out_,   kMaxVerifyBatch * H,                    "d_batch_gpu_moe_out");
        alloc_dev(d_batch_topk_idx_,      kMaxVerifyBatch * cfg_.top_k,           "d_batch_topk_idx");
        alloc_dev(d_batch_topk_wt_,       kMaxVerifyBatch * cfg_.top_k,           "d_batch_topk_wt");
        alloc_dev(d_batch_logits_,        static_cast<size_t>(kMaxVerifyBatch) * cfg_.vocab_size, "d_batch_logits");
        alloc_dev(d_batch_argmax_,        kMaxVerifyBatch,                        "d_batch_argmax");
        alloc_dev(d_hot_in_,              kMaxVerifyBatch * H,                    "d_hot_in");
        alloc_dev(d_hot_out_,             kMaxVerifyBatch * H,                    "d_hot_out");

        alloc_mapped(h_batch_argmax_, d_mapped_batch_argmax_, kMaxVerifyBatch, "mapped_batch_argmax");
        alloc_mapped(h_batch_hidden_in_, d_mapped_batch_hidden_in_, kMaxVerifyBatch * H,          "mapped_batch_hidden_in");
        alloc_mapped(h_batch_topk_idx_,  d_mapped_batch_topk_idx_,  kMaxVerifyBatch * cfg_.top_k, "mapped_batch_topk_idx");
        alloc_mapped(h_batch_topk_wt_,   d_mapped_batch_topk_wt_,   kMaxVerifyBatch * cfg_.top_k, "mapped_batch_topk_wt");
        alloc_mapped(h_batch_cpu_out_,   d_mapped_batch_cpu_out_,   kMaxVerifyBatch * H,          "mapped_batch_cpu_out");

        // Strike E3.5: Single contiguous slab for all 30 DeltaNet live states + 1-slot pre-step backup
        constexpr size_t kConvFloats = size_t(4) * 8192u;
        constexpr size_t kSsmFloats  = size_t(32) * 128u * 128u;
        size_t total_dn_floats = 0u;
        for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
            if (!layers_[l].is_qsa) total_dn_floats += (kConvFloats + kSsmFloats);
        }
        dn_state_slab_bytes_ = total_dn_floats * sizeof(float);
        dn_layer0_bytes_     = (kConvFloats + kSsmFloats) * sizeof(float);
        alloc_dev(d_dn_state_slab_,     total_dn_floats, "d_dn_state_slab");
        alloc_dev(d_pre_dn_state_slab_, total_dn_floats, "d_pre_dn_state_slab");
        alloc_dev(d_dn_node0_conv_,     kConvFloats,     "d_dn_node0_conv");
        alloc_dev(d_dn_node0_ssm_,      kSsmFloats,      "d_dn_node0_ssm");
        alloc_dev(d_tree_meta_,         1u,              "d_tree_meta");
        {
            size_t off = 0u;
            for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
                if (!layers_[l].is_qsa) {
                    d_conv_states_[l] = d_dn_state_slab_ + off; off += kConvFloats;
                    d_ssm_states_[l]  = d_dn_state_slab_ + off; off += kSsmFloats;
                }
            }
        }

        size_t replay_bytes   = 0;
        size_t ple_snap_bytes = 0;
        d_dn_replay_qkv_in_.assign(cfg_.num_layers, nullptr);
        d_dn_replay_ba_.assign(cfg_.num_layers, nullptr);
        for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
            if (!layers_[l].is_qsa) {
                alloc_dev(d_dn_replay_qkv_in_[l], kMaxVerifyBatch * 8192, "dn_replay_qkv_in");
                alloc_dev(d_dn_replay_ba_[l],     kMaxVerifyBatch * 64,   "dn_replay_ba");
                replay_bytes += size_t(kMaxVerifyBatch) * (8192u + 64u) * sizeof(float);
            }
        }
        for (uint32_t s = 0; s < kMaxDraftK; ++s) {
            if (ple_assets_ok_) {
                alloc_dev(snapshots_[s].d_ple_ring, 10 * hc_dim, "snap_ple");
                ple_snap_bytes += size_t(10) * hc_dim * sizeof(float);
            }
        }
        const double total_snap_mib = static_cast<double>(dn_state_slab_bytes_ + replay_bytes + ple_snap_bytes) / (1024.0 * 1024.0);
        std::printf("[StateSnapshots] 1-slot DeltaNet replay rollback = %.1f MiB (pre-step=%.1f contiguous + replay=%.1f + PLE=%.1f MiB)\n",
                    total_snap_mib,
                    static_cast<double>(dn_state_slab_bytes_) / (1024.0 * 1024.0),
                    static_cast<double>(replay_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(ple_snap_bytes) / (1024.0 * 1024.0));
    }

    if (qsa_layer_count > 0u) {
        qsa_layer_count_ = qsa_layer_count;
        qsa_kv_bytes_    = qsa_kv_bytes;
        const double fp16_bytes = static_cast<double>(qsa_layer_count) * static_cast<double>(cfg_.max_seq_len) * 2.0 * 2.0 * 256.0 * sizeof(half);
        const double cur_mib    = static_cast<double>(qsa_kv_bytes) / (1024.0 * 1024.0);
        const double saved_mib  = std::max(0.0, fp16_bytes - static_cast<double>(qsa_kv_bytes)) / (1024.0 * 1024.0);
        std::printf("[QSA KV] format=%s | ctx=%u | VRAM=%.1f MiB (saved %.1f MiB vs FP16)\n",
                    (cfg_.kv_mode == KvCacheMode::K8V4) ? "k8v4" : "fp16",
                    cfg_.max_seq_len, cur_mib, saved_mib);
    }

    reset_state();
    for (auto& row : static_hot_slot_) row.fill(-1);
}

void Qwen4Model::destroy_cuda_graphs() noexcept {
    for (auto& by_snap : verify_graphs_) {
        for (auto& g : by_snap) {
            for (auto& e : g.pre)      { if (e) { cudaGraphExecDestroy(e); e = nullptr; } }
            for (auto& e : g.qsa_post) { if (e) { cudaGraphExecDestroy(e); e = nullptr; } }
            for (auto& e : g.shexp)    { if (e) { cudaGraphExecDestroy(e); e = nullptr; } }
            if (g.out_all)             { cudaGraphExecDestroy(g.out_all); g.out_all = nullptr; }
        }
    }
    for (auto& e : snap_restore_graphs_) {
        if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    }
    if (mtp_graph_pre_)              { cudaGraphExecDestroy(mtp_graph_pre_);              mtp_graph_pre_              = nullptr; }
    if (mtp_graph_post_refresh_)     { cudaGraphExecDestroy(mtp_graph_post_refresh_);     mtp_graph_post_refresh_     = nullptr; }
    if (mtp_graph_post_draft_full_)  { cudaGraphExecDestroy(mtp_graph_post_draft_full_);  mtp_graph_post_draft_full_  = nullptr; }
    if (mtp_graph_post_draft_short_) { cudaGraphExecDestroy(mtp_graph_post_draft_short_); mtp_graph_post_draft_short_ = nullptr; }
    mtp_graph_short_n_ = 0;
}

Qwen4Model::~Qwen4Model() {
    free_dev(d_dn_state_slab_);
    free_dev(d_pre_dn_state_slab_);
    free_dev(d_dn_node0_conv_);
    free_dev(d_dn_node0_ssm_);
    free_dev(d_tree_meta_);
    dn_state_slab_bytes_ = 0u;
    d_conv_states_.clear();
    d_ssm_states_.clear();
    for (auto*& p : d_dn_replay_qkv_in_) free_dev(p);
    for (auto*& p : d_dn_replay_ba_)     free_dev(p);
    for (auto& snap : snapshots_) {
        free_dev(snap.d_ple_ring);
    }

    free_pinned(h_batch_argmax_); d_mapped_batch_argmax_ = nullptr;
    free_pinned(h_batch_hidden_in_); free_pinned(h_batch_topk_idx_);
    free_pinned(h_batch_topk_wt_);   free_pinned(h_batch_cpu_out_);
    d_mapped_batch_hidden_in_ = nullptr;
    d_mapped_batch_topk_idx_  = nullptr;
    d_mapped_batch_topk_wt_   = nullptr;
    d_mapped_batch_cpu_out_   = nullptr;

    free_pinned(h_topk_out_vals_); free_pinned(h_topk_out_ids_);
    free_dev(d_topk_stage_vals_);  free_dev(d_topk_stage_ids_);
    free_dev(d_topk_batch_stage_vals_); free_dev(d_topk_batch_stage_ids_);
    free_dev(d_topk_out_vals_);    free_dev(d_topk_out_ids_);

    free_dev(d_mtp_k_cache_);         free_dev(d_mtp_v_cache_);
    free_dev(d_mtp_prev_H_);          free_dev(d_mtp_streams_4x_);
    free_dev(d_mtp_e_raw_);           free_dev(d_mtp_e_norm_);
    free_dev(d_mtp_h_norm_);          free_dev(d_mtp_eh_4x4096_);
    free_dev(d_dflash2_mask_embd_);   free_dev(d_dflash2_taps_);
    free_dev(d_dflash2_blk_embd_);    free_dev(d_dflash2_h_final_);
    free_dev(d_dflash2_h_sel_);       free_dev(d_dflash2_logits_);
    free_dev(d_dflash2_topk_ids_);    free_dev(d_dflash2_topk_vals_);
    free_dev(d_dflash2_stage_ids_);   free_dev(d_dflash2_stage_vals_);
    free_dev(d_dflash2_stage_lse_m_); free_dev(d_dflash2_stage_lse_s_);
    free_dev(d_dflash2_row_lse_);
    free_pinned(h_dflash2_topk_ids_); free_pinned(h_dflash2_topk_vals_);
    free_pinned(h_dflash2_row_lse_);
    free_pinned(h_dflash2_h_sel_);
    dflash2_.reset();
    free_dev(d_batch_streams_4x_);    free_dev(d_batch_saved_H_);
    free_dev(d_batch_hc_norm_);       free_dev(d_batch_hc_down_260_);
    free_dev(d_batch_hc_up_4x_);      free_dev(d_batch_branch_in_);
    free_dev(d_batch_branch_in_q8_.qs);
    free_dev(d_batch_branch_in_q8_.d);
    free_dev(d_batch_branch_out_);    free_dev(d_batch_qkv_gate_);
    free_dev(d_batch_qkv_conv_);
    free_dev(d_batch_beta_alpha_);    free_dev(d_batch_k_tmp_512_);
    free_dev(d_batch_v_tmp_512_);     free_dev(d_batch_attn_tmp_4096_);
    free_dev(d_batch_router_logits_); free_dev(d_batch_shexp_gate_s_);
    free_dev(d_batch_ffn_gate_);      free_dev(d_batch_ffn_up_);
    free_dev(d_batch_gpu_moe_out_);   free_dev(d_batch_topk_idx_);
    free_dev(d_batch_topk_wt_);       free_dev(d_batch_logits_);
    free_dev(d_batch_argmax_);        free_dev(d_hot_in_);
    free_dev(d_hot_out_);

    for (auto*& p : d_k_caches_)    free_dev(p);
    for (auto*& p : d_v_caches_)    free_dev(p);
    for (auto*& p : d_k8_q_)        free_dev(p);
    for (auto*& p : d_k8_s_)        free_dev(p);
    for (auto*& p : d_v4_q_)        free_dev(p);
    for (auto*& p : d_v4_s_)        free_dev(p);

    free_pinned(h_ple_embd_pinned_);
    free_dev(d_ple_embd_);     free_dev(d_ple_k_8192_);  free_dev(d_ple_v_2048_);
    free_dev(d_ple_q_norm_);   free_dev(d_ple_k_norm_);  free_dev(d_ple_gated_);
    free_dev(d_ple_conv_in_);  free_dev(d_ple_conv_ring_);
    free_dev(d_ple_ring_tmp_);

    free_dev(d_streams_4x_);   free_dev(d_hc_norm_);     free_dev(d_hc_down_260_);
    free_dev(d_hc_up_4x_);     free_dev(d_branch_in_);   free_dev(d_branch_out_);
    free_dev(d_qkv_gate_);     free_dev(d_qkv_conv_tmp_);free_dev(d_beta_alpha_);
    free_dev(d_attn_tmp_4096_);free_dev(d_q_tmp_4096_);  free_dev(d_k_tmp_512_);
    free_dev(d_v_tmp_512_);    free_dev(d_router_logits_);free_dev(d_topk_idx_);
    free_dev(d_topk_wt_);      free_dev(d_shexp_gate_s_);free_dev(d_ffn_gate_);
    free_dev(d_ffn_up_);       free_dev(d_gpu_moe_out_); free_dev(d_logits_);
    free_dev(d_next_token_);
    free_dev(d_cur_pos_);
    free_dev(d_draft_vocab_ids_);
    clear_static_hot_cache();

    if (snap_done_event_)   { cudaEventDestroy(snap_done_event_);   snap_done_event_   = nullptr; }
    if (snap_start_event_)  { cudaEventDestroy(snap_start_event_);  snap_start_event_  = nullptr; }
    if (snap_stream_)       { cudaStreamDestroy(snap_stream_);      snap_stream_       = nullptr; }
    if (batch_stage_event_) { cudaEventDestroy(batch_stage_event_); batch_stage_event_ = nullptr; }
    if (stream_)            { cudaStreamDestroy(stream_);           stream_ = nullptr; }
}

bool Qwen4Model::reconfigure_kv(
    uint32_t     new_max_seq_len,
    bool         use_k8v4,
    uint32_t     hot_max_mib,
    uint32_t     hot_min_free_mib,
    std::string* out_error
) {
    // Clamp and round down to multiple of 256 within [2048 .. 131072]
    uint32_t req_seq = std::clamp<uint32_t>(new_max_seq_len, 2048u, 131072u);
    req_seq = (req_seq / 256u) * 256u;
    if (req_seq < 2048u) req_seq = 2048u;

    const KvCacheMode target_mode = use_k8v4 ? KvCacheMode::K8V4 : KvCacheMode::FP16;
    if (cfg_.kv_mode == target_mode && cfg_.max_seq_len == req_seq) {
        return true;
    }

    // 6 GB VRAM safety guard: FP16 QSA KV = 20 MiB/1K (32K = 640 MiB); k8v4 = 8.125 MiB/1K (128K = 1040 MiB)
    if (!use_k8v4 && req_seq > 32768u) {
        if (out_error) {
            *out_error = "FP16 KV supports up to 32K on 6 GB VRAM; switch to k8v4 for 64K-128K";
        }
        return false;
    }

    const KvCacheMode old_mode    = cfg_.kv_mode;
    const uint32_t    old_max_seq = cfg_.max_seq_len;

    check_cuda_m(cudaStreamSynchronize(stream_), "sync reconfigure_kv");
    if (snap_stream_ && snap_in_flight_) {
        check_cuda_m(cudaStreamSynchronize(snap_stream_), "sync snap reconfigure_kv");
        snap_in_flight_ = false;
    }
    destroy_cuda_graphs();
    clear_static_hot_cache();

    auto free_all_qsa_kv = [&]() {
        for (auto*& p : d_k_caches_) free_dev(p);
        for (auto*& p : d_v_caches_) free_dev(p);
        for (auto*& p : d_k8_q_)     free_dev(p);
        for (auto*& p : d_k8_s_)     free_dev(p);
        for (auto*& p : d_v4_q_)     free_dev(p);
        for (auto*& p : d_v4_s_)     free_dev(p);
    };

    auto try_alloc_qsa_kv = [&](uint32_t seq_len, KvCacheMode mode, size_t& out_bytes) -> bool {
        out_bytes = 0u;
        for (uint32_t l = 0u; l < cfg_.num_layers; ++l) {
            if (!layers_[l].is_qsa) continue;
            if (mode == KvCacheMode::K8V4) {
                const size_t k_q_n = static_cast<size_t>(seq_len) * 2u * 256u;
                const size_t k_s_n = static_cast<size_t>(seq_len) * 2u * 8u;
                const size_t v_q_n = static_cast<size_t>(seq_len) * 2u * 128u;
                const size_t v_s_n = static_cast<size_t>(seq_len) * 2u * 8u;
                if (cudaMalloc(&d_k8_q_[l], k_q_n * sizeof(int8_t))  != cudaSuccess ||
                    cudaMalloc(&d_k8_s_[l], k_s_n * sizeof(half))    != cudaSuccess ||
                    cudaMalloc(&d_v4_q_[l], v_q_n * sizeof(uint8_t)) != cudaSuccess ||
                    cudaMalloc(&d_v4_s_[l], v_s_n * sizeof(half))    != cudaSuccess) {
                    free_all_qsa_kv();
                    return false;
                }
                out_bytes += k_q_n * sizeof(int8_t) + k_s_n * sizeof(half)
                           + v_q_n * sizeof(uint8_t) + v_s_n * sizeof(half);
            } else {
                const size_t kv_n = static_cast<size_t>(seq_len) * 2u * 256u;
                if (cudaMalloc(&d_k_caches_[l], kv_n * sizeof(half)) != cudaSuccess ||
                    cudaMalloc(&d_v_caches_[l], kv_n * sizeof(half)) != cudaSuccess) {
                    free_all_qsa_kv();
                    return false;
                }
                out_bytes += 2u * kv_n * sizeof(half);
            }
        }
        return true;
    };

    free_all_qsa_kv();
    size_t new_bytes = 0u;
    if (!try_alloc_qsa_kv(req_seq, target_mode, new_bytes)) {
        size_t old_bytes = 0u;
        (void)try_alloc_qsa_kv(old_max_seq, old_mode, old_bytes);
        cfg_.kv_mode     = old_mode;
        cfg_.max_seq_len = old_max_seq;
        qsa_kv_bytes_    = old_bytes;
        reset_state();
        (void)build_static_iq3s_hot_cache(hot_max_mib, hot_min_free_mib);
        if (out_error) {
            *out_error = "Insufficient VRAM for requested context window; reverted to previous KV configuration.";
        }
        return false;
    }

    cfg_.kv_mode     = target_mode;
    cfg_.max_seq_len = req_seq;
    qsa_kv_bytes_    = new_bytes;
    reset_state();

    // At 128K k8v4, KV takes ~1040 MiB — allow 0 HotCache experts cleanly if free VRAM is below reserve.
    const uint32_t eff_hot_max  = (req_seq >= 131072u) ? 0u : hot_max_mib;
    const uint32_t eff_min_free = (req_seq >= 131072u) ? std::min<uint32_t>(hot_min_free_mib, 900u) : hot_min_free_mib;
    const uint32_t hot_cnt      = (eff_hot_max > 0u) ? build_static_iq3s_hot_cache(eff_hot_max, eff_min_free) : 0u;

    size_t vf = 0, vt = 0;
    cudaMemGetInfo(&vf, &vt);
    std::printf("[QSA KV] Reconfigured live: ctx=%u | format=%s | VRAM=%.1f MiB | HotCache=%u experts | VRAM free=%.2f GiB\n",
                cfg_.max_seq_len,
                use_k8v4 ? "k8v4" : "fp16",
                qsa_kv_vram_mib(),
                hot_cnt,
                static_cast<double>(vf) / (1024.0 * 1024.0 * 1024.0));
    return true;
}

void Qwen4Model::set_kv_format(bool use_k8v4, uint32_t hot_max_mib, uint32_t hot_min_free_mib) {
    (void)reconfigure_kv(cfg_.max_seq_len, use_k8v4, hot_max_mib, hot_min_free_mib, nullptr);
}

void Qwen4Model::reset_state() {
    if (adaptive_) {
        update_adaptive_cache(true);
        adaptive_->scores.fill(0);
        adaptive_stats_ = {};
    }
    if (snap_stream_ && snap_in_flight_) {
        check_cuda_m(cudaStreamSynchronize(snap_stream_), "sync snap_stream reset");
        snap_in_flight_ = false;
    }
    token_hist_ = {ple_eos_id_, ple_eos_id_, ple_eos_id_};
    if (d_dn_state_slab_ && dn_state_slab_bytes_ > 0u) {
        check_cuda_m(cudaMemsetAsync(d_dn_state_slab_, 0, dn_state_slab_bytes_, stream_), "zero dn_state_slab");
    } else {
        for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
            if (d_conv_states_[l]) {
                check_cuda_m(cudaMemsetAsync(d_conv_states_[l], 0, 4 * 8192 * sizeof(float), stream_), "zero conv_state");
            }
            if (d_ssm_states_[l]) {
                check_cuda_m(cudaMemsetAsync(d_ssm_states_[l], 0, 32 * 128 * 128 * sizeof(float), stream_), "zero ssm_state");
            }
        }
    }
    if (d_ple_conv_ring_) {
        const size_t bytes = size_t(10) * cfg_.hc_count * cfg_.hidden_dim * sizeof(float);
        check_cuda_m(cudaMemsetAsync(d_ple_conv_ring_, 0, bytes, stream_), "zero ple_conv_ring");
    }
    check_cuda_m(cudaStreamSynchronize(stream_), "sync reset_state");
    suffix_matcher_.reset();
    reflex_bandit_.reset();
    if (dflash2_ready_) dflash2_->reset_state(stream_);
    if (!h_draft_vocab_ids_.empty() && draft_base_count_ < h_draft_vocab_ids_.size()) {
        for (uint32_t i = 0; i < kDraftContextSlots; ++i) {
            const int32_t old_id = h_draft_vocab_ids_[draft_base_count_ + i];
            if (old_id >= 0 && static_cast<uint32_t>(old_id) < draft_vocab_in_set_.size()) {
                draft_vocab_in_set_[static_cast<size_t>(old_id)] = 0u;
            }
            h_draft_vocab_ids_[draft_base_count_ + i] = -1;
        }
        draft_ctx_cursor_ = 0u;
        draft_ctx_dirty_  = true;
    }
}

void Qwen4Model::set_arch_flags(const ArchFlags& flags) {
    cfg_.arch = flags;
    destroy_cuda_graphs();
    reset_state();
}

float Qwen4Model::last_token_nll(int32_t target_id) {
    check_cuda_m(
        cudaMemcpyAsync(h_logits_.data(), d_logits_, cfg_.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream_),
        "D2H logits nll"
    );
    check_cuda_m(cudaStreamSynchronize(stream_), "sync logits nll");

    float max_l = h_logits_[0];
    for (uint32_t i = 1; i < cfg_.vocab_size; ++i) {
        if (h_logits_[i] > max_l) max_l = h_logits_[i];
    }
    double sum_exp = 0.0;
    for (uint32_t i = 0; i < cfg_.vocab_size; ++i) {
        sum_exp += std::exp(static_cast<double>(h_logits_[i] - max_l));
    }
    const double log_z = static_cast<double>(max_l) + std::log(sum_exp);
    return static_cast<float>(log_z - static_cast<double>(h_logits_[target_id]));
}

std::array<uint64_t, 16> Qwen4Model::compute_ple_ngram_rows(int32_t token_id) {
    token_hist_[0] = token_hist_[1];
    token_hist_[1] = token_hist_[2];
    token_hist_[2] = token_id;

    const int32_t c0 = token_hist_[2];
    const int32_t c1 = token_hist_[1];
    const int32_t c2 = (c1 == ple_eos_id_) ? ple_eos_id_ : token_hist_[0];

    const uint64_t t0 = static_cast<uint64_t>(static_cast<uint32_t>(c0));
    const uint64_t t1 = static_cast<uint64_t>(static_cast<uint32_t>(c1));
    const uint64_t t2 = static_cast<uint64_t>(static_cast<uint32_t>(c2));

    const uint64_t m0 = cfg_.arch.ple_rev_mult ? ple_mult_[2] : ple_mult_[0];
    const uint64_t m1 = ple_mult_[1];
    const uint64_t m2 = cfg_.arch.ple_rev_mult ? ple_mult_[0] : ple_mult_[2];

    const uint64_t h2 = (t0 * m0) ^ (t1 * m1);
    const uint64_t h3 = h2 ^ (t2 * m2);

    std::array<uint64_t, 16> rows{};
    for (size_t h = 0; h < 8; ++h) {
        rows[h]     = ple_head_offset_[h]     + (h2 % ple_head_vocab_[h]);
        rows[h + 8] = ple_head_offset_[h + 8] + (h3 % ple_head_vocab_[h + 8]);
    }
    return rows;
}

std::vector<Qwen4Model::SparseProb> Qwen4Model::build_sparse_dist(const float* logits, const SamplerParams& sampler) {
    const uint32_t k = std::min<uint32_t>(std::max<uint32_t>(1, sampler.top_k), cfg_.vocab_size);
    std::vector<std::pair<float, int32_t>> cands;
    cands.reserve(cfg_.vocab_size);
    for (uint32_t i = 0; i < cfg_.vocab_size; ++i) {
        cands.emplace_back(logits[i], static_cast<int32_t>(i));
    }

    std::nth_element(cands.begin(), cands.begin() + k, cands.end(),
                     [](const auto& a, const auto& b) { return a.first > b.first; });
    cands.resize(k);
    std::sort(cands.begin(), cands.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    const float inv_t = 1.0f / std::max(sampler.temperature, 1e-5f);
    const float max_l = cands.front().first;
    float sum_p = 0.0f;
    for (auto& c : cands) {
        c.first = std::exp((c.first - max_l) * inv_t);
        sum_p += c.first;
    }

    float cum = 0.0f;
    size_t keep = cands.size();
    for (size_t i = 0; i < cands.size(); ++i) {
        cands[i].first /= sum_p;
        cum += cands[i].first;
        if (cum >= sampler.top_p) { keep = i + 1; break; }
    }

    std::vector<SparseProb> dist;
    dist.reserve(keep);
    const float renorm = 1.0f / std::max(cum, 1e-9f);
    for (size_t i = 0; i < keep; ++i) {
        dist.push_back({cands[i].second, cands[i].first * renorm});
    }
    return dist;
}

std::vector<Qwen4Model::SparseProb> Qwen4Model::build_sparse_dist_from_topk(
    const float* vals, const int32_t* ids, uint32_t k, const SamplerParams& sampler
) {
    const float inv_t = 1.0f / std::max(sampler.temperature, 1e-5f);
    const float max_l = vals[0];

    std::vector<SparseProb> dist;
    dist.reserve(k);
    float sum_p = 0.0f;
    for (uint32_t i = 0; i < k; ++i) {
        if (ids[i] < 0) break;
        const float p = std::exp((vals[i] - max_l) * inv_t);
        dist.push_back({ids[i], p});
        sum_p += p;
    }
    if (dist.empty()) {
        dist.push_back({0, 1.0f});
        return dist;
    }

    float  cum  = 0.0f;
    size_t keep = dist.size();
    for (size_t i = 0; i < dist.size(); ++i) {
        dist[i].prob /= sum_p;
        cum += dist[i].prob;
        if (cum >= sampler.top_p) { keep = i + 1; break; }
    }
    dist.resize(keep);
    const float renorm = 1.0f / std::max(cum, 1e-9f);
    for (auto& sp : dist) sp.prob *= renorm;
    return dist;
}

std::vector<Qwen4Model::SparseProb> Qwen4Model::sample_dist_from_device_logits_n(
    const float* d_logits_ptr, uint32_t vocab_n, const SamplerParams& sampler
) {
    if (sampler.top_k >= 1 && sampler.top_k <= kMaxGpuTopK) {
        const uint32_t k = std::min<uint32_t>(sampler.top_k, vocab_n);
        gpu_topk_logits(
            d_logits_ptr, vocab_n, k,
            d_topk_stage_vals_, d_topk_stage_ids_,
            d_topk_out_vals_, d_topk_out_ids_, stream_
        );
        check_cuda_m(cudaMemcpyAsync(h_topk_out_vals_, d_topk_out_vals_, k * sizeof(float), cudaMemcpyDeviceToHost, stream_), "D2H topk vals");
        check_cuda_m(cudaMemcpyAsync(h_topk_out_ids_,  d_topk_out_ids_,  k * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_), "D2H topk ids");
        check_cuda_m(cudaStreamSynchronize(stream_), "sync topk");
        return build_sparse_dist_from_topk(h_topk_out_vals_, h_topk_out_ids_, k, sampler);
    }

    check_cuda_m(cudaMemcpyAsync(h_logits_.data(), d_logits_ptr, vocab_n * sizeof(float), cudaMemcpyDeviceToHost, stream_), "D2H full logits");
    check_cuda_m(cudaStreamSynchronize(stream_), "sync full logits");
    if (vocab_n < cfg_.vocab_size) {
        std::fill(h_logits_.begin() + vocab_n, h_logits_.end(), -1.0e30f);
    }
    return build_sparse_dist(h_logits_.data(), sampler);
}

std::vector<Qwen4Model::SparseProb> Qwen4Model::sample_dist_from_device_logits(
    const float* d_logits_ptr, const SamplerParams& sampler
) {
    return sample_dist_from_device_logits_n(d_logits_ptr, cfg_.vocab_size, sampler);
}

int32_t Qwen4Model::sample_from_sparse(const std::vector<SparseProb>& dist) {
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    float r = u(rng_);
    for (const auto& sp : dist) {
        r -= sp.prob;
        if (r <= 0.0f) return sp.token;
    }
    return dist.front().token;
}

int32_t Qwen4Model::sample_logits_cpu(const SamplerParams& sampler) {
    return sample_from_sparse(sample_dist_from_device_logits(d_logits_, sampler));
}

ForwardStats Qwen4Model::forward_token(int32_t token_id, uint32_t pos, const SamplerParams& sampler) {
    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t H      = cfg_.hidden_dim;
    const uint32_t hc_dim = cfg_.hc_count * H;
    const auto&    af     = cfg_.arch;

    std::array<uint64_t, 16> ple_rows{};
    bool ple_ok = false;
    if (af.enable_ple && ple_assets_ok_) {
        ple_rows = compute_ple_ngram_rows(token_id);
        ngram_prefetcher_.prefetch_batch_async(ple_rows);
        ple_ok   = true;
    }

    gpu_embed_lookup(token_embd_->data, token_embd_->dtype, token_id, H, d_branch_in_, stream_);
    gpu_hc_init_streams(d_branch_in_, d_streams_4x_, H, stream_);

    uint32_t total_hot       = 0;
    uint32_t total_cold      = 0;
    uint32_t promotions_done = 0;

    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        const LayerWeights& lw = layers_[l];

        if (l == ple_layer_idx_ && ple_ok) {
            ngram_prefetcher_.wait_prefetch_async();
            const auto& view   = ngram_prefetcher_.view();
            const auto* traits = ggml_get_type_traits(view.dtype);
            if (traits && traits->to_float) {
                for (size_t h = 0; h < 16; ++h) {
                    const uint8_t* ptr = ngram_prefetcher_.row_ptr(ple_rows[h]);
                    traits->to_float(ptr, h_ple_embd_pinned_ + h * 128, 128);
                }
                check_cuda_m(
                    cudaMemcpyAsync(d_ple_embd_, h_ple_embd_pinned_, H * sizeof(float), cudaMemcpyHostToDevice, stream_),
                    "H2D ple_embd"
                );
                gpu_matvec(ple_key_->data,   ple_key_->dtype,   d_ple_embd_, d_ple_k_8192_, H, hc_dim, 1.0f, false, stream_);
                gpu_matvec(ple_value_->data, ple_value_->dtype, d_ple_embd_, d_ple_v_2048_, H, H,      1.0f, false, stream_);

                gpu_grouped_rmsnorm(d_streams_4x_, static_cast<const float*>(ple_norm_query_->data), d_ple_q_norm_, H, cfg_.hc_count, cfg_.rms_eps, stream_);
                gpu_grouped_rmsnorm(d_ple_k_8192_, static_cast<const float*>(ple_norm_key_->data),   d_ple_k_norm_, H, cfg_.hc_count, cfg_.rms_eps, stream_);

                gpu_ple_gate(d_ple_q_norm_, d_ple_k_norm_, d_ple_v_2048_, d_ple_gated_, H, af.ple_sqrt_signed_gate, stream_);
                gpu_grouped_rmsnorm(d_ple_gated_, static_cast<const float*>(ple_norm_conv_->data), d_ple_conv_in_, H, cfg_.hc_count, cfg_.rms_eps, stream_);
                gpu_ple_dilated_conv_add(
                    d_ple_gated_, d_ple_conv_in_,
                    static_cast<const half*>(ple_conv1d_->data),
                    d_ple_conv_ring_, d_streams_4x_, hc_dim, pos,
                    af.ple_disable_conv, af.ple_rev_conv, stream_
                );
            }
        }

        // --- 2A. Attention / DeltaNet Sub-block ---
        gpu_grouped_rmsnorm(d_streams_4x_, static_cast<const float*>(lw.hc_attn_norm->data), d_hc_norm_, H, cfg_.hc_count, cfg_.rms_eps, stream_);
        gpu_matvec(lw.hc_attn_down_inject->data, lw.hc_attn_down_inject->dtype, d_hc_norm_, d_hc_down_260_, hc_dim, 260, af.hc_down_scale, false, stream_);
        gpu_silu_inplace(d_hc_down_260_, 256, stream_);
        gpu_matvec(lw.hc_attn_up->data, lw.hc_attn_up->dtype, d_hc_down_260_, d_hc_up_4x_, 256, hc_dim, 1.0f, false, stream_);
        gpu_hc_gated_mix(d_hc_norm_, d_hc_up_4x_, d_branch_in_, H, af.hc_mix_scale, stream_);

        if (lw.is_qsa) {
            gpu_matvec(lw.attn_q->data, lw.attn_q->dtype, d_branch_in_, d_qkv_gate_, H, 8192, 1.0f, false, stream_);
            gpu_matvec(lw.attn_k->data, lw.attn_k->dtype, d_branch_in_, d_k_tmp_512_, H, 512, 1.0f, false, stream_);
            gpu_matvec(lw.attn_v->data, lw.attn_v->dtype, d_branch_in_, d_v_tmp_512_, H, 512, 1.0f, false, stream_);

            if (cfg_.kv_mode == KvCacheMode::K8V4) {
                gpu_qsa_decode_step_k8v4(
                    d_qkv_gate_, d_k_tmp_512_, d_v_tmp_512_,
                    static_cast<const float*>(lw.attn_q_norm->data),
                    static_cast<const float*>(lw.attn_k_norm->data),
                    d_k8_q_[l], d_k8_s_[l], d_v4_q_[l], d_v4_s_[l],
                    d_q_tmp_4096_, d_attn_tmp_4096_,
                    pos, cfg_.max_seq_len, cfg_.rope_dim, cfg_.rope_freq_base, cfg_.rms_eps,
                    af.qsa_rope_interleaved, af.qsa_kv_mod, stream_
                );
            } else {
                gpu_qsa_decode_step(
                    d_qkv_gate_, d_k_tmp_512_, d_v_tmp_512_,
                    static_cast<const float*>(lw.attn_q_norm->data),
                    static_cast<const float*>(lw.attn_k_norm->data),
                    d_k_caches_[l], d_v_caches_[l],
                    d_q_tmp_4096_, d_attn_tmp_4096_,
                    pos, cfg_.max_seq_len, cfg_.rope_dim, cfg_.rope_freq_base, cfg_.rms_eps,
                    af.qsa_rope_interleaved, af.qsa_kv_mod, stream_
                );
            }
            gpu_matvec(lw.attn_output->data, lw.attn_output->dtype, d_attn_tmp_4096_, d_branch_out_, 4096, H, 1.0f, false, stream_);
        } else {
            gpu_matvec(lw.attn_qkv_gate->data, lw.attn_qkv_gate->dtype, d_branch_in_, d_qkv_gate_, H, 12288, 1.0f, false, stream_);
            gpu_matvec(lw.ssm_beta_alpha->data, lw.ssm_beta_alpha->dtype, d_branch_in_, d_beta_alpha_, H, 64, 1.0f, false, stream_);

            gpu_deltanet_step(
                d_qkv_gate_, d_beta_alpha_,
                static_cast<const float*>(lw.ssm_conv1d->data),
                static_cast<const float*>(lw.ssm_a->data),
                static_cast<const float*>(lw.ssm_dt_bias->data),
                static_cast<const float*>(lw.ssm_norm->data),
                d_conv_states_[l], d_ssm_states_[l],
                d_qkv_conv_tmp_, d_attn_tmp_4096_,
                cfg_.rms_eps, af.gdn_tiled_qk, af.gdn_sigmoid_gate,
                af.gdn_swap_ba, af.gdn_rev_conv, stream_
            );
            gpu_matvec(lw.ssm_out->data, lw.ssm_out->dtype, d_attn_tmp_4096_, d_branch_out_, 4096, H, 1.0f, false, stream_);
        }

        const float eff_inj = af.hc_inject_scale / af.hc_down_scale;
        gpu_hc_post_scatter(d_streams_4x_, d_branch_out_, d_hc_down_260_ + 256, H, eff_inj, stream_);

        // --- 2B. Split-Compute MoE Sub-block ---
        gpu_grouped_rmsnorm(d_streams_4x_, static_cast<const float*>(lw.hc_ffn_norm->data), d_hc_norm_, H, cfg_.hc_count, cfg_.rms_eps, stream_);
        gpu_matvec(lw.hc_ffn_down_inject->data, lw.hc_ffn_down_inject->dtype, d_hc_norm_, d_hc_down_260_, hc_dim, 260, af.hc_down_scale, false, stream_);
        gpu_silu_inplace(d_hc_down_260_, 256, stream_);
        gpu_matvec(lw.hc_ffn_up->data, lw.hc_ffn_up->dtype, d_hc_down_260_, d_hc_up_4x_, 256, hc_dim, 1.0f, false, stream_);
        gpu_hc_gated_mix(d_hc_norm_, d_hc_up_4x_, d_branch_in_, H, af.hc_mix_scale, stream_);

        gpu_matvec(lw.ffn_gate_inp->data, lw.ffn_gate_inp->dtype, d_branch_in_, d_router_logits_, H, cfg_.num_experts, 1.0f, false, stream_);
        gpu_router_topk_softmax(d_router_logits_, cfg_.num_experts, cfg_.top_k, d_topk_idx_, d_topk_wt_, af.moe_norm_topk, stream_);

        check_cuda_m(cudaMemsetAsync(d_branch_out_, 0, H * sizeof(float), stream_), "zero branch_out");

        auto gpu_moe_fn = [&](cudaStream_t st,
                              const float* d_in,
                              float* d_out,
                              const std::vector<int32_t>& hot_ids,
                              const std::vector<float>& hot_wts) {
            gpu_matvec(lw.ffn_gate_inp_shexp->data, lw.ffn_gate_inp_shexp->dtype, d_in, d_shexp_gate_s_, H, 1, 1.0f, false, st);
            gpu_matvec(lw.ffn_gate_shexp->data, lw.ffn_gate_shexp->dtype, d_in, d_ffn_gate_, H, cfg_.ffn_dim, 1.0f, false, st);
            gpu_matvec(lw.ffn_up_shexp->data, lw.ffn_up_shexp->dtype, d_in, d_ffn_up_, H, cfg_.ffn_dim, 1.0f, false, st);
            gpu_swiglu_inplace(d_ffn_gate_, d_ffn_up_, cfg_.ffn_dim, st);
            gpu_matvec(lw.ffn_down_shexp->data, lw.ffn_down_shexp->dtype, d_ffn_gate_, d_out, cfg_.ffn_dim, H, 1.0f, false, st);
            gpu_scale_by_sigmoid_scalar(d_out, d_shexp_gate_s_, H, st);

            for (size_t i = 0; i < hot_ids.size(); ++i) {
                const HotExpertSlot* slot = moe_.hot_cache().lookup(l, hot_ids[i]);
                if (!slot) continue;
                gpu_matvec(slot->d_gate, slot->gate_type, d_in, d_ffn_gate_, H, cfg_.ffn_dim, 1.0f, false, st);
                gpu_matvec(slot->d_up,   slot->up_type,   d_in, d_ffn_up_,   H, cfg_.ffn_dim, 1.0f, false, st);
                gpu_swiglu_inplace(d_ffn_gate_, d_ffn_up_, cfg_.ffn_dim, st);
                gpu_matvec(slot->d_down, slot->down_type, d_ffn_gate_, d_out, cfg_.ffn_dim, H, hot_wts[i], true, st);
            }
        };

        const SplitDispatchStats ds = moe_.dispatch_layer(
            l, lw.moe_exps, d_branch_in_, d_topk_idx_, d_topk_wt_,
            d_gpu_moe_out_, d_branch_out_, stream_, gpu_moe_fn
        );
        if (diagnostic_trace_) {
            const auto& buf = moe_.staging();
            diagnostic_trace_->push_back({{buf.h_hidden_in, buf.h_hidden_in + H},
                                          {buf.h_router_indices, buf.h_router_indices + cfg_.top_k}});
        }
        total_hot  += ds.hot_gpu_experts;
        total_cold += ds.cold_cpu_experts;

        if (hot_cache_enabled_ && hot_promotions_enabled_ &&
            cfg_.hot_promote_thresh > 0 &&
            promotions_done < cfg_.max_promotions_per_token &&
            hot_arena_.capacity_experts() > 0) {
            const auto& stg = moe_.staging();
            for (uint32_t k = 0; k < cfg_.top_k; ++k) {
                const int32_t eid = stg.h_router_indices[k];
                if (moe_.hot_cache().lookup(l, eid) == nullptr &&
                    moe_.hot_cache().access_count(l, eid) >= cfg_.hot_promote_thresh) {
                    hot_arena_.promote_expert(l, eid, lw.moe_exps, moe_.hot_cache(), stream_);
                    ++promotions_done;
                    break;
                }
            }
        }

        gpu_hc_post_scatter(d_streams_4x_, d_branch_out_, d_hc_down_260_ + 256, H, eff_inj, stream_);
    }

    if (d_mtp_prev_H_) {
        check_cuda_m(
            cudaMemcpyAsync(d_mtp_prev_H_, d_streams_4x_, hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream_),
            "save d_mtp_prev_H"
        );
    }

    gpu_grouped_rmsnorm(d_streams_4x_, static_cast<const float*>(output_hc_norm_->data), d_hc_norm_, H, cfg_.hc_count, cfg_.rms_eps, stream_);
    gpu_matvec(output_hc_down_->data, output_hc_down_->dtype, d_hc_norm_, d_hc_down_260_, hc_dim, 256, af.hc_down_scale, false, stream_);
    gpu_silu_inplace(d_hc_down_260_, 256, stream_);
    gpu_matvec(output_hc_up_->data, output_hc_up_->dtype, d_hc_down_260_, d_hc_up_4x_, 256, hc_dim, 1.0f, false, stream_);
    gpu_hc_gated_mix(d_hc_norm_, d_hc_up_4x_, d_branch_in_, H, af.hc_mix_scale, stream_);

    gpu_matvec(output_weight_->data, output_weight_->dtype, d_branch_in_, d_logits_, H, cfg_.vocab_size, 1.0f, false, stream_);

    int32_t next_tok = 0;
    if (sampler.temperature <= 0.0f) {
        gpu_argmax(d_logits_, cfg_.vocab_size, d_next_token_, stream_);
        check_cuda_m(cudaMemcpyAsync(&next_tok, d_next_token_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_), "D2H next_tok");
        check_cuda_m(cudaStreamSynchronize(stream_), "sync forward_token");
    } else {
        next_tok = sample_logits_cpu(sampler);
    }

    const auto t1 = std::chrono::steady_clock::now();
    return ForwardStats{
        next_tok,
        total_hot,
        total_cold,
        ple_ok,
        std::chrono::duration<double, std::milli>(t1 - t0).count()
    };
}

// ============================================================================
// Phase 4B: Layer-40 MTP Forward Pass (100% GPU-Resident, Zero CPU Sync)
// ============================================================================

void Qwen4Model::set_adaptive_cache(bool enable, bool phase4_control) {
    if (adaptive_requested_ == enable && phase4_control_ == phase4_control) return;
    phase4_control_ = phase4_control;
    if (adaptive_) update_adaptive_cache(true);
    adaptive_.reset();
    adaptive_stats_ = {};
    adaptive_requested_ = enable;
    if (enable) init_adaptive_cache();
}

void Qwen4Model::init_adaptive_cache() {
    if (!static_hot_expert_count() || cfg_.top_k != 8 || cfg_.num_layers != kHotLayerLimit) return;
    auto state = std::make_unique<AdaptiveCache>();
    for (uint32_t l = 0; l < kHotLayerLimit; ++l) {
        const bool iq4 = l >= kHotIq3sLayers;
        const uint32_t capacity = iq4 ? static_hot_iq4xs_count_ : static_hot_count_;
        for (uint32_t e = 0; e < 256; ++e) {
            const int32_t slot = static_hot_slot_[l][e];
            state->original_hot[l * 256 + e] = slot >= 0;
            if (slot < 0 || uint32_t(slot) < capacity - capacity / 5) continue;
            const uint32_t key = l * 256 + e;
            state->slots[iq4].push_back({uint32_t(slot), key, key});
        }
    }
    if (state->slots[0].empty() && state->slots[1].empty()) return;
    std::printf("[Adaptive] movable IQ3_S=%zu IQ4_XS=%zu schedule=%s\n",
                state->slots[0].size(), state->slots[1].size(), phase4_control_ ? "32" : "32 through 128 then every 128");
    adaptive_ = std::move(state);
}

uint32_t Qwen4Model::cache_window(uint32_t pos) const noexcept {
    if (!adaptive_) return kMaxVerifyBatch;
    // Absolute positions keep placement invariant to draft width and prefill splits.
    // Fill the movable slots early, then amortize uploads and clipped drafts.
    // Four initial upload budgets can populate the full movable tail.
    const uint32_t period = phase4_control_ || pos < AdaptiveCache::steady
        ? AdaptiveCache::initial : AdaptiveCache::steady;
    return period - pos % period;
}

// Route rows are provisional until verification and rollback finish. The
// accepted path is either [0,1,...] or [0,branch_b_idx,branch_b_idx+1].
void Qwen4Model::commit_routes(uint32_t start, uint32_t count, uint32_t alternate) {
    if (!adaptive_) return;
    if (count > cache_window(start) || count > kMaxVerifyBatch ||
        (alternate && alternate + count - 1 > kMaxVerifyBatch))
        throw std::logic_error("adaptive cache boundary crossed");
    for (uint32_t l = 0; l < kHotLayerLimit; ++l) {
        for (uint32_t t = 0; t < count; ++t) {
            const uint32_t row = alternate && t ? alternate + t - 1 : t;
            for (int32_t e : adaptive_->routes[l][row]) {
                if (uint32_t(e) >= 256) continue;
                ++adaptive_->scores[l * 256 + e];
                ++adaptive_stats_.routes;
                adaptive_stats_.hits += static_hot_slot_[l][e] >= 0;
                adaptive_stats_.original_hits += adaptive_->original_hot[l * 256 + e];
            }
        }
    }
    if (count == cache_window(start)) update_adaptive_cache(false);
}

void Qwen4Model::update_adaptive_cache(bool restore) {
    auto& state = *adaptive_;
    const auto begin = std::chrono::steady_clock::now();
    bool changed = false;
    for (int group = 0; group < 2; ++group) {
        auto& slots = state.slots[group];
        if (slots.empty()) continue;
        const size_t gate = group ? static_hot_iq4xs_gate_b_ : static_hot_gate_bytes_;
        const size_t up = group ? static_hot_iq4xs_up_b_ : static_hot_up_bytes_;
        const size_t down = group ? static_hot_iq4xs_down_b_ : static_hot_down_bytes_;
        auto load = [&](AdaptiveCache::Slot& slot, uint32_t key) {
            const auto& me = layers_[key / 256].moe_exps;
            const auto copy = [&](uint8_t* dst, const TensorDescriptor* src, size_t bytes) {
                check_cuda_m(cudaMemcpyAsync(dst + slot.index * bytes,
                    static_cast<const uint8_t*>(src->data) + (key % 256) * bytes,
                    bytes, cudaMemcpyHostToDevice, stream_), "adaptive expert upload");
            };
            copy(group ? d_static_hot_iq4xs_gate_ : d_static_hot_gate_, me.gate_exps, gate);
            copy(group ? d_static_hot_iq4xs_up_ : d_static_hot_up_, me.up_exps, up);
            copy(group ? d_static_hot_iq4xs_down_ : d_static_hot_down_, me.down_exps, down);
            slot.key = key;
            changed = true;
            if (!restore) {
                ++adaptive_stats_.swaps;
                adaptive_stats_.bytes += gate + up + down;
            }
        };
        if (restore) {
            // An original expert can now occupy another movable slot.
            // Invalidate the whole tail before restoring individual entries.
            for (const auto& slot : slots) static_hot_slot_[slot.key / 256][slot.key % 256] = -1;
            for (auto& slot : slots) if (slot.key != slot.original) load(slot, slot.original);
        } else {
            const uint32_t first = group ? kHotIq3sLayers : 0;
            const uint32_t last = group ? kHotLayerLimit : kHotIq3sLayers;
            std::vector<uint32_t> candidates;
            for (uint32_t l = first; l < last; ++l)
                for (uint32_t e = 0; e < 256; ++e)
                    if (static_hot_slot_[l][e] < 0 && state.scores[l * 256 + e] >= 3)
                        candidates.push_back(l * 256 + e);
            // Bound uploads to 24 MiB of IQ3_S and 8 MiB of IQ4_XS per window.
            const size_t budget = (group ? 8u : 24u) * 1024u * 1024u;
            const size_t n = std::min({slots.size(), candidates.size(), budget / (gate + up + down)});
            auto hotter = [&](uint32_t a, uint32_t b) {
                return state.scores[a] != state.scores[b] ? state.scores[a] > state.scores[b] : a < b;
            };
            std::partial_sort(candidates.begin(), candidates.begin() + n, candidates.end(), hotter);
            std::partial_sort(slots.begin(), slots.begin() + n, slots.end(),
                [&](const auto& a, const auto& b) { return hotter(b.key, a.key); });
            for (size_t i = 0; i < n; ++i) {
                auto& victim = slots[i];
                if (state.scores[candidates[i]] < state.scores[victim.key] + 3) break;
                static_hot_slot_[victim.key / 256][victim.key % 256] = -1;
                load(victim, candidates[i]);
            }
        }
        for (const auto& slot : slots) static_hot_slot_[slot.key / 256][slot.key % 256] = int32_t(slot.index);
    }
    if (changed) {
        // Graphs read these same addresses on stream_. Publish only after
        // all three weight planes and finish before reusing the host map.
        check_cuda_m(cudaMemcpyAsync(d_static_hot_slot_, static_hot_slot_.data(), sizeof(static_hot_slot_),
                                    cudaMemcpyHostToDevice, stream_), "adaptive slot map");
        check_cuda_m(cudaStreamSynchronize(stream_), "adaptive cache commit");
    }
    if (!restore) {
        size_t free = 0, total = 0;
        check_cuda_m(cudaMemGetInfo(&free, &total), "adaptive VRAM telemetry");
        adaptive_stats_.min_free_mib = std::min(adaptive_stats_.min_free_mib, free / (1024 * 1024));
        for (auto& score : state.scores) score >>= 1;
        adaptive_stats_.update_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - begin).count();
    }
}

void Qwen4Model::clear_static_hot_cache() {
    adaptive_.reset();
    adaptive_stats_ = {};
    if (static_hot_expert_count() > 0u) {
        destroy_cuda_graphs();
    }
    free_dev(d_static_hot_slot_);
    free_dev(d_static_hot_gate_);
    free_dev(d_static_hot_up_);
    free_dev(d_static_hot_down_);
    free_dev(d_static_hot_iq4xs_gate_);
    free_dev(d_static_hot_iq4xs_up_);
    free_dev(d_static_hot_iq4xs_down_);
    free_dev(d_static_hot_in_);
    free_dev(d_static_hot_tmp_);
    free_dev(d_static_hot_out_);
    for (auto& row : static_hot_slot_) row.fill(-1);
    static_hot_count_        = 0u;
    static_hot_iq4xs_count_  = 0u;
    static_hot_gate_bytes_   = 0u;
    static_hot_up_bytes_     = 0u;
    static_hot_down_bytes_   = 0u;
    static_hot_iq4xs_gate_b_ = 0u;
    static_hot_iq4xs_up_b_   = 0u;
    static_hot_iq4xs_down_b_ = 0u;
}

bool Qwen4Model::load_hot_freq_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const auto sz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0, std::ios::beg);
    constexpr size_t kLegacy24Bytes = size_t(24) * 256u * sizeof(uint32_t);
    constexpr size_t kFull40Bytes   = size_t(40) * 256u * sizeof(uint32_t);
    for (auto& row : expert_freq_) row.fill(0u);
    if (sz == kFull40Bytes) {
        ifs.read(reinterpret_cast<char*>(expert_freq_.data()), static_cast<std::streamsize>(kFull40Bytes));
        loaded_hot_freq_legacy_24_ = false;
        return ifs.gcount() == static_cast<std::streamsize>(kFull40Bytes);
    }
    if (sz == kLegacy24Bytes) {
        ifs.read(reinterpret_cast<char*>(expert_freq_.data()), static_cast<std::streamsize>(kLegacy24Bytes));
        loaded_hot_freq_legacy_24_ = true;
        return ifs.gcount() == static_cast<std::streamsize>(kLegacy24Bytes);
    }
    return false;
}

bool Qwen4Model::save_hot_freq_file(const std::string& path) {
    // Cross-domain additive merge with gentle 0.75x decay of prior saved counts (supports 24L or 40L files)
    {
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (ifs) {
            const auto sz = static_cast<size_t>(ifs.tellg());
            ifs.seekg(0, std::ios::beg);
            constexpr size_t kLegacy24Bytes = size_t(24) * 256u * sizeof(uint32_t);
            constexpr size_t kFull40Bytes   = size_t(40) * 256u * sizeof(uint32_t);
            uint32_t prev_layers = 0u;
            if (sz == kFull40Bytes)        prev_layers = 40u;
            else if (sz == kLegacy24Bytes) prev_layers = 24u;
            if (prev_layers > 0u) {
                std::array<std::array<uint32_t, 256>, kHotLayerLimit> prev{};
                const size_t read_b = static_cast<size_t>(prev_layers) * 256u * sizeof(uint32_t);
                ifs.read(reinterpret_cast<char*>(prev.data()), static_cast<std::streamsize>(read_b));
                if (ifs.gcount() == static_cast<std::streamsize>(read_b)) {
                    for (uint32_t l = 0; l < prev_layers; ++l) {
                        for (uint32_t e = 0; e < 256u; ++e) {
                            const uint64_t merged = (static_cast<uint64_t>(prev[l][e]) * 3ull) / 4ull
                                                  + static_cast<uint64_t>(expert_freq_[l][e]);
                            expert_freq_[l][e] = static_cast<uint32_t>(std::min<uint64_t>(merged, UINT32_MAX));
                        }
                    }
                }
            }
        }
    }

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(expert_freq_.data()), static_cast<std::streamsize>(sizeof(expert_freq_)));
    if (ofs) loaded_hot_freq_legacy_24_ = false;
    return static_cast<bool>(ofs);
}

uint32_t Qwen4Model::build_static_iq3s_hot_cache(uint32_t max_budget_mib, uint32_t min_free_vram_mib) {
    clear_static_hot_cache();
    destroy_cuda_graphs();
    check_cuda_m(cudaStreamSynchronize(stream_), "sync before HotCache cudaMemGetInfo");
    if (cfg_.num_layers < kHotIq3sLayers || cfg_.num_experts != 256u) {
        return 0u;
    }

    const size_t g3_b = layers_[0].moe_exps.gate_exps->nb[2];
    const size_t u3_b = layers_[0].moe_exps.up_exps->nb[2];
    const size_t d3_b = layers_[0].moe_exps.down_exps->nb[2];
    for (uint32_t l = 0; l < kHotIq3sLayers; ++l) {
        const auto& me = layers_[l].moe_exps;
        if (!me.gate_exps || !me.up_exps || !me.down_exps ||
            me.gate_exps->dtype != GGML_TYPE_IQ3_S ||
            me.up_exps->dtype   != GGML_TYPE_IQ3_S ||
            me.down_exps->dtype != GGML_TYPE_Q4_K  ||
            me.gate_exps->nb[2] != g3_b || me.up_exps->nb[2] != u3_b || me.down_exps->nb[2] != d3_b) {
            return 0u;
        }
    }

    bool   has_iq4xs = (cfg_.num_layers >= kHotLayerLimit);
    size_t g4_b = 0u, u4_b = 0u, d4_b = 0u;
    if (has_iq4xs) {
        g4_b = layers_[kHotIq3sLayers].moe_exps.gate_exps->nb[2];
        u4_b = layers_[kHotIq3sLayers].moe_exps.up_exps->nb[2];
        d4_b = layers_[kHotIq3sLayers].moe_exps.down_exps->nb[2];
        for (uint32_t l = kHotIq3sLayers; l < kHotLayerLimit; ++l) {
            const auto& me = layers_[l].moe_exps;
            if (!me.gate_exps || !me.up_exps || !me.down_exps ||
                me.gate_exps->dtype != GGML_TYPE_IQ4_XS ||
                me.up_exps->dtype   != GGML_TYPE_IQ4_XS ||
                me.down_exps->dtype != GGML_TYPE_Q4_K   ||
                me.gate_exps->nb[2] != g4_b || me.up_exps->nb[2] != u4_b || me.down_exps->nb[2] != d4_b) {
                has_iq4xs = false;
                break;
            }
        }
    }

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        return 0u;
    }
    const size_t free_mib  = free_b / (1024ull * 1024ull);
    const size_t res_mib   = static_cast<size_t>(min_free_vram_mib);
    const size_t allow_mib = (free_mib > res_mib) ? std::min<size_t>(max_budget_mib, free_mib - res_mib) : 0ull;
    const size_t budget_b  = allow_mib * 1024ull * 1024ull;
    const size_t per_iq3_b = g3_b + u3_b + d3_b;
    const size_t per_iq4_b = g4_b + u4_b + d4_b;
    if (budget_b < per_iq3_b) {
        std::printf("[HotCache] Skipped (free=%zu MiB <= reserve=%zu MiB)\n", free_mib, res_mib);
        return 0u;
    }

    struct HotEntry {
        double   score;
        uint32_t freq;
        uint32_t layer;
        uint32_t eid;
    };
    std::vector<HotEntry> all_e;
    all_e.reserve(kHotLayerLimit * 256u);
    for (uint32_t l = 0; l < kHotLayerLimit; ++l) {
        const bool is_iq3 = (l < kHotIq3sLayers);
        if (!is_iq3 && !has_iq4xs) continue;

        uint64_t layer_total = 0u;
        for (uint32_t eid = 0; eid < 256u; ++eid) {
            layer_total += static_cast<uint64_t>(expert_freq_[l][eid]);
        }
        if (layer_total == 0u) continue;

        // Per-layer probability-normalized cost-weighted Zipf score:
        // immune to L0-23 having larger legacy accumulated totals than L24-39.
        const double inv_tot = 1.0 / static_cast<double>(layer_total);
        const double wt_mul  = is_iq3 ? (1.55 / 1.422) : (1.00 / 1.622);
        for (uint32_t eid = 0; eid < 256u; ++eid) {
            const uint32_t f = expert_freq_[l][eid];
            if (f > 0u) {
                const double prob = static_cast<double>(f) * inv_tot;
                all_e.push_back({ prob * wt_mul, f, l, eid });
            }
        }
    }
    if (all_e.empty()) {
        return 0u;
    }

    auto cmp_he = [](const HotEntry& a, const HotEntry& b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.freq  != b.freq)  return a.freq  > b.freq;
        if (a.layer != b.layer) return a.layer < b.layer;
        return a.eid < b.eid;
    };
    std::sort(all_e.begin(), all_e.end(), cmp_he);

    std::vector<HotEntry> chosen_iq3, chosen_iq4;
    size_t used_b = 0u;
    for (const auto& he : all_e) {
        const bool   is_iq3 = (he.layer < kHotIq3sLayers);
        const size_t need   = is_iq3 ? per_iq3_b : per_iq4_b;
        if (used_b + need > budget_b) continue;
        if (is_iq3) chosen_iq3.push_back(he);
        else        chosen_iq4.push_back(he);
        used_b += need;
    }

    const uint32_t n3 = static_cast<uint32_t>(chosen_iq3.size());
    const uint32_t n4 = static_cast<uint32_t>(chosen_iq4.size());
    if (n3 == 0u && n4 == 0u) return 0u;

    alloc_dev(d_static_hot_slot_, static_cast<size_t>(kHotLayerLimit) * 256u,                  "d_static_hot_slot");
    alloc_dev(d_static_hot_in_,   static_cast<size_t>(kMaxVerifyBatch) * cfg_.hidden_dim,      "d_static_hot_in");
    alloc_dev(d_static_hot_tmp_,  static_cast<size_t>(kMaxVerifyBatch) * cfg_.top_k * cfg_.ffn_dim, "d_static_hot_tmp");
    alloc_dev(d_static_hot_out_,  static_cast<size_t>(kMaxVerifyBatch) * cfg_.hidden_dim,      "d_static_hot_out");

    if (n3 > 0u) {
        alloc_dev(d_static_hot_gate_, static_cast<size_t>(n3) * g3_b, "d_static_hot_gate");
        alloc_dev(d_static_hot_up_,   static_cast<size_t>(n3) * u3_b, "d_static_hot_up");
        alloc_dev(d_static_hot_down_, static_cast<size_t>(n3) * d3_b, "d_static_hot_down");
        for (uint32_t s = 0; s < n3; ++s) {
            const auto& e  = chosen_iq3[s];
            const auto& me = layers_[e.layer].moe_exps;
            check_cuda_m(cudaMemcpyAsync(d_static_hot_gate_ + static_cast<size_t>(s) * g3_b, static_cast<const uint8_t*>(me.gate_exps->data) + static_cast<size_t>(e.eid) * g3_b, g3_b, cudaMemcpyHostToDevice, stream_), "H2D hot iq3 g");
            check_cuda_m(cudaMemcpyAsync(d_static_hot_up_   + static_cast<size_t>(s) * u3_b, static_cast<const uint8_t*>(me.up_exps->data)   + static_cast<size_t>(e.eid) * u3_b, u3_b, cudaMemcpyHostToDevice, stream_), "H2D hot iq3 u");
            check_cuda_m(cudaMemcpyAsync(d_static_hot_down_ + static_cast<size_t>(s) * d3_b, static_cast<const uint8_t*>(me.down_exps->data) + static_cast<size_t>(e.eid) * d3_b, d3_b, cudaMemcpyHostToDevice, stream_), "H2D hot iq3 d");
            static_hot_slot_[e.layer][e.eid] = static_cast<int32_t>(s);
        }
    }

    if (n4 > 0u) {
        alloc_dev(d_static_hot_iq4xs_gate_, static_cast<size_t>(n4) * g4_b, "d_static_hot_iq4xs_gate");
        alloc_dev(d_static_hot_iq4xs_up_,   static_cast<size_t>(n4) * u4_b, "d_static_hot_iq4xs_up");
        alloc_dev(d_static_hot_iq4xs_down_, static_cast<size_t>(n4) * d4_b, "d_static_hot_iq4xs_down");
        for (uint32_t s = 0; s < n4; ++s) {
            const auto& e  = chosen_iq4[s];
            const auto& me = layers_[e.layer].moe_exps;
            check_cuda_m(cudaMemcpyAsync(d_static_hot_iq4xs_gate_ + static_cast<size_t>(s) * g4_b, static_cast<const uint8_t*>(me.gate_exps->data) + static_cast<size_t>(e.eid) * g4_b, g4_b, cudaMemcpyHostToDevice, stream_), "H2D hot iq4 g");
            check_cuda_m(cudaMemcpyAsync(d_static_hot_iq4xs_up_   + static_cast<size_t>(s) * u4_b, static_cast<const uint8_t*>(me.up_exps->data)   + static_cast<size_t>(e.eid) * u4_b, u4_b, cudaMemcpyHostToDevice, stream_), "H2D hot iq4 u");
            check_cuda_m(cudaMemcpyAsync(d_static_hot_iq4xs_down_ + static_cast<size_t>(s) * d4_b, static_cast<const uint8_t*>(me.down_exps->data) + static_cast<size_t>(e.eid) * d4_b, d4_b, cudaMemcpyHostToDevice, stream_), "H2D hot iq4 d");
            static_hot_slot_[e.layer][e.eid] = static_cast<int32_t>(s);
        }
    }

    check_cuda_m(
        cudaMemcpyAsync(d_static_hot_slot_, static_hot_slot_.data(),
                        static_cast<size_t>(kHotLayerLimit) * 256u * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream_),
        "H2D d_static_hot_slot"
    );
    check_cuda_m(cudaStreamSynchronize(stream_), "sync build_static_hot_cache");

    destroy_cuda_graphs();

    static_hot_count_        = n3;
    static_hot_iq4xs_count_  = n4;
    static_hot_gate_bytes_   = g3_b;
    static_hot_up_bytes_     = u3_b;
    static_hot_down_bytes_   = d3_b;
    static_hot_iq4xs_gate_b_ = g4_b;
    static_hot_iq4xs_up_b_   = u4_b;
    static_hot_iq4xs_down_b_ = d4_b;

    size_t after_free = 0, after_total = 0;
    cudaMemGetInfo(&after_free, &after_total);
    const double used_mib = static_cast<double>(used_b) / (1024.0 * 1024.0);
    const double free_gib = static_cast<double>(after_free) / (1024.0 * 1024.0 * 1024.0);
    std::printf("[HotCache] Static blk.0..39: %u experts (L0-23=%u IQ3_S + L24-39=%u IQ4_XS | %.1f MiB VRAM) | VRAM free: %.2f GiB\n",
                n3 + n4, n3, n4, used_mib, free_gib);
    if (adaptive_requested_) init_adaptive_cache();
    return n3 + n4;
}

float Qwen4Model::self_test_static_hot_expert() {
    if (static_hot_count_ == 0u) return -1.0f;
    uint32_t test_l = 0u;
    int32_t  test_e = -1;
    int32_t  slot   = -1;
    for (uint32_t l = 0; l < kHotIq3sLayers && slot < 0; ++l) {
        for (int32_t e = 0; e < 256; ++e) {
            if (static_hot_slot_[l][e] >= 0) {
                test_l = l; test_e = e; slot = static_hot_slot_[l][e];
                break;
            }
        }
    }
    if (slot < 0) return -1.0f;

    const uint32_t H = cfg_.hidden_dim;
    const uint32_t F = cfg_.ffn_dim;
    std::vector<float> h_x(H, 0.0f);
    for (uint32_t i = 0; i < H; ++i) {
        h_x[i] = 0.05f * std::sin(static_cast<float>(i) * 0.13f);
    }
    std::vector<float> h_gpu(H, 0.0f);
    std::vector<float> h_cpu(H, 0.0f);

    const uint8_t* g_ptr = d_static_hot_gate_ + static_cast<size_t>(slot) * static_hot_gate_bytes_;
    const uint8_t* u_ptr = d_static_hot_up_   + static_cast<size_t>(slot) * static_hot_up_bytes_;
    const uint8_t* d_ptr = d_static_hot_down_ + static_cast<size_t>(slot) * static_hot_down_bytes_;

    check_cuda_m(cudaMemcpyAsync(d_static_hot_in_, h_x.data(), H * sizeof(float), cudaMemcpyHostToDevice, stream_), "selftest H2D x");
    gpu_matvec(g_ptr, GGML_TYPE_IQ3_S, d_static_hot_in_, d_static_hot_tmp_,     H, F, 1.0f, false, stream_);
    gpu_matvec(u_ptr, GGML_TYPE_IQ3_S, d_static_hot_in_, d_static_hot_tmp_ + F, H, F, 1.0f, false, stream_);
    gpu_swiglu_inplace(d_static_hot_tmp_, d_static_hot_tmp_ + F, F, stream_);
    gpu_matvec(d_ptr, GGML_TYPE_Q4_K,  d_static_hot_tmp_, d_static_hot_out_,    F, H, 1.0f, false, stream_);
    check_cuda_m(cudaMemcpyAsync(h_gpu.data(), d_static_hot_out_, H * sizeof(float), cudaMemcpyDeviceToHost, stream_), "selftest D2H y");
    check_cuda_m(cudaStreamSynchronize(stream_), "selftest sync");

    const float wt = 1.0f;
    moe_.run_cpu_experts_direct(layers_[test_l].moe_exps, h_x.data(), &test_e, &wt, 1u, h_cpu.data());

    float max_err = 0.0f;
    for (uint32_t i = 0; i < H; ++i) {
        max_err = std::max(max_err, std::fabs(h_gpu[i] - h_cpu[i]));
    }
    return max_err;
}

float Qwen4Model::self_test_static_hot_iq4xs_expert() {
    if (static_hot_iq4xs_count_ == 0u) return -1.0f;
    uint32_t test_l = kHotIq3sLayers;
    int32_t  test_e = -1;
    int32_t  slot   = -1;
    for (uint32_t l = kHotIq3sLayers; l < kHotLayerLimit && slot < 0; ++l) {
        for (int32_t e = 0; e < 256; ++e) {
            if (static_hot_slot_[l][e] >= 0) {
                test_l = l; test_e = e; slot = static_hot_slot_[l][e];
                break;
            }
        }
    }
    if (slot < 0) return -1.0f;

    const uint32_t H = cfg_.hidden_dim;
    const uint32_t F = cfg_.ffn_dim;
    std::vector<float> h_x(H, 0.0f);
    for (uint32_t i = 0; i < H; ++i) {
        h_x[i] = 0.05f * std::sin(static_cast<float>(i) * 0.17f);
    }
    std::vector<float> h_gpu(H, 0.0f);
    std::vector<float> h_cpu(H, 0.0f);

    int32_t h_idx[8] = { test_e, -1, -1, -1, -1, -1, -1, -1 };
    float   h_wt[8]  = { 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    check_cuda_m(cudaMemcpyAsync(d_static_hot_in_, h_x.data(), H * sizeof(float), cudaMemcpyHostToDevice, stream_), "st iq4 x");
    check_cuda_m(cudaMemcpyAsync(d_batch_topk_idx_, h_idx, sizeof(h_idx), cudaMemcpyHostToDevice, stream_), "st iq4 idx");
    check_cuda_m(cudaMemcpyAsync(d_batch_topk_wt_,  h_wt,  sizeof(h_wt),  cudaMemcpyHostToDevice, stream_), "st iq4 wt");
    check_cuda_m(cudaMemsetAsync(d_static_hot_out_, 0, H * sizeof(float), stream_), "st iq4 zero");

    gpu_static_hot_moe_iq4xs_q4k_fused(
        d_static_hot_iq4xs_gate_, d_static_hot_iq4xs_up_, d_static_hot_iq4xs_down_,
        static_hot_iq4xs_gate_b_, static_hot_iq4xs_up_b_, static_hot_iq4xs_down_b_,
        d_static_hot_slot_ + static_cast<size_t>(test_l) * 256u,
        d_batch_topk_idx_, d_batch_topk_wt_,
        d_static_hot_in_, d_static_hot_tmp_, d_static_hot_out_,
        H, F, 1u, 1u, stream_
    );
    check_cuda_m(cudaMemcpyAsync(h_gpu.data(), d_static_hot_out_, H * sizeof(float), cudaMemcpyDeviceToHost, stream_), "st iq4 D2H");
    check_cuda_m(cudaStreamSynchronize(stream_), "st iq4 sync");

    const float wt = 1.0f;
    moe_.run_cpu_experts_direct(layers_[test_l].moe_exps, h_x.data(), &test_e, &wt, 1u, h_cpu.data());

    float max_err = 0.0f;
    for (uint32_t i = 0; i < H; ++i) {
        max_err = std::max(max_err, std::fabs(h_gpu[i] - h_cpu[i]));
    }
    return max_err;
}

void Qwen4Model::self_test_strike2_kernels() {
    if (layers_.empty()) return;
    const uint32_t H  = cfg_.hidden_dim;
    const uint32_t F  = cfg_.ffn_dim;
    const uint32_t B  = 3u;
    const auto&    lw = layers_[0];

    auto max_diff_h = [&](const float* d_a, const float* d_b, size_t n) -> float {
        std::vector<float> a(n), b(n);
        check_cuda_m(cudaMemcpyAsync(a.data(), d_a, n * sizeof(float), cudaMemcpyDeviceToHost, stream_), "st2 D2H a");
        check_cuda_m(cudaMemcpyAsync(b.data(), d_b, n * sizeof(float), cudaMemcpyDeviceToHost, stream_), "st2 D2H b");
        check_cuda_m(cudaStreamSynchronize(stream_), "st2 sync");
        float mx = 0.0f;
        for (size_t i = 0; i < n; ++i) mx = std::max(mx, std::fabs(a[i] - b[i]));
        return mx;
    };

    // Prepare deterministic inputs on device
    std::vector<float> hx(B * H);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = 0.05f * std::sin(static_cast<float>(i) * 0.17f);
    check_cuda_m(cudaMemcpyAsync(d_batch_branch_in_, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice, stream_), "st2 H2D x");

    std::vector<float> hxn(B * cfg_.hc_count * H);
    for (size_t i = 0; i < hxn.size(); ++i) hxn[i] = 0.05f * std::cos(static_cast<float>(i) * 0.11f);
    check_cuda_m(cudaMemcpyAsync(d_batch_hc_norm_, hxn.data(), hxn.size() * sizeof(float), cudaMemcpyHostToDevice, stream_), "st2 H2D xn");

    std::vector<float> hd(B * 260u);
    for (size_t i = 0; i < hd.size(); ++i) hd[i] = 0.1f * std::sin(static_cast<float>(i) * 0.23f);
    check_cuda_m(cudaMemcpyAsync(d_batch_hc_down_260_, hd.data(), hd.size() * sizeof(float), cudaMemcpyHostToDevice, stream_), "st2 H2D hd");

    // 1. Q8_0 __dp4a vs FP32 Q8_0 ref (wide-K shexp gate 2048->512, B=3)
    float err_q8 = -1.0f;
    if (lw.ffn_gate_shexp && lw.ffn_gate_shexp->dtype == GGML_TYPE_Q8_0) {
        gpu_matvec_batch(lw.ffn_gate_shexp->data, GGML_TYPE_Q8_0, d_batch_branch_in_, d_batch_ffn_gate_, H, F, B, 1.0f, false, stream_);
        gpu_selftest_q8_0_ref_batch(lw.ffn_gate_shexp->data, d_batch_branch_in_, d_batch_ffn_up_, H, F, B, 1.0f, stream_);
        err_q8 = max_diff_h(d_batch_ffn_gate_, d_batch_ffn_up_, B * F);
    }

    // 2. Fused shexp gate+up+swiglu vs 3-kernel Q8_0 __dp4a chain
    float err_shexp = -1.0f;
    if (lw.ffn_gate_shexp && lw.ffn_up_shexp &&
        lw.ffn_gate_shexp->dtype == GGML_TYPE_Q8_0 && lw.ffn_up_shexp->dtype == GGML_TYPE_Q8_0) {
        gpu_fused_gate_up_swiglu_batch(
            lw.ffn_gate_shexp->data, GGML_TYPE_Q8_0,
            lw.ffn_up_shexp->data,   GGML_TYPE_Q8_0,
            d_batch_branch_in_, d_batch_gpu_moe_out_, H, F, B, stream_
        );
        gpu_matvec_batch(lw.ffn_gate_shexp->data, GGML_TYPE_Q8_0, d_batch_branch_in_, d_batch_ffn_gate_, H, F, B, 1.0f, false, stream_);
        gpu_matvec_batch(lw.ffn_up_shexp->data,   GGML_TYPE_Q8_0, d_batch_branch_in_, d_batch_ffn_up_,   H, F, B, 1.0f, false, stream_);
        gpu_swiglu_inplace(d_batch_ffn_gate_, d_batch_ffn_up_, B * F, stream_);
        err_shexp = max_diff_h(d_batch_gpu_moe_out_, d_batch_ffn_gate_, B * F);
    }

    // 3. Fused hc_up + silu + gated_mix vs 3-kernel reference (using FP32 Q8_0 ref for hc_up)
    float err_hc = -1.0f;
    if (lw.hc_attn_up && lw.hc_attn_up->dtype == GGML_TYPE_Q8_0) {
        gpu_hc_up_gated_mix_batch(lw.hc_attn_up->data, GGML_TYPE_Q8_0,
                                  d_batch_hc_norm_, d_batch_hc_down_260_, d_batch_branch_out_,
                                  H, cfg_.hc_count, 260u, B, cfg_.arch.hc_mix_scale, stream_);
        gpu_silu_inplace_strided_batch(d_batch_hc_down_260_, 256u, 260u, B, stream_);
        gpu_matvec_batch(lw.hc_attn_up->data, GGML_TYPE_Q8_0, d_batch_hc_down_260_, d_batch_hc_up_4x_, 256u, cfg_.hc_count * H, B, 1.0f, false, stream_, 260u);
        gpu_hc_gated_mix_batch(d_batch_hc_norm_, d_batch_hc_up_4x_, d_batch_branch_in_, H, B, cfg_.arch.hc_mix_scale, stream_);
        err_hc = max_diff_h(d_batch_branch_out_, d_batch_branch_in_, B * H);
    }

    // 4. Vectorized Q6_K batch (first 256 rows of output_weight_, B=3) & indexed Q6_K (B=1)
    float err_q6k_b = -1.0f;
    float err_q6k_i = -1.0f;
    if (output_weight_ && output_weight_->dtype == GGML_TYPE_Q6_K) {
        check_cuda_m(cudaMemcpyAsync(d_batch_branch_in_, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice, stream_), "st2 H2D x2");
        constexpr uint32_t kRows = 256u;
        gpu_matvec_batch(output_weight_->data, GGML_TYPE_Q6_K, d_batch_branch_in_, d_batch_logits_, H, kRows, B, 1.0f, false, stream_);
        gpu_selftest_q6_K_ref_batch(output_weight_->data, d_batch_branch_in_, d_logits_, H, kRows, B, 1.0f, stream_);
        err_q6k_b = max_diff_h(d_batch_logits_, d_logits_, B * kRows);

        std::vector<int32_t> h_ids(kRows);
        for (uint32_t i = 0; i < kRows; ++i) h_ids[i] = static_cast<int32_t>(i);
        int32_t* d_ids = nullptr;
        alloc_dev(d_ids, kRows, "st2 d_ids");
        check_cuda_m(cudaMemcpyAsync(d_ids, h_ids.data(), kRows * sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "st2 H2D ids");
        const size_t row_bytes = output_weight_->nb[1] ? output_weight_->nb[1] : ggml_row_size(output_weight_->dtype, H);
        gpu_matvec_q6_K_indexed_rows_vec(output_weight_->data, row_bytes, d_ids, d_batch_branch_in_, d_batch_logits_, H, kRows, stream_);
        gpu_selftest_q6_K_ref_batch(output_weight_->data, d_batch_branch_in_, d_logits_, H, kRows, 1u, 1.0f, stream_);
        err_q6k_i = max_diff_h(d_batch_logits_, d_logits_, kRows);
        free_dev(d_ids);
    }

    std::printf("[SelfTest] Strike #2 GPU Kernels       : q8_soa_fp32=%.2e hc_mix=%.2e shexp=%.2e q6k_batch=%.2e q6k_idx=%.2e\n",
                err_q8, err_hc, err_shexp, err_q6k_b, err_q6k_i);

    // Strike E3.4: Also verify batch_n = 6 (W=6) to cover all active DFlash2 batch paths
    if (kMaxVerifyBatch >= 6u) {
        constexpr uint32_t B6 = 6u;
        std::vector<float> hx6(B6 * H);
        for (size_t i = 0; i < hx6.size(); ++i) hx6[i] = 0.05f * std::sin(static_cast<float>(i) * 0.13f);
        check_cuda_m(cudaMemcpyAsync(d_batch_branch_in_, hx6.data(), hx6.size() * sizeof(float), cudaMemcpyHostToDevice, stream_), "st2b6 H2D x");
        std::vector<float> hxn6(B6 * cfg_.hc_count * H);
        for (size_t i = 0; i < hxn6.size(); ++i) hxn6[i] = 0.05f * std::cos(static_cast<float>(i) * 0.09f);
        check_cuda_m(cudaMemcpyAsync(d_batch_hc_norm_, hxn6.data(), hxn6.size() * sizeof(float), cudaMemcpyHostToDevice, stream_), "st2b6 H2D xn");
        std::vector<float> hd6(B6 * 260u);
        for (size_t i = 0; i < hd6.size(); ++i) hd6[i] = 0.1f * std::sin(static_cast<float>(i) * 0.19f);
        check_cuda_m(cudaMemcpyAsync(d_batch_hc_down_260_, hd6.data(), hd6.size() * sizeof(float), cudaMemcpyHostToDevice, stream_), "st2b6 H2D hd");

        float e_sh_6 = -1.0f, e_hc_6 = -1.0f;
        if (lw.ffn_gate_shexp && lw.ffn_up_shexp &&
            lw.ffn_gate_shexp->dtype == GGML_TYPE_Q8_0 && lw.ffn_up_shexp->dtype == GGML_TYPE_Q8_0) {
            gpu_fused_gate_up_swiglu_batch(lw.ffn_gate_shexp->data, GGML_TYPE_Q8_0, lw.ffn_up_shexp->data, GGML_TYPE_Q8_0,
                                           d_batch_branch_in_, d_batch_gpu_moe_out_, H, F, B6, stream_);
            gpu_matvec_batch(lw.ffn_gate_shexp->data, GGML_TYPE_Q8_0, d_batch_branch_in_, d_batch_ffn_gate_, H, F, B6, 1.0f, false, stream_);
            gpu_matvec_batch(lw.ffn_up_shexp->data,   GGML_TYPE_Q8_0, d_batch_branch_in_, d_batch_ffn_up_,   H, F, B6, 1.0f, false, stream_);
            gpu_swiglu_inplace(d_batch_ffn_gate_, d_batch_ffn_up_, B6 * F, stream_);
            e_sh_6 = max_diff_h(d_batch_gpu_moe_out_, d_batch_ffn_gate_, B6 * F);
        }
        if (lw.hc_attn_up && lw.hc_attn_up->dtype == GGML_TYPE_Q8_0) {
            gpu_hc_up_gated_mix_batch(lw.hc_attn_up->data, GGML_TYPE_Q8_0, d_batch_hc_norm_, d_batch_hc_down_260_,
                                      d_batch_branch_out_, H, cfg_.hc_count, 260u, B6, cfg_.arch.hc_mix_scale, stream_);
            gpu_silu_inplace_strided_batch(d_batch_hc_down_260_, 256u, 260u, B6, stream_);
            gpu_matvec_batch(lw.hc_attn_up->data, GGML_TYPE_Q8_0, d_batch_hc_down_260_, d_batch_hc_up_4x_, 256u, cfg_.hc_count * H, B6, 1.0f, false, stream_, 260u);
            gpu_hc_gated_mix_batch(d_batch_hc_norm_, d_batch_hc_up_4x_, d_batch_branch_in_, H, B6, cfg_.arch.hc_mix_scale, stream_);
            e_hc_6 = max_diff_h(d_batch_branch_out_, d_batch_branch_in_, B6 * H);
        }
        std::printf("[SelfTest] Strike #2 GPU Kernels (B=6) : hc_mix=%.2e shexp=%.2e\n", e_hc_6, e_sh_6);
    }
}

void Qwen4Model::init_draft_vocab(const std::vector<int32_t>& base_ids) {
    if (mtp_graph_post_draft_short_) {
        cudaGraphExecDestroy(mtp_graph_post_draft_short_);
        mtp_graph_post_draft_short_ = nullptr;
    }
    free_dev(d_draft_vocab_ids_);
    h_draft_vocab_ids_.clear();
    draft_vocab_in_set_.assign(cfg_.vocab_size, 0u);
    draft_base_count_ = 0u;
    draft_ctx_cursor_ = 0u;
    draft_ctx_dirty_  = false;

    if (base_ids.empty()) {
        return;
    }

    h_draft_vocab_ids_.reserve(base_ids.size() + kDraftContextSlots);
    for (int32_t id : base_ids) {
        if (id >= 0 && static_cast<uint32_t>(id) < cfg_.vocab_size && !draft_vocab_in_set_[static_cast<size_t>(id)]) {
            draft_vocab_in_set_[static_cast<size_t>(id)] = 1u;
            h_draft_vocab_ids_.push_back(id);
        }
    }
    draft_base_count_ = static_cast<uint32_t>(h_draft_vocab_ids_.size());
    h_draft_vocab_ids_.resize(static_cast<size_t>(draft_base_count_) + kDraftContextSlots, -1);

    if (dflash2_ready_ && h_draft_vocab_ids_.size() > dflash2_logits_vocab_cap_) {
        free_dev(d_dflash2_logits_);
        dflash2_logits_vocab_cap_ = static_cast<uint32_t>(h_draft_vocab_ids_.size());
        alloc_dev(d_dflash2_logits_, static_cast<size_t>(7u) * dflash2_logits_vocab_cap_, "d_dflash2_logits");
    }

    alloc_dev(d_draft_vocab_ids_, h_draft_vocab_ids_.size(), "d_draft_vocab_ids");
    check_cuda_m(
        cudaMemcpyAsync(d_draft_vocab_ids_, h_draft_vocab_ids_.data(),
                        h_draft_vocab_ids_.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_),
        "H2D init d_draft_vocab_ids"
    );
    check_cuda_m(cudaStreamSynchronize(stream_), "sync init d_draft_vocab_ids");
}

void Qwen4Model::register_draft_context_token(int32_t token_id) {
    if (!d_draft_vocab_ids_ || token_id < 0 || static_cast<uint32_t>(token_id) >= draft_vocab_in_set_.size()) {
        return;
    }
    if (draft_vocab_in_set_[static_cast<size_t>(token_id)] != 0u) {
        return; // Already in base tier (1) or active context ring (2)
    }

    const size_t  slot   = static_cast<size_t>(draft_base_count_) + draft_ctx_cursor_;
    const int32_t old_id = h_draft_vocab_ids_[slot];
    if (old_id >= 0 && static_cast<uint32_t>(old_id) < draft_vocab_in_set_.size()) {
        draft_vocab_in_set_[static_cast<size_t>(old_id)] = 0u;
    }

    h_draft_vocab_ids_[slot]                         = token_id;
    draft_vocab_in_set_[static_cast<size_t>(token_id)] = 2u;
    draft_ctx_cursor_                                = (draft_ctx_cursor_ + 1u) % kDraftContextSlots;
    draft_ctx_dirty_                                 = true;
}

int32_t Qwen4Model::mtp_forward_step(
    const float*             d_prev_H_8192,
    int32_t                  next_token_id,
    uint32_t                 mtp_pos,
    bool                     compute_logits,
    const SamplerParams&     sampler,
    std::vector<SparseProb>* out_dist,
    float*                   out_top1_conf
) {
    const uint32_t H       = cfg_.hidden_dim;
    const uint32_t hc_dim  = cfg_.hc_count * H;
    const auto&    af      = cfg_.arch;
    const float    eff_inj = af.hc_inject_scale / af.hc_down_scale;

    // 1. Variable-input prelude (2 eager launches: next_token_id + d_prev_H_8192)
    gpu_embed_lookup(token_embd_->data, token_embd_->dtype, next_token_id, H, d_mtp_e_raw_, stream_);
    if (af.mtp_global_hnorm) {
        gpu_grouped_rmsnorm(d_prev_H_8192, static_cast<const float*>(mtp_.nextn_hnorm->data), d_mtp_h_norm_, hc_dim, 1, cfg_.rms_eps, stream_);
    } else {
        gpu_grouped_rmsnorm(d_prev_H_8192, static_cast<const float*>(mtp_.nextn_hnorm->data), d_mtp_h_norm_, H, cfg_.hc_count, cfg_.rms_eps, stream_);
    }

    // 2. Graph-captured Pre-QSA chain (11 launches -> 1 CUDA Graph launch)
    capture_or_launch(mtp_graph_pre_, stream_, [&]() {
        gpu_grouped_rmsnorm(d_mtp_e_raw_, static_cast<const float*>(mtp_.nextn_enorm->data), d_mtp_e_norm_, H, 1, cfg_.rms_eps, stream_);
        gpu_mtp_concat_eh(d_mtp_e_norm_, d_mtp_h_norm_, d_mtp_eh_4x4096_, H, af.mtp_swap_eh, stream_);
        gpu_matvec_batch(
            mtp_.nextn_eh_proj->data, mtp_.nextn_eh_proj->dtype,
            d_mtp_eh_4x4096_, d_mtp_streams_4x_,
            2u * H, H, cfg_.hc_count, 1.0f, false, stream_
        );

        gpu_grouped_rmsnorm(d_mtp_streams_4x_, static_cast<const float*>(mtp_.hc_attn_norm->data), d_hc_norm_, H, cfg_.hc_count, cfg_.rms_eps, stream_);
        gpu_matvec(mtp_.hc_attn_down_inject->data, mtp_.hc_attn_down_inject->dtype, d_hc_norm_, d_hc_down_260_, hc_dim, 260, af.hc_down_scale, false, stream_);
        if (mtp_.hc_attn_up->dtype == GGML_TYPE_Q8_0) {
            gpu_hc_up_gated_mix_batch(mtp_.hc_attn_up->data, mtp_.hc_attn_up->dtype, d_hc_norm_, d_hc_down_260_, d_branch_in_, H, cfg_.hc_count, 260u, 1u, af.hc_mix_scale, stream_);
        } else {
            gpu_silu_inplace(d_hc_down_260_, 256, stream_);
            gpu_matvec(mtp_.hc_attn_up->data, mtp_.hc_attn_up->dtype, d_hc_down_260_, d_hc_up_4x_, 256, hc_dim, 1.0f, false, stream_);
            gpu_hc_gated_mix(d_hc_norm_, d_hc_up_4x_, d_branch_in_, H, af.hc_mix_scale, stream_);
        }

        gpu_matvec(mtp_.attn_q->data, mtp_.attn_q->dtype, d_branch_in_, d_qkv_gate_, H, 8192, 1.0f, false, stream_);
        gpu_matvec(mtp_.attn_k->data, mtp_.attn_k->dtype, d_branch_in_, d_k_tmp_512_, H, 512, 1.0f, false, stream_);
        gpu_matvec(mtp_.attn_v->data, mtp_.attn_v->dtype, d_branch_in_, d_v_tmp_512_, H, 512, 1.0f, false, stream_);
    });

    // 3. Eager QSA decode step (depends on varying mtp_pos)
    gpu_qsa_decode_step(
        d_qkv_gate_, d_k_tmp_512_, d_v_tmp_512_,
        static_cast<const float*>(mtp_.attn_q_norm->data),
        static_cast<const float*>(mtp_.attn_k_norm->data),
        d_mtp_k_cache_, d_mtp_v_cache_,
        d_q_tmp_4096_, d_attn_tmp_4096_,
        mtp_pos, cfg_.max_seq_len, cfg_.rope_dim, cfg_.rope_freq_base, cfg_.rms_eps,
        af.qsa_rope_interleaved, af.qsa_kv_mod, stream_
    );

    auto emit_post_body = [&]() {
        gpu_matvec(mtp_.attn_output->data, mtp_.attn_output->dtype, d_attn_tmp_4096_, d_branch_out_, 4096, H, 1.0f, false, stream_);
        gpu_hc_post_scatter(d_mtp_streams_4x_, d_branch_out_, d_hc_down_260_ + 256, H, eff_inj, stream_);

        gpu_grouped_rmsnorm(d_mtp_streams_4x_, static_cast<const float*>(mtp_.hc_ffn_norm->data), d_hc_norm_, H, cfg_.hc_count, cfg_.rms_eps, stream_);
        gpu_matvec(mtp_.hc_ffn_down_inject->data, mtp_.hc_ffn_down_inject->dtype, d_hc_norm_, d_hc_down_260_, hc_dim, 260, af.hc_down_scale, false, stream_);
        if (mtp_.hc_ffn_up->dtype == GGML_TYPE_Q8_0) {
            gpu_hc_up_gated_mix_batch(mtp_.hc_ffn_up->data, mtp_.hc_ffn_up->dtype, d_hc_norm_, d_hc_down_260_, d_branch_in_, H, cfg_.hc_count, 260u, 1u, af.hc_mix_scale, stream_);
        } else {
            gpu_silu_inplace(d_hc_down_260_, 256, stream_);
            gpu_matvec(mtp_.hc_ffn_up->data, mtp_.hc_ffn_up->dtype, d_hc_down_260_, d_hc_up_4x_, 256, hc_dim, 1.0f, false, stream_);
            gpu_hc_gated_mix(d_hc_norm_, d_hc_up_4x_, d_branch_in_, H, af.hc_mix_scale, stream_);
        }

        gpu_matvec(mtp_.ffn_gate_inp->data, mtp_.ffn_gate_inp->dtype, d_branch_in_, d_router_logits_, H, cfg_.num_experts, 1.0f, false, stream_);
        gpu_router_topk_softmax(d_router_logits_, cfg_.num_experts, cfg_.top_k, d_topk_idx_, d_topk_wt_, af.moe_norm_topk, stream_);

        gpu_matvec(mtp_.ffn_gate_inp_shexp->data, mtp_.ffn_gate_inp_shexp->dtype, d_branch_in_, d_shexp_gate_s_, H, 1, 1.0f, false, stream_);
        if (mtp_.ffn_gate_shexp->dtype == GGML_TYPE_Q8_0 && mtp_.ffn_up_shexp->dtype == GGML_TYPE_Q8_0) {
            gpu_fused_gate_up_swiglu_batch(
                mtp_.ffn_gate_shexp->data, mtp_.ffn_gate_shexp->dtype,
                mtp_.ffn_up_shexp->data,   mtp_.ffn_up_shexp->dtype,
                d_branch_in_, d_ffn_gate_, H, cfg_.ffn_dim, 1u, stream_
            );
        } else {
            gpu_matvec(mtp_.ffn_gate_shexp->data, mtp_.ffn_gate_shexp->dtype, d_branch_in_, d_ffn_gate_, H, cfg_.ffn_dim, 1.0f, false, stream_);
            gpu_matvec(mtp_.ffn_up_shexp->data, mtp_.ffn_up_shexp->dtype, d_branch_in_, d_ffn_up_, H, cfg_.ffn_dim, 1.0f, false, stream_);
            gpu_swiglu_inplace(d_ffn_gate_, d_ffn_up_, cfg_.ffn_dim, stream_);
        }
        gpu_matvec(mtp_.ffn_down_shexp->data, mtp_.ffn_down_shexp->dtype, d_ffn_gate_, d_branch_out_, cfg_.ffn_dim, H, 1.0f, false, stream_);
        gpu_scale_by_sigmoid_scalar(d_branch_out_, d_shexp_gate_s_, H, stream_);

        gpu_mtp_moe_q4_K_fused(
            mtp_.ffn_gate_exps->data, mtp_.ffn_up_exps->data, mtp_.ffn_down_exps->data,
            mtp_.ffn_gate_exps->nb[2], mtp_.ffn_up_exps->nb[2], mtp_.ffn_down_exps->nb[2],
            d_topk_idx_, d_topk_wt_, d_branch_in_, d_attn_tmp_4096_, d_branch_out_,
            H, cfg_.ffn_dim, cfg_.top_k, stream_
        );

        gpu_hc_post_scatter(d_mtp_streams_4x_, d_branch_out_, d_hc_down_260_ + 256, H, eff_inj, stream_);
    };

    // 4A. KV-refresh-only path (19 launches -> 1 CUDA Graph launch)
    if (!compute_logits) {
        capture_or_launch(mtp_graph_post_refresh_, stream_, emit_post_body);
        return 0;
    }

    // 4B. Draft path: In-Place Indexed Q6_K Shortlist (base + 512 dynamic ctx) or Full Vocab
    const bool     use_indexed = (spec_cfg_.shortlist_vocab > 0u && d_draft_vocab_ids_ != nullptr && output_weight_->dtype == GGML_TYPE_Q6_K);
    const uint32_t vocab_eval  = use_indexed ? static_cast<uint32_t>(h_draft_vocab_ids_.size()) : cfg_.vocab_size;

    // Async 2 KB upload of dynamic context ring whenever a new out-of-base token was seen
    if (use_indexed && draft_ctx_dirty_) {
        check_cuda_m(
            cudaMemcpyAsync(
                d_draft_vocab_ids_ + draft_base_count_,
                h_draft_vocab_ids_.data() + draft_base_count_,
                kDraftContextSlots * sizeof(int32_t),
                cudaMemcpyHostToDevice, stream_
            ),
            "H2D update draft ctx vocab"
        );
        draft_ctx_dirty_ = false;
    }

    auto emit_post_and_lm = [&]() {
        emit_post_body();

        gpu_grouped_rmsnorm(d_mtp_streams_4x_, static_cast<const float*>(mtp_.nextn_hc_head_norm->data), d_hc_norm_, H, cfg_.hc_count, cfg_.rms_eps, stream_);
        gpu_matvec(mtp_.nextn_hc_head_down->data, mtp_.nextn_hc_head_down->dtype, d_hc_norm_, d_hc_down_260_, hc_dim, 256, af.hc_down_scale, false, stream_);
        if (mtp_.nextn_hc_head_up->dtype == GGML_TYPE_Q8_0) {
            gpu_hc_up_gated_mix_batch(mtp_.nextn_hc_head_up->data, mtp_.nextn_hc_head_up->dtype, d_hc_norm_, d_hc_down_260_, d_branch_in_, H, cfg_.hc_count, 256u, 1u, af.hc_mix_scale, stream_);
        } else {
            gpu_silu_inplace(d_hc_down_260_, 256, stream_);
            gpu_matvec(mtp_.nextn_hc_head_up->data, mtp_.nextn_hc_head_up->dtype, d_hc_down_260_, d_hc_up_4x_, 256, hc_dim, 1.0f, false, stream_);
            gpu_hc_gated_mix(d_hc_norm_, d_hc_up_4x_, d_branch_in_, H, af.hc_mix_scale, stream_);
        }

        if (use_indexed) {
            const size_t row_bytes = output_weight_->nb[1] ? output_weight_->nb[1] : ggml_row_size(output_weight_->dtype, H);
            gpu_matvec_q6_K_indexed_rows_vec(
                output_weight_->data, row_bytes, d_draft_vocab_ids_,
                d_branch_in_, d_logits_, H, vocab_eval, stream_
            );
        } else {
            gpu_matvec(output_weight_->data, output_weight_->dtype, d_branch_in_, d_logits_, H, cfg_.vocab_size, 1.0f, false, stream_);
        }
    };

    if (use_indexed) {
        capture_or_launch(mtp_graph_post_draft_short_, stream_, emit_post_and_lm);
    } else {
        capture_or_launch(mtp_graph_post_draft_full_, stream_, emit_post_and_lm);
    }

    auto remap_id = [&](int32_t raw_id) -> int32_t {
        if (!use_indexed) return raw_id;
        if (raw_id < 0 || static_cast<size_t>(raw_id) >= h_draft_vocab_ids_.size()) return 0;
        const int32_t mapped = h_draft_vocab_ids_[static_cast<size_t>(raw_id)];
        return (mapped >= 0) ? mapped : 0;
    };

    // 5. Token selection + True Raw T=1.0 Confidence
    if (sampler.temperature <= 0.0f && !out_dist) {
        if (out_top1_conf) {
            constexpr uint32_t kConfK = 16u;
            gpu_topk_logits(
                d_logits_, vocab_eval, kConfK,
                d_topk_stage_vals_, d_topk_stage_ids_,
                d_topk_out_vals_, d_topk_out_ids_, stream_
            );
            check_cuda_m(cudaMemcpyAsync(h_topk_out_vals_, d_topk_out_vals_, kConfK * sizeof(float), cudaMemcpyDeviceToHost, stream_), "D2H mtp conf vals");
            check_cuda_m(cudaMemcpyAsync(h_topk_out_ids_,  d_topk_out_ids_,  kConfK * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_), "D2H mtp conf ids");
            check_cuda_m(cudaStreamSynchronize(stream_), "sync mtp conf");

            const float max_l = h_topk_out_vals_[0];
            float sum_e = 0.0f;
            for (uint32_t i = 0; i < kConfK; ++i) {
                if (h_topk_out_ids_[i] < 0) break;
                sum_e += std::exp(h_topk_out_vals_[i] - max_l);
            }
            *out_top1_conf = (sum_e > 0.0f) ? (1.0f / sum_e) : 1.0f;
            return remap_id(h_topk_out_ids_[0]);
        }

        int32_t draft_tok = 0;
        gpu_argmax(d_logits_, vocab_eval, d_next_token_, stream_);
        check_cuda_m(cudaMemcpyAsync(&draft_tok, d_next_token_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_), "D2H mtp draft_tok");
        check_cuda_m(cudaStreamSynchronize(stream_), "sync mtp_forward_step");
        return remap_id(draft_tok);
    }

    auto dist = sample_dist_from_device_logits_n(d_logits_, vocab_eval, sampler);
    if (use_indexed) {
        for (auto& sp : dist) sp.token = remap_id(sp.token);
    }
    const int32_t tok = sample_from_sparse(dist);
    if (out_top1_conf) {
        if (sampler.top_k >= 1 && sampler.top_k <= kMaxGpuTopK) {
            const uint32_t tk    = std::min<uint32_t>(sampler.top_k, vocab_eval);
            const float    max_l = h_topk_out_vals_[0];
            float          sum_e = 0.0f;
            float          tok_e = 0.0f;
            for (uint32_t i = 0; i < tk; ++i) {
                if (h_topk_out_ids_[i] < 0) break;
                const float e = std::exp(h_topk_out_vals_[i] - max_l);
                sum_e += e;
                if (remap_id(h_topk_out_ids_[i]) == tok) tok_e = e;
            }
            *out_top1_conf = (sum_e > 0.0f) ? (tok_e / sum_e) : 0.0f;
        } else {
            float p_tok = 0.0f;
            for (const auto& sp : dist) {
                if (sp.token == tok) { p_tok = sp.prob; break; }
            }
            *out_top1_conf = p_tok;
        }
    }
    if (out_dist) *out_dist = std::move(dist);
    return tok;
}

// ============================================================================
// Phase 4B: Batched Verification (Zero-Copy Stage/Scatter + Fused Batch Ops)
// ============================================================================

void Qwen4Model::restore_snapshot(uint32_t snap_idx) {
    if (snap_in_flight_ && snap_done_event_) {
        check_cuda_m(cudaStreamWaitEvent(stream_, snap_done_event_, 0), "wait snap_done restore");
        snap_in_flight_ = false;
    }
    const StateSnapshot& snap = snapshots_[snap_idx];
    const uint32_t kept = snap_idx + 1u;
    const auto& af = cfg_.arch;
    capture_or_launch(snap_restore_graphs_[snap_idx], stream_, [&]() {
        if (!phase6_pipeline_control_ && cfg_.num_layers <= DeltaNetReplayPlan::capacity) {
            DeltaNetReplayPlan plan{};
            for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
                const auto& lw = layers_[l];
                if (lw.is_qsa) continue;
                plan.layers[plan.count++] = {
                    d_pre_dn_state_slab_ + (d_conv_states_[l] - d_dn_state_slab_),
                    d_pre_dn_state_slab_ + (d_ssm_states_[l] - d_dn_state_slab_),
                    d_dn_replay_qkv_in_[l], d_dn_replay_ba_[l],
                    static_cast<const float*>(lw.ssm_conv1d->data),
                    static_cast<const float*>(lw.ssm_a->data),
                    static_cast<const float*>(lw.ssm_dt_bias->data),
                    d_conv_states_[l], d_ssm_states_[l]
                };
            }
            gpu_deltanet_replay(plan, kept, cfg_.rms_eps, af.gdn_rev_conv,
                                 af.gdn_tiled_qk, af.gdn_swap_ba, stream_);
        } else {
            // 1. Single contiguous D2D restore of all 30 DeltaNet conv+SSM states
            check_cuda_m(cudaMemcpyAsync(d_dn_state_slab_, d_pre_dn_state_slab_, dn_state_slab_bytes_, cudaMemcpyDeviceToDevice, stream_), "restore dn_state_slab");
            // 2. Bit-for-bit exact replay of conv1d + recurrence for kept tokens [0 .. kept-1]
            for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
                if (!layers_[l].is_qsa) {
                    const LayerWeights& lw = layers_[l];
                    for (uint32_t t = 0; t < kept; ++t) {
                        gpu_deltanet_conv_only(
                            d_dn_replay_qkv_in_[l] + static_cast<size_t>(t) * 8192u,
                            static_cast<const float*>(lw.ssm_conv1d->data),
                            d_conv_states_[l],
                            d_batch_qkv_conv_ + static_cast<size_t>(t) * 8192u,
                            af.gdn_rev_conv, stream_
                        );
                    }
                    gpu_deltanet_recurrence_batch(
                        d_batch_qkv_conv_, d_batch_qkv_gate_, d_dn_replay_ba_[l],
                        static_cast<const float*>(lw.ssm_a->data),
                        static_cast<const float*>(lw.ssm_dt_bias->data),
                        static_cast<const float*>(lw.ssm_norm->data),
                        d_ssm_states_[l], d_batch_attn_tmp_4096_,
                        nullptr, nullptr, nullptr,
                        kept, cfg_.rms_eps, af.gdn_tiled_qk, af.gdn_sigmoid_gate, af.gdn_swap_ba, stream_
                    );
                }
            }
        }
        if (ple_assets_ok_ && d_ple_conv_ring_ && snap.d_ple_ring) {
            const size_t bytes = size_t(10) * cfg_.hc_count * cfg_.hidden_dim * sizeof(float);
            check_cuda_m(cudaMemcpyAsync(d_ple_conv_ring_, snap.d_ple_ring, bytes, cudaMemcpyDeviceToDevice, stream_), "restore ple");
        }
    });
    token_hist_ = snap.token_hist;
}

float Qwen4Model::self_test_deltanet_replay_rollback(bool compare_pipeline) {
    if (!d_dn_state_slab_ || !d_pre_dn_state_slab_ || layers_.empty()) return -1.0f;
    const int32_t t4[4] = { 100, 200, 300, 400 };
    const int32_t t2[2] = { 100, 200 };
    const int32_t tn[1] = { 500 };
    uint32_t du = 0u, dt = 0u;

    if (compare_pipeline) {
        // Start with nonzero history. Both graphs replay the same immutable
        // snapshot. Compare the complete state, including unused conv rows.
        const int32_t input[kMaxVerifyBatch] = { 300, 400, 500, 600, 700, 800 };
        reset_state();
        forward_verify_batch(t2, 2u, 0u, false, LogitMode::None, du, dt);
        forward_verify_batch(input, kMaxVerifyBatch, 2u, true, LogitMode::None, du, dt);
        std::vector<unsigned char> reference(dn_state_slab_bytes_), actual(dn_state_slab_bytes_);
        for (uint32_t kept = 1; kept < kMaxVerifyBatch; ++kept) {
            auto measure = [&](bool control, unsigned char* dest) {
                set_phase6_pipeline_control(control);
                check_cuda_m(cudaMemsetAsync(d_dn_state_slab_, 0xff, dn_state_slab_bytes_, stream_), "poison replay output");
                restore_snapshot(kept - 1);
                check_cuda_m(cudaMemcpyAsync(dest, d_dn_state_slab_, dn_state_slab_bytes_, cudaMemcpyDeviceToHost, stream_), "copy replay state");
                check_cuda_m(cudaStreamSynchronize(stream_), "replay warmup");
                std::array<double, 7> ms{};
                for (auto& sample : ms) {
                    const auto start = std::chrono::steady_clock::now();
                    for (int i = 0; i < 8; ++i) restore_snapshot(kept - 1);
                    check_cuda_m(cudaStreamSynchronize(stream_), "time replay");
                    sample = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / 8;
                }
                std::sort(ms.begin(), ms.end());
                return ms[3];
            };
            const double old_ms = measure(true, reference.data());
            const double new_ms = measure(false, actual.data());
            const auto mismatch = std::mismatch(reference.begin(), reference.end(), actual.begin());
            if (mismatch.first != reference.end()) {
                throw std::runtime_error("DeltaNet state mismatch after keeping " + std::to_string(kept)
                    + " tokens at byte " + std::to_string(mismatch.first - reference.begin()));
            }
            std::printf("[Replay] kept=%u phase6=%.3fms phase7=%.3fms bitwise=PASS\n", kept, old_ms, new_ms);
        }
    }
    std::vector<float> l_rb(cfg_.vocab_size);
    std::vector<float> l_ref(cfg_.vocab_size);
    float mx = 0.0f;
    for (int iter = 0; iter < 3; ++iter) {
        reset_state();
        forward_verify_batch(t4, 4u, 0u, true, LogitMode::None, du, dt);
        restore_snapshot(1u); // kept = 2 tokens ([100, 200])
        forward_verify_batch(tn, 1u, 2u, false, LogitMode::All, du, dt);
        check_cuda_m(cudaMemcpyAsync(l_rb.data(), d_batch_logits_, cfg_.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream_), "rb st logits");
        check_cuda_m(cudaStreamSynchronize(stream_), "rb st sync");

        reset_state();
        forward_verify_batch(t2, 2u, 0u, false, LogitMode::None, du, dt);
        forward_verify_batch(tn, 1u, 2u, false, LogitMode::All, du, dt);
        check_cuda_m(cudaMemcpyAsync(l_ref.data(), d_batch_logits_, cfg_.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream_), "rb ref logits");
        check_cuda_m(cudaStreamSynchronize(stream_), "rb ref sync");

        for (size_t i = 0; i < cfg_.vocab_size; ++i) {
            mx = std::max(mx, std::fabs(l_rb[i] - l_ref[i]));
        }
    }
    reset_state();
    return mx;
}

float Qwen4Model::self_test_gpu_topk_sparse_verify() {
    constexpr uint32_t N  = 4u;
    constexpr uint32_t TK = 20u;
    const uint32_t V = cfg_.vocab_size;
    if (!d_batch_logits_ || !d_topk_batch_stage_vals_ || !d_topk_batch_stage_ids_ || V < TK) return -1.0f;

    SamplerParams sp{};
    sp.temperature = 0.6f;
    sp.top_k       = TK;
    sp.top_p       = 0.95f;

    std::vector<float> h_logits(static_cast<size_t>(N) * V);
    std::mt19937 rng(12345u);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    for (auto& v : h_logits) v = nd(rng);

    // Tie the winning logits in different slices to test lowest-ID selection.
    h_logits[1] = h_logits[V - 1] = 32.f;
    check_cuda_m(cudaMemcpyAsync(d_batch_logits_, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice, stream_), "st topk H2D");
    gpu_topk_logits_batch(d_batch_logits_, N, V, 1, d_topk_batch_stage_vals_, d_topk_batch_stage_ids_,
                          d_topk_out_vals_, d_mapped_batch_argmax_, stream_);
    gpu_topk_logits_batch(
        d_batch_logits_, N, V, TK,
        d_topk_batch_stage_vals_, d_topk_batch_stage_ids_,
        d_topk_out_vals_, d_topk_out_ids_, stream_
    );
    check_cuda_m(cudaMemcpyAsync(h_topk_out_vals_, d_topk_out_vals_, N * TK * sizeof(float),   cudaMemcpyDeviceToHost, stream_), "st topk vals");
    check_cuda_m(cudaMemcpyAsync(h_topk_out_ids_,  d_topk_out_ids_,  N * TK * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_), "st topk ids");
    check_cuda_m(cudaStreamSynchronize(stream_), "st topk sync");

    float max_err = 0.0f;
    std::vector<int32_t> idx(V);
    for (uint32_t r = 0u; r < N; ++r) {
        const float* row = h_logits.data() + static_cast<size_t>(r) * V;
        const auto gpu_dist = build_sparse_dist_from_topk(
            h_topk_out_vals_ + static_cast<size_t>(r) * TK,
            h_topk_out_ids_  + static_cast<size_t>(r) * TK,
            TK, sp
        );

        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + TK, idx.end(), [&](int32_t a, int32_t b) {
            return (row[a] > row[b]) || (row[a] == row[b] && a < b);
        });
        if (h_batch_argmax_[r] != idx.front())
            throw std::runtime_error("Mapped greedy token mismatch at row " + std::to_string(r));
        float ref_v[TK];
        int32_t ref_i[TK];
        for (uint32_t j = 0u; j < TK; ++j) {
            ref_i[j] = idx[j];
            ref_v[j] = row[idx[j]];
        }
        const auto cpu_dist = build_sparse_dist_from_topk(ref_v, ref_i, TK, sp);

        if (gpu_dist.size() != cpu_dist.size()) return 1.0f;
        for (size_t j = 0; j < gpu_dist.size(); ++j) {
            if (gpu_dist[j].token != cpu_dist[j].token) return 1.0f;
            max_err = std::max(max_err, std::fabs(gpu_dist[j].prob - cpu_dist[j].prob));
        }
    }
    return max_err;
}

float Qwen4Model::self_test_fused_hc_kernel() {
    if (layers_.empty() || !layers_[0].hc_attn_down_inject || !layers_[0].hc_attn_up) return -1.0f;
    const LayerWeights& lw = layers_[0];
    if (lw.hc_attn_down_inject->dtype != GGML_TYPE_Q8_0 || lw.hc_attn_up->dtype != GGML_TYPE_Q8_0) return -1.0f;

    const uint32_t H      = cfg_.hidden_dim;
    const uint32_t hc_dim = cfg_.hc_count * H;
    constexpr uint32_t B  = kMaxVerifyBatch;

    std::vector<float> hxn(static_cast<size_t>(B) * hc_dim);
    for (size_t i = 0; i < hxn.size(); ++i) hxn[i] = 0.05f * std::cos(static_cast<float>(i) * 0.07f);
    check_cuda_m(cudaMemcpyAsync(d_batch_hc_norm_, hxn.data(), hxn.size() * sizeof(float), cudaMemcpyHostToDevice, stream_), "sthc H2D xn");

    // Fused path: hc_down_silu + presilu up_gated_mix
    gpu_hc_down_silu_batch(lw.hc_attn_down_inject->data, lw.hc_attn_down_inject->dtype,
                           d_batch_hc_norm_, d_batch_hc_down_260_, hc_dim, 260u, B, cfg_.arch.hc_down_scale, stream_);
    gpu_hc_up_gated_mix_presilu_batch(lw.hc_attn_up->data, lw.hc_attn_up->dtype,
                                      d_batch_hc_norm_, d_batch_hc_down_260_, d_batch_branch_out_,
                                      H, cfg_.hc_count, 260u, B, cfg_.arch.hc_mix_scale, stream_);

    // Unfused reference path
    gpu_matvec_batch(lw.hc_attn_down_inject->data, lw.hc_attn_down_inject->dtype,
                     d_batch_hc_norm_, d_batch_hc_down_260_, hc_dim, 260u, B, cfg_.arch.hc_down_scale, false, stream_);
    gpu_silu_inplace_strided_batch(d_batch_hc_down_260_, 256u, 260u, B, stream_);
    gpu_matvec_batch(lw.hc_attn_up->data, lw.hc_attn_up->dtype,
                     d_batch_hc_down_260_, d_batch_hc_up_4x_, 256u, hc_dim, B, 1.0f, false, stream_, 260u);
    gpu_hc_gated_mix_batch(d_batch_hc_norm_, d_batch_hc_up_4x_, d_batch_branch_in_, H, B, cfg_.arch.hc_mix_scale, stream_);

    std::vector<float> a(static_cast<size_t>(B) * H), b(static_cast<size_t>(B) * H);
    check_cuda_m(cudaMemcpyAsync(a.data(), d_batch_branch_out_, a.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_), "sthc D2H a");
    check_cuda_m(cudaMemcpyAsync(b.data(), d_batch_branch_in_,  b.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_), "sthc D2H b");
    check_cuda_m(cudaStreamSynchronize(stream_), "sthc sync");

    float max_e = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        max_e = std::max(max_e, std::fabs(a[i] - b[i]));
    }
    return max_e;
}

float Qwen4Model::self_test_k8v4_qsa() {
    constexpr uint32_t kSeq   = 32u;
    constexpr uint32_t kBatch = 4u;
    constexpr uint32_t kPos   = 12u;

    std::vector<float> h_qg(static_cast<size_t>(kPos + kBatch) * 8192u);
    std::vector<float> h_k(static_cast<size_t>(kPos + kBatch) * 512u);
    std::vector<float> h_v(static_cast<size_t>(kPos + kBatch) * 512u);
    std::vector<float> h_qn(256u, 1.0f), h_kn(256u, 1.0f);

    for (size_t i = 0; i < h_qg.size(); ++i) h_qg[i] = 0.25f * std::sin(static_cast<float>(i) * 0.017f);
    for (size_t i = 0; i < h_k.size(); ++i)  h_k[i]  = 0.5f * std::cos(static_cast<float>(i) * 0.031f);
    for (size_t i = 0; i < h_v.size(); ++i)  h_v[i]  = 0.4f * std::sin(static_cast<float>(i) * 0.023f);

    float *d_qg = nullptr, *d_k = nullptr, *d_v = nullptr, *d_qn = nullptr, *d_kn = nullptr;
    float *d_qt = nullptr, *d_o16 = nullptr, *d_o84 = nullptr;
    half  *d_kf = nullptr, *d_vf = nullptr, *d_ks = nullptr, *d_vs = nullptr;
    int8_t* d_kq = nullptr;
    uint8_t* d_vq = nullptr;
    uint32_t* d_p = nullptr;

    alloc_dev(d_qg, h_qg.size(), "stkv qg");
    alloc_dev(d_k,  h_k.size(),  "stkv k");
    alloc_dev(d_v,  h_v.size(),  "stkv v");
    alloc_dev(d_qn, 256u,        "stkv qn");
    alloc_dev(d_kn, 256u,        "stkv kn");
    alloc_dev(d_qt, kBatch * 4096u, "stkv qt");
    alloc_dev(d_o16, kBatch * 4096u, "stkv o16");
    alloc_dev(d_o84, kBatch * 4096u, "stkv o84");
    alloc_dev(d_kf, kSeq * 2u * 256u, "stkv kf");
    alloc_dev(d_vf, kSeq * 2u * 256u, "stkv vf");
    alloc_dev(d_kq, kSeq * 2u * 256u, "stkv kq");
    alloc_dev(d_ks, kSeq * 2u * 8u,   "stkv ks");
    alloc_dev(d_vq, kSeq * 2u * 128u, "stkv vq");
    alloc_dev(d_vs, kSeq * 2u * 8u,   "stkv vs");
    alloc_dev(d_p,  1u,               "stkv pos");

    check_cuda_m(cudaMemcpyAsync(d_qg, h_qg.data(), h_qg.size() * sizeof(float), cudaMemcpyHostToDevice, stream_), "stkv H2D qg");
    check_cuda_m(cudaMemcpyAsync(d_k,  h_k.data(),  h_k.size()  * sizeof(float), cudaMemcpyHostToDevice, stream_), "stkv H2D k");
    check_cuda_m(cudaMemcpyAsync(d_v,  h_v.data(),  h_v.size()  * sizeof(float), cudaMemcpyHostToDevice, stream_), "stkv H2D v");
    check_cuda_m(cudaMemcpyAsync(d_qn, h_qn.data(), 256u * sizeof(float),        cudaMemcpyHostToDevice, stream_), "stkv H2D qn");
    check_cuda_m(cudaMemcpyAsync(d_kn, h_kn.data(), 256u * sizeof(float),        cudaMemcpyHostToDevice, stream_), "stkv H2D kn");

    // Seed positions 0..kPos-1
    for (uint32_t p = 0u; p < kPos; ++p) {
        gpu_qsa_decode_step(
            d_qg + static_cast<size_t>(p) * 8192u,
            d_k  + static_cast<size_t>(p) * 512u,
            d_v  + static_cast<size_t>(p) * 512u,
            d_qn, d_kn, d_kf, d_vf, d_qt, d_o16,
            p, kSeq, cfg_.rope_dim, cfg_.rope_freq_base, cfg_.rms_eps,
            cfg_.arch.qsa_rope_interleaved, cfg_.arch.qsa_kv_mod, stream_
        );
        gpu_qsa_decode_step_k8v4(
            d_qg + static_cast<size_t>(p) * 8192u,
            d_k  + static_cast<size_t>(p) * 512u,
            d_v  + static_cast<size_t>(p) * 512u,
            d_qn, d_kn, d_kq, d_ks, d_vq, d_vs, d_qt, d_o84,
            p, kSeq, cfg_.rope_dim, cfg_.rope_freq_base, cfg_.rms_eps,
            cfg_.arch.qsa_rope_interleaved, cfg_.arch.qsa_kv_mod, stream_
        );
    }

    const uint32_t start_p = kPos;
    check_cuda_m(cudaMemcpyAsync(d_p, &start_p, sizeof(uint32_t), cudaMemcpyHostToDevice, stream_), "stkv H2D pos");
    gpu_qsa_decode_batch_dpos(
        d_qg + static_cast<size_t>(kPos) * 8192u,
        d_k  + static_cast<size_t>(kPos) * 512u,
        d_v  + static_cast<size_t>(kPos) * 512u,
        d_qn, d_kn, d_kf, d_vf, d_qt, d_o16, d_p,
        kBatch, kSeq, cfg_.rope_dim, cfg_.rope_freq_base, cfg_.rms_eps,
        cfg_.arch.qsa_rope_interleaved, cfg_.arch.qsa_kv_mod, stream_
    );
    gpu_qsa_decode_batch_dpos_k8v4(
        d_qg + static_cast<size_t>(kPos) * 8192u,
        d_k  + static_cast<size_t>(kPos) * 512u,
        d_v  + static_cast<size_t>(kPos) * 512u,
        d_qn, d_kn, d_kq, d_ks, d_vq, d_vs, d_qt, d_o84, d_p,
        kBatch, kSeq, cfg_.rope_dim, cfg_.rope_freq_base, cfg_.rms_eps,
        cfg_.arch.qsa_rope_interleaved, cfg_.arch.qsa_kv_mod, stream_
    );

    std::vector<float> o16(kBatch * 4096u), o84(kBatch * 4096u);
    check_cuda_m(cudaMemcpyAsync(o16.data(), d_o16, o16.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_), "stkv D2H o16");
    check_cuda_m(cudaMemcpyAsync(o84.data(), d_o84, o84.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_), "stkv D2H o84");
    check_cuda_m(cudaStreamSynchronize(stream_), "stkv sync");

    float max_e = 0.0f;
    for (size_t i = 0; i < o16.size(); ++i) {
        max_e = std::max(max_e, std::fabs(o16[i] - o84[i]));
    }

    free_dev(d_qg); free_dev(d_k); free_dev(d_v); free_dev(d_qn); free_dev(d_kn);
    free_dev(d_qt); free_dev(d_o16); free_dev(d_o84);
    free_dev(d_kf); free_dev(d_vf); free_dev(d_kq); free_dev(d_ks);
    free_dev(d_vq); free_dev(d_vs); free_dev(d_p);
    return max_e;
}

Qwen4Model::Q8Dp4aSelfTestResult Qwen4Model::self_test_q8_dp4a_vs_fp32() {
    Q8Dp4aSelfTestResult out{};
    // Graph nodes capture both the precision and the launch dimensions.
    destroy_cuda_graphs();
    q8_dp4a_enabled_ = false;
    gdn_plan_ = qsa_plan_ = {};
    if (!d_batch_branch_in_q8_.qs || !d_batch_branch_in_q8_.d) return out;
    const uint32_t H = cfg_.hidden_dim;
    if (H % 32u) return out;

    // Use the actual input for both kernels. The old HC call overwrote this
    // vector with the previous self-test's scratch contents.
    std::vector<float> hx(size_t(kMaxVerifyBatch) * H);
    for (size_t i = 0; i < hx.size(); ++i)
        hx[i] = 0.08f * std::sin(float(i) * 0.071f) + 0.03f * std::cos(float(i) * 0.19f);
    check_cuda_m(cudaMemcpyAsync(d_batch_branch_in_, hx.data(), hx.size() * sizeof(float),
                                 cudaMemcpyHostToDevice, stream_), "tune input");
    struct Events {
        cudaEvent_t begin{}, end{};
        ~Events() { if (begin) cudaEventDestroy(begin); if (end) cudaEventDestroy(end); }
    } events;
    check_cuda_m(cudaEventCreate(&events.begin), "tune begin");
    check_cuda_m(cudaEventCreate(&events.end), "tune end");

    // Reuse the normal projection buffers. No device allocations per variant.
    auto tune = [&](const LayerWeights& lw, Dp4aPlan& plan) {
        const bool qsa = lw.is_qsa;
        const char* group = qsa ? "QSA" : "GDN";
        const uint32_t rows = qsa ? 8192u : 12288u;
        const auto* w = qsa ? lw.attn_q : lw.attn_qkv_gate;
        if (!w || w->dtype != GGML_TYPE_Q8_0) return;
        constexpr uint32_t variants[] = {0, 2, 4, 8}; // zero is FP32
        constexpr int trials = 5, repeats = 6;
        double fp_sum = 0, dp_sum = 0;
        bool valid = true;
        std::vector<float> first;
        for (uint32_t n = 1; n <= kMaxVerifyBatch; ++n) {
            auto run = [&](uint32_t warps) {
                if (warps) gpu_quantize_q8_1_batch(d_batch_branch_in_, d_batch_branch_in_q8_, H, n, stream_);
                auto project = [&](const TensorDescriptor* weight, float* dst, uint32_t dim) {
                    if (warps && weight->dtype == GGML_TYPE_Q8_0)
                        gpu_matvec_q8_0_soa_dp4a_batch(weight->data, d_batch_branch_in_q8_, dst, H, dim, n, 1.f, false, stream_, warps);
                    else
                        gpu_matvec_batch(weight->data, weight->dtype, d_batch_branch_in_, dst, H, dim, n, 1.f, false, stream_);
                };
                project(w, d_batch_qkv_gate_, rows);
                if (qsa) {
                    project(lw.attn_k, d_batch_k_tmp_512_, 512);
                    project(lw.attn_v, d_batch_v_tmp_512_, 512);
                }
            };
            // Pack output by token to compare row zero across all batch widths.
            auto read = [&]() {
                const size_t stride = rows + (qsa ? 1024u : 0u);
                std::vector<float> y(n * stride);
                auto copy = [&](const float* src, size_t offset, size_t width) {
                    check_cuda_m(cudaMemcpy2DAsync(y.data() + offset, stride * sizeof(float), src, width * sizeof(float),
                                width * sizeof(float), n, cudaMemcpyDeviceToHost, stream_), "tune result");
                };
                copy(d_batch_qkv_gate_, 0, rows);
                if (qsa) {
                    copy(d_batch_k_tmp_512_, rows, 512);
                    copy(d_batch_v_tmp_512_, rows + 512, 512);
                }
                check_cuda_m(cudaStreamSynchronize(stream_), "tune read");
                return y;
            };
            run(0);
            const auto ref = read();
            run(4);
            const auto dp = read();
            if (n == 1) first = dp;
            valid &= std::equal(first.begin(), first.end(), dp.begin());
            for (auto warps : {2u, 8u}) {
                run(warps);
                valid &= read() == dp;
            }
            double err = 0, norm = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                const double diff = double(ref[i]) - dp[i];
                err += diff * diff;
                norm += double(ref[i]) * ref[i];
            }
            const float rel = norm > 0 ? float(std::sqrt(err / norm)) : 1.f;
            valid &= std::isfinite(rel) && rel < 0.01f;
            out.max_rel_err = std::max(out.max_rel_err, std::isfinite(rel) ? rel : 1.f);

            // Rotate order to reduce clock ramp and thermal bias. Include the
            // activation quantization launch once per projection group.
            std::array<std::array<double, trials>, 4> us{};
            for (int r = 0; r < trials; ++r) {
                for (int k = 0; k < 4; ++k) {
                    const int v = (r + k) % 4;
                    check_cuda_m(cudaEventRecord(events.begin, stream_), "tune start");
                    for (int it = 0; it < repeats; ++it) run(variants[v]);
                    check_cuda_m(cudaEventRecord(events.end, stream_), "tune stop");
                    check_cuda_m(cudaEventSynchronize(events.end), "tune sync");
                    float ms = 0;
                    check_cuda_m(cudaEventElapsedTime(&ms, events.begin, events.end), "tune time");
                    us[v][r] = ms * 1000.0 / repeats;
                }
            }
            for (auto& times : us) std::sort(times.begin(), times.end());
            auto median = [&](int v) { return us[v][trials / 2]; };
            int best = 2;
            for (int v : {1, 3}) if (median(v) < median(best) * 0.99) best = v;
            plan.warps[n - 1] = variants[best];
            fp_sum += median(0);
            dp_sum += median(best);
            std::printf("[DP4A] %s N=%u us fp32=%.2f w2=%.2f w4=%.2f w8=%.2f best_w=%u rel=%.3g\n",
                        group, n, median(0), median(1), median(2), median(3), variants[best], rel);
        }
        // A candidate's target distribution must not depend on how many
        // siblings were drafted. Only launch geometry may vary with width.
        plan.enabled = valid && dp_sum < 0.98 * fp_sum;
        std::printf("[DP4A] %s parity=%s sum_us=%.1f/%.1f recommendation=%s\n",
                    group, valid ? "PASS" : "FAIL", fp_sum, dp_sum, plan.enabled ? "dp4a" : "fp32");
        if (!valid) out.max_rel_err = 1.f;
    };
    for (bool qsa : {false, true}) {
        for (const auto& lw : layers_) {
            if (lw.is_qsa != qsa) continue;
            tune(lw, qsa ? qsa_plan_ : gdn_plan_);
            break;
        }
    }
    out.auto_enabled = out.max_rel_err >= 0 && out.max_rel_err < 0.01f && (gdn_plan_.enabled || qsa_plan_.enabled);
    return out;
}

void Qwen4Model::restore_snapshot_tree_branch_b(uint32_t branch_b_idx, uint32_t branch_b_len, uint32_t start_pos) {
    if (snap_in_flight_ && snap_done_event_) {
        check_cuda_m(cudaStreamWaitEvent(stream_, snap_done_event_, 0), "wait snap_done tree restore");
        snap_in_flight_ = false;
    }
    const auto& af = cfg_.arch;
    const uint32_t b_len = (branch_b_len >= 2u) ? 2u : 1u;
    const uint32_t replay_n = 1u + b_len;
    // 1. Restore all 30 DeltaNet conv+SSM states from pre-step slab
    check_cuda_m(cudaMemcpyAsync(d_dn_state_slab_, d_pre_dn_state_slab_, dn_state_slab_bytes_, cudaMemcpyDeviceToDevice, stream_), "tree restore dn_slab");
    // 2. Replay exact token sequence [0, branch_b_idx, (branch_b_idx + 1)] across all 30 DeltaNet layers
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        if (!layers_[l].is_qsa) {
            const LayerWeights& lw = layers_[l];
            gpu_deltanet_conv_only(
                d_dn_replay_qkv_in_[l],
                static_cast<const float*>(lw.ssm_conv1d->data),
                d_conv_states_[l],
                d_batch_qkv_conv_,
                af.gdn_rev_conv, stream_
            );
            check_cuda_m(cudaMemcpyAsync(d_batch_beta_alpha_, d_dn_replay_ba_[l], 64u * sizeof(float), cudaMemcpyDeviceToDevice, stream_), "tree replay ba0");
            for (uint32_t j = 0u; j < b_len; ++j) {
                const uint32_t slot = branch_b_idx + j;
                gpu_deltanet_conv_only(
                    d_dn_replay_qkv_in_[l] + static_cast<size_t>(slot) * 8192u,
                    static_cast<const float*>(lw.ssm_conv1d->data),
                    d_conv_states_[l],
                    d_batch_qkv_conv_ + static_cast<size_t>(j + 1u) * 8192u,
                    af.gdn_rev_conv, stream_
                );
                check_cuda_m(cudaMemcpyAsync(
                    d_batch_beta_alpha_ + static_cast<size_t>(j + 1u) * 64u,
                    d_dn_replay_ba_[l] + static_cast<size_t>(slot) * 64u,
                    64u * sizeof(float), cudaMemcpyDeviceToDevice, stream_
                ), "tree replay baB");
            }
            gpu_deltanet_recurrence_batch(
                d_batch_qkv_conv_, d_dn_replay_qkv_in_[l], d_batch_beta_alpha_,
                static_cast<const float*>(lw.ssm_a->data),
                static_cast<const float*>(lw.ssm_dt_bias->data),
                static_cast<const float*>(lw.ssm_norm->data),
                d_ssm_states_[l], d_batch_attn_tmp_4096_,
                nullptr, nullptr, nullptr,
                replay_n, cfg_.rms_eps, af.gdn_tiled_qk, af.gdn_sigmoid_gate, af.gdn_swap_ba, stream_
            );
        } else {
            // 3. Copy QSA KV slots start_pos + branch_b_idx + j -> start_pos + 1 + j
            for (uint32_t j = 0u; j < b_len; ++j) {
                if (cfg_.kv_mode == KvCacheMode::K8V4) {
                    gpu_qsa_copy_kv_slot_k8v4(
                        d_k8_q_[l], d_k8_s_[l], d_v4_q_[l], d_v4_s_[l],
                        start_pos + branch_b_idx + j, start_pos + 1u + j, stream_
                    );
                } else {
                    gpu_qsa_copy_kv_slot_fp16(
                        d_k_caches_[l], d_v_caches_[l],
                        start_pos + branch_b_idx + j, start_pos + 1u + j, stream_
                    );
                }
            }
        }
    }
    // 4. Restore PLE ring to exact post-[t0, b1(, b2)] state (d_ple_ring_tmp_)
    if (d_ple_conv_ring_ && d_ple_ring_tmp_) {
        const size_t hc_dim = static_cast<size_t>(cfg_.hc_count) * cfg_.hidden_dim;
        check_cuda_m(
            cudaMemcpyAsync(d_ple_conv_ring_, d_ple_ring_tmp_,
                            size_t(10) * hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream_),
            "tree restore ple B"
        );
        token_hist_ = tree_b_token_hist_;
    }
}

Qwen4Model::TreeSelfTestResult Qwen4Model::self_test_two_branch_tree() {
    if (!d_tree_meta_ || !d_dn_node0_conv_ || !d_dn_node0_ssm_ || layers_.empty()) {
        return {-1.0f, -1.0f, -1.0f, -1.0f, -1.0f};
    }

    // (a) Verify Branch B (len=1) logits in [t0, a1, a2, a3, b1] match linear [t0, b1]
    const int32_t tree_toks[5] = { 100, 200, 300, 400, 500 };
    const int32_t lin_toks[2]  = { 100, 500 };
    const int32_t next_tok[1]  = { 600 };
    const int32_t lin3_toks[3] = { 100, 500, 600 };
    VerifyTreeMeta tm{};
    tm.depth[0] = 0; tm.depth[1] = 1; tm.depth[2] = 2; tm.depth[3] = 3; tm.depth[4] = 1; tm.depth[5] = 5;
    tm.ancestor_mask[0] = 0x01u;
    tm.ancestor_mask[1] = 0x03u;
    tm.ancestor_mask[2] = 0x07u;
    tm.ancestor_mask[3] = 0x0Fu;
    tm.ancestor_mask[4] = 0x11u; // node 0 | node 4
    tm.ancestor_mask[5] = 0x3Fu;
    tm.branch_b_idx     = 4;
    tm.branch_b_len     = 1;

    uint32_t du = 0, dt = 0;
    reset_state();
    forward_verify_batch(tree_toks, 5u, 0u, true, LogitMode::All, du, dt,
                         nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &tm);
    std::vector<float> logits_tree_b(cfg_.vocab_size);
    check_cuda_m(cudaMemcpyAsync(logits_tree_b.data(), d_batch_logits_ + static_cast<size_t>(4) * cfg_.vocab_size,
                                 cfg_.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream_), "sttree D2H b");
    check_cuda_m(cudaStreamSynchronize(stream_), "sttree sync b");

    // (b) Commit Branch B (len=1) and forward follow-up token t2 at pos=2
    restore_snapshot_tree_branch_b(4u, 1u, 0u);
    forward_verify_batch(next_tok, 1u, 2u, false, LogitMode::All, du, dt);
    std::vector<float> logits_tree_next(cfg_.vocab_size);
    check_cuda_m(cudaMemcpyAsync(logits_tree_next.data(), d_batch_logits_,
                                 cfg_.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream_), "sttree D2H next");
    check_cuda_m(cudaStreamSynchronize(stream_), "sttree sync next");

    reset_state();
    forward_verify_batch(lin_toks, 2u, 0u, true, LogitMode::All, du, dt);
    std::vector<float> logits_lin_b(cfg_.vocab_size);
    check_cuda_m(cudaMemcpyAsync(logits_lin_b.data(), d_batch_logits_ + static_cast<size_t>(1) * cfg_.vocab_size,
                                 cfg_.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream_), "sttree D2H lin");
    check_cuda_m(cudaStreamSynchronize(stream_), "sttree sync lin");

    reset_state();
    forward_verify_batch(lin3_toks, 3u, 0u, false, LogitMode::All, du, dt);
    std::vector<float> logits_lin_next(cfg_.vocab_size);
    check_cuda_m(cudaMemcpyAsync(logits_lin_next.data(), d_batch_logits_ + static_cast<size_t>(2) * cfg_.vocab_size,
                                 cfg_.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream_), "sttree D2H lin3");
    check_cuda_m(cudaStreamSynchronize(stream_), "sttree sync lin3");

    float max_logit_err = 0.0f;
    float max_next_err  = 0.0f;
    for (size_t i = 0; i < cfg_.vocab_size; ++i) {
        max_logit_err = std::max(max_logit_err, std::fabs(logits_tree_b[i] - logits_lin_b[i]));
        max_next_err  = std::max(max_next_err,  std::fabs(logits_tree_next[i] - logits_lin_next[i]));
    }

    // (b2) Verify 2-token Branch B [t0, a1, a2, b1, b2] vs linear [t0, b1, b2]
    float max_logit_err_b2 = 0.0f;
    float max_next_err_b2  = 0.0f;
    {
        const int32_t tree2_toks[5] = { 100, 200, 300, 500, 550 };
        const int32_t lin2b_toks[3] = { 100, 500, 550 };
        const int32_t lin2n_toks[4] = { 100, 500, 550, 600 };
        VerifyTreeMeta tm2{};
        tm2.depth[0] = 0; tm2.depth[1] = 1; tm2.depth[2] = 2; tm2.depth[3] = 1; tm2.depth[4] = 2; tm2.depth[5] = 5;
        tm2.ancestor_mask[0] = 0x01u;
        tm2.ancestor_mask[1] = 0x03u;
        tm2.ancestor_mask[2] = 0x07u;
        tm2.ancestor_mask[3] = 0x09u; // node 0 | node 3
        tm2.ancestor_mask[4] = 0x19u; // node 0 | node 3 | node 4
        tm2.ancestor_mask[5] = 0x3Fu;
        tm2.branch_b_idx     = 3;
        tm2.branch_b_len     = 2;

        std::vector<float> lt2(cfg_.vocab_size);
        std::vector<float> ltn2(cfg_.vocab_size);
        std::vector<float> ll2(cfg_.vocab_size);
        std::vector<float> lln2(cfg_.vocab_size);
        for (int iter = 0; iter < 3; ++iter) {
            reset_state();
            forward_verify_batch(tree2_toks, 5u, 0u, true, LogitMode::All, du, dt,
                                 nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &tm2);
            check_cuda_m(cudaMemcpyAsync(lt2.data(), d_batch_logits_ + static_cast<size_t>(4) * cfg_.vocab_size,
                                         cfg_.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream_), "sttree2 D2H b2");
            check_cuda_m(cudaStreamSynchronize(stream_), "sttree2 sync b2");

            restore_snapshot_tree_branch_b(3u, 2u, 0u);
            forward_verify_batch(next_tok, 1u, 3u, false, LogitMode::All, du, dt);
            check_cuda_m(cudaMemcpyAsync(ltn2.data(), d_batch_logits_,
                                         cfg_.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream_), "sttree2 D2H n2");
            check_cuda_m(cudaStreamSynchronize(stream_), "sttree2 sync n2");

            reset_state();
            forward_verify_batch(lin2b_toks, 3u, 0u, true, LogitMode::All, du, dt);
            check_cuda_m(cudaMemcpyAsync(ll2.data(), d_batch_logits_ + static_cast<size_t>(2) * cfg_.vocab_size,
                                         cfg_.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream_), "sttree2 D2H l2");
            check_cuda_m(cudaStreamSynchronize(stream_), "sttree2 sync l2");

            reset_state();
            forward_verify_batch(lin2n_toks, 4u, 0u, false, LogitMode::All, du, dt);
            check_cuda_m(cudaMemcpyAsync(lln2.data(), d_batch_logits_ + static_cast<size_t>(3) * cfg_.vocab_size,
                                         cfg_.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream_), "sttree2 D2H ln2");
            check_cuda_m(cudaStreamSynchronize(stream_), "sttree2 sync ln2");

            for (size_t i = 0; i < cfg_.vocab_size; ++i) {
                max_logit_err_b2 = std::max(max_logit_err_b2, std::fabs(lt2[i] - ll2[i]));
                max_next_err_b2  = std::max(max_next_err_b2,  std::fabs(ltn2[i] - lln2[i]));
            }
        }
    }
    reset_state();

    // (c) Analytical marginal exactness of 2-stage Leviathan tree sampler
    constexpr int V = 8;
    const double p[V]  = {0.32, 0.25, 0.16, 0.10, 0.07, 0.05, 0.03, 0.02};
    const double qA[V] = {0.20, 0.35, 0.15, 0.12, 0.08, 0.05, 0.03, 0.02};
    double r1_raw[V], Z1 = 0.0;
    for (int v = 0; v < V; ++v) { r1_raw[v] = std::max(0.0, p[v] - qA[v]); Z1 += r1_raw[v]; }
    double r1[V], qB[V];
    double sum_qb = 0.0;
    for (int v = 0; v < V; ++v) { r1[v] = (Z1 > 0.0) ? (r1_raw[v] / Z1) : 0.0; qB[v] = (v == 1) ? 0.0 : qA[v]; sum_qb += qB[v]; }
    for (int v = 0; v < V; ++v) qB[v] /= sum_qb;
    double r2_raw[V], Z2 = 0.0;
    for (int v = 0; v < V; ++v) { r2_raw[v] = std::max(0.0, r1[v] - qB[v]); Z2 += r2_raw[v]; }
    float max_dist_err = 0.0f;
    for (int v = 0; v < V; ++v) {
        const double r2   = (Z2 > 0.0) ? (r2_raw[v] / Z2) : 0.0;
        const double emit = std::min(p[v], qA[v]) + Z1 * (std::min(r1[v], qB[v]) + Z2 * r2);
        max_dist_err = std::max(max_dist_err, static_cast<float>(std::fabs(emit - p[v])));
    }
    return {max_logit_err, max_next_err, max_logit_err_b2, max_next_err_b2, max_dist_err};
}

void Qwen4Model::forward_verify_batch(
    const int32_t* tokens,
    uint32_t       n_tokens,
    uint32_t       start_pos,
    bool           save_snapshots,
    LogitMode      logit_mode,
    uint32_t&      out_unique_experts,
    uint32_t&      out_total_experts,
    uint32_t*      out_hot_experts,
    double*        out_stage_wait_ms,
    double*        out_cpu_moe_ms,
    double*        out_cpu_l0_23_ms,
    double*        out_cpu_l24_39_ms,
    double*        out_cpu_p1_ms,
    double*        out_cpu_p2_ms,
    uint32_t*      out_hot_l0_23,
    uint32_t*      out_hot_l24_39,
    double*        out_ple_ms,
    double*        out_gpu_l0_23_ms,
    double*        out_gpu_l24_39_ms,
    double*               out_flt_ms,
    double*               out_gl_ms,
    const VerifyTreeMeta* tree_meta
) {
    const uint32_t H       = cfg_.hidden_dim;
    const uint32_t F       = cfg_.ffn_dim;
    const uint32_t hc_dim  = cfg_.hc_count * H;
    const auto&    af      = cfg_.arch;
    const float    eff_inj = af.hc_inject_scale / af.hc_down_scale;

    out_unique_experts = 0;
    out_total_experts  = 0;
    if (out_hot_experts)   *out_hot_experts   = 0;
    if (out_hot_l0_23)     *out_hot_l0_23     = 0;
    if (out_hot_l24_39)    *out_hot_l24_39    = 0;
    if (out_ple_ms)        *out_ple_ms        = 0.0;
    if (out_gpu_l0_23_ms)  *out_gpu_l0_23_ms  = 0.0;
    if (out_gpu_l24_39_ms) *out_gpu_l24_39_ms = 0.0;
    if (out_flt_ms)        *out_flt_ms        = 0.0;
    if (out_gl_ms)         *out_gl_ms         = 0.0;
    if (out_stage_wait_ms) *out_stage_wait_ms = 0.0;
    if (out_cpu_moe_ms)    *out_cpu_moe_ms    = 0.0;
    if (out_cpu_l0_23_ms)  *out_cpu_l0_23_ms  = 0.0;
    if (out_cpu_l24_39_ms) *out_cpu_l24_39_ms = 0.0;
    if (out_cpu_p1_ms)     *out_cpu_p1_ms     = 0.0;
    if (out_cpu_p2_ms)     *out_cpu_p2_ms     = 0.0;

    // Strike E4.1: Split pre-step DeltaNet snapshot — copy ONLY Layer 0 (~2.1 MiB) before Layer 0,
    // and overlap Layers 1..29 (~61.7 MiB) on snap_stream_ behind Layer 0 CPU MoE.
    bool snap_split_pending = false;
    if (save_snapshots && d_dn_state_slab_ && d_pre_dn_state_slab_ && dn_state_slab_bytes_ > 0u) {
        const bool can_split = snap_stream_ && snap_start_event_ && snap_done_event_ &&
                               !layers_.empty() && !layers_[0].is_qsa &&
                               dn_layer0_bytes_ > 0u && dn_state_slab_bytes_ > dn_layer0_bytes_;
        if (can_split) {
            check_cuda_m(cudaMemcpyAsync(d_pre_dn_state_slab_, d_dn_state_slab_, dn_layer0_bytes_, cudaMemcpyDeviceToDevice, stream_), "save dn_layer0");
            check_cuda_m(cudaEventRecord(snap_start_event_, stream_), "record snap_start");
            snap_split_pending = true;
        } else {
            check_cuda_m(cudaMemcpyAsync(d_pre_dn_state_slab_, d_dn_state_slab_, dn_state_slab_bytes_, cudaMemcpyDeviceToDevice, stream_), "save dn_state_slab");
        }
    }

    uint32_t promotions_done = 0;
    const bool use_hot_cache = hot_cache_enabled_ && (hot_arena_.capacity_experts() > 0);
    if (use_hot_cache && (++hot_decay_counter_ & 255ull) == 0ull) {
        moe_.hot_cache().decay_frequencies();
    }

    // Strike E4.3: Upload invariant 16-byte device tree descriptor before graph launch
    const bool is_tree = (tree_meta && tree_meta->branch_b_idx > 0 && static_cast<uint32_t>(tree_meta->branch_b_idx) < n_tokens);
    VerifyTreeMeta eff_tree{};
    if (is_tree) {
        eff_tree = *tree_meta;
        if (eff_tree.branch_b_len <= 0) eff_tree.branch_b_len = 1;
    } else {
        for (uint32_t i = 0u; i < 6u; ++i) {
            eff_tree.depth[i]         = static_cast<uint8_t>(i);
            eff_tree.ancestor_mask[i] = static_cast<uint8_t>((1u << (i + 1u)) - 1u);
        }
        eff_tree.branch_b_idx = 0;
        eff_tree.branch_b_len = 0;
    }
    const uint32_t b_end_idx = is_tree ? static_cast<uint32_t>(eff_tree.branch_b_idx + eff_tree.branch_b_len) : 0u;
    if (d_tree_meta_) {
        check_cuda_m(cudaMemcpyAsync(d_tree_meta_, &eff_tree, sizeof(VerifyTreeMeta), cudaMemcpyHostToDevice, stream_), "H2D d_tree_meta");
    }

    // 1. Pre-compute PLE hashes + snapshot token_hist_ + submit parallel async NVMe prefetch BEFORE Layer 0
    std::array<std::array<uint64_t, 16>, kMaxVerifyBatch> batch_ple_rows{};
    std::array<uint64_t, kMaxVerifyBatch * 16>            flat_ple_rows{};
    bool ple_ok = false;
    if (af.enable_ple && ple_assets_ok_) {
        const auto t_ple_sub0 = std::chrono::steady_clock::now();
        ple_ok = true;
        std::array<int32_t, 3> saved_end_hist{};
        for (uint32_t t = 0; t < n_tokens; ++t) {
            const bool in_tree_b = is_tree && static_cast<int>(t) >= eff_tree.branch_b_idx && t < b_end_idx;
            if (in_tree_b && static_cast<int>(t) == eff_tree.branch_b_idx) {
                saved_end_hist = token_hist_;
                token_hist_    = snapshots_[0].token_hist;
            }
            batch_ple_rows[t] = compute_ple_ngram_rows(tokens[t]);
            if (in_tree_b) {
                if (t + 1u == b_end_idx) {
                    tree_b_token_hist_ = token_hist_;
                    token_hist_        = saved_end_hist;
                }
            } else if (save_snapshots && t + 1 < n_tokens) {
                snapshots_[t].token_hist = token_hist_;
            }
            for (size_t h = 0; h < 16; ++h) {
                flat_ple_rows[static_cast<size_t>(t) * 16u + h] = batch_ple_rows[t][h];
            }
        }
        ngram_prefetcher_.prefetch_batch_async(
            std::span<const uint64_t>(flat_ple_rows.data(), static_cast<size_t>(n_tokens) * 16u)
        );
        if (out_ple_ms) {
            const auto t_ple_sub1 = std::chrono::steady_clock::now();
            *out_ple_ms += std::chrono::duration<double, std::milli>(t_ple_sub1 - t_ple_sub0).count();
        }
    }

    // Upload start_pos once for graphed QSA decode kernels (zero eager QSA launches per layer)
    check_cuda_m(cudaMemcpyAsync(d_cur_pos_, &start_pos, sizeof(uint32_t), cudaMemcpyHostToDevice, stream_), "H2D d_cur_pos");

    // 2. Initial embeddings -> d_batch_streams_4x_
    for (uint32_t t = 0; t < n_tokens; ++t) {
        float* s_t = d_batch_streams_4x_ + static_cast<size_t>(t) * hc_dim;
        gpu_embed_lookup(token_embd_->data, token_embd_->dtype, tokens[t], H, d_branch_in_, stream_);
        gpu_hc_init_streams(d_branch_in_, s_t, H, stream_);
    }

    // 3. Layer-by-layer forward pass across all N tokens
    const bool      use_graphs = (!use_hot_cache && n_tokens >= 1 && n_tokens <= kMaxVerifyBatch);
    VerifyGraphSet* gset       = nullptr;
    if (use_graphs) {
        gset = &verify_graphs_[n_tokens - 1][save_snapshots ? 1 : 0];
        if (gset->pre.empty()) {
            gset->pre.assign(cfg_.num_layers, nullptr);
            gset->qsa_post.assign(cfg_.num_layers, nullptr);
            gset->shexp.assign(cfg_.num_layers, nullptr);
        }
    }

    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        const LayerWeights& lw = layers_[l];
        if (l == 1u && snap_split_pending) {
            check_cuda_m(cudaStreamWaitEvent(stream_, snap_done_event_, 0), "wait snap_done");
            snap_split_pending = false;
            snap_in_flight_    = false;
        }

        // Layer-1 PLE (each token t uses its own pinned slot h_ple_embd_pinned_ + t*H)
        if (l == ple_layer_idx_ && ple_ok) {
            const auto t_ple0 = std::chrono::steady_clock::now();
            ngram_prefetcher_.wait_prefetch_async();
            const auto& view   = ngram_prefetcher_.view();
            const auto* traits = ggml_get_type_traits(view.dtype);
            if (traits && traits->to_float) {
                for (uint32_t t = 0; t < n_tokens; ++t) {
                    float* s_t     = d_batch_streams_4x_ + static_cast<size_t>(t) * hc_dim;
                    float* h_ple_t = h_ple_embd_pinned_  + static_cast<size_t>(t) * H;
                    for (size_t h = 0; h < 16; ++h) {
                        const uint8_t* ptr = ngram_prefetcher_.row_ptr(batch_ple_rows[t][h]);
                        traits->to_float(ptr, h_ple_t + h * 128, 128);
                    }
                    check_cuda_m(cudaMemcpyAsync(d_ple_embd_, h_ple_t, H * sizeof(float), cudaMemcpyHostToDevice, stream_), "H2D batch ple");
                    gpu_matvec(ple_key_->data,   ple_key_->dtype,   d_ple_embd_, d_ple_k_8192_, H, hc_dim, 1.0f, false, stream_);
                    gpu_matvec(ple_value_->data, ple_value_->dtype, d_ple_embd_, d_ple_v_2048_, H, H,      1.0f, false, stream_);

                    gpu_grouped_rmsnorm(s_t,           static_cast<const float*>(ple_norm_query_->data), d_ple_q_norm_, H, cfg_.hc_count, cfg_.rms_eps, stream_);
                    gpu_grouped_rmsnorm(d_ple_k_8192_, static_cast<const float*>(ple_norm_key_->data),   d_ple_k_norm_, H, cfg_.hc_count, cfg_.rms_eps, stream_);
                    gpu_ple_gate(d_ple_q_norm_, d_ple_k_norm_, d_ple_v_2048_, d_ple_gated_, H, af.ple_sqrt_signed_gate, stream_);
                    gpu_grouped_rmsnorm(d_ple_gated_, static_cast<const float*>(ple_norm_conv_->data), d_ple_conv_in_, H, cfg_.hc_count, cfg_.rms_eps, stream_);
                    const bool in_tree_b = is_tree && static_cast<int>(t) >= eff_tree.branch_b_idx && t < b_end_idx;
                    if (in_tree_b && d_ple_ring_tmp_ && snapshots_[0].d_ple_ring) {
                        if (static_cast<int>(t) == eff_tree.branch_b_idx) {
                            check_cuda_m(
                                cudaMemcpyAsync(d_ple_ring_tmp_, snapshots_[0].d_ple_ring,
                                                size_t(10) * hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream_),
                                "copy ple snap0 to tmp"
                            );
                        }
                        const uint32_t ple_pos_b = start_pos + 1u + (t - static_cast<uint32_t>(eff_tree.branch_b_idx));
                        gpu_ple_dilated_conv_add(
                            d_ple_gated_, d_ple_conv_in_,
                            static_cast<const half*>(ple_conv1d_->data),
                            d_ple_ring_tmp_, s_t, hc_dim, ple_pos_b,
                            af.ple_disable_conv, af.ple_rev_conv, stream_
                        );
                    } else {
                        gpu_ple_dilated_conv_add(
                            d_ple_gated_, d_ple_conv_in_,
                            static_cast<const half*>(ple_conv1d_->data),
                            d_ple_conv_ring_, s_t, hc_dim, start_pos + t,
                            af.ple_disable_conv, af.ple_rev_conv, stream_
                        );
                        if (save_snapshots && t + 1 < n_tokens && snapshots_[t].d_ple_ring) {
                            check_cuda_m(
                                cudaMemcpyAsync(snapshots_[t].d_ple_ring, d_ple_conv_ring_,
                                                size_t(10) * hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream_),
                                "save ple snap"
                            );
                        }
                    }
                }
            }
            if (out_ple_ms) {
                const auto t_ple1 = std::chrono::steady_clock::now();
                *out_ple_ms += std::chrono::duration<double, std::milli>(t_ple1 - t_ple0).count();
            }
        }

        // --- 3A + 3B (Pre-MoE): Graph-captured per layer ---
        const auto& plan = lw.is_qsa ? qsa_plan_ : gdn_plan_;
        const uint32_t warps = q8_dp4a_enabled_ && plan.enabled && n_tokens > 0 && n_tokens <= kMaxVerifyBatch &&
            lw.hc_attn_down_inject->dtype == GGML_TYPE_Q8_0 && lw.hc_attn_up->dtype == GGML_TYPE_Q8_0
            ? plan.warps[n_tokens - 1] : 0u;
        auto emit_attn_hc = [&]() {
            if (use_graphs && l > 0 && l != ple_layer_idx_) {
                gpu_hc_post_scatter_moe_batch(
                    d_batch_streams_4x_, d_mapped_batch_cpu_out_, d_batch_gpu_moe_out_,
                    d_batch_hc_down_260_, H, 260, 256, n_tokens, eff_inj, stream_
                );
            }
            gpu_grouped_rmsnorm_batch(
                d_batch_streams_4x_, static_cast<const float*>(lw.hc_attn_norm->data),
                d_batch_hc_norm_, H, cfg_.hc_count, n_tokens, cfg_.rms_eps, stream_
            );
            if (lw.hc_attn_down_inject->dtype == GGML_TYPE_Q8_0 && lw.hc_attn_up->dtype == GGML_TYPE_Q8_0) {
                gpu_hc_down_silu_batch(lw.hc_attn_down_inject->data, lw.hc_attn_down_inject->dtype,
                                       d_batch_hc_norm_, d_batch_hc_down_260_, hc_dim, 260u, n_tokens, af.hc_down_scale, stream_);
                gpu_hc_up_gated_mix_presilu_batch(lw.hc_attn_up->data, lw.hc_attn_up->dtype,
                                                  d_batch_hc_norm_, d_batch_hc_down_260_, d_batch_branch_in_,
                                                  H, cfg_.hc_count, 260u, n_tokens, af.hc_mix_scale, stream_,
                                                  warps ? d_batch_branch_in_q8_ : Q8_1SoA{});
            } else {
                gpu_matvec_batch(lw.hc_attn_down_inject->data, lw.hc_attn_down_inject->dtype,
                                 d_batch_hc_norm_, d_batch_hc_down_260_, hc_dim, 260, n_tokens, af.hc_down_scale, false, stream_);
                if (lw.hc_attn_up->dtype == GGML_TYPE_Q8_0) {
                    gpu_hc_up_gated_mix_batch(lw.hc_attn_up->data, lw.hc_attn_up->dtype,
                                              d_batch_hc_norm_, d_batch_hc_down_260_, d_batch_branch_in_,
                                              H, cfg_.hc_count, 260u, n_tokens, af.hc_mix_scale, stream_);
                } else {
                    gpu_silu_inplace_strided_batch(d_batch_hc_down_260_, 256, 260, n_tokens, stream_);
                    gpu_matvec_batch(lw.hc_attn_up->data, lw.hc_attn_up->dtype,
                                     d_batch_hc_down_260_, d_batch_hc_up_4x_, 256, hc_dim, n_tokens, 1.0f, false, stream_, 260);
                    gpu_hc_gated_mix_batch(d_batch_hc_norm_, d_batch_hc_up_4x_, d_batch_branch_in_, H, n_tokens, af.hc_mix_scale, stream_);
                }
            }
            // Sprint E2.3: Exact DFlash2 target taps at layers [20, 24, 28, 32, 36] (target_layer_ids = [19,23,27,31,35])
            if (dflash2_ready_ && l >= 20u && l <= 36u && ((l - 20u) % 4u) == 0u) {
                dflash2_scatter_tap_batch(d_batch_branch_in_, d_dflash2_taps_, n_tokens, (l - 20u) / 4u, H, stream_);
            }
        };

        auto emit_moe_pre_and_stage = [&]() {
            gpu_hc_post_scatter_batch(
                d_batch_streams_4x_, d_batch_branch_out_, d_batch_hc_down_260_,
                H, 260, 256, n_tokens, eff_inj, stream_
            );
            gpu_grouped_rmsnorm_batch(
                d_batch_streams_4x_, static_cast<const float*>(lw.hc_ffn_norm->data),
                d_batch_hc_norm_, H, cfg_.hc_count, n_tokens, cfg_.rms_eps, stream_
            );
            if (lw.hc_ffn_down_inject->dtype == GGML_TYPE_Q8_0 && lw.hc_ffn_up->dtype == GGML_TYPE_Q8_0) {
                gpu_hc_down_silu_batch(lw.hc_ffn_down_inject->data, lw.hc_ffn_down_inject->dtype,
                                       d_batch_hc_norm_, d_batch_hc_down_260_, hc_dim, 260u, n_tokens, af.hc_down_scale, stream_);
                gpu_hc_up_gated_mix_presilu_batch(lw.hc_ffn_up->data, lw.hc_ffn_up->dtype,
                                                  d_batch_hc_norm_, d_batch_hc_down_260_, d_batch_branch_in_,
                                                  H, cfg_.hc_count, 260u, n_tokens, af.hc_mix_scale, stream_);
            } else {
                gpu_matvec_batch(lw.hc_ffn_down_inject->data, lw.hc_ffn_down_inject->dtype,
                                 d_batch_hc_norm_, d_batch_hc_down_260_, hc_dim, 260, n_tokens, af.hc_down_scale, false, stream_);
                if (lw.hc_ffn_up->dtype == GGML_TYPE_Q8_0) {
                    gpu_hc_up_gated_mix_batch(lw.hc_ffn_up->data, lw.hc_ffn_up->dtype,
                                              d_batch_hc_norm_, d_batch_hc_down_260_, d_batch_branch_in_,
                                              H, cfg_.hc_count, 260u, n_tokens, af.hc_mix_scale, stream_);
                } else {
                    gpu_silu_inplace_strided_batch(d_batch_hc_down_260_, 256, 260, n_tokens, stream_);
                    gpu_matvec_batch(lw.hc_ffn_up->data, lw.hc_ffn_up->dtype,
                                     d_batch_hc_down_260_, d_batch_hc_up_4x_, 256, hc_dim, n_tokens, 1.0f, false, stream_, 260);
                    gpu_hc_gated_mix_batch(d_batch_hc_norm_, d_batch_hc_up_4x_, d_batch_branch_in_, H, n_tokens, af.hc_mix_scale, stream_);
                }
            }

            // Keep routing in FP32. Quantization here can change the expert set.
            gpu_matvec_batch(lw.ffn_gate_inp->data, lw.ffn_gate_inp->dtype,
                             d_batch_branch_in_, d_batch_router_logits_, H, cfg_.num_experts, n_tokens, 1.0f, false, stream_);
            if (!phase6_pipeline_control_ && cfg_.num_experts == 256 && cfg_.top_k == 8) {
                gpu_router_top8_stage_batch(
                    d_batch_router_logits_, d_batch_branch_in_, H, n_tokens,
                    d_batch_topk_idx_, d_batch_topk_wt_, d_mapped_batch_hidden_in_,
                    d_mapped_batch_topk_idx_, d_mapped_batch_topk_wt_, af.moe_norm_topk, stream_
                );
            } else {
                gpu_router_topk_softmax_batch(
                    d_batch_router_logits_, cfg_.num_experts, cfg_.top_k, n_tokens,
                    d_batch_topk_idx_, d_batch_topk_wt_, af.moe_norm_topk, stream_
                );
                gpu_stage_moe_batch(
                    d_batch_branch_in_, d_batch_topk_idx_, d_batch_topk_wt_,
                    d_mapped_batch_hidden_in_, d_mapped_batch_topk_idx_, d_mapped_batch_topk_wt_,
                    n_tokens * H, n_tokens * cfg_.top_k, stream_
                );
            }
        };

        if (lw.is_qsa) {
            auto emit_qsa_full = [&]() {
                emit_attn_hc();
                if (warps && lw.attn_q->dtype == GGML_TYPE_Q8_0 && d_batch_branch_in_q8_.qs) {
                    gpu_matvec_q8_0_soa_dp4a_batch(lw.attn_q->data, d_batch_branch_in_q8_, d_batch_qkv_gate_,  H, 8192, n_tokens, 1.0f, false, stream_, warps);
                } else {
                    gpu_matvec_batch(lw.attn_q->data, lw.attn_q->dtype, d_batch_branch_in_, d_batch_qkv_gate_,  H, 8192, n_tokens, 1.0f, false, stream_);
                }
                if (warps && lw.attn_k->dtype == GGML_TYPE_Q8_0 && d_batch_branch_in_q8_.qs) {
                    gpu_matvec_q8_0_soa_dp4a_batch(lw.attn_k->data, d_batch_branch_in_q8_, d_batch_k_tmp_512_, H, 512,  n_tokens, 1.0f, false, stream_, warps);
                } else {
                    gpu_matvec_batch(lw.attn_k->data, lw.attn_k->dtype, d_batch_branch_in_, d_batch_k_tmp_512_, H, 512,  n_tokens, 1.0f, false, stream_);
                }
                if (warps && lw.attn_v->dtype == GGML_TYPE_Q8_0 && d_batch_branch_in_q8_.qs) {
                    gpu_matvec_q8_0_soa_dp4a_batch(lw.attn_v->data, d_batch_branch_in_q8_, d_batch_v_tmp_512_, H, 512,  n_tokens, 1.0f, false, stream_, warps);
                } else {
                    gpu_matvec_batch(lw.attn_v->data, lw.attn_v->dtype, d_batch_branch_in_, d_batch_v_tmp_512_, H, 512,  n_tokens, 1.0f, false, stream_);
                }
                if (cfg_.kv_mode == KvCacheMode::K8V4) {
                    gpu_qsa_decode_batch_dpos_k8v4(
                        d_batch_qkv_gate_, d_batch_k_tmp_512_, d_batch_v_tmp_512_,
                        static_cast<const float*>(lw.attn_q_norm->data),
                        static_cast<const float*>(lw.attn_k_norm->data),
                        d_k8_q_[l], d_k8_s_[l], d_v4_q_[l], d_v4_s_[l],
                        d_batch_qkv_conv_, d_batch_attn_tmp_4096_,
                        d_cur_pos_, n_tokens, cfg_.max_seq_len, cfg_.rope_dim,
                        cfg_.rope_freq_base, cfg_.rms_eps,
                        af.qsa_rope_interleaved, af.qsa_kv_mod, stream_, d_tree_meta_
                    );
                } else {
                    gpu_qsa_decode_batch_dpos(
                        d_batch_qkv_gate_, d_batch_k_tmp_512_, d_batch_v_tmp_512_,
                        static_cast<const float*>(lw.attn_q_norm->data),
                        static_cast<const float*>(lw.attn_k_norm->data),
                        d_k_caches_[l], d_v_caches_[l],
                        d_batch_qkv_conv_, d_batch_attn_tmp_4096_,
                        d_cur_pos_, n_tokens, cfg_.max_seq_len, cfg_.rope_dim,
                        cfg_.rope_freq_base, cfg_.rms_eps,
                        af.qsa_rope_interleaved, af.qsa_kv_mod, stream_, d_tree_meta_
                    );
                }
                gpu_matvec_batch(lw.attn_output->data, lw.attn_output->dtype, d_batch_attn_tmp_4096_, d_batch_branch_out_, 4096, H, n_tokens, 1.0f, false, stream_);
                emit_moe_pre_and_stage();
            };

            const auto tgl0 = std::chrono::steady_clock::now();
            if (use_graphs) capture_or_launch(gset->pre[l], stream_, emit_qsa_full);
            else emit_qsa_full();
            if (out_gl_ms) {
                *out_gl_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tgl0).count();
            }
        } else {
            auto emit_gdn_full = [&]() {
                emit_attn_hc();
                if (warps && lw.attn_qkv_gate->dtype == GGML_TYPE_Q8_0 && d_batch_branch_in_q8_.qs) {
                    gpu_matvec_q8_0_soa_dp4a_batch(lw.attn_qkv_gate->data, d_batch_branch_in_q8_, d_batch_qkv_gate_, H, 12288, n_tokens, 1.0f, false, stream_, warps);
                } else {
                    gpu_matvec_batch(lw.attn_qkv_gate->data, lw.attn_qkv_gate->dtype, d_batch_branch_in_, d_batch_qkv_gate_, H, 12288, n_tokens, 1.0f, false, stream_);
                }
                // The snapshot lives until verification finishes. Its beta/alpha
                // buffer is also a valid projection destination for the recurrence.
                const bool direct_replay = save_snapshots && !phase6_pipeline_control_;
                float* beta_alpha = direct_replay ? d_dn_replay_ba_[l] : d_batch_beta_alpha_;
                gpu_matvec_batch(lw.ssm_beta_alpha->data, lw.ssm_beta_alpha->dtype, d_batch_branch_in_,
                                 beta_alpha, H, 64, n_tokens, 1.0f, false, stream_);
                if (save_snapshots) {
                    if (!direct_replay) {
                        check_cuda_m(cudaMemcpyAsync(d_dn_replay_ba_[l], d_batch_beta_alpha_, static_cast<size_t>(n_tokens) * 64u * sizeof(float), cudaMemcpyDeviceToDevice, stream_), "save dn_replay_ba");
                        for (uint32_t t = 0; t < n_tokens; ++t) {
                            check_cuda_m(cudaMemcpyAsync(
                                d_dn_replay_qkv_in_[l] + static_cast<size_t>(t) * 8192u,
                                d_batch_qkv_gate_ + static_cast<size_t>(t) * 12288u,
                                8192u * sizeof(float), cudaMemcpyDeviceToDevice, stream_
                            ), "save dn_replay_qkv_in");
                        }
                    }
                    gpu_deltanet_conv_tree_batch(
                        d_batch_qkv_gate_,
                        static_cast<const float*>(lw.ssm_conv1d->data),
                        d_conv_states_[l], d_dn_node0_conv_,
                        d_batch_qkv_conv_, n_tokens, af.gdn_rev_conv, d_tree_meta_, stream_,
                        direct_replay ? d_dn_replay_qkv_in_[l] : nullptr
                    );
                    gpu_deltanet_recurrence_tree_batch(
                        d_batch_qkv_conv_, d_batch_qkv_gate_, beta_alpha,
                        static_cast<const float*>(lw.ssm_a->data),
                        static_cast<const float*>(lw.ssm_dt_bias->data),
                        static_cast<const float*>(lw.ssm_norm->data),
                        d_ssm_states_[l], d_dn_node0_ssm_, d_batch_attn_tmp_4096_,
                        n_tokens, cfg_.rms_eps, af.gdn_tiled_qk, af.gdn_sigmoid_gate, af.gdn_swap_ba, d_tree_meta_, stream_
                    );
                } else {
                    for (uint32_t t = 0; t < n_tokens; ++t) {
                        gpu_deltanet_conv_only(
                            d_batch_qkv_gate_ + static_cast<size_t>(t) * 12288,
                            static_cast<const float*>(lw.ssm_conv1d->data),
                            d_conv_states_[l],
                            d_batch_qkv_conv_ + static_cast<size_t>(t) * 8192,
                            af.gdn_rev_conv, stream_
                        );
                    }
                    gpu_deltanet_recurrence_batch(
                        d_batch_qkv_conv_, d_batch_qkv_gate_, d_batch_beta_alpha_,
                        static_cast<const float*>(lw.ssm_a->data),
                        static_cast<const float*>(lw.ssm_dt_bias->data),
                        static_cast<const float*>(lw.ssm_norm->data),
                        d_ssm_states_[l], d_batch_attn_tmp_4096_,
                        nullptr, nullptr, nullptr,
                        n_tokens, cfg_.rms_eps, af.gdn_tiled_qk, af.gdn_sigmoid_gate, af.gdn_swap_ba, stream_
                    );
                }
                gpu_matvec_batch(lw.ssm_out->data, lw.ssm_out->dtype, d_batch_attn_tmp_4096_, d_batch_branch_out_, 4096, H, n_tokens, 1.0f, false, stream_);
                emit_moe_pre_and_stage();
            };

            const auto tgl0 = std::chrono::steady_clock::now();
            if (use_graphs) capture_or_launch(gset->pre[l], stream_, emit_gdn_full);
            else emit_gdn_full();
            if (out_gl_ms) {
                *out_gl_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tgl0).count();
            }
        }

        check_cuda_m(cudaEventRecord(batch_stage_event_, stream_), "record batch_stage");
        if (l == 0u && snap_split_pending) {
            const size_t l0_floats = dn_layer0_bytes_ / sizeof(float);
            check_cuda_m(cudaStreamWaitEvent(snap_stream_, snap_start_event_, 0), "wait snap_start");
            check_cuda_m(cudaMemcpyAsync(
                d_pre_dn_state_slab_ + l0_floats,
                d_dn_state_slab_ + l0_floats,
                dn_state_slab_bytes_ - dn_layer0_bytes_,
                cudaMemcpyDeviceToDevice, snap_stream_
            ), "save dn_layers_1_29");
            check_cuda_m(cudaEventRecord(snap_done_event_, snap_stream_), "record snap_done");
            snap_in_flight_ = true;
        }

        auto emit_shexp = [&]() {
            check_cuda_m(cudaMemsetAsync(d_batch_gpu_moe_out_, 0, static_cast<size_t>(n_tokens) * H * sizeof(float), stream_), "zero batch_gpu_moe_out");
            gpu_matvec_batch(lw.ffn_gate_inp_shexp->data, lw.ffn_gate_inp_shexp->dtype, d_batch_branch_in_, d_batch_shexp_gate_s_, H, 1, n_tokens, 1.0f, false, stream_);
            if (lw.ffn_gate_shexp->dtype == GGML_TYPE_Q8_0 && lw.ffn_up_shexp->dtype == GGML_TYPE_Q8_0) {
                gpu_fused_gate_up_swiglu_batch(
                    lw.ffn_gate_shexp->data, lw.ffn_gate_shexp->dtype,
                    lw.ffn_up_shexp->data,   lw.ffn_up_shexp->dtype,
                    d_batch_branch_in_, d_batch_ffn_gate_, H, F, n_tokens, stream_
                );
            } else {
                gpu_matvec_batch(lw.ffn_gate_shexp->data, lw.ffn_gate_shexp->dtype, d_batch_branch_in_, d_batch_ffn_gate_, H, F, n_tokens, 1.0f, false, stream_);
                gpu_matvec_batch(lw.ffn_up_shexp->data,   lw.ffn_up_shexp->dtype,   d_batch_branch_in_, d_batch_ffn_up_,   H, F, n_tokens, 1.0f, false, stream_);
                gpu_swiglu_inplace(d_batch_ffn_gate_, d_batch_ffn_up_, n_tokens * F, stream_);
            }
            gpu_matvec_batch(lw.ffn_down_shexp->data,     lw.ffn_down_shexp->dtype,     d_batch_ffn_gate_,  d_batch_gpu_moe_out_,  F, H, n_tokens, 1.0f, false, stream_);
            gpu_scale_by_sigmoid_scalar_batch(d_batch_gpu_moe_out_, d_batch_shexp_gate_s_, H, n_tokens, stream_);
            if (l < kHotIq3sLayers && static_hot_count_ > 0u) {
                gpu_static_hot_moe_iq3s_q4k_fused(
                    d_static_hot_gate_, d_static_hot_up_, d_static_hot_down_,
                    static_hot_gate_bytes_, static_hot_up_bytes_, static_hot_down_bytes_,
                    d_static_hot_slot_ + static_cast<size_t>(l) * 256u,
                    d_batch_topk_idx_, d_batch_topk_wt_,
                    d_batch_branch_in_, d_static_hot_tmp_, d_batch_gpu_moe_out_,
                    H, F, cfg_.top_k, n_tokens, stream_
                );
            } else if (l >= kHotIq3sLayers && l < kHotLayerLimit && static_hot_iq4xs_count_ > 0u) {
                gpu_static_hot_moe_iq4xs_q4k_fused(
                    d_static_hot_iq4xs_gate_, d_static_hot_iq4xs_up_, d_static_hot_iq4xs_down_,
                    static_hot_iq4xs_gate_b_, static_hot_iq4xs_up_b_, static_hot_iq4xs_down_b_,
                    d_static_hot_slot_ + static_cast<size_t>(l) * 256u,
                    d_batch_topk_idx_, d_batch_topk_wt_,
                    d_batch_branch_in_, d_static_hot_tmp_, d_batch_gpu_moe_out_,
                    H, F, cfg_.top_k, n_tokens, stream_
                );
            }
        };
        const auto tgl_sh0 = std::chrono::steady_clock::now();
        if (use_graphs) capture_or_launch(gset->shexp[l], stream_, emit_shexp);
        else emit_shexp();
        if (out_gl_ms) {
            *out_gl_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tgl_sh0).count();
        }

        const auto ts0 = std::chrono::steady_clock::now();
        check_cuda_m(cudaEventSynchronize(batch_stage_event_), "sync batch_stage");
        if (diagnostic_trace_) {
            diagnostic_trace_->push_back({{h_batch_hidden_in_, h_batch_hidden_in_ + H},
                                          {h_batch_topk_idx_, h_batch_topk_idx_ + cfg_.top_k}});
        }
        const auto ts1 = std::chrono::steady_clock::now();
        const double stage_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
        if (out_stage_wait_ms) {
            *out_stage_wait_ms += stage_ms;
        }
        if (l < kHotIq3sLayers) {
            if (out_gpu_l0_23_ms) *out_gpu_l0_23_ms += stage_ms;
        } else {
            if (out_gpu_l24_39_ms) *out_gpu_l24_39_ms += stage_ms;
        }

        int32_t  cold_idx_buf[kMaxVerifyBatch * 8];
        uint32_t hot_evals_layer  = 0;
        uint32_t cold_evals_layer = 0;
        int32_t  promo_candidate  = -1;
        uint64_t promo_best_freq  = 0;

        const auto tflt0 = std::chrono::steady_clock::now();
        const uint32_t n_ev = n_tokens * cfg_.top_k;
        int32_t local_idx[kMaxVerifyBatch * 8];
        std::memcpy(local_idx, h_batch_topk_idx_, static_cast<size_t>(n_ev) * sizeof(int32_t));

        if (adaptive_ && l < kHotLayerLimit)
            std::memcpy(adaptive_->routes[l], local_idx, n_ev * sizeof(int32_t));
        const bool use_static_hot = ((l < kHotIq3sLayers && static_hot_count_ > 0u) ||
                                     (l >= kHotIq3sLayers && l < kHotLayerLimit && static_hot_iq4xs_count_ > 0u));
        if (l < kHotLayerLimit) {
            for (uint32_t ev = 0; ev < n_ev; ++ev) {
                const int32_t eid = local_idx[ev];
                if (eid >= 0 && eid < 256) {
                    ++expert_freq_[l][static_cast<size_t>(eid)];
                }
            }
        }

        if (use_static_hot) {
            // ZERO eager GPU launches here — all hot experts run inside graph.shexp[l] on device.
            for (uint32_t ev = 0; ev < n_ev; ++ev) {
                const int32_t eid = local_idx[ev];
                if (eid < 0 || eid >= static_cast<int32_t>(cfg_.num_experts)) {
                    cold_idx_buf[ev] = -1;
                    continue;
                }
                if (static_hot_slot_[l][static_cast<size_t>(eid)] >= 0) {
                    cold_idx_buf[ev] = -1;
                    ++hot_evals_layer;
                } else {
                    cold_idx_buf[ev] = eid;
                    ++cold_evals_layer;
                }
            }
        } else if (use_hot_cache) {
            struct HotTask {
                const HotExpertSlot* slot  = nullptr;
                int32_t              eid   = -1;
                uint32_t             count = 0;
                uint32_t             tok[kMaxVerifyBatch]{};
                float                wt[kMaxVerifyBatch]{};
            };

            HotTask  hot_tasks[kMaxVerifyBatch * 8]{};
            uint32_t num_hot_tasks = 0;

            for (uint32_t t = 0; t < n_tokens; ++t) {
                for (uint32_t k = 0; k < cfg_.top_k; ++k) {
                    const uint32_t ev  = t * cfg_.top_k + k;
                    const int32_t  eid = h_batch_topk_idx_[ev];
                    const float    wt  = h_batch_topk_wt_[ev];

                    if (eid < 0 || eid >= static_cast<int32_t>(cfg_.num_experts)) {
                        cold_idx_buf[ev] = -1;
                        continue;
                    }

                    moe_.hot_cache().record_access(l, eid);
                    const HotExpertSlot* slot = moe_.hot_cache().lookup(l, eid);
                    if (slot) {
                        cold_idx_buf[ev] = -1;
                        ++hot_evals_layer;

                        uint32_t found = num_hot_tasks;
                        for (uint32_t hi = 0; hi < num_hot_tasks; ++hi) {
                            if (hot_tasks[hi].eid == eid) { found = hi; break; }
                        }
                        if (found == num_hot_tasks) {
                            hot_tasks[found].slot  = slot;
                            hot_tasks[found].eid   = eid;
                            hot_tasks[found].count = 0;
                            ++num_hot_tasks;
                        }
                        HotTask& ht = hot_tasks[found];
                        if (ht.count < kMaxVerifyBatch) {
                            ht.tok[ht.count] = t;
                            ht.wt[ht.count]  = wt;
                            ++ht.count;
                        }
                    } else {
                        cold_idx_buf[ev] = eid;
                        ++cold_evals_layer;
                        if (hot_promotions_enabled_ && cfg_.hot_promote_thresh > 0 && promotions_done < cfg_.max_promotions_per_token) {
                            const uint64_t f = moe_.hot_cache().access_count(l, eid);
                            if (f >= cfg_.hot_promote_thresh && f > promo_best_freq) {
                                promo_best_freq = f;
                                promo_candidate = eid;
                            }
                        }
                    }
                }
            }

            for (uint32_t hi = 0; hi < num_hot_tasks; ++hi) {
                const HotTask&       ht   = hot_tasks[hi];
                const HotExpertSlot* slot = ht.slot;
                const uint32_t       m    = ht.count;
                if (m == 1) {
                    const uint32_t t = ht.tok[0];
                    gpu_matvec(slot->d_gate, slot->gate_type, d_batch_branch_in_ + static_cast<size_t>(t) * H, d_batch_ffn_gate_, H, F, 1.0f, false, stream_);
                    gpu_matvec(slot->d_up,   slot->up_type,   d_batch_branch_in_ + static_cast<size_t>(t) * H, d_batch_ffn_up_,   H, F, 1.0f, false, stream_);
                    gpu_swiglu_inplace(d_batch_ffn_gate_, d_batch_ffn_up_, F, stream_);
                    gpu_matvec(slot->d_down, slot->down_type, d_batch_ffn_gate_, d_batch_gpu_moe_out_ + static_cast<size_t>(t) * H, F, H, ht.wt[0], true, stream_);
                } else {
                    gpu_gather_rows(
                        d_batch_branch_in_, d_hot_in_, H, m,
                        ht.tok[0], ht.tok[1], (m > 2 ? ht.tok[2] : 0u), (m > 3 ? ht.tok[3] : 0u), stream_
                    );
                    gpu_matvec_batch(slot->d_gate, slot->gate_type, d_hot_in_, d_batch_ffn_gate_, H, F, m, 1.0f, false, stream_);
                    gpu_matvec_batch(slot->d_up,   slot->up_type,   d_hot_in_, d_batch_ffn_up_,   H, F, m, 1.0f, false, stream_);
                    gpu_swiglu_inplace(d_batch_ffn_gate_, d_batch_ffn_up_, m * F, stream_);
                    gpu_matvec_batch(slot->d_down, slot->down_type, d_batch_ffn_gate_, d_hot_out_, F, H, m, 1.0f, false, stream_);
                    gpu_scatter_weighted_add(
                        d_hot_out_, d_batch_gpu_moe_out_, H, m,
                        ht.tok[0], ht.tok[1], (m > 2 ? ht.tok[2] : 0u), (m > 3 ? ht.tok[3] : 0u),
                        ht.wt[0],  ht.wt[1],  (m > 2 ? ht.wt[2] : 0.0f), (m > 3 ? ht.wt[3] : 0.0f), stream_
                    );
                }
            }

            (void)cudaStreamQuery(stream_);
        } else {
            cold_evals_layer = n_tokens * cfg_.top_k;
        }

        if (out_hot_experts) {
            *out_hot_experts += hot_evals_layer;
        }
        if (l < kHotIq3sLayers && out_hot_l0_23)  *out_hot_l0_23  += hot_evals_layer;
        if (l >= kHotIq3sLayers && out_hot_l24_39) *out_hot_l24_39 += hot_evals_layer;
        out_total_experts += n_tokens * cfg_.top_k;

        if (out_flt_ms) {
            *out_flt_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tflt0).count();
        }
        if (l == 0u) moe_.set_pool_park_hint(false);
        if (cold_evals_layer > 0) {
            const int32_t* idx_ptr = (use_hot_cache || use_static_hot) ? cold_idx_buf : local_idx;
            const bool     want_pt = (out_cpu_p1_ms || out_cpu_p2_ms);
            PassTimings    pt{};
            const auto tc0 = std::chrono::steady_clock::now();
            const BatchMoEStats bms = moe_.run_cpu_experts_batch(
                lw.moe_exps, h_batch_hidden_in_, idx_ptr, h_batch_topk_wt_, n_tokens, h_batch_cpu_out_,
                want_pt ? &pt : nullptr
            );
            const auto tc1 = std::chrono::steady_clock::now();
            const double layer_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count();
            if (out_cpu_moe_ms) {
                *out_cpu_moe_ms += layer_ms;
            }
            if (l < kHotIq3sLayers) {
                if (out_cpu_l0_23_ms) *out_cpu_l0_23_ms += layer_ms;
            } else {
                if (out_cpu_l24_39_ms) *out_cpu_l24_39_ms += layer_ms;
            }
            if (want_pt) {
                if (out_cpu_p1_ms) *out_cpu_p1_ms += pt.pass1_us * 1e-3;
                if (out_cpu_p2_ms) *out_cpu_p2_ms += pt.pass2_us * 1e-3;
            }
            out_unique_experts += bms.unique_experts_eval;
        } else if (use_graphs && l + 1 != ple_layer_idx_ && l + 1 != cfg_.num_layers) {
            std::memset(h_batch_cpu_out_, 0, static_cast<size_t>(n_tokens) * H * sizeof(float));
        }
        if (l + 1u == cfg_.num_layers) moe_.set_pool_park_hint(true);

        // When using CUDA graphs, fold this post-scatter into pre[l+1] except right before PLE or Output HC.
        if (!use_graphs || (l + 1 == ple_layer_idx_) || (l + 1 == cfg_.num_layers)) {
            gpu_hc_post_scatter_moe_batch(
                d_batch_streams_4x_,
                (cold_evals_layer > 0) ? d_mapped_batch_cpu_out_ : nullptr,
                d_batch_gpu_moe_out_,
                d_batch_hc_down_260_,
                H, 260, 256, n_tokens, eff_inj, stream_
            );
        }

        if (promo_candidate >= 0) {
            if (hot_arena_.promote_expert(l, promo_candidate, lw.moe_exps, moe_.hot_cache(), stream_)) {
                ++promotions_done;
            }
        }
    }

    // DFlash2 consumes the intermediate taps. Only MTP needs final hidden rows.
    if (!dflash2_ready_ || phase6_pipeline_control_) {
        check_cuda_m(cudaMemcpyAsync(d_batch_saved_H_, d_batch_streams_4x_, n_tokens * hc_dim * sizeof(float),
                                     cudaMemcpyDeviceToDevice, stream_), "save batch H");
    }

    if (logit_mode == LogitMode::None) {
        return;
    }

    if (logit_mode == LogitMode::LastOnly) {
        const float* s_last = d_batch_streams_4x_ + static_cast<size_t>(n_tokens - 1) * hc_dim;
        gpu_grouped_rmsnorm(s_last, static_cast<const float*>(output_hc_norm_->data), d_hc_norm_, H, cfg_.hc_count, cfg_.rms_eps, stream_);
        gpu_matvec(output_hc_down_->data, output_hc_down_->dtype, d_hc_norm_, d_hc_down_260_, hc_dim, 256, af.hc_down_scale, false, stream_);
        gpu_silu_inplace(d_hc_down_260_, 256, stream_);
        gpu_matvec(output_hc_up_->data, output_hc_up_->dtype, d_hc_down_260_, d_hc_up_4x_, 256, hc_dim, 1.0f, false, stream_);
        gpu_hc_gated_mix(d_hc_norm_, d_hc_up_4x_, d_branch_in_, H, af.hc_mix_scale, stream_);
        gpu_matvec(output_weight_->data, output_weight_->dtype, d_branch_in_, d_logits_, H, cfg_.vocab_size, 1.0f, false, stream_);
        return;
    }

    auto emit_out_all = [&]() {
        gpu_grouped_rmsnorm_batch(
            d_batch_streams_4x_, static_cast<const float*>(output_hc_norm_->data),
            d_batch_hc_norm_, H, cfg_.hc_count, n_tokens, cfg_.rms_eps, stream_
        );
        gpu_matvec_batch(output_hc_down_->data, output_hc_down_->dtype, d_batch_hc_norm_, d_batch_hc_down_260_, hc_dim, 256, n_tokens, af.hc_down_scale, false, stream_);
        if (output_hc_up_->dtype == GGML_TYPE_Q8_0) {
            gpu_hc_up_gated_mix_batch(output_hc_up_->data, output_hc_up_->dtype,
                                      d_batch_hc_norm_, d_batch_hc_down_260_, d_batch_branch_in_,
                                      H, cfg_.hc_count, 256u, n_tokens, af.hc_mix_scale, stream_);
        } else {
            gpu_silu_inplace(d_batch_hc_down_260_, n_tokens * 256, stream_);
            gpu_matvec_batch(output_hc_up_->data, output_hc_up_->dtype, d_batch_hc_down_260_, d_batch_hc_up_4x_, 256, hc_dim, n_tokens, 1.0f, false, stream_);
            gpu_hc_gated_mix_batch(d_batch_hc_norm_, d_batch_hc_up_4x_, d_batch_branch_in_, H, n_tokens, af.hc_mix_scale, stream_);
        }
        gpu_matvec_batch(output_weight_->data, output_weight_->dtype, d_batch_branch_in_, d_batch_logits_, H, cfg_.vocab_size, n_tokens, 1.0f, false, stream_);
        if (phase6_pipeline_control_) {
            gpu_argmax_batch(d_batch_logits_, cfg_.vocab_size, n_tokens, d_batch_argmax_, stream_);
        } else {
            // Reuse the sparse verifier's workspace. The final reduction writes
            // the winning IDs straight to pinned host memory, one per row.
            gpu_topk_logits_batch(d_batch_logits_, n_tokens, cfg_.vocab_size, 1,
                                  d_topk_batch_stage_vals_, d_topk_batch_stage_ids_,
                                  d_topk_out_vals_, d_mapped_batch_argmax_, stream_);
        }
    };
    const auto tgl_out0 = std::chrono::steady_clock::now();
    if (use_graphs) capture_or_launch(gset->out_all, stream_, emit_out_all);
    else emit_out_all();
    if (out_gl_ms) {
        *out_gl_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tgl_out0).count();
    }
}

// Replay a common prefix, changing only the final step or the preceding state.
void Qwen4Model::diagnose_greedy_prefix(const std::vector<int32_t>& prompt, const std::vector<int32_t>& prefix,
                                        int32_t legacy_id, int32_t verifier_id) {
    if (prefix.empty()) throw std::invalid_argument("replay needs a nonempty prefix");
    struct ResetTrace {
        std::vector<RouteTrace>*& active;
        ~ResetTrace() { active = nullptr; }
    } guard{diagnostic_trace_};
    SamplerParams greedy{};
    greedy.temperature = 0;
    for (bool batch_history : {false, true}) {
        std::vector<RouteTrace> traces[2];
        for (bool batch_last : {false, true}) {
            uint32_t pos = 0;
            if (batch_history) {
                prefill_with_mtp(prompt, greedy, pos);
            } else {
                reset_state();
                for (auto id : prompt) forward_token(id, pos++, greedy);
            }
            for (size_t t = 0; t < prefix.size(); ++t) {
                const bool last = t + 1 == prefix.size();
                if (last) diagnostic_trace_ = &traces[batch_last];
                if (last ? batch_last : batch_history)
                    greedy_verifier_step(prefix[t], pos++);
                else
                    forward_token(prefix[t], pos++, greedy);
            }
            diagnostic_trace_ = nullptr;
            const float* logits = batch_last ? d_batch_logits_ : d_logits_;
            std::vector<float> scores(cfg_.vocab_size);
            check_cuda_m(cudaMemcpyAsync(scores.data(), logits, scores.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_), "diagnostic logits");
            check_cuda_m(cudaStreamSynchronize(stream_), "sync diagnostic");
            const auto best = std::max_element(scores.begin(), scores.end());
            std::printf("  [Replay history=%s last=%s] top=%d logits[%d]=%.6f logits[%d]=%.6f\n",
                        batch_history ? "verifier" : "legacy", batch_last ? "verifier" : "legacy",
                        int(best - scores.begin()), legacy_id, scores.at(legacy_id), verifier_id, scores.at(verifier_id));
        }
        bool first_delta = true, first_route = true, first_large = true;
        for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
            auto& a = traces[0].at(l);
            auto& b = traces[1].at(l);
            float delta = 0;
            for (size_t i = 0; i < a.hidden.size(); ++i)
                delta = std::max(delta, std::abs(a.hidden[i] - b.hidden[i]));
            std::sort(a.ids.begin(), a.ids.end());
            std::sort(b.ids.begin(), b.ids.end());
            if ((first_delta && delta > 0) || (first_large && delta > 1e-4f) || (first_route && a.ids != b.ids))
                std::printf("  [MoE input] layer=%u max_abs=%.8g expert_set=%s\n", l, delta, a.ids == b.ids ? "same" : "changed");
            first_delta &= delta == 0;
            first_large &= delta <= 1e-4f;
            first_route &= a.ids == b.ids;
        }
    }
    reset_state();
}

void Qwen4Model::check_router_stage(bool benchmark) {
    if (cfg_.num_experts != 256 || cfg_.top_k != 8 || !d_batch_router_logits_) return;
    // Use only the inference buffers, before any live request.
    const uint32_t H = cfg_.hidden_dim;
    std::array<float, kMaxVerifyBatch * 256> logits;
    std::vector<float> hidden(kMaxVerifyBatch * H);
    for (size_t i = 0; i < hidden.size(); ++i) hidden[i] = (int(i % 257) - 128) / 64.f;
    for (size_t i = 0; i < logits.size(); ++i) {
        switch (i / 256) {
            case 0: logits[i] = 0.f; break; // ties across all warps
            case 1: logits[i] = i % 256 == 255 ? 500.f : -500.f; break;
            case 2: logits[i] = float(i % 17); break;
            default: logits[i] = 3.1f * std::sin(float(i) * 0.713f); break;
        }
    }
    check_cuda_m(cudaMemcpyAsync(d_batch_router_logits_, logits.data(), sizeof(logits), cudaMemcpyHostToDevice, stream_), "router logits");
    check_cuda_m(cudaMemcpyAsync(d_batch_branch_in_, hidden.data(), hidden.size() * sizeof(float), cudaMemcpyHostToDevice, stream_), "router inputs");
    auto launch = [&](bool fused, uint32_t n, bool norm) {
        if (fused) {
            gpu_router_top8_stage_batch(d_batch_router_logits_, d_batch_branch_in_, H, n, d_batch_topk_idx_,
                                        d_batch_topk_wt_, d_mapped_batch_hidden_in_, d_mapped_batch_topk_idx_,
                                        d_mapped_batch_topk_wt_, norm, stream_);
        } else {
            gpu_router_topk_softmax_batch(d_batch_router_logits_, 256, 8, n, d_batch_topk_idx_, d_batch_topk_wt_, norm, stream_);
            gpu_stage_moe_batch(d_batch_branch_in_, d_batch_topk_idx_, d_batch_topk_wt_, d_mapped_batch_hidden_in_,
                                d_mapped_batch_topk_idx_, d_mapped_batch_topk_wt_, n * H, n * 8, stream_);
        }
    };
    for (uint32_t n = 1; n <= kMaxVerifyBatch; ++n) {
        for (bool norm : {false, true}) {
            launch(false, n, norm);
            check_cuda_m(cudaStreamSynchronize(stream_), "reference router");
            const size_t count = size_t(n) * 8;
            std::array<int32_t, kMaxVerifyBatch * 8> ref_ids{}, ids{};
            std::array<float, kMaxVerifyBatch * 8> ref_w{}, weights{};
            std::copy_n(h_batch_topk_idx_, count, ref_ids.data());
            std::copy_n(h_batch_topk_wt_, count, ref_w.data());
            // The reference already wrote these buffers. Poison them to detect missed writes.
            std::fill_n(h_batch_topk_idx_, count, -1);
            std::fill_n(h_batch_topk_wt_, count, -1.f);
            std::fill_n(h_batch_hidden_in_, n * H, -100.f);
            check_cuda_m(cudaMemsetAsync(d_batch_topk_idx_, 0xff, count * sizeof(int32_t), stream_), "clear test IDs");
            check_cuda_m(cudaMemsetAsync(d_batch_topk_wt_, 0xff, count * sizeof(float), stream_), "clear test weights");
            launch(true, n, norm);
            check_cuda_m(cudaMemcpyAsync(ids.data(), d_batch_topk_idx_, count * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_), "test IDs");
            check_cuda_m(cudaMemcpyAsync(weights.data(), d_batch_topk_wt_, count * sizeof(float), cudaMemcpyDeviceToHost, stream_), "test weights");
            check_cuda_m(cudaStreamSynchronize(stream_), "fused router");
            if (std::memcmp(ids.data(), ref_ids.data(), count * sizeof(int32_t)) ||
                std::memcmp(weights.data(), ref_w.data(), count * sizeof(float)) ||
                std::memcmp(h_batch_topk_idx_, ref_ids.data(), count * sizeof(int32_t)) ||
                std::memcmp(h_batch_topk_wt_, ref_w.data(), count * sizeof(float)) ||
                std::memcmp(h_batch_hidden_in_, hidden.data(), n * H * sizeof(float)))
                throw std::runtime_error("GPU router/stage mismatch at width " + std::to_string(n));
        }
    }
    std::printf("[SelfTest] Router + mapped MoE inputs widths=1..6 norm=off/on bitwise=PASS\n");
    if (!benchmark) return;

    struct Timer {
        cudaEvent_t begin{}, end{};
        ~Timer() { if (begin) cudaEventDestroy(begin); if (end) cudaEventDestroy(end); }
    } timer;
    check_cuda_m(cudaEventCreate(&timer.begin), "router timer start");
    check_cuda_m(cudaEventCreate(&timer.end), "router timer end");
    constexpr int repeats = 64;
    for (uint32_t n : {1u, 3u, 6u}) {
        std::array<float, 7> us[2]{};
        for (int r = 0; r < 7; ++r) {
            for (int pass = 0; pass < 2; ++pass) {
                const int mode = (r + pass) % 2;
                check_cuda_m(cudaEventRecord(timer.begin, stream_), "router start");
                for (int k = 0; k < repeats; ++k) launch(mode != 0, n, cfg_.arch.moe_norm_topk);
                check_cuda_m(cudaEventRecord(timer.end, stream_), "router finish");
                check_cuda_m(cudaEventSynchronize(timer.end), "router sync");
                float ms = 0;
                check_cuda_m(cudaEventElapsedTime(&ms, timer.begin, timer.end), "router elapsed");
                us[mode][r] = ms * 1000.f / repeats;
            }
        }
        for (auto& samples : us) std::sort(samples.begin(), samples.end());
        std::printf("[Router] N=%u phase6=%.2fus phase7=%.2fus\n", n, us[0][3], us[1][3]);
    }
}

void Qwen4Model::set_phase6_pipeline_control(bool enabled) {
    if (phase6_pipeline_control_ == enabled) return;
    check_cuda_m(cudaStreamSynchronize(stream_), "finish pipeline before switching graphs");
    destroy_cuda_graphs();
    phase6_pipeline_control_ = enabled;
}

void Qwen4Model::read_batch_argmax(int32_t* ids, uint32_t n) {
    if (phase6_pipeline_control_) {
        check_cuda_m(cudaMemcpyAsync(ids, d_batch_argmax_, n * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, stream_), "D2H batch argmax");
    }
    check_cuda_m(cudaStreamSynchronize(stream_), "sync batch argmax");
    if (!phase6_pipeline_control_) std::copy_n(h_batch_argmax_, n, ids);
}

int32_t Qwen4Model::greedy_verifier_step(int32_t token, uint32_t pos) {
    uint32_t unique = 0, total = 0;
    forward_verify_batch(&token, 1u, pos, false, LogitMode::All, unique, total);
    int32_t result;
    read_batch_argmax(&result, 1);
    commit_routes(pos, 1);
    return result;
}

int32_t Qwen4Model::prefill_with_mtp(
    const std::vector<int32_t>& prompt_ids,
    const SamplerParams&        sampler,
    uint32_t&                   out_next_pos,
    double*                     out_prefill_ms
) {
    reset_state();
    out_next_pos = 0;
    if (prompt_ids.empty()) {
        if (out_prefill_ms) *out_prefill_ms = 0.0;
        return 0;
    }

    suffix_matcher_.ingest_batch(prompt_ids.data(), prompt_ids.size());
    for (int32_t tid : prompt_ids) register_draft_context_token(tid);

    const auto t0 = std::chrono::steady_clock::now();
    int32_t next_tok = 0;

    if (!mtp_ready_ && !dflash2_ready_) {
        uint32_t pos = 0;
        for (int32_t tid : prompt_ids) {
            next_tok = forward_token(tid, pos++, sampler).next_token_id;
        }
        out_next_pos = pos;
    } else {
        const uint32_t hc_dim = cfg_.hc_count * cfg_.hidden_dim;
        uint32_t dummy_u = 0, dummy_t = 0;

        for (size_t start = 0; start < prompt_ids.size(); ) {
            const auto width = std::min(kMaxVerifyBatch, cache_window(static_cast<uint32_t>(start)));
            const uint32_t n = static_cast<uint32_t>(std::min<size_t>(width, prompt_ids.size() - start));
            const bool     is_last = (start + n == prompt_ids.size());

            forward_verify_batch(
                prompt_ids.data() + start, n, static_cast<uint32_t>(start),
                false, is_last ? LogitMode::LastOnly : LogitMode::None,
                dummy_u, dummy_t
            );

            commit_routes(static_cast<uint32_t>(start), n);
            if (dflash2_ready_) {
                dflash2_->ingest_context_taps(d_dflash2_taps_, n, static_cast<uint32_t>(start), stream_);
            } else {
                if (start > 0) {
                    mtp_forward_step(d_mtp_prev_H_, prompt_ids[start], static_cast<uint32_t>(start - 1), false, sampler);
                }
                for (uint32_t j = 0; j + 1 < n; ++j) {
                    mtp_forward_step(
                        d_batch_saved_H_ + static_cast<size_t>(j) * hc_dim,
                        prompt_ids[start + j + 1],
                        static_cast<uint32_t>(start + j),
                        false, sampler
                    );
                }
                check_cuda_m(
                    cudaMemcpyAsync(d_mtp_prev_H_, d_batch_saved_H_ + static_cast<size_t>(n - 1) * hc_dim,
                                    hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream_),
                    "prefill save d_mtp_prev_H"
                );
            }

            if (is_last) {
                if (sampler.temperature <= 0.0f) {
                    gpu_argmax(d_logits_, cfg_.vocab_size, d_next_token_, stream_);
                    check_cuda_m(cudaMemcpyAsync(&next_tok, d_next_token_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_), "D2H prefill argmax");
                    check_cuda_m(cudaStreamSynchronize(stream_), "sync prefill argmax");
                } else {
                    next_tok = sample_logits_cpu(sampler);
                }
            }
            start += n;
        }
        out_next_pos = static_cast<uint32_t>(prompt_ids.size());
    }

    if (out_prefill_ms) {
        const auto t1 = std::chrono::steady_clock::now();
        *out_prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    suffix_matcher_.ingest(next_tok);
    register_draft_context_token(next_tok);
    return next_tok;
}

int32_t Qwen4Model::continue_prefill_with_mtp(
    const std::vector<int32_t>& delta_ids,
    uint32_t&                   pos_inout,
    const SamplerParams&        sampler,
    double*                     out_prefill_ms
) {
    if (pos_inout == 0u) {
        return prefill_with_mtp(delta_ids, sampler, pos_inout, out_prefill_ms);
    }
    if (delta_ids.empty()) {
        if (out_prefill_ms) *out_prefill_ms = 0.0;
        return 0;
    }

    suffix_matcher_.ingest_batch(delta_ids.data(), delta_ids.size());
    for (int32_t tid : delta_ids) register_draft_context_token(tid);
    reflex_bandit_.soften_for_new_turn();

    const auto     t0       = std::chrono::steady_clock::now();
    const uint32_t base_pos = pos_inout;
    int32_t        next_tok = 0;

    if (!mtp_ready_ && !dflash2_ready_) {
        uint32_t pos = base_pos;
        for (int32_t tid : delta_ids) {
            next_tok = forward_token(tid, pos++, sampler).next_token_id;
        }
        pos_inout = pos;
    } else {
        const uint32_t hc_dim = cfg_.hc_count * cfg_.hidden_dim;
        uint32_t dummy_u = 0, dummy_t = 0;

        for (size_t start = 0; start < delta_ids.size(); ) {
            const uint32_t cur_pos = base_pos + static_cast<uint32_t>(start);
            const auto width = std::min(kMaxVerifyBatch, cache_window(cur_pos));
            const uint32_t n = static_cast<uint32_t>(std::min<size_t>(width, delta_ids.size() - start));
            const bool is_last = (start + n == delta_ids.size());

            forward_verify_batch(
                delta_ids.data() + start, n, cur_pos,
                false, is_last ? LogitMode::LastOnly : LogitMode::None,
                dummy_u, dummy_t
            );

            commit_routes(cur_pos, n);
            if (dflash2_ready_) {
                dflash2_->ingest_context_taps(d_dflash2_taps_, n, cur_pos, stream_);
            } else {
                if (cur_pos > 0u) {
                    mtp_forward_step(d_mtp_prev_H_, delta_ids[start], cur_pos - 1u, false, sampler);
                }
                for (uint32_t j = 0; j + 1 < n; ++j) {
                    mtp_forward_step(
                        d_batch_saved_H_ + static_cast<size_t>(j) * hc_dim,
                        delta_ids[start + j + 1],
                        cur_pos + j,
                        false, sampler
                    );
                }
                check_cuda_m(
                    cudaMemcpyAsync(d_mtp_prev_H_, d_batch_saved_H_ + static_cast<size_t>(n - 1) * hc_dim,
                                    hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream_),
                    "continue_prefill save d_mtp_prev_H"
                );
            }

            if (is_last) {
                if (sampler.temperature <= 0.0f) {
                    gpu_argmax(d_logits_, cfg_.vocab_size, d_next_token_, stream_);
                    check_cuda_m(cudaMemcpyAsync(&next_tok, d_next_token_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_), "D2H continue_prefill argmax");
                    check_cuda_m(cudaStreamSynchronize(stream_), "sync continue_prefill argmax");
                } else {
                    next_tok = sample_logits_cpu(sampler);
                }
            }
            start += n;
        }
        pos_inout = base_pos + static_cast<uint32_t>(delta_ids.size());
    }

    if (out_prefill_ms) {
        const auto t1 = std::chrono::steady_clock::now();
        *out_prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    suffix_matcher_.ingest(next_tok);
    register_draft_context_token(next_tok);
    return next_tok;
}

void ReflexBandit::soften_for_new_turn() noexcept {
    for (uint32_t a = 0u; a < kMaxArms; ++a) {
        reward_mass[a] *= 0.5f;
        pull_count[a]  *= 0.5f;
    }
    quiet_rounds   = 0u;
    probe_interval = 4u;
    accept_ema     = std::max(accept_ema, 0.45f);
}

uint32_t ReflexBandit::select_k_cap(uint32_t max_k, const VerifyCostProfile& cost) noexcept {
    const uint32_t k_hi = std::min<uint32_t>(max_k, kMaxArms - 1u);
    if (k_hi == 0u) return 0u;

    // DFlash2 flat 1-pass mode: restrict bandit to 3 fast-converging macro caps {0, min(3, k_hi), k_hi}
    if (cost.flat_draft_cost) {
        const uint32_t arm_mid = std::min<uint32_t>(3u, k_hi);

        // Wakeup probe runs FIRST, caps backoff at 8 rounds, and returns k_hi (5u)
        if (quiet_rounds >= probe_interval) {
            quiet_rounds   = 0u;
            probe_interval = std::min<uint32_t>(8u, probe_interval * 2u);
            return k_hi;
        }

        // Warmup: give k_hi (5u) 3 pulls first, arm_mid (3u) 1 pull; allow K=0 only if accept_ema < 0.15
        if (arm_pulls[k_hi] < 3u) return k_hi;
        if (k_hi > arm_mid && arm_pulls[arm_mid] < 1u) return arm_mid;
        if (arm_pulls[0u] == 0u && total_rounds >= 16u && accept_ema < 0.15f) return 0u;

        // Gate K=0 strictly ineligible whenever accept_ema >= 0.15f
        const bool allow_k0 = (total_rounds >= 16u && accept_ema < 0.15f);

        uint32_t cand_arms[3]{};
        uint32_t n_cands = 0u;
        if (allow_k0) cand_arms[n_cands++] = 0u;
        if (k_hi > arm_mid) cand_arms[n_cands++] = arm_mid;
        cand_arms[n_cands++] = k_hi;

        float total_c = 0.0f, sum_mean = 0.0f, global_best = 0.0f;
        uint32_t n_pulled = 0u;
        for (uint32_t i = 0u; i < n_cands; ++i) {
            const uint32_t k = cand_arms[i];
            if (pull_count[k] >= 1e-4f) {
                const float m = reward_mass[k] / pull_count[k];
                total_c     += pull_count[k];
                sum_mean    += m;
                global_best  = std::max(global_best, m);
                ++n_pulled;
            }
        }
        const float mean_obs = (n_pulled > 0u) ? (sum_mean / static_cast<float>(n_pulled)) : 1.0f;
        const float log_term = std::log(total_c + 2.0f);
        uint32_t best_k = k_hi;
        float best_score = -1.0f;
        for (uint32_t i = 0u; i < n_cands; ++i) {
            const uint32_t k = cand_arms[i];
            float score = 0.0f;
            if (pull_count[k] < 1e-4f) {
                float e_emit = 1.0f, p_pow = 1.0f;
                for (uint32_t j = 1u; j <= k; ++j) { p_pow *= accept_ema; e_emit += p_pow; }
                const float t_rel = cost.c_w[k + 1] + (k > 0u ? cost.draft_delta : 0.0f);
                score = mean_obs * (e_emit / std::max(t_rel, 1e-4f));
            } else {
                const float m = reward_mass[k] / pull_count[k];
                score = m + 0.05f * global_best * std::sqrt(log_term / (pull_count[k] + 0.25f));
            }
            if (score > best_score) { best_score = score; best_k = k; }
        }
        return best_k;
    }

    // Absorbing-refusal wakeup probe (MTP mode): exponentially back off 4 -> 8 -> 16 -> 32 -> 64
    if (quiet_rounds >= probe_interval) {
        quiet_rounds   = 0u;
        probe_interval = std::min<uint32_t>(64u, probe_interval * 2u);
        return 1u;
    }

    // Warm exploration: pull K=min(2, k_hi) -> 1 -> 3 -> 4 -> 5 first; K=0 only when acceptance is low or cost is high
    const uint32_t first_arm = std::min<uint32_t>(2u, k_hi);
    if (arm_pulls[first_arm] == 0u) return first_arm;
    if (k_hi >= 1u && arm_pulls[1u] == 0u) return 1u;
    if (k_hi >= 3u && arm_pulls[3u] == 0u) return 3u;
    if (k_hi >= 4u && arm_pulls[4u] == 0u) return 4u;
    if (k_hi >= 5u && arm_pulls[5u] == 0u) return 5u;
    if (arm_pulls[0u] == 0u &&
        (accept_ema < 0.30f || (cost.c_w[2] - 1.0f + cost.draft_delta) > accept_ema)) {
        return 0u;
    }

    float    total_c          = 0.0f;
    float    sum_mean         = 0.0f;
    float    global_best_mean = 0.0f;
    uint32_t n_pulled         = 0u;
    for (uint32_t k = 0u; k <= k_hi; ++k) {
        if (pull_count[k] >= 1e-4f) {
            const float mean_k = reward_mass[k] / pull_count[k];
            total_c          += pull_count[k];
            sum_mean         += mean_k;
            global_best_mean  = std::max(global_best_mean, mean_k);
            ++n_pulled;
        }
    }
    const float mean_obs = (n_pulled > 0u) ? (sum_mean / static_cast<float>(n_pulled)) : 1.0f;
    const float log_term = std::log(total_c + 2.0f);

    uint32_t best_k     = first_arm;
    float    best_score = -1.0f;
    for (uint32_t k = 0u; k <= k_hi; ++k) {
        float score = 0.0f;
        if (pull_count[k] < 1e-4f) {
            float e_emit = 1.0f;
            float p_pow  = 1.0f;
            for (uint32_t j = 1u; j <= k; ++j) {
                p_pow  *= accept_ema;
                e_emit += p_pow;
            }
            const float t_rel = cost.c_w[k + 1] +
                (cost.flat_draft_cost ? (k > 0u ? cost.draft_delta : 0.0f) : (static_cast<float>(k) * cost.draft_delta));
            score = mean_obs * (e_emit / std::max(t_rel, 1e-4f));
        } else {
            const float mean_k    = reward_mass[k] / pull_count[k];
            const float ucb_bonus = 0.08f * global_best_mean * std::sqrt(log_term / (pull_count[k] + 0.25f));
            score = mean_k + ucb_bonus;
        }
        if (score > best_score) {
            best_score = score;
            best_k     = k;
        }
    }
    return best_k;
}

void ReflexBandit::observe(uint32_t k_offered, uint32_t accepted, uint32_t emitted, double round_wall_ms) noexcept {
    const uint32_t arm = std::min<uint32_t>(k_offered, kMaxArms - 1u);
    const float    r_t = static_cast<float>(emitted) / static_cast<float>(std::max(round_wall_ms * 1e-3, 1e-5));
    // Only soft-decay other pulled arms on active speculative rounds (k_offered > 0),
    // with a ratio-preserving 0.05f floor so absorbing-refusal quiet rounds never inflate UCB bonus.
    if (k_offered > 0u) {
        for (uint32_t a = 0u; a < kMaxArms; ++a) {
            if (a != arm && pull_count[a] > 1e-4f) {
                const float new_c = std::max(0.05f, pull_count[a] * 0.95f);
                const float scale = new_c / pull_count[a];
                pull_count[a]   = new_c;
                reward_mass[a] *= scale;
            }
        }
    }
    reward_mass[arm] = kGamma * reward_mass[arm] + r_t;
    pull_count[arm]  = kGamma * pull_count[arm] + 1.0f;
    arm_pulls[arm]  += 1u;
    total_rounds    += 1u;

    if (k_offered == 0u) {
        // Absorbing-refusal guard: never modify accept_ema when no draft was offered
        quiet_rounds += 1u;
    } else {
        const float rate = static_cast<float>(accepted) / static_cast<float>(k_offered);
        accept_ema = 0.85f * accept_ema + 0.15f * rate;
        if (accepted > 0u) {
            quiet_rounds   = 0u;
            probe_interval = 4u;
        }
    }
}

// Hold the input tokens fixed so draft acceptance cannot skew the comparison.
// Each timed call starts with empty recurrent state and a warm PLE cache.
bool Qwen4Model::benchmark_verify_widths(const std::vector<int32_t>& ids, uint32_t runs) {
    const uint32_t width = dflash2_ready_ ? kMaxVerifyBatch : 4u;
    if (ids.size() < width || !runs) throw std::invalid_argument("invalid fixed-input benchmark");
    std::array<int32_t, kMaxVerifyBatch> serial{}, got{};
    reset_state();
    for (uint32_t i = 0; i < width; ++i) serial[i] = greedy_verifier_step(ids[i], i);
    bool ok = true;
    for (uint32_t n = 1; n <= width; ++n) {
        std::vector<double> times;
        bool match = true;
        for (uint32_t r = 0; r <= runs; ++r) {
            reset_state();
            check_cuda_m(cudaStreamSynchronize(stream_), "fixed-input reset");
            uint32_t unique = 0, total = 0;
            const auto start = std::chrono::steady_clock::now();
            forward_verify_batch(ids.data(), n, 0, true, LogitMode::All, unique, total);
            check_cuda_m(cudaStreamSynchronize(stream_), "fixed-input verify");
            const auto stop = std::chrono::steady_clock::now();
            if (r) times.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
            read_batch_argmax(got.data(), n);
            match &= std::equal(got.begin(), got.begin() + n, serial.begin());
        }
        std::sort(times.begin(), times.end());
        std::printf("[Fixed] dp4a=%d N=%u median_ms=%.3f serial_parity=%s\n",
                    q8_dp4a_enabled_, n, times[runs / 2], match ? "PASS" : "FAIL");
        ok &= match;
    }
    reset_state();
    return ok;
}

VerifyCostProfile Qwen4Model::calibrate_verify_cost() {
    reset_state();
    constexpr uint32_t kSeedLen = 4u;
    const int32_t seed_toks[kMaxVerifyBatch] = { 100, 200, 300, 400, 500, 600 };
    uint32_t dummy_u = 0u, dummy_t = 0u;
    const uint32_t hc_dim = cfg_.hc_count * cfg_.hidden_dim;

    forward_verify_batch(seed_toks, kSeedLen, 0u, false, LogitMode::LastOnly, dummy_u, dummy_t);
    if (d_mtp_prev_H_ && d_batch_saved_H_) {
        check_cuda_m(
            cudaMemcpyAsync(d_mtp_prev_H_, d_batch_saved_H_ + static_cast<size_t>(kSeedLen - 1u) * hc_dim,
                            hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream_),
            "calibrate copy d_mtp_prev_H"
        );
    }
    check_cuda_m(cudaStreamSynchronize(stream_), "calibrate seed sync");

    const uint32_t max_w = dflash2_ready_ ? kMaxVerifyBatch : 4u;
    float t_w[7] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint32_t w = 1u; w <= max_w; ++w) {
        const uint32_t n_warm = (w == 1u) ? 4u : 2u;
        for (uint32_t wu = 0u; wu < n_warm; ++wu) {
            forward_verify_batch(seed_toks, w, kSeedLen, false, LogitMode::All, dummy_u, dummy_t);
            check_cuda_m(cudaStreamSynchronize(stream_), "calibrate warmup sync");
        }

        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t r = 0u; r < 4u; ++r) {
            forward_verify_batch(seed_toks, w, kSeedLen, false, LogitMode::All, dummy_u, dummy_t);
            check_cuda_m(cudaStreamSynchronize(stream_), "calibrate iter sync");
        }
        const auto t1 = std::chrono::steady_clock::now();
        t_w[w] = static_cast<float>(std::chrono::duration<double, std::milli>(t1 - t0).count() / 4.0);
    }

    float draft_ms = 0.0f, df2_blk_ms = 0.0f, df2_lm_ms = 0.0f, df2_topk_ms = 0.0f, df2_sel_ms = 0.0f;
    if (dflash2_ready_ && d_draft_vocab_ids_) {
        const uint32_t v_act = static_cast<uint32_t>(h_draft_vocab_ids_.size());
        cudaEvent_t e0 = nullptr, e1 = nullptr, e2 = nullptr, e3 = nullptr;
        check_cuda_m(cudaEventCreate(&e0), "cal e0");
        check_cuda_m(cudaEventCreate(&e1), "cal e1");
        check_cuda_m(cudaEventCreate(&e2), "cal e2");
        check_cuda_m(cudaEventCreate(&e3), "cal e3");

        auto run_df2_draft = [&](bool record) {
            gpu_embed_lookup(token_embd_->data, token_embd_->dtype, seed_toks[kSeedLen - 1u], cfg_.hidden_dim, d_branch_in_, stream_);
            dflash2_fill_block_mask_embd(d_branch_in_, d_dflash2_mask_embd_, d_dflash2_blk_embd_, cfg_.hidden_dim, 6u, stream_);
            if (record) check_cuda_m(cudaEventRecord(e0, stream_), "cal rec e0");
            dflash2_->forward_block(d_dflash2_blk_embd_, 6u, kSeedLen, d_dflash2_h_final_, d_dflash2_h_sel_, stream_);
            if (record) check_cuda_m(cudaEventRecord(e1, stream_), "cal rec e1");
            gpu_q6k_indexed_matvec_batch(
                output_weight_->data, output_weight_->nb[1],
                d_draft_vocab_ids_, d_dflash2_h_final_ + cfg_.hidden_dim, d_dflash2_logits_,
                cfg_.hidden_dim, v_act, kMaxDraftK, stream_
            );
            if (record) check_cuda_m(cudaEventRecord(e2, stream_), "cal rec e2");
            dflash2_topk16_rows(
                d_dflash2_logits_, d_draft_vocab_ids_,
                d_dflash2_topk_ids_, d_dflash2_topk_vals_,
                v_act, kMaxDraftK, stream_, d_dflash2_stage_ids_, d_dflash2_stage_vals_
            );
            if (record) check_cuda_m(cudaEventRecord(e3, stream_), "cal rec e3");
            check_cuda_m(cudaMemcpyAsync(h_dflash2_topk_ids_,  d_dflash2_topk_ids_,  kMaxDraftK * 16u * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_), "cal df2 ids");
            check_cuda_m(cudaMemcpyAsync(h_dflash2_topk_vals_, d_dflash2_topk_vals_, kMaxDraftK * 16u * sizeof(float),   cudaMemcpyDeviceToHost, stream_), "cal df2 vals");
            check_cuda_m(cudaMemcpyAsync(h_dflash2_h_sel_,     d_dflash2_h_sel_,     kMaxDraftK * dflash2_->header().selector_rank * sizeof(float), cudaMemcpyDeviceToHost, stream_), "cal df2 hsel");
            check_cuda_m(cudaStreamSynchronize(stream_), "cal df2 sync");
            int32_t dt[kMaxDraftK]{};
            const auto ts0 = std::chrono::steady_clock::now();
            dflash2_->run_host_selector(seed_toks[kSeedLen - 1u], kMaxDraftK, h_dflash2_h_sel_, h_dflash2_topk_ids_, h_dflash2_topk_vals_, dt);
            const auto ts1 = std::chrono::steady_clock::now();
            if (record) {
                float mb = 0.0f, ml = 0.0f, mt = 0.0f;
                check_cuda_m(cudaEventElapsedTime(&mb, e0, e1), "cal el blk");
                check_cuda_m(cudaEventElapsedTime(&ml, e1, e2), "cal el lm");
                check_cuda_m(cudaEventElapsedTime(&mt, e2, e3), "cal el topk");
                df2_blk_ms  += mb;
                df2_lm_ms   += ml;
                df2_topk_ms += mt;
                df2_sel_ms  += static_cast<float>(std::chrono::duration<double, std::milli>(ts1 - ts0).count());
            }
        };
        for (uint32_t wu = 0u; wu < 3u; ++wu) run_df2_draft(false);
        const auto td0 = std::chrono::steady_clock::now();
        for (uint32_t r = 0u; r < 5u; ++r) run_df2_draft(true);
        const auto td1 = std::chrono::steady_clock::now();
        draft_ms    = static_cast<float>(std::chrono::duration<double, std::milli>(td1 - td0).count() / 5.0);
        df2_blk_ms  /= 5.0f;
        df2_lm_ms   /= 5.0f;
        df2_topk_ms /= 5.0f;
        df2_sel_ms  /= 5.0f;
        cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2); cudaEventDestroy(e3);
    } else if (mtp_ready_) {
        SamplerParams greedy{};
        greedy.temperature = 0.0f;
        (void)mtp_forward_step(d_mtp_prev_H_, seed_toks[kSeedLen - 1u], kSeedLen - 1u, true, greedy);
        check_cuda_m(cudaStreamSynchronize(stream_), "calibrate draft warmup sync");

        const auto td0 = std::chrono::steady_clock::now();
        for (uint32_t r = 0u; r < 3u; ++r) {
            (void)mtp_forward_step(d_mtp_prev_H_, seed_toks[kSeedLen - 1u], kSeedLen - 1u, true, greedy);
            check_cuda_m(cudaStreamSynchronize(stream_), "calibrate draft iter sync");
        }
        const auto td1 = std::chrono::steady_clock::now();
        draft_ms = static_cast<float>(std::chrono::duration<double, std::milli>(td1 - td0).count() / 3.0);
    }

    VerifyCostProfile prof{};
    prof.base_ms         = std::max(t_w[1], 0.1f);
    prof.draft_ms        = draft_ms;
    prof.draft_blk_ms    = df2_blk_ms;
    prof.draft_lm_ms     = df2_lm_ms;
    prof.draft_topk_ms   = df2_topk_ms;
    prof.draft_sel_ms    = df2_sel_ms;
    prof.flat_draft_cost = dflash2_ready_;
    prof.draft_delta     = draft_ms / prof.base_ms;
    for (uint32_t w = 1u; w <= max_w; ++w) {
        prof.c_w[w] = std::max(1.0f, t_w[w] / prof.base_ms);
        if (w >= 2u) {
            prof.c_w[w] = std::max(prof.c_w[w], prof.c_w[w - 1u] + 0.06f);
        }
    }
    prof.calibrated = true;
    verify_cost_ = prof;
    reset_state();
    return verify_cost_;
}

SpecStepResult Qwen4Model::speculative_decode_step(
    int32_t                     cur_token,
    uint32_t&                   pos_inout,
    uint32_t                    draft_k,
    const SamplerParams&        sampler,
    const std::vector<int32_t>* stop_tokens
) {
    SpecStepResult res{};
    if ((!mtp_ready_ && !dflash2_ready_) || draft_k == 0 || pos_inout == 0 || pos_inout + draft_k + 1 >= cfg_.max_seq_len) {
        const auto st = forward_token(cur_token, pos_inout++, sampler);
        res.emitted_tokens.push_back(st.next_token_id);
        suffix_matcher_.ingest(st.next_token_id);
        register_draft_context_token(st.next_token_id);
        res.total_ms = st.elapsed_ms;
        return res;
    }

    const uint32_t max_k = std::min({draft_k, kMaxDraftK, cache_window(pos_inout) - 1u});
    const uint32_t start_pos  = pos_inout;
    const uint32_t hc_dim     = cfg_.hc_count * cfg_.hidden_dim;
    const bool     stochastic = (sampler.temperature > 0.0f);

    const auto t_start = std::chrono::steady_clock::now();
    const auto ple_before = ngram_prefetcher_.stats();

    // 1. Draft up to max_k tokens: Zero-Cost Suffix Matcher first, else Layer-40 MTP (Adaptive K)
    std::array<int32_t, kMaxVerifyBatch>            verify_tokens{};
    std::array<std::vector<SparseProb>, kMaxDraftK> draft_dists{};
    verify_tokens[0] = cur_token;

    uint32_t K           = 0;
    uint32_t bandit_arm  = 0;
    bool     used_suffix = false;

    const bool score_prefixes = adaptive_ && !phase4_control_ && !stochastic &&
                                spec_cfg_.adaptive_k && !spec_cfg_.use_reflex_bandit &&
                                dflash2_ready_ && d_draft_vocab_ids_;
    if (spec_cfg_.use_suffix_draft) {
        // Short repeated fragments can displace an entire learned draft with
        // only one or two copied tokens, especially in structured output.
        const uint32_t s_hit = suffix_matcher_.propose(verify_tokens.data() + 1, max_k,
                                                       score_prefixes ? 8u : 3u);
        if (s_hit > 0) {
            K           = s_hit;
            used_suffix = true;
            if (stochastic) {
                for (uint32_t k = 0; k < K; ++k) {
                    draft_dists[k] = {{verify_tokens[k + 1], 1.0f}};
                }
            }
        }
    }

    const bool use_bandit = spec_cfg_.use_reflex_bandit && !used_suffix && max_k > 0;
    if (!used_suffix) {
        const uint32_t k_cap = use_bandit
            ? reflex_bandit_.select_k_cap(max_k, verify_cost_)
            : max_k;
        bandit_arm = k_cap;
        if (dflash2_ready_ && d_draft_vocab_ids_) {
            if (k_cap > 0u) {
                if (draft_ctx_dirty_) {
                    check_cuda_m(
                        cudaMemcpyAsync(
                            d_draft_vocab_ids_ + draft_base_count_,
                            h_draft_vocab_ids_.data() + draft_base_count_,
                            kDraftContextSlots * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream_
                        ),
                        "df2 sync draft ctx"
                    );
                    draft_ctx_dirty_ = false;
                }
                static bool s_warned_ctx_mismatch = false;
                if (!s_warned_ctx_mismatch && dflash2_->ctx_len() != start_pos) {
                    std::fprintf(stderr, "[DFlash2 WARN] ctx_len mismatch before draft: ctx_len=%u start_pos=%u\n",
                                 dflash2_->ctx_len(), start_pos);
                    s_warned_ctx_mismatch = true;
                }
                const uint32_t v_act = static_cast<uint32_t>(h_draft_vocab_ids_.size());
                gpu_embed_lookup(token_embd_->data, token_embd_->dtype, cur_token, cfg_.hidden_dim, d_branch_in_, stream_);
                dflash2_fill_block_mask_embd(d_branch_in_, d_dflash2_mask_embd_, d_dflash2_blk_embd_, cfg_.hidden_dim, 6u, stream_);
                dflash2_->forward_block(d_dflash2_blk_embd_, 6u, start_pos, d_dflash2_h_final_, d_dflash2_h_sel_, stream_);
                gpu_q6k_indexed_matvec_batch_vec(
                    output_weight_->data, output_weight_->nb[1],
                    d_draft_vocab_ids_, d_dflash2_h_final_ + cfg_.hidden_dim, d_dflash2_logits_,
                    cfg_.hidden_dim, v_act, k_cap, stream_
                );
                dflash2_topk16_rows(
                    d_dflash2_logits_, d_draft_vocab_ids_,
                    d_dflash2_topk_ids_, d_dflash2_topk_vals_,
                    v_act, k_cap, stream_,
                    d_dflash2_stage_ids_, d_dflash2_stage_vals_,
                    d_dflash2_stage_lse_m_, d_dflash2_stage_lse_s_, d_dflash2_row_lse_
                );
                check_cuda_m(
                    cudaMemcpyAsync(h_dflash2_topk_ids_, d_dflash2_topk_ids_,
                                    static_cast<size_t>(k_cap) * 16u * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_),
                    "D2H df2 topk ids"
                );
                check_cuda_m(
                    cudaMemcpyAsync(h_dflash2_topk_vals_, d_dflash2_topk_vals_,
                                    static_cast<size_t>(k_cap) * 16u * sizeof(float), cudaMemcpyDeviceToHost, stream_),
                    "D2H df2 topk vals"
                );
                check_cuda_m(
                    cudaMemcpyAsync(h_dflash2_row_lse_, d_dflash2_row_lse_,
                                    static_cast<size_t>(k_cap) * sizeof(float), cudaMemcpyDeviceToHost, stream_),
                    "D2H df2 row lse"
                );
                check_cuda_m(
                    cudaMemcpyAsync(h_dflash2_h_sel_, d_dflash2_h_sel_,
                                    static_cast<size_t>(k_cap) * dflash2_->header().selector_rank * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream_),
                    "D2H df2 h_sel"
                );
                check_cuda_m(cudaStreamSynchronize(stream_), "sync df2 draft");
                const auto t_df2_sel0 = std::chrono::steady_clock::now();

                int32_t  draft_toks[kMaxDraftK]{};
                float    slot_probs[kMaxDraftK]{};
                float    q_probs_16[kMaxDraftK * 16]{};
                uint64_t sel_rng = rng_();
                if (sel_rng == 0u) sel_rng = 0x9E3779B97F4A7C15ULL;
                dflash2_->run_host_selector(
                    cur_token, k_cap, h_dflash2_h_sel_,
                    h_dflash2_topk_ids_, h_dflash2_topk_vals_,
                    draft_toks, nullptr, slot_probs,
                    stochastic ? sampler.temperature : 0.0f,
                    stochastic ? &sel_rng : nullptr,
                    stochastic ? q_probs_16 : nullptr,
                    h_dflash2_row_lse_,
                    stochastic ? sampler.top_p : 1.0f
                );
                const auto t_df2_sel1 = std::chrono::steady_clock::now();
                res.draft_sel_ms = std::chrono::duration<double, std::milli>(t_df2_sel1 - t_df2_sel0).count();
                const double draft_gpu_ms = std::chrono::duration<double, std::milli>(t_df2_sel0 - t_start).count();
                const double ref_blk = std::max(0.0, static_cast<double>(verify_cost_.draft_blk_ms));
                const double ref_lm  = std::max(0.0, static_cast<double>(verify_cost_.draft_lm_ms + verify_cost_.draft_topk_ms));
                if (ref_blk + ref_lm > 0.01) {
                    res.draft_blk_ms = draft_gpu_ms * (ref_blk / (ref_blk + ref_lm));
                    res.draft_lm_ms  = draft_gpu_ms * (ref_lm  / (ref_blk + ref_lm));
                } else {
                    res.draft_blk_ms = draft_gpu_ms * 0.65;
                    res.draft_lm_ms  = draft_gpu_ms * 0.35;
                }

                // All slots are available after a single DFlash2 block. Estimate
                // the yield of every prefix, including the guaranteed target row.
                // Greedy matching is less uncertain than sampling from the draft.
                uint32_t limit = k_cap;
                if (score_prefixes) {
                    float reach = 1.f, yield = 1.f, best = 0.f;
                    for (uint32_t w = 1; w <= k_cap; ++w) {
                        const float p = std::clamp(slot_probs[w - 1], 0.f, 1.f);
                        // Temper the independence assumption without making a
                        // low-confidence numeric continuation look reliable.
                        reach *= 0.5f * (p + std::sqrt(p));
                        yield += reach;
                        const float cost = verify_cost_.c_w[w + 1] + verify_cost_.draft_delta;
                        const float rate = yield / std::max(1.f, cost);
                        if (rate > best) {
                            best = rate;
                            limit = w;
                        }
                    }
                }
                float cum_conf = 1.0f;
                for (uint32_t k = 0u; k < limit; ++k) {
                    verify_tokens[k + 1] = draft_toks[k];
                    if (stochastic) {
                        draft_dists[k].clear();
                        draft_dists[k].reserve(16);
                        for (uint32_t m = 0u; m < 16u; ++m) {
                            const float qp = q_probs_16[k * 16u + m];
                            if (qp > 0.0f) {
                                draft_dists[k].push_back({h_dflash2_topk_ids_[k * 16u + m], qp});
                            }
                        }
                    }
                    K = k + 1u;
                    if (!score_prefixes && K < k_cap) {
                        const float step_conf = slot_probs[k];
                        cum_conf *= step_conf;
                        if (use_bandit || spec_cfg_.adaptive_k) {
                            // Strike E5.1: Calibrated c_W marginal-cost gating (replaces hand-tuned constants)
                            const float marginal_cost = verify_cost_.c_w[K + 2] - verify_cost_.c_w[K + 1];
                            if (cum_conf < marginal_cost) break;
                        }
                    }
                }
            }
        } else {
            float cum_conf = 1.0f;
            for (uint32_t k = 0; k < k_cap; ++k) {
                const float*  prev_h    = (k == 0) ? d_mtp_prev_H_ : d_mtp_streams_4x_;
                float         step_conf = 1.0f;
                const bool    want_conf = spec_cfg_.adaptive_k || use_bandit;
                const int32_t d_tok     = mtp_forward_step(
                    prev_h, verify_tokens[k], start_pos - 1 + k, true, sampler,
                    stochastic ? &draft_dists[k] : nullptr,
                    want_conf ? &step_conf : nullptr
                );
                verify_tokens[k + 1] = d_tok;
                K = k + 1;

                if (K < k_cap) {
                    cum_conf *= step_conf;
                    if (use_bandit) {
                        const float marginal_floor =
                            (verify_cost_.c_w[K + 1] - verify_cost_.c_w[K]) + verify_cost_.draft_delta;
                        const float step_thresh = std::max(
                            (K == 1u) ? spec_cfg_.k2_conf_thresh : spec_cfg_.k3_conf_thresh,
                            marginal_floor
                        );
                        const float cum_thresh = std::max(spec_cfg_.cum_conf_thresh, marginal_floor);
                        if (step_conf < step_thresh || cum_conf < cum_thresh) break;
                    } else if (spec_cfg_.adaptive_k) {
                        if (K == 1) {
                            if (step_conf < spec_cfg_.k2_conf_thresh) break;
                        } else {
                            if (step_conf < spec_cfg_.k3_conf_thresh || cum_conf < spec_cfg_.cum_conf_thresh) break;
                        }
                    }
                }
            }
        }
    }

    const uint32_t K_a_draft = K;
    bool     use_tree     = false;
    uint32_t branch_b_idx = 0u;
    uint32_t branch_b_len = 0u;
    int32_t  d1_b         = -1;
    int32_t  d2_b         = -1;
    std::vector<SparseProb> q_b_dist;
    std::vector<SparseProb> q_b2_dist;
    VerifyTreeMeta tree_meta{};

    if (!used_suffix && tree_spec_enabled_ && dflash2_ready_ && stochastic && K >= 1u && K <= 4u && draft_dists[0].size() >= 2u) {
        const int32_t d1_a = verify_tokens[1];
        float q_d1_a = 0.0f;
        for (const auto& sp : draft_dists[0]) {
            if (sp.token == d1_a) { q_d1_a = sp.prob; break; }
        }
        const float rem_mass = 1.0f - q_d1_a;
        const uint32_t n_without_b = K + 1u;
        const uint32_t n_with_b1   = K + 2u;
        const float    marg_b1     = verify_cost_.c_w[n_with_b1] - verify_cost_.c_w[n_without_b];
        if (rem_mass > 0.05f && n_with_b1 <= kMaxVerifyBatch) {
            // Build exact without-replacement q_B(v) over remaining DFlash2 slot-1 candidates
            q_b_dist.reserve(draft_dists[0].size());
            float sum_qb = 0.0f;
            for (const auto& sp : draft_dists[0]) {
                if (sp.token != d1_a && sp.prob > 0.0f) {
                    q_b_dist.push_back({sp.token, sp.prob});
                    sum_qb += sp.prob;
                }
            }
            if (sum_qb > 1e-7f && !q_b_dist.empty()) {
                for (auto& sp : q_b_dist) sp.prob /= sum_qb;
                const int32_t cand_b1 = sample_from_sparse(q_b_dist);
                float q_b1_cond = 0.0f;
                for (const auto& sp : q_b_dist) {
                    if (sp.token == cand_b1) { q_b1_cond = sp.prob; break; }
                }
                // Strike E5.1: c_W marginal-cost gate for Branch B
                if (rem_mass * q_b1_cond >= marg_b1) {
                    d1_b         = cand_b1;
                    branch_b_idx = K + 1u;
                    branch_b_len = 1u;
                    verify_tokens[branch_b_idx] = d1_b;
                    use_tree     = true;

                    // Optional 2-token Branch B when K <= 3 and conditioned p(b2|b1) beats marginal cost
                    if (max_k >= 2 && K <= 3u && K + 3u <= kMaxVerifyBatch && dflash2_->header().selector_rank > 0u) {
                        int32_t  b2_tok   = -1;
                        float    b2_prob  = 0.0f;
                        float    q_b2_16[16]{};
                        uint64_t b2_rng   = rng_();
                        if (b2_rng == 0u) b2_rng = 0xD1B54A32D192ED03ULL;
                        const uint32_t sel_r = dflash2_->header().selector_rank;
                        dflash2_->run_host_selector(
                            d1_b, 1u,
                            h_dflash2_h_sel_     + sel_r,
                            h_dflash2_topk_ids_  + 16u,
                            h_dflash2_topk_vals_ + 16u,
                            &b2_tok, nullptr, &b2_prob,
                            sampler.temperature,
                            &b2_rng,
                            q_b2_16,
                            h_dflash2_row_lse_ + 1u,
                            sampler.top_p
                        );
                        const float marg_b2 = verify_cost_.c_w[K + 3u] - verify_cost_.c_w[K + 2u];
                        if (b2_prob >= 0.55f && b2_prob >= marg_b2 && b2_tok >= 0) {
                            d2_b = b2_tok;
                            branch_b_len = 2u;
                            verify_tokens[branch_b_idx + 1u] = d2_b;
                            q_b2_dist.clear();
                            q_b2_dist.reserve(16);
                            for (uint32_t m = 0u; m < 16u; ++m) {
                                if (q_b2_16[m] > 0.0f) {
                                    q_b2_dist.push_back({h_dflash2_topk_ids_[16u + m], q_b2_16[m]});
                                }
                            }
                        }
                    }

                    for (uint32_t i = 0u; i < 6u; ++i) {
                        tree_meta.depth[i]         = static_cast<uint8_t>(i);
                        tree_meta.ancestor_mask[i] = static_cast<uint8_t>((1u << (i + 1u)) - 1u);
                    }
                    tree_meta.depth[branch_b_idx]         = 1u;
                    tree_meta.ancestor_mask[branch_b_idx] = static_cast<uint8_t>(1u | (1u << branch_b_idx));
                    if (branch_b_len == 2u) {
                        tree_meta.depth[branch_b_idx + 1u]         = 2u;
                        tree_meta.ancestor_mask[branch_b_idx + 1u] = static_cast<uint8_t>(1u | (1u << branch_b_idx) | (1u << (branch_b_idx + 1u)));
                    }
                    tree_meta.branch_b_idx = static_cast<int32_t>(branch_b_idx);
                    tree_meta.branch_b_len = static_cast<int32_t>(branch_b_len);
                }
            }
        }
    }
    (void)K_a_draft;

    const uint32_t N = use_tree ? (K + 1u + branch_b_len) : (K + 1u);
    const auto t_draft_end = std::chrono::steady_clock::now();

    // 2. Verify all N tokens in one batched pass (linear chain or 2-branch tree inside same CUDA Graph)
    forward_verify_batch(
        verify_tokens.data(), N, start_pos, true, LogitMode::All,
        res.unique_experts_sum, res.total_experts_sum,
        &res.hot_experts_sum, &res.stage_wait_ms, &res.cpu_moe_ms,
        &res.cpu_l0_23_ms, &res.cpu_l24_39_ms, &res.cpu_p1_ms, &res.cpu_p2_ms,
        &res.hot_l0_23_sum, &res.hot_l24_39_sum, &res.ple_ms,
        &res.gpu_l0_23_ms, &res.gpu_l24_39_ms,
        &res.misc_flt_ms, &res.misc_gl_ms,
        use_tree ? &tree_meta : nullptr
    );
    const auto t_after_batch = std::chrono::steady_clock::now();

    // 3. Accept / Reject verification (100% lossless against full 248,320-vocab target head)
    auto is_stop_tok = [&](int32_t tok) -> bool {
        if (!stop_tokens) return false;
        for (int32_t st : *stop_tokens) {
            if (tok == st) return true;
        }
        return false;
    };

    uint32_t accepted          = 0;
    int32_t  final_tok         = 0;
    bool     branch_b_accepted = false;

    if (!stochastic) {
        std::array<int32_t, kMaxVerifyBatch> target_argmax{};
        read_batch_argmax(target_argmax.data(), N);

        bool hit_stop = false;
        for (uint32_t k = 0; k < K; ++k) {
            if (target_argmax[k] == verify_tokens[k + 1]) {
                res.emitted_tokens.push_back(verify_tokens[k + 1]);
                if (is_stop_tok(verify_tokens[k + 1])) {
                    hit_stop = true;
                    break; // Keep stop token un-forwarded for exact multi-turn continuation
                }
                ++accepted;
            } else {
                final_tok = target_argmax[k];
                res.emitted_tokens.push_back(final_tok);
                break;
            }
        }
        if (!hit_stop && accepted == K) {
            final_tok = target_argmax[K];
            res.emitted_tokens.push_back(final_tok);
        }
    } else {
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        auto find_prob = [](const std::vector<SparseProb>& dist, int32_t tok) -> float {
            for (const auto& sp : dist) {
                if (sp.token == tok) return sp.prob;
            }
            return 0.0f;
        };

        std::array<std::vector<SparseProb>, kMaxVerifyBatch> p_dists{};
        if (sampler.top_k >= 1 && sampler.top_k <= kMaxGpuTopK) {
            const uint32_t tk = std::min<uint32_t>(sampler.top_k, cfg_.vocab_size);
            gpu_topk_logits_batch(
                d_batch_logits_, N, cfg_.vocab_size, tk,
                d_topk_batch_stage_vals_, d_topk_batch_stage_ids_,
                d_topk_out_vals_, d_topk_out_ids_, stream_
            );
            check_cuda_m(cudaMemcpyAsync(h_topk_out_vals_, d_topk_out_vals_, N * tk * sizeof(float), cudaMemcpyDeviceToHost, stream_), "D2H batch topk vals");
            check_cuda_m(cudaMemcpyAsync(h_topk_out_ids_,  d_topk_out_ids_,  N * tk * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_), "D2H batch topk ids");
            check_cuda_m(cudaStreamSynchronize(stream_), "sync batch topk");

            for (uint32_t t = 0; t < N; ++t) {
                p_dists[t] = build_sparse_dist_from_topk(
                    h_topk_out_vals_ + static_cast<size_t>(t) * tk,
                    h_topk_out_ids_  + static_cast<size_t>(t) * tk,
                    tk, sampler
                );
            }
        } else {
            for (uint32_t t = 0; t < N; ++t) {
                p_dists[t] = sample_dist_from_device_logits(
                    d_batch_logits_ + static_cast<size_t>(t) * cfg_.vocab_size, sampler
                );
            }
        }

        bool rejected = false;
        for (uint32_t k = 0; k < K; ++k) {
            const auto& p_dist  = p_dists[k];
            const int32_t d_tok = verify_tokens[k + 1];
            const float   p_d   = find_prob(p_dist, d_tok);
            const float   q_d   = find_prob(draft_dists[k], d_tok);

            if (q_d > 0.0f && u01(rng_) * q_d <= p_d) {
                res.emitted_tokens.push_back(d_tok);
                if (is_stop_tok(d_tok)) {
                    rejected = true; // Do not increment accepted or emit bonus token past stop
                    break;
                }
                ++accepted;
            } else if (use_tree && k == 0u) {
                // Exact 2-stage Leviathan tree sampler at slot 1
                std::vector<SparseProb> r1;
                float Z1 = 0.0f;
                for (const auto& sp : p_dist) {
                    const float diff = std::max(0.0f, sp.prob - find_prob(draft_dists[0], sp.token));
                    if (diff > 0.0f) {
                        r1.push_back({sp.token, diff});
                        Z1 += diff;
                    }
                }
                if (Z1 > 1e-12f) {
                    for (auto& r : r1) r.prob /= Z1;
                } else {
                    r1 = p_dist;
                }

                const float r1_b = find_prob(r1, d1_b);
                const float q_b  = find_prob(q_b_dist, d1_b);
                if (q_b > 0.0f && u01(rng_) * q_b <= r1_b) {
                    res.emitted_tokens.push_back(d1_b);
                    if (!is_stop_tok(d1_b)) {
                        res.tree_b2_hit   = true;
                        branch_b_accepted = true;
                        accepted          = 1u;
                        if (branch_b_len == 2u && !q_b2_dist.empty()) {
                            const auto& p_b2 = p_dists[branch_b_idx];
                            const float p_d2 = find_prob(p_b2, d2_b);
                            const float q_d2 = find_prob(q_b2_dist, d2_b);
                            if (q_d2 > 0.0f && u01(rng_) * q_d2 <= p_d2) {
                                res.emitted_tokens.push_back(d2_b);
                                if (!is_stop_tok(d2_b)) {
                                    accepted  = 2u;
                                    final_tok = sample_from_sparse(p_dists[branch_b_idx + 1u]);
                                    res.emitted_tokens.push_back(final_tok);
                                }
                            } else {
                                std::vector<SparseProb> resid2;
                                float sum_r2 = 0.0f;
                                for (const auto& sp : p_b2) {
                                    const float diff = std::max(0.0f, sp.prob - find_prob(q_b2_dist, sp.token));
                                    if (diff > 0.0f) { resid2.push_back({sp.token, diff}); sum_r2 += diff; }
                                }
                                if (sum_r2 > 1e-7f) {
                                    for (auto& r : resid2) r.prob /= sum_r2;
                                    final_tok = sample_from_sparse(resid2);
                                } else {
                                    final_tok = sample_from_sparse(p_b2);
                                }
                                res.emitted_tokens.push_back(final_tok);
                            }
                        } else {
                            final_tok = sample_from_sparse(p_dists[branch_b_idx]);
                            res.emitted_tokens.push_back(final_tok);
                        }
                    }
                    rejected = true;
                    break;
                }

                // Branch B also rejected: sample from exact second-stage residual r2 = max(0, r1 - q_B) / Z2
                std::vector<SparseProb> r2;
                float Z2 = 0.0f;
                for (const auto& sp : r1) {
                    const float diff = std::max(0.0f, sp.prob - find_prob(q_b_dist, sp.token));
                    if (diff > 0.0f) {
                        r2.push_back({sp.token, diff});
                        Z2 += diff;
                    }
                }
                if (Z2 > 1e-12f) {
                    for (auto& r : r2) r.prob /= Z2;
                    final_tok = sample_from_sparse(r2);
                } else {
                    final_tok = sample_from_sparse(r1);
                }
                res.emitted_tokens.push_back(final_tok);
                rejected = true;
                break;
            } else {
                std::vector<SparseProb> resid;
                float sum_r = 0.0f;
                for (const auto& sp : p_dist) {
                    const float diff = std::max(0.0f, sp.prob - find_prob(draft_dists[k], sp.token));
                    if (diff > 0.0f) {
                        resid.push_back({sp.token, diff});
                        sum_r += diff;
                    }
                }
                if (sum_r > 1e-7f) {
                    for (auto& r : resid) r.prob /= sum_r;
                    final_tok = sample_from_sparse(resid);
                } else {
                    final_tok = sample_from_sparse(p_dist);
                }
                res.emitted_tokens.push_back(final_tok);
                rejected = true;
                break;
            }
        }
        if (!rejected) {
            final_tok = sample_from_sparse(p_dists[K]);
            res.emitted_tokens.push_back(final_tok);
        }
    }
    const auto t_after_accept = std::chrono::steady_clock::now();

    // 4. Rollback DeltaNet + PLE state if any draft was rejected (or Branch B accepted)
    const auto t_rb0 = std::chrono::steady_clock::now();
    if (branch_b_accepted) {
        restore_snapshot_tree_branch_b(branch_b_idx, accepted, start_pos);
    } else if (accepted < K) {
        restore_snapshot(accepted);
    }
    const auto t_rb1 = std::chrono::steady_clock::now();

    // 5. Refresh drafter state with committed verified rows (async on stream_!)
    if (dflash2_ready_) {
        if (branch_b_accepted) {
            const size_t tap_stride = static_cast<size_t>(5u) * cfg_.hidden_dim;
            check_cuda_m(
                cudaMemcpyAsync(
                    d_dflash2_taps_ + tap_stride,
                    d_dflash2_taps_ + static_cast<size_t>(branch_b_idx) * tap_stride,
                    static_cast<size_t>(accepted) * tap_stride * sizeof(float), cudaMemcpyDeviceToDevice, stream_
                ),
                "tree copy dflash2 tap B"
            );
            dflash2_->ingest_context_taps(d_dflash2_taps_, accepted + 1u, start_pos, stream_);
        } else {
            dflash2_->ingest_context_taps(d_dflash2_taps_, accepted + 1u, start_pos, stream_);
        }
    } else {
        if (used_suffix || K == 0) {
            mtp_forward_step(d_mtp_prev_H_, verify_tokens[0], start_pos - 1, false, sampler);
        }
        for (uint32_t j = 0; j < accepted; ++j) {
            mtp_forward_step(
                d_batch_saved_H_ + static_cast<size_t>(j) * hc_dim,
                verify_tokens[j + 1],
                start_pos + j,
                false,
                sampler
            );
        }
        check_cuda_m(
            cudaMemcpyAsync(d_mtp_prev_H_, d_batch_saved_H_ + static_cast<size_t>(accepted) * hc_dim,
                            hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream_),
            "update d_mtp_prev_H"
        );
    }
    const auto t_ing1 = std::chrono::steady_clock::now();

    suffix_matcher_.ingest_batch(res.emitted_tokens.data(), res.emitted_tokens.size());
    for (int32_t tok : res.emitted_tokens) {
        register_draft_context_token(tok);
    }
    commit_routes(start_pos, accepted + 1u, branch_b_accepted ? branch_b_idx : 0u);
    pos_inout = start_pos + accepted + 1;

    const auto t_end = std::chrono::steady_clock::now();
    res.accepted_drafts = accepted;
    res.drafted_count   = K;
    res.used_suffix     = used_suffix;
    res.draft_ms        = std::chrono::duration<double, std::milli>(t_draft_end - t_start).count();
    res.verify_ms       = std::chrono::duration<double, std::milli>(t_end - t_draft_end).count();
    res.lm_sync_ms      = std::chrono::duration<double, std::milli>(t_after_accept - t_after_batch).count();
    res.sample_ms       = res.lm_sync_ms;
    res.rollback_ms     = std::chrono::duration<double, std::milli>(t_rb1 - t_rb0).count();
    res.ingest_ms       = std::chrono::duration<double, std::milli>(t_ing1 - t_rb1).count();
    res.mtp_refresh_ms  = std::chrono::duration<double, std::milli>(t_end - t_after_accept).count();
    res.total_ms        = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    {
        const auto ple_after = ngram_prefetcher_.stats();
        res.ple_async_q         = static_cast<double>(ple_after.async_queued         - ple_before.async_queued);
        res.ple_async_sync      = static_cast<double>(ple_after.async_sync_complete  - ple_before.async_sync_complete);
        res.ple_async_pend      = static_cast<double>(ple_after.async_pending_io     - ple_before.async_pending_io);
        res.ple_fallback_misses = static_cast<double>(ple_after.fallback_sync_misses - ple_before.fallback_sync_misses);
        res.ple_submit_ms       = ple_after.async_submit_ms - ple_before.async_submit_ms;
        res.ple_wait_ms         = ple_after.async_wait_ms   - ple_before.async_wait_ms;
    }
    if (use_bandit) {
        // For flat 1-pass DFlash2, credit the selected macro arm k_cap (not post-truncated K)
        const uint32_t obs_arm = verify_cost_.flat_draft_cost ? bandit_arm : K;
        reflex_bandit_.observe(
            obs_arm, accepted, static_cast<uint32_t>(res.emitted_tokens.size()), res.total_ms
        );
    }
    return res;
}

MtpOracleStats Qwen4Model::evaluate_mtp_oracle(const std::vector<int32_t>& token_ids) {
    MtpOracleStats stats{};
    if (!mtp_ready_ || token_ids.size() < 4) return stats;

    reset_state();
    SamplerParams greedy{};
    greedy.temperature = 0.0f;

    int32_t prev_backbone_pred = 0;
    double  total_mtp_ms       = 0.0;

    for (size_t i = 0; i + 1 < token_ids.size(); ++i) {
        if (i > 0) {
            const auto t0 = std::chrono::steady_clock::now();
            const int32_t mtp_pred = mtp_forward_step(
                d_mtp_prev_H_, token_ids[i], static_cast<uint32_t>(i - 1), true, greedy
            );
            const auto t1 = std::chrono::steady_clock::now();
            total_mtp_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

            check_cuda_m(cudaMemcpy(h_logits_.data(), d_logits_, cfg_.vocab_size * sizeof(float), cudaMemcpyDeviceToHost), "copy mtp oracle logits");

            const int32_t target_pred = forward_token(token_ids[i], static_cast<uint32_t>(i), greedy).next_token_id;
            prev_backbone_pred = target_pred;

            if (mtp_pred == target_pred) {
                ++stats.top1_hits;
                ++stats.top5_hits;
            } else {
                const float target_logit = h_logits_[target_pred];
                int higher = 0;
                for (uint32_t v = 0; v < cfg_.vocab_size; ++v) {
                    if (h_logits_[v] > target_logit) {
                        if (++higher >= 5) break;
                    }
                }
                if (higher < 5) ++stats.top5_hits;
            }
            ++stats.steps;
        } else {
            prev_backbone_pred = forward_token(token_ids[0], 0, greedy).next_token_id;
        }
    }

    (void)prev_backbone_pred;
    stats.avg_mtp_ms = stats.steps > 0 ? (total_mtp_ms / stats.steps) : 0.0;
    return stats;
}

} // namespace qwen4