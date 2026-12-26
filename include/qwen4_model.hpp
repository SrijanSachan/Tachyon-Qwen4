#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "cpu_pool.hpp"
#include "dflash2_drafter.hpp"
#include "gpu_ops.hpp"
#include "moe_dispatcher.hpp"
#include "ngram_prefetch.hpp"
#include "suffix_matcher.hpp"
#include "tier_loader.hpp"
#include "vram_expert_cache.hpp"

namespace qwen4 {

constexpr uint32_t kMaxDraftK      = 5;
constexpr uint32_t kMaxVerifyBatch = kMaxDraftK + 1;

struct SamplerParams {
    float    temperature = 0.0f;
    uint32_t top_k       = 20;
    float    top_p       = 0.95f;
    uint64_t seed        = 42;
};

struct ArchFlags {
    float hc_down_scale        = 0.25f;
    float hc_mix_scale         = 0.25f;
    float hc_inject_scale      = 0.25f;
    bool  gdn_tiled_qk         = true;
    bool  gdn_sigmoid_gate     = true;
    bool  gdn_swap_ba          = false;
    bool  gdn_rev_conv         = false;
    bool  qsa_rope_interleaved = true;
    bool  qsa_kv_mod           = false;
    bool  moe_norm_topk        = true;
    bool  enable_ple           = true;
    bool  ple_disable_conv     = false;
    bool  ple_rev_conv         = false;
    bool  ple_rev_mult         = false;
    bool  ple_sqrt_signed_gate = true;
    bool  mtp_global_hnorm     = true;
    bool  mtp_swap_eh          = false;
};

enum class DrafterMode : uint8_t {
    MTP     = 0,
    DFlash2 = 1,
};

enum class KvCacheMode : uint8_t {
    FP16 = 0,
    K8V4 = 1,
};

struct ModelConfig {
    uint32_t    num_layers               = 40;
    uint32_t    hidden_dim               = 2048;
    uint32_t    hc_count                 = 4;
    uint32_t    hc_low_rank              = 256;
    uint32_t    ffn_dim                  = 512;
    uint32_t    num_experts              = 256;
    uint32_t    top_k                    = 8;
    uint32_t    vocab_size               = 248320;
    uint32_t    full_attn_interval       = 4;
    uint32_t    rope_dim                 = 64;
    float       rope_freq_base           = 1.0e7f;
    float       rms_eps                  = 1.0e-6f;
    uint32_t    max_seq_len              = 4096;
    ArchFlags   arch{};
    size_t      hot_cache_vram_bytes     = 0;
    uint64_t    hot_promote_thresh       = 0;
    uint32_t    max_promotions_per_token = 0;
    DrafterMode drafter_mode             = DrafterMode::MTP;
    KvCacheMode kv_mode                  = KvCacheMode::K8V4;
    std::string dflash2_path             = R"(D:\QWEN 4\dflash2\dflash2_q8_0.bin)";
};

struct ForwardStats {
    int32_t  next_token_id     = 0;
    uint32_t total_hot_hits    = 0;
    uint32_t total_cold_misses = 0;
    bool     ple_prefetched    = false;
    double   elapsed_ms        = 0.0;
};

struct VerifyCostProfile {
    float c_w[7]          = { 0.0f, 1.0f, 1.06f, 1.15f, 1.32f, 1.48f, 1.65f }; // T_verify(W) / T_verify(1) for W=1..6
    float draft_delta     = 0.031f;                                            // single draft step / T_verify(1)
    float base_ms         = 0.0f;                                              // measured T_verify(1) in ms
    float draft_ms        = 0.0f;                                              // measured draft step in ms
    float draft_blk_ms    = 0.0f;                                              // DFlash2 5-layer block ms
    float draft_lm_ms     = 0.0f;                                              // DFlash2 batch Q6_K LM head ms
    float draft_topk_ms   = 0.0f;                                              // DFlash2 2-stage top-16 ms
    float draft_sel_ms    = 0.0f;                                              // DFlash2 host selector ms
    bool  flat_draft_cost = false;                                             // true for 1-pass DFlash2 (draft cost independent of K)
    bool  calibrated      = false;
};

struct ReflexBandit {
    static constexpr uint32_t kMaxArms = 6;    // K = 0..5
    static constexpr float    kGamma   = 0.9f;

    float    reward_mass[kMaxArms] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f }; // S_K
    float    pull_count[kMaxArms]  = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f }; // C_K
    uint64_t arm_pulls[kMaxArms]   = { 0, 0, 0, 0, 0, 0 };
    float    accept_ema            = 0.65f;
    uint32_t quiet_rounds          = 0;
    uint32_t probe_interval        = 4;        // backoff: 4 -> 8 -> 16 -> 32 -> 64
    uint32_t total_rounds          = 0;

    void reset() noexcept { *this = ReflexBandit{}; }
    void soften_for_new_turn() noexcept;
    uint32_t select_k_cap(uint32_t max_k, const VerifyCostProfile& cost) noexcept;
    void observe(uint32_t k_offered, uint32_t accepted, uint32_t emitted, double round_wall_ms) noexcept;
};

struct SpecConfig {
    uint32_t shortlist_vocab   = 131072; // 0 = full 248320 vocab; 131072 (+ special tail) covers English+C++ BPE (~2x faster draft LM)
    bool     adaptive_k        = false;  // confidence-gated early stop in [1 .. draft_k]
    bool     use_suffix_draft  = false;  // zero-cost 3/4-gram online suffix matcher
    bool     use_reflex_bandit = false;  // discounted online tok/s bandit choosing K in {0..3}
    float    k2_conf_thresh    = 0.60f;  // min raw T=1.0 prob after k=1 to draft a 2nd token (K=2)
    float    k3_conf_thresh    = 0.78f;  // min raw T=1.0 prob after k=2 to extend to a 3rd token (K=3)
    float    cum_conf_thresh   = 0.58f;  // min cumulative raw T=1.0 prob to extend past K=2
};

struct SpecStepResult {
    std::vector<int32_t> emitted_tokens;
    uint32_t             accepted_drafts     = 0;
    uint32_t             drafted_count       = 0;
    bool                 used_suffix         = false;
    bool                 tree_b2_hit         = false;
    uint32_t             unique_experts_sum  = 0;
    uint32_t             hot_experts_sum     = 0;
    uint32_t             hot_l0_23_sum       = 0;
    uint32_t             hot_l24_39_sum      = 0;
    uint32_t             total_experts_sum   = 0;
    double               draft_ms            = 0.0;
    double               verify_ms           = 0.0;
    double               stage_wait_ms       = 0.0;
    double               cpu_moe_ms          = 0.0;
    double               cpu_l0_23_ms        = 0.0;
    double               cpu_l24_39_ms       = 0.0;
    double               cpu_p1_ms           = 0.0;
    double               cpu_p2_ms           = 0.0;
    double               lm_sync_ms          = 0.0;
    double               mtp_refresh_ms      = 0.0;
    double               rollback_ms         = 0.0;
    double               ingest_ms           = 0.0;
    double               sample_ms           = 0.0;
    double               ple_ms              = 0.0;
    double               gpu_l0_23_ms        = 0.0;
    double               gpu_l24_39_ms       = 0.0;
    double               draft_blk_ms        = 0.0;
    double               draft_lm_ms         = 0.0;
    double               draft_sel_ms        = 0.0;
    double               ple_async_q         = 0.0;
    double               ple_async_sync      = 0.0;
    double               ple_async_pend      = 0.0;
    double               ple_fallback_misses = 0.0;
    double               ple_submit_ms       = 0.0;
    double               ple_wait_ms         = 0.0;
    double               misc_flt_ms         = 0.0;
    double               misc_gl_ms          = 0.0;
    double               total_ms            = 0.0;
};

struct MtpOracleStats {
    uint32_t steps       = 0;
    uint32_t top1_hits   = 0;
    uint32_t top5_hits   = 0;
    double   avg_mtp_ms  = 0.0;
};

class Qwen4Model {
public:
    Qwen4Model(const TierLoader& loader, PhysicalCorePool& pool, const ModelConfig& cfg = ModelConfig{});
    ~Qwen4Model();

    Qwen4Model(const Qwen4Model&)            = delete;
    Qwen4Model& operator=(const Qwen4Model&) = delete;

    void reset_state();
    void seed_sampling(uint32_t seed) { rng_.seed(seed); }
    // Greedy control using the verifier's arithmetic, with no draft or rollback.
    int32_t greedy_verifier_step(int32_t token, uint32_t pos);
    void diagnose_greedy_prefix(const std::vector<int32_t>& prompt, const std::vector<int32_t>& prefix,
                                int32_t legacy_id, int32_t verifier_id);
    void set_arch_flags(const ArchFlags& flags);
    void set_spec_config(const SpecConfig& scfg) noexcept { spec_cfg_ = scfg; }
    void init_draft_vocab(const std::vector<int32_t>& base_ids);
    [[nodiscard]] const SpecConfig& spec_config() const noexcept { return spec_cfg_; }
    [[nodiscard]] const VerifyCostProfile& verify_cost_profile() const noexcept { return verify_cost_; }
    void set_verify_cost_profile(const VerifyCostProfile& p) noexcept { verify_cost_ = p; }
    VerifyCostProfile calibrate_verify_cost();
    bool benchmark_verify_widths(const std::vector<int32_t>& ids, uint32_t runs);
    [[nodiscard]] const ReflexBandit& reflex_bandit() const noexcept { return reflex_bandit_; }
    void reset_reflex_bandit() noexcept { reflex_bandit_.reset(); }

    ForwardStats forward_token(int32_t token_id, uint32_t pos, const SamplerParams& sampler = SamplerParams{});
    float        last_token_nll(int32_t target_id);

    [[nodiscard]] bool mtp_available() const noexcept { return mtp_ready_; }
    [[nodiscard]] bool dflash2_active() const noexcept { return dflash2_ready_; }
    [[nodiscard]] bool drafter_available() const noexcept { return mtp_ready_ || dflash2_ready_; }

    int32_t prefill_with_mtp(
        const std::vector<int32_t>& prompt_ids,
        const SamplerParams&        sampler,
        uint32_t&                   out_next_pos,
        double*                     out_prefill_ms = nullptr
    );

    int32_t continue_prefill_with_mtp(
        const std::vector<int32_t>& delta_ids,
        uint32_t&                   pos_inout,
        const SamplerParams&        sampler,
        double*                     out_prefill_ms = nullptr
    );

    SpecStepResult speculative_decode_step(
        int32_t                     cur_token,
        uint32_t&                   pos_inout,
        uint32_t                    draft_k,
        const SamplerParams&        sampler,
        const std::vector<int32_t>* stop_tokens = nullptr
    );

    MtpOracleStats evaluate_mtp_oracle(const std::vector<int32_t>& token_ids);

    [[nodiscard]] const ModelConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] size_t hot_cache_capacity() const noexcept { return hot_arena_.capacity_experts(); }
    [[nodiscard]] size_t hot_cache_resident() const noexcept { return hot_arena_.resident_experts(); }

    void set_hot_cache_enabled(bool enabled) noexcept { hot_cache_enabled_ = enabled; }
    [[nodiscard]] bool hot_cache_enabled() const noexcept { return hot_cache_enabled_; }
    void clear_hot_cache() { hot_arena_.clear(moe_.hot_cache(), stream_); }
    void set_hot_promotions_enabled(bool enabled) noexcept { hot_promotions_enabled_ = enabled; }
    void set_pool_spin_us(uint32_t us) noexcept { moe_.set_pool_spin_us(us); }
    [[nodiscard]] uint32_t pool_spin_us() const noexcept { return moe_.pool_spin_us(); }
    void set_pool_park_hint(bool park) noexcept { moe_.set_pool_park_hint(park); }
    void set_turbo_tail_skip(bool enable) noexcept { moe_.set_turbo_tail_skip(enable); }
    [[nodiscard]] bool turbo_tail_skip() const noexcept { return moe_.turbo_tail_skip(); }
    void set_tree_spec_enabled(bool enable) noexcept { tree_spec_enabled_ = enable; }
    [[nodiscard]] bool tree_spec_enabled() const noexcept { return tree_spec_enabled_; }
    void set_q8_dp4a_enabled(bool enable) noexcept {
        if (q8_dp4a_enabled_ != enable) {
            q8_dp4a_enabled_ = enable;
            destroy_cuda_graphs();
        }
    }
    [[nodiscard]] bool q8_dp4a_enabled() const noexcept { return q8_dp4a_enabled_; }
    void set_kv_format(bool use_k8v4, uint32_t hot_max_mib, uint32_t hot_min_free_mib);
    bool reconfigure_kv(
        uint32_t     new_max_seq_len,
        bool         use_k8v4,
        uint32_t     hot_max_mib,
        uint32_t     hot_min_free_mib,
        std::string* out_error = nullptr
    );
    [[nodiscard]] bool is_k8v4_kv() const noexcept { return cfg_.kv_mode == KvCacheMode::K8V4; }
    [[nodiscard]] uint32_t max_seq_len() const noexcept { return cfg_.max_seq_len; }
    [[nodiscard]] double qsa_kv_vram_mib() const noexcept { return static_cast<double>(qsa_kv_bytes_) / (1024.0 * 1024.0); }

    // Strike #1 / E3.5: Static all-40-layer VRAM Hot-Expert Cache (blk.0..23 IQ3_S + blk.24..39 IQ4_XS)
    static constexpr uint32_t kHotLayerLimit  = 40u;
    static constexpr uint32_t kHotIq3sLayers  = 24u;
    bool     load_hot_freq_file(const std::string& path);
    bool     save_hot_freq_file(const std::string& path);
    uint32_t build_static_iq3s_hot_cache(uint32_t max_budget_mib = 480u, uint32_t min_free_vram_mib = 880u);
    void     clear_static_hot_cache();
    struct AdaptiveStats {
        uint32_t swaps = 0;
        uint64_t bytes = 0, routes = 0, hits = 0, original_hits = 0;
        size_t min_free_mib = SIZE_MAX;
        double update_ms = 0;
    };
    void set_adaptive_cache(bool enable, bool phase4_control = false);
    [[nodiscard]] bool adaptive_cache_active() const noexcept { return adaptive_ != nullptr; }
    [[nodiscard]] AdaptiveStats adaptive_stats() const noexcept { return adaptive_stats_; }
    [[nodiscard]] uint32_t static_hot_expert_count() const noexcept { return static_hot_count_ + static_hot_iq4xs_count_; }
    [[nodiscard]] uint32_t static_hot_iq3s_count()   const noexcept { return static_hot_count_; }
    [[nodiscard]] uint32_t static_hot_iq4xs_count()  const noexcept { return static_hot_iq4xs_count_; }
    [[nodiscard]] bool     loaded_hot_freq_legacy_24() const noexcept { return loaded_hot_freq_legacy_24_; }
    [[nodiscard]] PleCacheStats ple_cache_stats() const noexcept { return ngram_prefetcher_.stats(); }
    float    self_test_static_hot_expert();
    float    self_test_static_hot_iq4xs_expert();
    void     self_test_strike2_kernels();
    float    self_test_deltanet_replay_rollback(bool compare_pipeline = false);
    float    self_test_gpu_topk_sparse_verify();
    void set_phase6_pipeline_control(bool enabled);
    void check_router_stage(bool benchmark);
    float    self_test_fused_hc_kernel();
    float    self_test_k8v4_qsa();
    struct Dp4aPlan {
        std::array<uint32_t, kMaxVerifyBatch> warps{};
        bool enabled = false;
    };
    struct Q8Dp4aSelfTestResult {
        float max_rel_err = -1.0f;
        bool auto_enabled = false;
    };
    Q8Dp4aSelfTestResult self_test_q8_dp4a_vs_fp32();
    struct TreeSelfTestResult {
        float logit_err    = -1.0f;
        float next_err     = -1.0f;
        float logit_err_b2 = -1.0f;
        float next_err_b2  = -1.0f;
        float dist_err     = -1.0f;
    };
    TreeSelfTestResult self_test_two_branch_tree();

private:
    struct LayerWeights {
        bool is_qsa = false;

        const TensorDescriptor* hc_attn_norm        = nullptr;
        const TensorDescriptor* hc_attn_down_inject = nullptr;
        const TensorDescriptor* hc_attn_up          = nullptr;
        const TensorDescriptor* hc_ffn_norm         = nullptr;
        const TensorDescriptor* hc_ffn_down_inject  = nullptr;
        const TensorDescriptor* hc_ffn_up           = nullptr;

        const TensorDescriptor* attn_qkv_gate  = nullptr;
        const TensorDescriptor* ssm_conv1d     = nullptr;
        const TensorDescriptor* ssm_beta_alpha = nullptr;
        const TensorDescriptor* ssm_a          = nullptr;
        const TensorDescriptor* ssm_dt_bias    = nullptr;
        const TensorDescriptor* ssm_norm       = nullptr;
        const TensorDescriptor* ssm_out        = nullptr;

        const TensorDescriptor* attn_q      = nullptr;
        const TensorDescriptor* attn_k      = nullptr;
        const TensorDescriptor* attn_v      = nullptr;
        const TensorDescriptor* attn_q_norm = nullptr;
        const TensorDescriptor* attn_k_norm = nullptr;
        const TensorDescriptor* attn_output = nullptr;

        const TensorDescriptor* ffn_gate_inp       = nullptr;
        const TensorDescriptor* ffn_gate_inp_shexp = nullptr;
        const TensorDescriptor* ffn_gate_shexp     = nullptr;
        const TensorDescriptor* ffn_up_shexp       = nullptr;
        const TensorDescriptor* ffn_down_shexp     = nullptr;
        LayerMoEWeights         moe_exps{};
    };

    struct MtpWeights {
        const TensorDescriptor* nextn_enorm        = nullptr;
        const TensorDescriptor* nextn_hnorm        = nullptr;
        const TensorDescriptor* nextn_eh_proj      = nullptr;
        const TensorDescriptor* nextn_hc_head_norm = nullptr;
        const TensorDescriptor* nextn_hc_head_down = nullptr;
        const TensorDescriptor* nextn_hc_head_up   = nullptr;

        const TensorDescriptor* hc_attn_norm        = nullptr;
        const TensorDescriptor* hc_attn_down_inject = nullptr;
        const TensorDescriptor* hc_attn_up          = nullptr;
        const TensorDescriptor* hc_ffn_norm         = nullptr;
        const TensorDescriptor* hc_ffn_down_inject  = nullptr;
        const TensorDescriptor* hc_ffn_up           = nullptr;

        const TensorDescriptor* attn_q      = nullptr;
        const TensorDescriptor* attn_k      = nullptr;
        const TensorDescriptor* attn_v      = nullptr;
        const TensorDescriptor* attn_q_norm = nullptr;
        const TensorDescriptor* attn_k_norm = nullptr;
        const TensorDescriptor* attn_output = nullptr;

        const TensorDescriptor* ffn_gate_inp       = nullptr;
        const TensorDescriptor* ffn_gate_inp_shexp = nullptr;
        const TensorDescriptor* ffn_gate_shexp     = nullptr;
        const TensorDescriptor* ffn_up_shexp       = nullptr;
        const TensorDescriptor* ffn_down_shexp     = nullptr;
        const TensorDescriptor* ffn_gate_exps      = nullptr;
        const TensorDescriptor* ffn_up_exps        = nullptr;
        const TensorDescriptor* ffn_down_exps      = nullptr;
    };

    struct SparseProb {
        int32_t token = 0;
        float   prob  = 0.0f;
    };

    enum class LogitMode : uint8_t {
        None     = 0,
        LastOnly = 1,
        All      = 2
    };

    struct StateSnapshot {
        float*                 d_ple_ring = nullptr;
        std::array<int32_t, 3> token_hist{248044, 248044, 248044};
    };
    
    struct VerifyGraphSet {
        std::vector<cudaGraphExec_t> pre;
        std::vector<cudaGraphExec_t> qsa_post;
        std::vector<cudaGraphExec_t> shexp;
        cudaGraphExec_t              out_all = nullptr;
    };

    void destroy_cuda_graphs() noexcept;
    void register_draft_context_token(int32_t token_id);

    const TensorDescriptor* require_tensor(const TierLoader& loader, const std::string& name);
    std::array<uint64_t, 16> compute_ple_ngram_rows(int32_t token_id);
    int32_t sample_logits_cpu(const SamplerParams& sampler);

    std::vector<SparseProb> build_sparse_dist(const float* logits, const SamplerParams& sampler);
    std::vector<SparseProb> build_sparse_dist_from_topk(
        const float* vals, const int32_t* ids, uint32_t k, const SamplerParams& sampler
    );
    std::vector<SparseProb> sample_dist_from_device_logits(
        const float* d_logits_ptr, const SamplerParams& sampler
    );
    std::vector<SparseProb> sample_dist_from_device_logits_n(
        const float* d_logits_ptr, uint32_t vocab_n, const SamplerParams& sampler
    );
    int32_t sample_from_sparse(const std::vector<SparseProb>& dist);

    int32_t mtp_forward_step(
        const float*             d_prev_H_8192,
        int32_t                  next_token_id,
        uint32_t                 mtp_pos,
        bool                     compute_logits,
        const SamplerParams&     sampler,
        std::vector<SparseProb>* out_dist = nullptr,
        float*                   out_top1_conf = nullptr
    );

    void forward_verify_batch(
        const int32_t* tokens,
        uint32_t       n_tokens,
        uint32_t       start_pos,
        bool           save_snapshots,
        LogitMode      logit_mode,
        uint32_t&      out_unique_experts,
        uint32_t&      out_total_experts,
        uint32_t*      out_hot_experts   = nullptr,
        double*        out_stage_wait_ms = nullptr,
        double*        out_cpu_moe_ms    = nullptr,
        double*        out_cpu_l0_23_ms  = nullptr,
        double*        out_cpu_l24_39_ms = nullptr,
        double*        out_cpu_p1_ms     = nullptr,
        double*        out_cpu_p2_ms     = nullptr,
        uint32_t*      out_hot_l0_23     = nullptr,
        uint32_t*      out_hot_l24_39    = nullptr,
        double*        out_ple_ms        = nullptr,
        double*        out_gpu_l0_23_ms  = nullptr,
        double*        out_gpu_l24_39_ms = nullptr,
        double*               out_flt_ms        = nullptr,
        double*               out_gl_ms         = nullptr,
        const VerifyTreeMeta* tree_meta         = nullptr
    );

    void restore_snapshot(uint32_t snap_idx);
    void restore_snapshot_tree_branch_b(uint32_t branch_b_idx, uint32_t branch_b_len, uint32_t start_pos);

    ModelConfig        cfg_;
    MoEDispatcher      moe_;
    VramHotExpertArena hot_arena_;
    NgramPrefetcher    ngram_prefetcher_;
    cudaStream_t       stream_            = nullptr;
    cudaEvent_t        batch_stage_event_ = nullptr;
    cudaStream_t       snap_stream_       = nullptr;
    cudaEvent_t        snap_start_event_  = nullptr;
    cudaEvent_t        snap_done_event_   = nullptr;
    bool               snap_in_flight_    = false;
    size_t             dn_layer0_bytes_   = 0u;

    uint32_t                 ple_layer_idx_  = 1;
    int32_t                  ple_eos_id_     = 248044;
    std::array<uint64_t, 3>  ple_mult_{};
    std::array<uint64_t, 16> ple_head_vocab_{};
    std::array<uint64_t, 16> ple_head_offset_{};
    bool                     ple_assets_ok_  = false;

    std::array<int32_t, 3>   token_hist_{248044, 248044, 248044};
    std::vector<float>       h_logits_;
    float*                   h_ple_embd_pinned_ = nullptr;
    struct RouteTrace {
        std::vector<float> hidden;
        std::vector<int32_t> ids;
    };
    std::vector<RouteTrace>* diagnostic_trace_ = nullptr;
    std::mt19937             rng_{42};

    const TensorDescriptor* token_embd_     = nullptr;
    const TensorDescriptor* output_hc_norm_ = nullptr;
    const TensorDescriptor* output_hc_down_ = nullptr;
    const TensorDescriptor* output_hc_up_   = nullptr;
    const TensorDescriptor* output_weight_  = nullptr;

    const TensorDescriptor* ple_key_        = nullptr;
    const TensorDescriptor* ple_value_      = nullptr;
    const TensorDescriptor* ple_norm_query_ = nullptr;
    const TensorDescriptor* ple_norm_key_   = nullptr;
    const TensorDescriptor* ple_norm_conv_  = nullptr;
    const TensorDescriptor* ple_conv1d_     = nullptr;

    std::vector<LayerWeights> layers_;
    MtpWeights                mtp_{};
    bool                      mtp_ready_ = false;

    std::vector<float*> d_conv_states_;
    std::vector<float*> d_ssm_states_;
    std::vector<half*>    d_k_caches_;
    std::vector<half*>    d_v_caches_;
    std::vector<int8_t*>  d_k8_q_;
    std::vector<half*>    d_k8_s_;
    std::vector<uint8_t*> d_v4_q_;
    std::vector<half*>    d_v4_s_;
    size_t                qsa_layer_count_ = 0u;
    size_t                qsa_kv_bytes_    = 0u;

    float*   d_ple_embd_      = nullptr;
    float*   d_ple_k_8192_    = nullptr;
    float*   d_ple_v_2048_    = nullptr;
    float*   d_ple_q_norm_    = nullptr;
    float*   d_ple_k_norm_    = nullptr;
    float*   d_ple_gated_     = nullptr;
    float*   d_ple_conv_in_   = nullptr;
    float*   d_ple_conv_ring_ = nullptr;
    float*   d_ple_ring_tmp_  = nullptr;
    std::array<int32_t, 3> tree_b_token_hist_{248044, 248044, 248044};

    float*   d_streams_4x_    = nullptr;
    float*   d_hc_norm_       = nullptr;
    float*   d_hc_down_260_   = nullptr;
    float*   d_hc_up_4x_      = nullptr;
    float*   d_branch_in_     = nullptr;
    float*   d_branch_out_    = nullptr;
    float*   d_qkv_gate_      = nullptr;
    float*   d_qkv_conv_tmp_  = nullptr;
    float*   d_beta_alpha_    = nullptr;
    float*   d_attn_tmp_4096_ = nullptr;
    float*   d_q_tmp_4096_    = nullptr;
    float*   d_k_tmp_512_     = nullptr;
    float*   d_v_tmp_512_     = nullptr;
    float*   d_router_logits_ = nullptr;
    int32_t* d_topk_idx_      = nullptr;
    float*   d_topk_wt_       = nullptr;
    float*   d_shexp_gate_s_  = nullptr;
    float*   d_ffn_gate_      = nullptr;
    float*   d_ffn_up_        = nullptr;
    float*   d_gpu_moe_out_   = nullptr;
    float*   d_logits_        = nullptr;
    int32_t* d_next_token_    = nullptr;

    half*    d_mtp_k_cache_       = nullptr;
    half*    d_mtp_v_cache_       = nullptr;
    float*   d_mtp_prev_H_        = nullptr;
    float*   d_mtp_streams_4x_    = nullptr;
    float*   d_mtp_e_raw_         = nullptr;
    float*   d_mtp_e_norm_        = nullptr;
    float*   d_mtp_h_norm_        = nullptr;
    float*   d_mtp_eh_4x4096_     = nullptr;

    float*   d_batch_streams_4x_    = nullptr;
    float*   d_batch_saved_H_       = nullptr;
    float*   d_batch_hc_norm_       = nullptr;
    float*   d_batch_hc_down_260_   = nullptr;
    float*   d_batch_hc_up_4x_      = nullptr;
    float*   d_batch_branch_in_     = nullptr;
    Q8_1SoA  d_batch_branch_in_q8_{};
    Dp4aPlan gdn_plan_{}, qsa_plan_{};
    bool     q8_dp4a_enabled_       = false;
    float*   d_batch_branch_out_    = nullptr;
    float*   d_batch_qkv_gate_      = nullptr;
    float*   d_batch_qkv_conv_      = nullptr;
    float*   d_batch_beta_alpha_    = nullptr;
    float*   d_batch_k_tmp_512_     = nullptr;
    float*   d_batch_v_tmp_512_     = nullptr;
    float*   d_batch_attn_tmp_4096_ = nullptr;
    float*   d_batch_router_logits_ = nullptr;
    float*   d_batch_shexp_gate_s_  = nullptr;
    float*   d_batch_ffn_gate_      = nullptr;
    float*   d_batch_ffn_up_        = nullptr;
    float*   d_batch_gpu_moe_out_   = nullptr;
    int32_t* d_batch_topk_idx_      = nullptr;
    float*   d_batch_topk_wt_       = nullptr;
    float*   d_batch_logits_        = nullptr;
    int32_t* d_batch_argmax_        = nullptr;
    int32_t* h_batch_argmax_        = nullptr;
    int32_t* d_mapped_batch_argmax_ = nullptr;
    bool phase6_pipeline_control_ = false;
    void read_batch_argmax(int32_t* ids, uint32_t n);

    float*   h_batch_hidden_in_        = nullptr;
    int32_t* h_batch_topk_idx_         = nullptr;
    float*   h_batch_topk_wt_          = nullptr;
    float*   h_batch_cpu_out_          = nullptr;
    float*   d_mapped_batch_hidden_in_ = nullptr;
    int32_t* d_mapped_batch_topk_idx_  = nullptr;
    float*   d_mapped_batch_topk_wt_   = nullptr;
    float*   d_mapped_batch_cpu_out_   = nullptr;

    uint32_t topk_stage_blocks_ = 0;
    float*   d_topk_stage_vals_       = nullptr;
    int32_t* d_topk_stage_ids_        = nullptr;
    float*   d_topk_batch_stage_vals_ = nullptr;
    int32_t* d_topk_batch_stage_ids_  = nullptr;
    float*   d_topk_out_vals_         = nullptr;
    int32_t* d_topk_out_ids_    = nullptr;
    float*   h_topk_out_vals_   = nullptr;
    int32_t* h_topk_out_ids_    = nullptr;

    float*   d_hot_in_               = nullptr;
    float*   d_hot_out_              = nullptr;
    bool     hot_cache_enabled_      = true;
    bool     hot_promotions_enabled_ = true;
    uint64_t hot_decay_counter_      = 0;

    // Strike E3.5: Contiguous single-slab DeltaNet live state + 1-slot pre-step backup
    float*              d_dn_state_slab_     = nullptr;
    float*              d_pre_dn_state_slab_ = nullptr;
    float*              d_dn_node0_conv_     = nullptr;
    float*              d_dn_node0_ssm_      = nullptr;
    VerifyTreeMeta*     d_tree_meta_         = nullptr;
    bool                tree_spec_enabled_   = true;
    size_t              dn_state_slab_bytes_ = 0u;
    std::vector<float*> d_dn_replay_qkv_in_;
    std::vector<float*> d_dn_replay_ba_;
    std::array<StateSnapshot, kMaxDraftK> snapshots_{};

    std::array<std::array<VerifyGraphSet, 2>, kMaxVerifyBatch> verify_graphs_{};
    std::array<cudaGraphExec_t, kMaxDraftK>                    snap_restore_graphs_{};
    cudaGraphExec_t mtp_graph_pre_              = nullptr;
    cudaGraphExec_t mtp_graph_post_refresh_     = nullptr;
    cudaGraphExec_t mtp_graph_post_draft_full_  = nullptr;
    cudaGraphExec_t mtp_graph_post_draft_short_ = nullptr;
    uint32_t        mtp_graph_short_n_          = 0;

    SpecConfig        spec_cfg_{};
    VerifyCostProfile verify_cost_{};
    ReflexBandit      reflex_bandit_{};
    SuffixMatcher     suffix_matcher_{};

    static constexpr uint32_t kDraftContextSlots = 512u;
    uint32_t                  draft_base_count_  = 0u;
    uint32_t                  draft_ctx_cursor_  = 0u;
    bool                      draft_ctx_dirty_   = false;
    std::vector<int32_t>      h_draft_vocab_ids_;
    std::vector<uint8_t>      draft_vocab_in_set_;
    int32_t*                  d_draft_vocab_ids_ = nullptr;

    // The GPU allocations and graph pointers stay fixed. Only the tail of
    // each format's frequency-ranked slots may change within a conversation.
    struct AdaptiveCache {
        struct Slot { uint32_t index, original, key; };
        std::vector<Slot> slots[2];
        std::array<uint16_t, kHotLayerLimit * 256> scores{};
        std::array<bool, kHotLayerLimit * 256> original_hot{};
        int32_t routes[kHotLayerLimit][kMaxVerifyBatch][8]{};
        static constexpr uint32_t initial = 32;
        static constexpr uint32_t steady = 128;
    };
    bool adaptive_requested_ = false;
    bool phase4_control_ = false;
    std::unique_ptr<AdaptiveCache> adaptive_;
    AdaptiveStats adaptive_stats_{};
    void init_adaptive_cache();
    void update_adaptive_cache(bool restore);
    void commit_routes(uint32_t start, uint32_t count, uint32_t alternate = 0);
    uint32_t cache_window(uint32_t pos) const noexcept;

    std::array<std::array<int32_t, 256>, kHotLayerLimit>  static_hot_slot_{};
    std::array<std::array<uint32_t, 256>, kHotLayerLimit> expert_freq_{};
    bool     loaded_hot_freq_legacy_24_ = false;
    uint32_t static_hot_count_          = 0u;
    uint32_t static_hot_iq4xs_count_    = 0u;
    size_t   static_hot_gate_bytes_     = 0u;
    size_t   static_hot_up_bytes_       = 0u;
    size_t   static_hot_down_bytes_     = 0u;
    size_t   static_hot_iq4xs_gate_b_   = 0u;
    size_t   static_hot_iq4xs_up_b_     = 0u;
    size_t   static_hot_iq4xs_down_b_   = 0u;
    int32_t* d_static_hot_slot_         = nullptr;
    uint8_t* d_static_hot_gate_         = nullptr;
    uint8_t* d_static_hot_up_           = nullptr;
    uint8_t* d_static_hot_down_         = nullptr;
    uint8_t* d_static_hot_iq4xs_gate_   = nullptr;
    uint8_t* d_static_hot_iq4xs_up_     = nullptr;
    uint8_t* d_static_hot_iq4xs_down_   = nullptr;
    float*   d_static_hot_in_           = nullptr;
    float*   d_static_hot_tmp_          = nullptr;
    float*   d_static_hot_out_          = nullptr;
    uint32_t* d_cur_pos_            = nullptr;

    std::unique_ptr<DFlash2Drafter> dflash2_;
    bool     dflash2_ready_            = false;
    float*   d_dflash2_mask_embd_      = nullptr;
    float*   d_dflash2_taps_           = nullptr;
    float*   d_dflash2_blk_embd_       = nullptr;
    float*   d_dflash2_h_final_        = nullptr;
    float*   d_dflash2_h_sel_          = nullptr;
    float*   d_dflash2_logits_         = nullptr;
    uint32_t dflash2_logits_vocab_cap_ = 0u;
    int32_t* d_dflash2_topk_ids_       = nullptr;
    float*   d_dflash2_topk_vals_      = nullptr;
    int32_t* d_dflash2_stage_ids_      = nullptr;
    float*   d_dflash2_stage_vals_     = nullptr;
    float*   d_dflash2_stage_lse_m_    = nullptr;
    float*   d_dflash2_stage_lse_s_    = nullptr;
    float*   d_dflash2_row_lse_        = nullptr;
    int32_t* h_dflash2_topk_ids_       = nullptr;
    float*   h_dflash2_topk_vals_      = nullptr;
    float*   h_dflash2_row_lse_        = nullptr;
    float*   h_dflash2_h_sel_          = nullptr;
};

} // namespace qwen4