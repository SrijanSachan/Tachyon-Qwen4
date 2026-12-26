#pragma once

#include <cuda_runtime.h>
#include <ggml.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <unordered_map>
#include <vector>

#include "cpu_pool.hpp"
#include "tier_loader.hpp"

namespace qwen4 {

constexpr uint32_t kDefaultTopK      = 8;
constexpr uint32_t kDefaultHiddenDim = 2048;

// Pinned mapped host-device staging buffer (8 KB hidden state + top-8 routing + 8 KB CPU partial sum).
struct MappedStagingBuffer {
    float*    h_hidden_in      = nullptr; // Host ptr: GPU -> CPU (hidden_dim floats, 8 KB)
    float*    d_hidden_in      = nullptr; // Mapped device ptr

    int32_t*  h_router_indices = nullptr; // Host ptr: GPU -> CPU (top_k expert IDs)
    int32_t*  d_router_indices = nullptr; // Mapped device ptr

    float*    h_router_weights = nullptr; // Host ptr: GPU -> CPU (top_k routing weights)
    float*    d_router_weights = nullptr; // Mapped device ptr

    float*    h_cpu_partial    = nullptr; // Host ptr: CPU -> GPU (hidden_dim floats, 8 KB)
    float*    d_cpu_partial    = nullptr; // Mapped device ptr

    uint32_t  hidden_dim       = 0;
    uint32_t  top_k            = 0;

    void allocate(uint32_t hidden, uint32_t k);
    void release() noexcept;

    MappedStagingBuffer() = default;
    ~MappedStagingBuffer() { release(); }

    MappedStagingBuffer(const MappedStagingBuffer&)            = delete;
    MappedStagingBuffer& operator=(const MappedStagingBuffer&) = delete;
};

// Packed expert weight tensors for a single MoE layer in Tier-2 DDR5 RAM.
// GGUF 3D layout: ne[0] = in_dim, ne[1] = out_dim, ne[2] = num_experts (256), nb[2] = expert stride in bytes.
struct LayerMoEWeights {
    const TensorDescriptor* gate_exps = nullptr; // [hidden_dim, ffn_dim, 256]
    const TensorDescriptor* up_exps   = nullptr; // [hidden_dim, ffn_dim, 256]
    const TensorDescriptor* down_exps = nullptr; // [ffn_dim, hidden_dim, 256]
};

// Optional VRAM hot-expert slot returned by LFU cache (native Tier-2 quant types, zero transcoding).
struct HotExpertSlot {
    void*     d_gate    = nullptr;
    void*     d_up      = nullptr;
    void*     d_down    = nullptr;
    ggml_type gate_type = GGML_TYPE_COUNT;
    ggml_type up_type   = GGML_TYPE_COUNT;
    ggml_type down_type = GGML_TYPE_COUNT;
};

// Dynamic LFU tracker for pinning hot experts in the ~1.5-2.0 GB VRAM cache.
class HotExpertCache {
public:
    static inline uint64_t make_key(uint32_t layer, int32_t expert_id) noexcept {
        return (static_cast<uint64_t>(layer) << 32) | static_cast<uint32_t>(expert_id);
    }

    void register_hot(uint32_t layer, int32_t expert_id, const HotExpertSlot& slot) {
        hot_slots_[make_key(layer, expert_id)] = slot;
    }

    void evict(uint32_t layer, int32_t expert_id) {
        hot_slots_.erase(make_key(layer, expert_id));
    }

    [[nodiscard]] const HotExpertSlot* lookup(uint32_t layer, int32_t expert_id) const noexcept {
        auto it = hot_slots_.find(make_key(layer, expert_id));
        return it != hot_slots_.end() ? &it->second : nullptr;
    }

    void record_access(uint32_t layer, int32_t expert_id) {
        ++freq_[make_key(layer, expert_id)];
    }

    [[nodiscard]] uint64_t access_count(uint32_t layer, int32_t expert_id) const noexcept {
        auto it = freq_.find(make_key(layer, expert_id));
        return it != freq_.end() ? it->second : 0;
    }

    void decay_frequencies() {
        for (auto& kv : freq_) {
            kv.second >>= 1;
            if (kv.second == 0 && hot_slots_.find(kv.first) != hot_slots_.end()) {
                kv.second = 1;
            }
        }
    }

    void clear() {
        hot_slots_.clear();
        freq_.clear();
    }

private:
    std::unordered_map<uint64_t, HotExpertSlot> hot_slots_;
    std::unordered_map<uint64_t, uint64_t>      freq_;
};

struct SplitDispatchStats {
    uint32_t hot_gpu_experts  = 0;
    uint32_t cold_cpu_experts = 0;
};

struct BatchMoEStats {
    uint32_t total_expert_evals  = 0;
    uint32_t unique_experts_eval = 0;
};

enum class MoESchedMode : uint8_t {
    Auto     = 0,
    RowTiled = 1,
    L1Fused  = 2,
    Phase5Row = 3, // benchmark control with the original global barrier
};

struct PassTimings {
    double pass1_us = 0.0; // Gate + Up + SwiGLU + Q8_K quantize (incl. barrier)
    double pass2_us = 0.0; // Down projection + deterministic router-order reduction
};

// Callback invoked on CUDA stream for GPU-resident shared expert + any VRAM hot-expert hits.
// Must write its combined output into d_gpu_moe_out (hidden_dim floats).
using GpuMoECallback = std::function<void(
    cudaStream_t                  stream,
    const float*                  d_hidden_in,
    float*                        d_gpu_moe_out,
    const std::vector<int32_t>&   hot_expert_ids,
    const std::vector<float>&     hot_expert_weights
)>;

class MoEDispatcher {
public:
    MoEDispatcher(PhysicalCorePool& pool, uint32_t hidden_dim, uint32_t ffn_dim, uint32_t top_k = kDefaultTopK);
    ~MoEDispatcher();

    MoEDispatcher(const MoEDispatcher&)            = delete;
    MoEDispatcher& operator=(const MoEDispatcher&) = delete;

    [[nodiscard]] HotExpertCache& hot_cache() noexcept { return hot_cache_; }
    [[nodiscard]] const MappedStagingBuffer& staging() const noexcept { return staging_; }
    void set_pool_spin_us(uint32_t us) noexcept { pool_.set_spin_wait_us(us); }
    [[nodiscard]] uint32_t pool_spin_us() const noexcept { return pool_.spin_wait_us(); }
    void set_pool_park_hint(bool park) noexcept { pool_.set_park_hint(park); }
    void set_turbo_tail_skip(bool enable) noexcept { turbo_tail_skip_ = enable; }
    [[nodiscard]] bool turbo_tail_skip() const noexcept { return turbo_tail_skip_; }
    void set_sched_mode(MoESchedMode mode) noexcept { sched_mode_ = mode; }
    [[nodiscard]] MoESchedMode sched_mode() const noexcept { return sched_mode_; }
    static void set_default_sched_mode(MoESchedMode mode) noexcept;
    [[nodiscard]] static MoESchedMode default_sched_mode() noexcept;

    // Runs one MoE layer with overlapped GPU (shared + hot experts) and 8-core AVX2 CPU (cold DDR5 experts).
    // Fuses: d_residual_inout += d_gpu_moe_out + cpu_partial_out.
    SplitDispatchStats dispatch_layer(
        uint32_t               layer_idx,
        const LayerMoEWeights& weights,
        const float*           d_hidden_in,       // [hidden_dim] on GPU (normalized MoE input)
        const int32_t*         d_topk_indices,    // [top_k] on GPU
        const float*           d_topk_weights,    // [top_k] on GPU
        float*                 d_gpu_moe_out,     // [hidden_dim] scratch on GPU for shared+hot output
        float*                 d_residual_inout,  // [hidden_dim] on GPU, updated in place
        cudaStream_t           stream,
        const GpuMoECallback&  gpu_callback = nullptr
    );

    // Direct CPU-only cold-expert benchmark/test entry point (no GPU router inputs required).
    void run_cpu_experts_direct(
        const LayerMoEWeights& weights,
        const float*           hidden_in,
        const int32_t*         expert_ids,
        const float*           expert_weights,
        uint32_t               num_experts,
        float*                 out_accum
    );

    // Batched multi-token CPU MoE with unique-expert DDR5 weight reuse (for Phase 4B MTP verification).
    BatchMoEStats run_cpu_experts_batch(
        const LayerMoEWeights& weights,
        const float*           hidden_in_batch,   // [n_tokens * hidden_dim]
        const int32_t*         indices_batch,     // [n_tokens * top_k]
        const float*           weights_batch,     // [n_tokens * top_k]
        uint32_t               n_tokens,
        float*                 out_accum_batch,   // [n_tokens * hidden_dim]
        PassTimings*           out_timings = nullptr
    );

    BatchMoEStats run_cpu_experts_batch_rowtiled(
        const LayerMoEWeights& weights,
        const float*           hidden_in_batch,
        const int32_t*         indices_batch,
        const float*           weights_batch,
        uint32_t               n_tokens,
        float*                 out_accum_batch,
        PassTimings*           out_timings = nullptr
    );

    BatchMoEStats run_cpu_experts_batch_l1_fused(
        const LayerMoEWeights& weights,
        const float*           hidden_in_batch,
        const int32_t*         indices_batch,
        const float*           weights_batch,
        uint32_t               n_tokens,
        float*                 out_accum_batch,
        PassTimings*           out_timings = nullptr
    );

private:
    template<bool Pipeline>
    BatchMoEStats run_row_tiles(const LayerMoEWeights&, const float*, const int32_t*,
                                const float*, uint32_t, float*, PassTimings*);

    void compute_cold_experts_avx2(
        const LayerMoEWeights&      weights,
        const float*                hidden_in,
        const std::vector<int32_t>& cold_ids,
        const std::vector<float>&   cold_weights,
        float*                      out_accum
    );

    PhysicalCorePool&   pool_;
    uint32_t            hidden_dim_ = 0;
    uint32_t            ffn_dim_    = 0;
    uint32_t            top_k_           = 0;
    bool                turbo_tail_skip_ = false;
    MoESchedMode        sched_mode_      = MoESchedMode::Auto;

    MappedStagingBuffer staging_;
    HotExpertCache      hot_cache_;
    cudaEvent_t         stage_ready_event_ = nullptr;

    // Reusable scratch buffers for CPU SwiGLU & quantized input vectors
    std::vector<float>   gate_buf_;
    std::vector<float>   up_buf_;
    std::vector<uint8_t> quant_in_hidden_;
    std::vector<uint8_t> quant_in_ffn_;
    std::vector<uint8_t> batch_quant_hidden_;
    std::vector<float>   batch_swiglu_;
    std::vector<uint8_t> batch_quant_ffn_;
    std::vector<float>   batch_down_out_;
};

// CUDA kernel launchers implemented in src/moe_kernels.cu
void launch_stage_moe_inputs(
    const float*   d_hidden_in,
    const int32_t* d_topk_indices,
    const float*   d_topk_weights,
    float*         d_mapped_hidden_out,
    int32_t*       d_mapped_indices_out,
    float*         d_mapped_weights_out,
    uint32_t       hidden_dim,
    uint32_t       top_k,
    cudaStream_t   stream
);

void launch_fused_moe_residual_add(
    float*       d_residual_inout,
    const float* d_gpu_moe_out,
    const float* d_mapped_cpu_partial,
    uint32_t     hidden_dim,
    bool         has_gpu_out,
    bool         has_cpu_out,
    cudaStream_t stream
);

} // namespace qwen4