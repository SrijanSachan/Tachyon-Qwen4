#pragma once

#include <cuda_runtime.h>
#include <ggml.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "moe_dispatcher.hpp"

namespace qwen4 {

// Zero-transcode Native-Quant LFU VRAM Hot-Expert Cache (~1.15 GiB = ~700 native IQ3_S/IQ4_XS/Q4_K experts).
// Uses a 4-slot event-synchronized pinned DMA ring for race-free, ~0.12 ms/expert async promotions.
class VramHotExpertArena {
public:
    static constexpr size_t kUploadRing = 4;

    VramHotExpertArena(size_t budget_bytes, uint32_t hidden_dim, uint32_t ffn_dim);
    ~VramHotExpertArena();

    VramHotExpertArena(const VramHotExpertArena&)            = delete;
    VramHotExpertArena& operator=(const VramHotExpertArena&) = delete;

    [[nodiscard]] size_t capacity_experts() const noexcept { return max_slots_; }
    [[nodiscard]] size_t resident_experts() const noexcept { return key_to_slot_.size(); }

    void clear(HotExpertCache& cache, cudaStream_t stream);

    // Promotes (layer, expert_id) natively (no CPU transcoding) into VRAM (evicting LFU slot if full).
    bool promote_expert(
        uint32_t               layer,
        int32_t                expert_id,
        const LayerMoEWeights& tier2_weights,
        HotExpertCache&        cache,
        cudaStream_t           stream
    );

private:
    struct SlotMeta {
        bool     occupied  = false;
        uint32_t layer     = 0;
        int32_t  expert_id = -1;
        void*    d_gate    = nullptr;
        void*    d_up      = nullptr;
        void*    d_down    = nullptr;
    };

    static bool is_native_gpu_type(ggml_type t) noexcept;
    static size_t copy_matrix_packed(
        const uint8_t* src,
        ggml_type      dtype,
        size_t         src_row_stride,
        uint32_t       in_dim,
        uint32_t       out_dim,
        uint8_t*       dst
    );

    uint32_t hidden_dim_     = 0;
    uint32_t ffn_dim_        = 0;
    size_t   gate_up_bytes_  = 0;
    size_t   down_bytes_     = 0;
    size_t   slot_bytes_     = 0;
    size_t   max_slots_      = 0;

    void*    vram_pool_      = nullptr;

    std::array<void*, kUploadRing>       pinned_ring_{};
    std::array<cudaEvent_t, kUploadRing> ring_events_{};
    std::array<bool, kUploadRing>        ring_in_use_{};
    size_t                               ring_cursor_ = 0;

    std::vector<SlotMeta>                slots_;
    std::unordered_map<uint64_t, size_t> key_to_slot_;
};

} // namespace qwen4