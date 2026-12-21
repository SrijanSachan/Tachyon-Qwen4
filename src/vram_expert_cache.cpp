#include "vram_expert_cache.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace qwen4 {

namespace {

void check_cuda_cache(cudaError_t err, const char* ctx) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error [") + ctx + "]: " + cudaGetErrorString(err));
    }
}

inline size_t align256(size_t n) noexcept {
    return (n + 255u) & ~size_t(255u);
}

} // namespace

bool VramHotExpertArena::is_native_gpu_type(ggml_type t) noexcept {
    return t == GGML_TYPE_IQ3_S  ||
           t == GGML_TYPE_IQ4_XS ||
           t == GGML_TYPE_Q4_K   ||
           t == GGML_TYPE_Q6_K   ||
           t == GGML_TYPE_Q8_0   ||
           t == GGML_TYPE_BF16   ||
           t == GGML_TYPE_F32;
}

VramHotExpertArena::VramHotExpertArena(size_t budget_bytes, uint32_t hidden_dim, uint32_t ffn_dim)
    : hidden_dim_(hidden_dim),
      ffn_dim_(ffn_dim) {
    // Size each slot for Q4_K (largest native backbone expert type: covers IQ3_S, IQ4_XS, and Q4_K)
    gate_up_bytes_ = align256(ggml_row_size(GGML_TYPE_Q4_K, hidden_dim_) * ffn_dim_);
    down_bytes_    = align256(ggml_row_size(GGML_TYPE_Q4_K, ffn_dim_) * hidden_dim_);
    slot_bytes_    = gate_up_bytes_ * 2 + down_bytes_;

    max_slots_ = (slot_bytes_ > 0) ? (budget_bytes / slot_bytes_) : 0;
    if (max_slots_ == 0) {
        return;
    }

    const size_t total_bytes = max_slots_ * slot_bytes_;
    check_cuda_cache(cudaMalloc(&vram_pool_, total_bytes), "cudaMalloc VramHotExpertArena");

    for (size_t r = 0; r < kUploadRing; ++r) {
        check_cuda_cache(cudaHostAlloc(&pinned_ring_[r], slot_bytes_, cudaHostAllocDefault), "cudaHostAlloc hot_expert ring");
        check_cuda_cache(cudaEventCreateWithFlags(&ring_events_[r], cudaEventDisableTiming), "cudaEventCreate hot_expert ring");
        ring_in_use_[r] = false;
    }

    slots_.resize(max_slots_);
    auto* base = static_cast<uint8_t*>(vram_pool_);
    for (size_t i = 0; i < max_slots_; ++i) {
        uint8_t* ptr     = base + i * slot_bytes_;
        slots_[i].d_gate = ptr;
        slots_[i].d_up   = ptr + gate_up_bytes_;
        slots_[i].d_down = ptr + gate_up_bytes_ * 2;
    }
}

VramHotExpertArena::~VramHotExpertArena() {
    for (size_t r = 0; r < kUploadRing; ++r) {
        if (ring_events_[r]) {
            cudaEventDestroy(ring_events_[r]);
            ring_events_[r] = nullptr;
        }
        if (pinned_ring_[r]) {
            cudaFreeHost(pinned_ring_[r]);
            pinned_ring_[r] = nullptr;
        }
    }
    if (vram_pool_) {
        cudaFree(vram_pool_);
        vram_pool_ = nullptr;
    }
}

void VramHotExpertArena::clear(HotExpertCache& cache, cudaStream_t stream) {
    if (stream) {
        cudaStreamSynchronize(stream);
    }
    for (auto& s : slots_) {
        s.occupied  = false;
        s.layer     = 0;
        s.expert_id = -1;
    }
    for (size_t r = 0; r < kUploadRing; ++r) {
        ring_in_use_[r] = false;
    }
    ring_cursor_ = 0;
    key_to_slot_.clear();
    cache.clear();
}

size_t VramHotExpertArena::copy_matrix_packed(
    const uint8_t* src,
    ggml_type      dtype,
    size_t         src_row_stride,
    uint32_t       in_dim,
    uint32_t       out_dim,
    uint8_t*       dst
) {
    const size_t row_bytes   = ggml_row_size(dtype, in_dim);
    const size_t total_bytes = row_bytes * out_dim;
    if (src_row_stride == row_bytes) {
        std::memcpy(dst, src, total_bytes);
    } else {
        for (uint32_t r = 0; r < out_dim; ++r) {
            std::memcpy(dst + r * row_bytes, src + r * src_row_stride, row_bytes);
        }
    }
    return total_bytes;
}

bool VramHotExpertArena::promote_expert(
    uint32_t               layer,
    int32_t                expert_id,
    const LayerMoEWeights& tier2_weights,
    HotExpertCache&        cache,
    cudaStream_t           stream
) {
    if (max_slots_ == 0 || !tier2_weights.gate_exps || !tier2_weights.up_exps || !tier2_weights.down_exps) {
        return false;
    }

    const auto* g = tier2_weights.gate_exps;
    const auto* u = tier2_weights.up_exps;
    const auto* d = tier2_weights.down_exps;

    if (!is_native_gpu_type(g->dtype) || !is_native_gpu_type(u->dtype) || !is_native_gpu_type(d->dtype)) {
        return false;
    }

    const size_t g_need = ggml_row_size(g->dtype, hidden_dim_) * ffn_dim_;
    const size_t u_need = ggml_row_size(u->dtype, hidden_dim_) * ffn_dim_;
    const size_t d_need = ggml_row_size(d->dtype, ffn_dim_) * hidden_dim_;
    if (g_need > gate_up_bytes_ || u_need > gate_up_bytes_ || d_need > down_bytes_) {
        return false;
    }

    const uint64_t key = HotExpertCache::make_key(layer, expert_id);
    if (key_to_slot_.find(key) != key_to_slot_.end()) {
        return true;
    }

    size_t target_slot = max_slots_;
    for (size_t i = 0; i < max_slots_; ++i) {
        if (!slots_[i].occupied) {
            target_slot = i;
            break;
        }
    }

    if (target_slot == max_slots_) {
        const uint64_t cand_freq = cache.access_count(layer, expert_id);
        uint64_t min_freq = std::numeric_limits<uint64_t>::max();
        for (size_t i = 0; i < max_slots_; ++i) {
            const uint64_t f = cache.access_count(slots_[i].layer, slots_[i].expert_id);
            if (f < min_freq) {
                min_freq    = f;
                target_slot = i;
            }
        }
        // Only evict a resident expert if the candidate is strictly hotter
        if (cand_freq <= min_freq) {
            return false;
        }
        const auto& victim = slots_[target_slot];
        cache.evict(victim.layer, victim.expert_id);
        key_to_slot_.erase(HotExpertCache::make_key(victim.layer, victim.expert_id));
    }

    // Acquire next pinned ring buffer; wait only if its previous DMA is still in flight
    const size_t ridx = ring_cursor_;
    ring_cursor_      = (ring_cursor_ + 1) % kUploadRing;
    if (ring_in_use_[ridx]) {
        check_cuda_cache(cudaEventSynchronize(ring_events_[ridx]), "sync hot_expert ring");
    }

    auto* host_buf = static_cast<uint8_t*>(pinned_ring_[ridx]);
    const uint8_t* src_g = static_cast<const uint8_t*>(g->data) + static_cast<size_t>(expert_id) * g->nb[2];
    const uint8_t* src_u = static_cast<const uint8_t*>(u->data) + static_cast<size_t>(expert_id) * u->nb[2];
    const uint8_t* src_d = static_cast<const uint8_t*>(d->data) + static_cast<size_t>(expert_id) * d->nb[2];

    const size_t g_bytes = copy_matrix_packed(src_g, g->dtype, g->nb[1], hidden_dim_, ffn_dim_, host_buf);
    const size_t u_bytes = copy_matrix_packed(src_u, u->dtype, u->nb[1], hidden_dim_, ffn_dim_, host_buf + gate_up_bytes_);
    const size_t d_bytes = copy_matrix_packed(src_d, d->dtype, d->nb[1], ffn_dim_, hidden_dim_, host_buf + gate_up_bytes_ * 2);

    SlotMeta& slot = slots_[target_slot];
    check_cuda_cache(cudaMemcpyAsync(slot.d_gate, host_buf,                      g_bytes, cudaMemcpyHostToDevice, stream), "H2D hot gate");
    check_cuda_cache(cudaMemcpyAsync(slot.d_up,   host_buf + gate_up_bytes_,     u_bytes, cudaMemcpyHostToDevice, stream), "H2D hot up");
    check_cuda_cache(cudaMemcpyAsync(slot.d_down, host_buf + gate_up_bytes_ * 2, d_bytes, cudaMemcpyHostToDevice, stream), "H2D hot down");
    check_cuda_cache(cudaEventRecord(ring_events_[ridx], stream), "record hot_expert ring");
    ring_in_use_[ridx] = true;

    slot.occupied     = true;
    slot.layer        = layer;
    slot.expert_id    = expert_id;
    key_to_slot_[key] = target_slot;

    cache.register_hot(layer, expert_id, HotExpertSlot{slot.d_gate, slot.d_up, slot.d_down, g->dtype, u->dtype, d->dtype});
    return true;
}

} // namespace qwen4