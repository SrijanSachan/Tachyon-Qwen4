#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <windows.h>
#include <memoryapi.h>

#include <malloc.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <utility>
#include <vector>

#include <ggml.h>

namespace qwen4 {

struct PleCacheStats {
    uint64_t hits          = 0;
    uint64_t misses        = 0;
    size_t   capacity_rows = 0;
    bool     direct_io     = false;
};

struct NgramTableView {
    const uint8_t* base_ptr    = nullptr; // Mapped Tier-3 NVMe pointer (fallback mmap mode only)
    HANDLE         direct_file = INVALID_HANDLE_VALUE; // Win32 FILE_FLAG_NO_BUFFERING handle
    uint64_t       file_offset = 0;       // Absolute tensor byte offset in direct_file
    uint64_t       num_rows    = 0;       // Total rows in the 20.5B PLE/N-gram table
    size_t         row_bytes   = 0;       // Byte stride per quantized row
    size_t         total_bytes = 0;       // Total tensor size in bytes
    ggml_type      dtype       = GGML_TYPE_COUNT;

    [[nodiscard]] bool is_direct_io() const noexcept {
        return direct_file != INVALID_HANDLE_VALUE;
    }

    [[nodiscard]] bool valid() const noexcept {
        return (direct_file != INVALID_HANDLE_VALUE || base_ptr != nullptr) && num_rows > 0 && row_bytes > 0;
    }
};

class NgramPrefetcher {
public:
    static constexpr size_t kMaxPrefetchRows = 32;
    static constexpr size_t kWays            = 8;
    static constexpr size_t kSectorAlign     = 4096;
    static constexpr size_t kCacheTargetBytes = size_t(64) * 1024 * 1024; // ~64 MiB

    NgramPrefetcher() noexcept = default;

    explicit NgramPrefetcher(NgramTableView view) {
        reset(view);
    }

    ~NgramPrefetcher() noexcept {
        free_bounce();
    }

    NgramPrefetcher(const NgramPrefetcher&)            = delete;
    NgramPrefetcher& operator=(const NgramPrefetcher&) = delete;

    NgramPrefetcher(NgramPrefetcher&& other) noexcept
        : view_(std::exchange(other.view_, NgramTableView{})),
          process_(std::exchange(other.process_, nullptr)),
          num_sets_(std::exchange(other.num_sets_, 0)),
          set_mask_(std::exchange(other.set_mask_, 0)),
          tags_(std::move(other.tags_)),
          last_use_(std::move(other.last_use_)),
          data_slab_(std::move(other.data_slab_)),
          bounce_buf_(std::exchange(other.bounce_buf_, nullptr)),
          bounce_bytes_(std::exchange(other.bounce_bytes_, 0)),
          clock_(std::exchange(other.clock_, 0)),
          hits_(std::exchange(other.hits_, 0)),
          misses_(std::exchange(other.misses_, 0)) {}

    NgramPrefetcher& operator=(NgramPrefetcher&& other) noexcept {
        if (this != &other) {
            free_bounce();
            view_         = std::exchange(other.view_, NgramTableView{});
            process_      = std::exchange(other.process_, nullptr);
            num_sets_     = std::exchange(other.num_sets_, 0);
            set_mask_     = std::exchange(other.set_mask_, 0);
            tags_         = std::move(other.tags_);
            last_use_     = std::move(other.last_use_);
            data_slab_    = std::move(other.data_slab_);
            bounce_buf_   = std::exchange(other.bounce_buf_, nullptr);
            bounce_bytes_ = std::exchange(other.bounce_bytes_, 0);
            clock_        = std::exchange(other.clock_, 0);
            hits_         = std::exchange(other.hits_, 0);
            misses_       = std::exchange(other.misses_, 0);
        }
        return *this;
    }

    void reset(NgramTableView view) {
        free_bounce();
        view_     = view;
        process_  = GetCurrentProcess();
        num_sets_ = 0;
        set_mask_ = 0;
        tags_.clear();
        last_use_.clear();
        data_slab_.clear();
        clock_  = 0;
        hits_   = 0;
        misses_ = 0;

        if (view_.is_direct_io() && view_.row_bytes > 0) {
            const size_t way_bytes = kWays * view_.row_bytes;
            size_t sets = 16u;
            while (sets * 2u * way_bytes <= kCacheTargetBytes) {
                sets *= 2u;
            }
            num_sets_ = sets;
            set_mask_ = sets - 1u;
            const size_t total_slots = num_sets_ * kWays;
            tags_.assign(total_slots, UINT64_MAX);
            last_use_.assign(total_slots, 0u);
            data_slab_.resize(total_slots * view_.row_bytes, 0u);

            bounce_bytes_ = align_up(view_.row_bytes + kSectorAlign, kSectorAlign);
            bounce_buf_   = static_cast<uint8_t*>(_aligned_malloc(bounce_bytes_, kSectorAlign));
        }
    }

    [[nodiscard]] bool valid() const noexcept {
        return view_.valid();
    }

    [[nodiscard]] const NgramTableView& view() const noexcept {
        return view_;
    }

    [[nodiscard]] PleCacheStats stats() const noexcept {
        return PleCacheStats{hits_, misses_, num_sets_ * kWays, view_.is_direct_io()};
    }

    bool prefetch_rows(std::span<const uint64_t> row_indices) const noexcept {
        if (!view_.valid() || row_indices.empty()) {
            return false;
        }
        // In direct Win32 mode, avoid OS standby-cache bloat; rows are cached in our 64 MiB LRU on read.
        if (view_.is_direct_io()) {
            return true;
        }

        std::array<WIN32_MEMORY_RANGE_ENTRY, kMaxPrefetchRows> entries{};
        size_t count = 0;
        for (uint64_t idx : row_indices) {
            if (count >= kMaxPrefetchRows) break;
            const uint64_t clamped = idx % view_.num_rows;
            const size_t   offset  = static_cast<size_t>(clamped) * view_.row_bytes;
            if (offset + view_.row_bytes > view_.total_bytes) continue;
            entries[count].VirtualAddress = const_cast<uint8_t*>(view_.base_ptr + offset);
            entries[count].NumberOfBytes  = view_.row_bytes;
            ++count;
        }
        if (count == 0) return false;
        return PrefetchVirtualMemory(process_, static_cast<ULONG_PTR>(count), entries.data(), 0) != FALSE;
    }

    bool prefetch_16(const std::array<uint64_t, 16>& row_indices) const noexcept {
        return prefetch_rows(std::span<const uint64_t>(row_indices.data(), row_indices.size()));
    }

    // Reads a quantized row via the 64 MiB 8-way LRU cache (direct Win32) or mmap fallback.
    [[nodiscard]] const uint8_t* read_row_ptr(uint64_t row_index) noexcept {
        if (!view_.valid()) {
            return nullptr;
        }
        const uint64_t row_idx = row_index % view_.num_rows;

        if (!view_.is_direct_io() || !bounce_buf_ || num_sets_ == 0u) {
            return view_.base_ptr ? (view_.base_ptr + static_cast<size_t>(row_idx) * view_.row_bytes) : nullptr;
        }

        const size_t set_idx = static_cast<size_t>((row_idx ^ (row_idx >> 13)) & set_mask_);
        const size_t base    = set_idx * kWays;

        for (size_t w = 0u; w < kWays; ++w) {
            if (tags_[base + w] == row_idx) {
                ++hits_;
                last_use_[base + w] = ++clock_;
                return data_slab_.data() + (base + w) * view_.row_bytes;
            }
        }

        // Miss: pick unused slot or least-recently-used way
        ++misses_;
        size_t victim = 0u;
        uint64_t best_use = last_use_[base];
        for (size_t w = 0u; w < kWays; ++w) {
            if (tags_[base + w] == UINT64_MAX) {
                victim = w;
                break;
            }
            if (last_use_[base + w] < best_use) {
                best_use = last_use_[base + w];
                victim   = w;
            }
        }

        const uint64_t off         = view_.file_offset + row_idx * view_.row_bytes;
        const uint64_t aligned_off = off & ~uint64_t(kSectorAlign - 1u);
        const size_t   head_pad    = static_cast<size_t>(off - aligned_off);
        const size_t   aligned_len = align_up(head_pad + view_.row_bytes, kSectorAlign);

        OVERLAPPED ov{};
        ov.Offset     = static_cast<DWORD>(aligned_off & 0xFFFFFFFFull);
        ov.OffsetHigh = static_cast<DWORD>(aligned_off >> 32);
        DWORD read_bytes = 0u;
        if (!ReadFile(view_.direct_file, bounce_buf_, static_cast<DWORD>(aligned_len), &read_bytes, &ov) ||
            read_bytes < head_pad + view_.row_bytes) {
            return view_.base_ptr ? (view_.base_ptr + static_cast<size_t>(row_idx) * view_.row_bytes) : nullptr;
        }

        uint8_t* dst = data_slab_.data() + (base + victim) * view_.row_bytes;
        std::memcpy(dst, bounce_buf_ + head_pad, view_.row_bytes);
        tags_[base + victim]     = row_idx;
        last_use_[base + victim] = ++clock_;
        return dst;
    }

    [[nodiscard]] const uint8_t* row_ptr(uint64_t row_index) noexcept {
        return read_row_ptr(row_index);
    }

private:
    static inline size_t align_up(size_t value, size_t alignment) noexcept {
        return (value + alignment - 1u) & ~(alignment - 1u);
    }

    void free_bounce() noexcept {
        if (bounce_buf_) {
            _aligned_free(bounce_buf_);
            bounce_buf_   = nullptr;
            bounce_bytes_ = 0;
        }
    }

    NgramTableView        view_{};
    HANDLE                process_      = nullptr;
    size_t                num_sets_     = 0;
    size_t                set_mask_     = 0;
    std::vector<uint64_t> tags_;
    std::vector<uint64_t> last_use_;
    std::vector<uint8_t>  data_slab_;
    uint8_t*              bounce_buf_   = nullptr;
    size_t                bounce_bytes_ = 0;
    uint64_t              clock_        = 0;
    uint64_t              hits_         = 0;
    uint64_t              misses_       = 0;
};

} // namespace qwen4