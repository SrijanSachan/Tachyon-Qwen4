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
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <span>
#include <utility>
#include <vector>

#include <ggml.h>

namespace qwen4 {

struct PleCacheStats {
    uint64_t hits                 = 0;
    uint64_t misses               = 0;
    uint64_t read_errors          = 0;
    uint64_t async_queued         = 0;
    uint64_t async_sync_complete  = 0;
    uint64_t async_pending_io     = 0;
    uint64_t fallback_sync_misses = 0;
    double   async_submit_ms      = 0.0;
    double   async_wait_ms        = 0.0;
    size_t   capacity_rows        = 0;
    bool     direct_io            = false;
};

struct NgramTableView {
    const uint8_t* base_ptr    = nullptr; // Mapped Tier-3 NVMe pointer (fallback mmap mode only)
    HANDLE         direct_file = INVALID_HANDLE_VALUE; // Win32 FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED handle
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
    static constexpr size_t kMaxPrefetchRows  = 32;
    static constexpr size_t kMaxAsyncSlots    = 128; // >= 6 * 16 = 96 max PLE rows per N=6 verify batch
    static constexpr size_t kWays             = 8;
    static constexpr size_t kSectorAlign      = 4096;
    static constexpr size_t kCacheTargetBytes = size_t(256) * 1024 * 1024; // ~256 MiB host RAM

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
          sync_event_(std::exchange(other.sync_event_, nullptr)),
          async_slab_(std::exchange(other.async_slab_, nullptr)),
          async_slab_bytes_(std::exchange(other.async_slab_bytes_, 0)),
          slot_stride_bytes_(std::exchange(other.slot_stride_bytes_, 0)),
          async_pending_count_(std::exchange(other.async_pending_count_, 0)),
          async_slots_(std::move(other.async_slots_)),
          clock_(std::exchange(other.clock_, 0)),
          hits_(std::exchange(other.hits_, 0)),
          misses_(std::exchange(other.misses_, 0)),
          read_errors_(std::exchange(other.read_errors_, 0)),
          async_queued_(std::exchange(other.async_queued_, 0)),
          async_sync_complete_(std::exchange(other.async_sync_complete_, 0)),
          async_pending_io_(std::exchange(other.async_pending_io_, 0)),
          fallback_sync_misses_(std::exchange(other.fallback_sync_misses_, 0)),
          async_submit_ms_(std::exchange(other.async_submit_ms_, 0.0)),
          async_wait_ms_(std::exchange(other.async_wait_ms_, 0.0)) {}

    NgramPrefetcher& operator=(NgramPrefetcher&& other) noexcept {
        if (this != &other) {
            free_bounce();
            view_                = std::exchange(other.view_, NgramTableView{});
            process_             = std::exchange(other.process_, nullptr);
            num_sets_            = std::exchange(other.num_sets_, 0);
            set_mask_            = std::exchange(other.set_mask_, 0);
            tags_                = std::move(other.tags_);
            last_use_            = std::move(other.last_use_);
            data_slab_           = std::move(other.data_slab_);
            bounce_buf_          = std::exchange(other.bounce_buf_, nullptr);
            bounce_bytes_        = std::exchange(other.bounce_bytes_, 0);
            sync_event_          = std::exchange(other.sync_event_, nullptr);
            async_slab_          = std::exchange(other.async_slab_, nullptr);
            async_slab_bytes_    = std::exchange(other.async_slab_bytes_, 0);
            slot_stride_bytes_   = std::exchange(other.slot_stride_bytes_, 0);
            async_pending_count_ = std::exchange(other.async_pending_count_, 0);
            async_slots_         = std::move(other.async_slots_);
            clock_               = std::exchange(other.clock_, 0);
            hits_                = std::exchange(other.hits_, 0);
            misses_               = std::exchange(other.misses_, 0);
            read_errors_          = std::exchange(other.read_errors_, 0);
            async_queued_         = std::exchange(other.async_queued_, 0);
            async_sync_complete_  = std::exchange(other.async_sync_complete_, 0);
            async_pending_io_     = std::exchange(other.async_pending_io_, 0);
            fallback_sync_misses_ = std::exchange(other.fallback_sync_misses_, 0);
            async_submit_ms_      = std::exchange(other.async_submit_ms_, 0.0);
            async_wait_ms_        = std::exchange(other.async_wait_ms_, 0.0);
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
        async_pending_count_ = 0;
        clock_                = 0;
        hits_                 = 0;
        misses_               = 0;
        read_errors_          = 0;
        async_queued_         = 0;
        async_sync_complete_  = 0;
        async_pending_io_     = 0;
        fallback_sync_misses_ = 0;
        async_submit_ms_      = 0.0;
        async_wait_ms_        = 0.0;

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
            sync_event_   = CreateEventW(nullptr, TRUE, FALSE, nullptr);

            slot_stride_bytes_ = bounce_bytes_;
            async_slab_bytes_  = kMaxAsyncSlots * slot_stride_bytes_;
            async_slab_        = static_cast<uint8_t*>(_aligned_malloc(async_slab_bytes_, kSectorAlign));
            if (async_slab_) {
                async_slots_.resize(kMaxAsyncSlots);
                for (size_t i = 0; i < kMaxAsyncSlots; ++i) {
                    AsyncSlot& slot = async_slots_[i];
                    slot            = AsyncSlot{};
                    slot.buf        = async_slab_ + i * slot_stride_bytes_;
                    slot.ov.hEvent  = CreateEventW(nullptr, TRUE, FALSE, nullptr);
                }
            }
        }
    }

    [[nodiscard]] bool valid() const noexcept {
        return view_.valid();
    }

    [[nodiscard]] const NgramTableView& view() const noexcept {
        return view_;
    }

    [[nodiscard]] PleCacheStats stats() const noexcept {
        return PleCacheStats{
            hits_, misses_, read_errors_,
            async_queued_, async_sync_complete_, async_pending_io_, fallback_sync_misses_,
            async_submit_ms_, async_wait_ms_,
            num_sets_ * kWays, view_.is_direct_io()
        };
    }

    bool prefetch_rows(std::span<const uint64_t> row_indices) const noexcept {
        if (!view_.valid() || row_indices.empty()) {
            return false;
        }
        // In direct Win32 mode, avoid OS standby-cache bloat; callers use prefetch_batch_async().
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

    // Submits parallel asynchronous FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING reads
    // for all unique cache misses in row_indices. Call wait_prefetch_async() before read_row_ptr().
    void prefetch_batch_async(std::span<const uint64_t> row_indices) noexcept {
        if (!view_.valid() || row_indices.empty()) {
            return;
        }
        if (!view_.is_direct_io() || !async_slab_ || num_sets_ == 0u || async_slots_.empty()) {
            (void)prefetch_rows(row_indices);
            return;
        }

        const auto t_sub0 = std::chrono::steady_clock::now();
        if (async_pending_count_ > 0u) {
            wait_prefetch_async();
        }
        async_pending_count_ = 0u;

        for (uint64_t raw_idx : row_indices) {
            const uint64_t row_idx = raw_idx % view_.num_rows;

            if (cache_contains(row_idx)) {
                continue;
            }

            bool duplicate = false;
            for (size_t j = 0u; j < async_pending_count_; ++j) {
                if (async_slots_[j].row_idx == row_idx) {
                    duplicate = true;
                    break;
                }
            }
            if (duplicate) {
                continue;
            }

            if (async_pending_count_ >= async_slots_.size()) {
                break; // Overflow falls back cleanly to read_row_ptr()
            }

            AsyncSlot& slot = async_slots_[async_pending_count_];
            if (!slot.buf || !slot.ov.hEvent) {
                break;
            }

            const uint64_t off         = view_.file_offset + row_idx * view_.row_bytes;
            const uint64_t aligned_off = off & ~uint64_t(kSectorAlign - 1u);
            const size_t   head_pad    = static_cast<size_t>(off - aligned_off);
            const size_t   aligned_len = align_up(head_pad + view_.row_bytes, kSectorAlign);

            HANDLE ev          = slot.ov.hEvent;
            slot.ov            = OVERLAPPED{};
            slot.ov.hEvent     = ev;
            slot.ov.Offset     = static_cast<DWORD>(aligned_off & 0xFFFFFFFFull);
            slot.ov.OffsetHigh = static_cast<DWORD>(aligned_off >> 32);
            ResetEvent(ev);

            slot.row_idx     = row_idx;
            slot.aligned_off = aligned_off;
            slot.head_pad    = head_pad;
            slot.need_bytes  = head_pad + view_.row_bytes;
            slot.aligned_len = aligned_len;
            slot.sync_bytes  = 0u;
            slot.last_err    = 0u;
            slot.pending     = false;
            slot.io_ok       = false;

            DWORD got = 0u;
            const BOOL ok = ReadFile(
                view_.direct_file,
                slot.buf,
                static_cast<DWORD>(aligned_len),
                &got,
                &slot.ov
            );
            if (ok) {
                slot.io_ok      = true;
                slot.sync_bytes = got;
                ++async_sync_complete_;
            } else {
                const DWORD err = GetLastError();
                if (err == ERROR_IO_PENDING) {
                    slot.pending = true;
                    ++async_pending_io_;
                } else {
                    slot.last_err = err;
                }
            }
            ++async_queued_;
            ++async_pending_count_;
        }
        const auto t_sub1 = std::chrono::steady_clock::now();
        async_submit_ms_ += std::chrono::duration<double, std::milli>(t_sub1 - t_sub0).count();
    }

    // Waits in parallel for all pending OVERLAPPED batch reads and populates the 256 MiB 8-way LRU cache.
    void wait_prefetch_async() noexcept {
        if (async_pending_count_ == 0u) {
            return;
        }
        const auto t_wt0 = std::chrono::steady_clock::now();

        // Wait in chunks of MAXIMUM_WAIT_OBJECTS (64)
        std::array<HANDLE, MAXIMUM_WAIT_OBJECTS> wait_handles{};
        DWORD wait_count = 0u;
        for (size_t i = 0u; i < async_pending_count_; ++i) {
            if (async_slots_[i].pending && async_slots_[i].ov.hEvent) {
                wait_handles[wait_count++] = async_slots_[i].ov.hEvent;
                if (wait_count == MAXIMUM_WAIT_OBJECTS) {
                    WaitForMultipleObjects(wait_count, wait_handles.data(), TRUE, INFINITE);
                    wait_count = 0u;
                }
            }
        }
        if (wait_count > 0u) {
            WaitForMultipleObjects(wait_count, wait_handles.data(), TRUE, INFINITE);
        }

        for (size_t i = 0u; i < async_pending_count_; ++i) {
            AsyncSlot& slot = async_slots_[i];
            DWORD got_bytes = slot.sync_bytes;
            DWORD last_err  = slot.last_err;
            bool  ok        = slot.io_ok;

            if (slot.pending) {
                got_bytes = 0u;
                if (GetOverlappedResult(view_.direct_file, &slot.ov, &got_bytes, TRUE)) {
                    ok = true;
                } else {
                    ok       = false;
                    last_err = GetLastError();
                }
            }

            if (ok && got_bytes >= slot.need_bytes) {
                insert_row_into_cache(slot.row_idx, slot.buf + slot.head_pad);
                ++misses_;
            } else {
                ++read_errors_;
                if (read_errors_ <= 5u || (read_errors_ & 255u) == 0u) {
                    std::fprintf(stderr,
                                 "[PLE ERROR] Async OVERLAPPED ReadFile failed for row=%llu (off=%llu len=%zu got=%lu err=%lu, total_errs=%llu)\n",
                                 static_cast<unsigned long long>(slot.row_idx),
                                 static_cast<unsigned long long>(slot.aligned_off),
                                 slot.aligned_len,
                                 static_cast<unsigned long>(got_bytes),
                                 static_cast<unsigned long>(last_err),
                                 static_cast<unsigned long long>(read_errors_));
                }
            }

            slot.pending = false;
            slot.io_ok   = false;
        }
        async_pending_count_ = 0u;
        const auto t_wt1 = std::chrono::steady_clock::now();
        async_wait_ms_ += std::chrono::duration<double, std::milli>(t_wt1 - t_wt0).count();
    }

    // Reads a quantized row via the 256 MiB 8-way LRU cache (direct Win32 OVERLAPPED) or mmap fallback.
    [[nodiscard]] const uint8_t* read_row_ptr(uint64_t row_index) noexcept {
        if (!view_.valid()) {
            return nullptr;
        }
        const uint64_t row_idx = row_index % view_.num_rows;

        if (!view_.is_direct_io() || !bounce_buf_ || !sync_event_ || num_sets_ == 0u) {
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

        // Miss: synchronous OVERLAPPED fallback (mandatory when handle uses FILE_FLAG_OVERLAPPED)
        ++misses_;
        ++fallback_sync_misses_;
        const uint64_t off         = view_.file_offset + row_idx * view_.row_bytes;
        const uint64_t aligned_off = off & ~uint64_t(kSectorAlign - 1u);
        const size_t   head_pad    = static_cast<size_t>(off - aligned_off);
        const size_t   aligned_len = align_up(head_pad + view_.row_bytes, kSectorAlign);
        const size_t   need_bytes  = head_pad + view_.row_bytes;

        bool  read_ok    = false;
        DWORD read_bytes = 0u;
        DWORD last_err   = 0u;

        for (int attempt = 0; attempt < 2; ++attempt) {
            OVERLAPPED ov{};
            ov.Offset     = static_cast<DWORD>(aligned_off & 0xFFFFFFFFull);
            ov.OffsetHigh = static_cast<DWORD>(aligned_off >> 32);
            ov.hEvent     = sync_event_;
            ResetEvent(sync_event_);
            read_bytes = 0u;

            BOOL ok = ReadFile(view_.direct_file, bounce_buf_, static_cast<DWORD>(aligned_len), &read_bytes, &ov);
            if (!ok) {
                last_err = GetLastError();
                if (last_err == ERROR_IO_PENDING) {
                    ok = GetOverlappedResult(view_.direct_file, &ov, &read_bytes, TRUE);
                    if (!ok) {
                        last_err = GetLastError();
                    }
                }
            }
            // Accept valid EOF short-reads as long as read_bytes covers head_pad + row_bytes.
            if (ok && read_bytes >= need_bytes) {
                read_ok = true;
                break;
            }
            if (ok) {
                last_err = GetLastError();
            }
        }

        if (!read_ok) {
            ++read_errors_;
            if (read_errors_ <= 5u || (read_errors_ & 255u) == 0u) {
                std::fprintf(stderr,
                             "[PLE ERROR] Direct ReadFile failed for row=%llu (off=%llu len=%zu got=%lu err=%lu, total_errs=%llu)\n",
                             static_cast<unsigned long long>(row_idx),
                             static_cast<unsigned long long>(aligned_off),
                             aligned_len,
                             static_cast<unsigned long>(read_bytes),
                             static_cast<unsigned long>(last_err),
                             static_cast<unsigned long long>(read_errors_));
            }
            // Do NOT touch cache ways on failure.
            return view_.base_ptr ? (view_.base_ptr + static_cast<size_t>(row_idx) * view_.row_bytes) : nullptr;
        }

        return insert_row_into_cache(row_idx, bounce_buf_ + head_pad);
    }

    [[nodiscard]] const uint8_t* row_ptr(uint64_t row_index) noexcept {
        return read_row_ptr(row_index);
    }

private:
    struct AsyncSlot {
        OVERLAPPED ov{};
        uint8_t*   buf         = nullptr;
        uint64_t   row_idx     = 0;
        uint64_t   aligned_off = 0;
        size_t     head_pad    = 0;
        size_t     need_bytes  = 0;
        size_t     aligned_len = 0;
        DWORD      sync_bytes  = 0;
        DWORD      last_err    = 0;
        bool       pending     = false;
        bool       io_ok       = false;
    };

    static inline size_t align_up(size_t value, size_t alignment) noexcept {
        return (value + alignment - 1u) & ~(alignment - 1u);
    }

    [[nodiscard]] bool cache_contains(uint64_t row_idx) const noexcept {
        const size_t set_idx = static_cast<size_t>((row_idx ^ (row_idx >> 13)) & set_mask_);
        const size_t base    = set_idx * kWays;
        for (size_t w = 0u; w < kWays; ++w) {
            if (tags_[base + w] == row_idx) {
                return true;
            }
        }
        return false;
    }

    uint8_t* insert_row_into_cache(uint64_t row_idx, const uint8_t* src_row) noexcept {
        const size_t set_idx = static_cast<size_t>((row_idx ^ (row_idx >> 13)) & set_mask_);
        const size_t base    = set_idx * kWays;

        for (size_t w = 0u; w < kWays; ++w) {
            if (tags_[base + w] == row_idx) {
                last_use_[base + w] = ++clock_;
                return data_slab_.data() + (base + w) * view_.row_bytes;
            }
        }

        size_t   victim   = 0u;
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

        uint8_t* dst = data_slab_.data() + (base + victim) * view_.row_bytes;
        std::memcpy(dst, src_row, view_.row_bytes);
        tags_[base + victim]     = row_idx;
        last_use_[base + victim] = ++clock_;
        return dst;
    }

    void free_bounce() noexcept {
        if (async_pending_count_ > 0u) {
            wait_prefetch_async();
        }
        for (auto& slot : async_slots_) {
            if (slot.ov.hEvent) {
                CloseHandle(slot.ov.hEvent);
                slot.ov.hEvent = nullptr;
            }
        }
        async_slots_.clear();
        if (async_slab_) {
            _aligned_free(async_slab_);
            async_slab_        = nullptr;
            async_slab_bytes_  = 0;
            slot_stride_bytes_ = 0;
        }
        if (sync_event_) {
            CloseHandle(sync_event_);
            sync_event_ = nullptr;
        }
        if (bounce_buf_) {
            _aligned_free(bounce_buf_);
            bounce_buf_   = nullptr;
            bounce_bytes_ = 0;
        }
    }

    NgramTableView         view_{};
    HANDLE                 process_             = nullptr;
    size_t                 num_sets_            = 0;
    size_t                 set_mask_            = 0;
    std::vector<uint64_t>  tags_;
    std::vector<uint64_t>  last_use_;
    std::vector<uint8_t>   data_slab_;
    uint8_t*               bounce_buf_          = nullptr;
    size_t                 bounce_bytes_        = 0;
    HANDLE                 sync_event_          = nullptr;
    uint8_t*               async_slab_          = nullptr;
    size_t                 async_slab_bytes_    = 0;
    size_t                 slot_stride_bytes_   = 0;
    size_t                 async_pending_count_ = 0;
    std::vector<AsyncSlot> async_slots_;
    uint64_t               clock_               = 0;
    uint64_t               hits_                 = 0;
    uint64_t               misses_               = 0;
    uint64_t               read_errors_          = 0;
    uint64_t               async_queued_         = 0;
    uint64_t               async_sync_complete_  = 0;
    uint64_t               async_pending_io_     = 0;
    uint64_t               fallback_sync_misses_ = 0;
    double                 async_submit_ms_      = 0.0;
    double                 async_wait_ms_        = 0.0;
};

} // namespace qwen4
