#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <windows.h>
#include <memoryapi.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

#include <ggml.h>

namespace qwen4 {

struct NgramTableView {
    const uint8_t* base_ptr   = nullptr; // Mapped Tier-3 NVMe pointer to tensor start
    uint64_t       num_rows   = 0;       // Total rows in the 20.5B PLE/N-gram table
    size_t         row_bytes  = 0;       // Byte stride per quantized row
    size_t         total_bytes = 0;      // Total tensor size in bytes
    ggml_type      dtype      = GGML_TYPE_COUNT;

    [[nodiscard]] bool valid() const noexcept {
        return base_ptr != nullptr && num_rows > 0 && row_bytes > 0;
    }
};

class NgramPrefetcher {
public:
    static constexpr size_t kMaxPrefetchRows = 32; // Layer 2 reads 16 rows/token; extra headroom for MTP draft=2

    NgramPrefetcher() noexcept = default;

    explicit NgramPrefetcher(NgramTableView view) noexcept
        : view_(view), process_(GetCurrentProcess()) {}

    void reset(NgramTableView view) noexcept {
        view_    = view;
        process_ = GetCurrentProcess();
    }

    [[nodiscard]] bool valid() const noexcept {
        return view_.valid();
    }

    [[nodiscard]] const NgramTableView& view() const noexcept {
        return view_;
    }

    // Issue async OS NVMe prefetch for up to kMaxPrefetchRows hashed row indices.
    // Call immediately after tokenization so SSD latency hides behind Layers 0 and 1.
    bool prefetch_rows(std::span<const uint64_t> row_indices) const noexcept {
        if (!view_.valid() || row_indices.empty()) {
            return false;
        }

        std::array<WIN32_MEMORY_RANGE_ENTRY, kMaxPrefetchRows> entries{};
        size_t count = 0;

        for (uint64_t idx : row_indices) {
            if (count >= kMaxPrefetchRows) {
                break;
            }
            const uint64_t clamped = idx % view_.num_rows;
            const size_t   offset  = static_cast<size_t>(clamped) * view_.row_bytes;
            if (offset + view_.row_bytes > view_.total_bytes) {
                continue;
            }
            entries[count].VirtualAddress = const_cast<uint8_t*>(view_.base_ptr + offset);
            entries[count].NumberOfBytes  = view_.row_bytes;
            ++count;
        }

        if (count == 0) {
            return false;
        }

        return PrefetchVirtualMemory(
            process_,
            static_cast<ULONG_PTR>(count),
            entries.data(),
            0
        ) != FALSE;
    }

    // Convenience overload for the standard 16-row Layer-2 PLE lookup.
    bool prefetch_16(const std::array<uint64_t, 16>& row_indices) const noexcept {
        return prefetch_rows(std::span<const uint64_t>(row_indices.data(), row_indices.size()));
    }

    // Direct pointer to a quantized row inside the NVMe memory-mapped view.
    [[nodiscard]] const uint8_t* row_ptr(uint64_t row_index) const noexcept {
        if (!view_.valid()) {
            return nullptr;
        }
        const uint64_t clamped = row_index % view_.num_rows;
        return view_.base_ptr + static_cast<size_t>(clamped) * view_.row_bytes;
    }

private:
    NgramTableView view_{};
    HANDLE         process_ = nullptr;
};

} // namespace qwen4