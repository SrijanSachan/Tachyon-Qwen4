#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace qwen4 {

// Zero-cost online N-gram suffix matcher (4-gram preferred, 3-gram fallback).
// Proposes up to max_k continuation tokens in < 1 us whenever the trailing
// context repeats an earlier span in the prompt or generated history
// (code edits, boilerplate, or <think>-to-answer echoes).
class SuffixMatcher {
public:
    static constexpr size_t kTableBits = 16;
    static constexpr size_t kTableSize = size_t(1) << kTableBits;
    static constexpr size_t kTableMask = kTableSize - 1;

    SuffixMatcher() {
        history_.reserve(8192);
        reset();
    }

    void reset() noexcept {
        history_.clear();
        table3_.fill(0u);
        table4_.fill(0u);
    }

    void ingest(int32_t token_id) {
        history_.push_back(token_id);
        const size_t n = history_.size();
        // Once token at index (n - 1) is appended, the n-gram ending at (n - 2)
        // has a known continuation token at (n - 1). Store 1-based index (end + 1).
        if (n >= 4) {
            const size_t end = n - 2;
            const uint32_t h3 = hash3(history_[end - 2], history_[end - 1], history_[end]);
            table3_[h3 & kTableMask] = static_cast<uint32_t>(end + 1);
        }
        if (n >= 5) {
            const size_t end = n - 2;
            const uint32_t h4 = hash4(history_[end - 3], history_[end - 2], history_[end - 1], history_[end]);
            table4_[h4 & kTableMask] = static_cast<uint32_t>(end + 1);
        }
    }

    void ingest_batch(const int32_t* tokens, size_t count) {
        for (size_t i = 0; i < count; ++i) {
            ingest(tokens[i]);
        }
    }

    // Attempts to propose up to max_k draft tokens following history_.back().
    // Returns the number of tokens written to out_drafts (0 on miss).
    [[nodiscard]] uint32_t propose(int32_t* out_drafts, uint32_t max_k) const noexcept {
        const size_t n = history_.size();
        if (max_k == 0 || n < 4) {
            return 0;
        }

        const size_t tail = n - 1;

        // 1. Prefer exact 4-gram match (highest precision)
        if (n >= 5) {
            const uint32_t h4    = hash4(history_[tail - 3], history_[tail - 2], history_[tail - 1], history_[tail]);
            const uint32_t entry = table4_[h4 & kTableMask];
            if (entry != 0) {
                const size_t pos = static_cast<size_t>(entry - 1);
                if (pos >= 3 && pos < tail &&
                    history_[pos]     == history_[tail] &&
                    history_[pos - 1] == history_[tail - 1] &&
                    history_[pos - 2] == history_[tail - 2] &&
                    history_[pos - 3] == history_[tail - 3]) {
                    return copy_continuation(pos, tail, out_drafts, max_k);
                }
            }
        }

        // 2. Fallback to exact 3-gram match
        {
            const uint32_t h3    = hash3(history_[tail - 2], history_[tail - 1], history_[tail]);
            const uint32_t entry = table3_[h3 & kTableMask];
            if (entry != 0) {
                const size_t pos = static_cast<size_t>(entry - 1);
                if (pos >= 2 && pos < tail &&
                    history_[pos]     == history_[tail] &&
                    history_[pos - 1] == history_[tail - 1] &&
                    history_[pos - 2] == history_[tail - 2]) {
                    return copy_continuation(pos, tail, out_drafts, max_k);
                }
            }
        }

        return 0;
    }

    [[nodiscard]] size_t size() const noexcept { return history_.size(); }

private:
    static inline uint32_t mix32(uint32_t x) noexcept {
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        x *= 0x846ca68bu;
        x ^= x >> 16;
        return x;
    }

    static inline uint32_t hash3(int32_t a, int32_t b, int32_t c) noexcept {
        uint32_t h = mix32(static_cast<uint32_t>(a) ^ 0x9e3779b9u);
        h = mix32(h ^ (static_cast<uint32_t>(b) * 0x85ebca6bu));
        h = mix32(h ^ (static_cast<uint32_t>(c) * 0xc2b2ae35u));
        return h;
    }

    static inline uint32_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) noexcept {
        uint32_t h = hash3(a, b, c);
        return mix32(h ^ (static_cast<uint32_t>(d) * 0x27d4eb2fu));
    }

    uint32_t copy_continuation(size_t match_pos, size_t tail, int32_t* out_drafts, uint32_t max_k) const noexcept {
        const size_t   avail = tail - match_pos;
        const uint32_t take  = static_cast<uint32_t>(std::min<size_t>(max_k, avail));
        for (uint32_t i = 0; i < take; ++i) {
            out_drafts[i] = history_[match_pos + 1 + i];
        }
        return take;
    }

    std::vector<int32_t>            history_;
    std::array<uint32_t, kTableSize> table3_{};
    std::array<uint32_t, kTableSize> table4_{};
};

} // namespace qwen4