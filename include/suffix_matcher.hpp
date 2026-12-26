#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace qwen4 {

// Phase B: Zero-allocation longest-match backward-extending suffix matcher
// with 8-entry circular hash rings and SFX_MIN confidence gating.
class SuffixMatcher {
public:
    static constexpr size_t   kTableSize = 32768u;
    static constexpr size_t   kTableMask = kTableSize - 1u;
    static constexpr uint32_t kRingCap   = 8u;
    static constexpr uint32_t kMaxCheck  = 32u;

    struct Bucket {
        uint32_t pos[kRingCap]{};
        uint8_t  count  = 0u;
        uint8_t  cursor = 0u;
    };

    SuffixMatcher()
        : table_(kTableSize) {
        history_.reserve(16384u);
    }

    void reset() noexcept {
        history_.clear();
        for (auto& b : table_) {
            b.count  = 0u;
            b.cursor = 0u;
        }
    }

    void ingest(int32_t token_id) {
        history_.push_back(token_id);
        const size_t n = history_.size();
        if (n >= 3u) {
            const uint32_t end = static_cast<uint32_t>(n - 1u);
            const uint32_t h3  = hash3(history_[n - 3u], history_[n - 2u], history_[n - 1u]);
            Bucket& b          = table_[h3 & kTableMask];
            b.pos[b.cursor]    = end;
            b.cursor           = static_cast<uint8_t>((b.cursor + 1u) & (kRingCap - 1u));
            if (b.count < kRingCap) {
                ++b.count;
            }
        }
    }

    void ingest_batch(const int32_t* tokens, size_t count) {
        for (size_t i = 0; i < count; ++i) {
            ingest(tokens[i]);
        }
    }

    // Attempts to propose up to max_k draft tokens following history_.back().
    // Returns the number of tokens written to out_drafts (0 on miss or low confidence).
    [[nodiscard]] uint32_t propose(int32_t* out_drafts, uint32_t max_k,
                                   uint32_t min_match = 3u) const noexcept {
        const size_t n = history_.size();
        if (max_k == 0u || n < 4u) {
            return 0u;
        }

        const size_t   tail = n - 1u;
        const uint32_t h3   = hash3(history_[tail - 2u], history_[tail - 1u], history_[tail]);
        const Bucket&  b    = table_[h3 & kTableMask];

        uint32_t best_match_len = 0u;
        size_t   best_end       = 0u;
        uint32_t exact3_count   = 0u;
        int32_t  first_next3    = 0;
        bool     all_agree3     = true;

        for (uint8_t ri = 0u; ri < b.count; ++ri) {
            const size_t cand_end = static_cast<size_t>(b.pos[ri]);
            if (cand_end < 2u || cand_end >= tail) {
                continue;
            }
            if (history_[cand_end]      != history_[tail] ||
                history_[cand_end - 1u] != history_[tail - 1u] ||
                history_[cand_end - 2u] != history_[tail - 2u]) {
                continue;
            }

            const int32_t next_tok = history_[cand_end + 1u];
            if (exact3_count == 0u) {
                first_next3 = next_tok;
            } else if (next_tok != first_next3) {
                all_agree3 = false;
            }
            ++exact3_count;

            uint32_t match_len = 3u;
            const uint32_t max_ext = static_cast<uint32_t>(std::min<size_t>(
                kMaxCheck, std::min<size_t>(cand_end + 1u, n)
            ));
            while (match_len < max_ext &&
                   history_[cand_end - match_len] == history_[tail - match_len]) {
                ++match_len;
            }

            if (match_len > best_match_len ||
                (match_len == best_match_len && cand_end > best_end)) {
                best_match_len = match_len;
                best_end       = cand_end;
            }
        }

        if (best_match_len == 0u || best_match_len < min_match) {
            return 0u;
        }

        const uint32_t avail = std::min<uint32_t>(max_k, static_cast<uint32_t>(tail - best_end));
        uint32_t drafted = 0u;
        if (best_match_len >= 5u) {
            drafted = avail;
        } else if (best_match_len == 4u) {
            drafted = std::min<uint32_t>(avail, 2u);
        } else if (best_match_len == 3u) {
            drafted = (avail >= 1u && all_agree3) ? 1u : 0u;
        }

        for (uint32_t i = 0u; i < drafted; ++i) {
            out_drafts[i] = history_[best_end + 1u + i];
        }
        return drafted;
    }

    [[nodiscard]] size_t size() const noexcept { return history_.size(); }

    static bool self_test() {
        SuffixMatcher sm;
        int32_t out[3]{};

        // A short repeated fragment should defer to the learned block drafter
        // when a stronger suffix match is required.
        const int32_t repeat[] = {1,2,3,4,5,6,7,8,9,1,2,3,4,5,6,7,8};
        sm.ingest_batch(repeat, 16);
        if (sm.propose(out, 3u, 8u) != 0u) return false;
        sm.ingest(8);
        if (sm.propose(out, 3u, 8u) != 3u || out[0] != 9) return false;
        sm.reset();

        // 1. Conflicting 3-gram continuation -> gated to 0
        const int32_t s1[] = {1, 2, 3, 10, 99, 1, 2, 3, 20, 1, 2, 3};
        sm.ingest_batch(s1, sizeof(s1) / sizeof(s1[0]));
        if (sm.propose(out, 3u) != 0u) return false;

        // 2. Unanimous 3-gram continuation -> drafts exactly 1
        sm.reset();
        const int32_t s2[] = {1, 2, 3, 42, 99, 1, 2, 3};
        sm.ingest_batch(s2, sizeof(s2) / sizeof(s2[0]));
        if (sm.propose(out, 3u) != 1u || out[0] != 42) return false;

        // 3. Longer match (5 tokens) beats more recent shorter match (4 tokens)
        sm.reset();
        const int32_t s3[] = {7, 8, 9, 10, 11, 50, 51, 52, 99, 8, 9, 10, 11, 60, 61, 62, 7, 8, 9, 10, 11};
        sm.ingest_batch(s3, sizeof(s3) / sizeof(s3[0]));
        if (sm.propose(out, 3u) != 3u || out[0] != 50 || out[1] != 51 || out[2] != 52) return false;

        // 4. 4-gram match caps at 2 tokens
        sm.reset();
        const int32_t s4[] = {100, 101, 102, 103, 70, 71, 72, 99, 100, 101, 102, 103};
        sm.ingest_batch(s4, sizeof(s4) / sizeof(s4[0]));
        if (sm.propose(out, 3u) != 2u || out[0] != 70 || out[1] != 71) return false;

        return true;
    }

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

    std::vector<int32_t> history_;
    std::vector<Bucket>  table_;
};

} // namespace qwen4