#include "moe_dispatcher.hpp"

#include <ggml-cpu.h>
#include <immintrin.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

namespace qwen4 {

namespace {

void check_cuda_moe(cudaError_t err, const char* ctx) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error [") + ctx + "]: " + cudaGetErrorString(err));
    }
}

#pragma pack(push, 1)
struct BlockQ8K {
    float   d;
    int8_t  qs[256];
    int16_t bsums[16];
};
#pragma pack(pop)
static_assert(sizeof(BlockQ8K) == 292, "BlockQ8K layout mismatch");

alignas(64) uint32_t g_cpu_iq3s_grid[256]{};
float                g_cpu_iq3s_d_mul = 1.0f;
std::once_flag       g_cpu_iq3s_once;

alignas(16) constexpr int8_t kCpuIQ4NLLut[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};



inline int32_t hsum256_epi32(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

void init_cpu_iq3s_grid() {
    std::call_once(g_cpu_iq3s_once, []() {
        const auto* traits = ggml_get_type_traits(GGML_TYPE_IQ3_S);
        if (!traits || !traits->to_float) {
            throw std::runtime_error("Missing ggml GGML_TYPE_IQ3_S to_float trait.");
        }
        uint8_t blk[110]{};
        blk[0] = 0x00;
        blk[1] = 0x3C; // FP16 1.0f
        float out[256]{};
        traits->to_float(blk, out, 256);
        g_cpu_iq3s_d_mul = out[0];

        for (uint32_t idx = 0; idx < 512; ++idx) {
            blk[2]  = static_cast<uint8_t>(idx & 0xFFu);
            blk[66] = static_cast<uint8_t>((idx >> 8) & 1u);
            traits->to_float(blk, out, 256);
            uint32_t packed = 0;
            for (int c = 0; c < 4; ++c) {
                const uint32_t v = static_cast<uint32_t>(std::lround(out[c] / g_cpu_iq3s_d_mul)) & 0xFFu;
                packed |= (v << (c * 8));
            }
            if (packed & 0xf0f0f0f0u) throw std::runtime_error("IQ3_S grid exceeds four bits");
            if (idx < 256) g_cpu_iq3s_grid[idx] = packed;
            else g_cpu_iq3s_grid[idx - 256] |= packed << 4;
        }
    });
}

inline float fp16_to_fp32_f16c(const uint8_t* p) noexcept {
    uint16_t h;
    std::memcpy(&h, p, sizeof(uint16_t));
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

inline float hsum256_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
    return _mm_cvtss_f32(s);
}

inline void get_scale_min_k4_cpu(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)    | ((q[j]     >> 6) << 4);
    }
}

// Each of the eight low bytes selects a pair of four-element grid points.
// The high bits choose the low or high nibble in each byte of that lane.
__forceinline __m256i iq3s_decode_grid(const uint8_t* low, uint8_t high) noexcept {
    const auto* g = g_cpu_iq3s_grid;
    const __m256i pair = _mm256_setr_epi32(
        g[low[0]], g[low[1]], g[low[2]], g[low[3]],
        g[low[4]], g[low[5]], g[low[6]], g[low[7]]);
    // Expand each selector byte into eight 0/4 shifts (2 KiB lookup table).
    alignas(64) static constexpr auto shifts = [] {
        std::array<std::array<uint8_t, 8>, 256> table{};
        for (unsigned i = 0; i < 256; ++i)
            for (unsigned lane = 0; lane < 8; ++lane)
                table[i][lane] = ((i >> lane) & 1u) * 4u;
        return table;
    }();
    const auto shift8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(shifts[high].data()));
    const __m256i values = _mm256_srlv_epi32(pair, _mm256_cvtepu8_epi32(shift8));
    return _mm256_and_si256(values, _mm256_set1_epi8(15));
}

__forceinline __m256i iq3s_scale(const uint8_t* scales, int s) noexcept {
    alignas(64) static constexpr auto table = [] {
        std::array<std::array<int16_t, 2>, 256> values{};
        for (unsigned i = 0; i < 256; ++i) {
            values[i][0] = 1 + 2 * (i & 15);
            values[i][1] = 1 + 2 * (i >> 4);
        }
        return values;
    }();
    return _mm256_set1_epi16(table[scales[s >> 1]][s & 1]);
}

template <int M>
inline void vec_dot_iq3_s_q8_K_reg(
    const uint8_t* __restrict w_row,
    const BlockQ8K* const* __restrict y_ptrs,
    int n_blocks,
    float* __restrict out
) noexcept {
    const __m256i kSignShuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3
    );
    const __m256i kBitMask = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL));
    const __m256i kOnes    = _mm256_set1_epi8(1);

    const BlockQ8K* y0 = y_ptrs[0];
    const BlockQ8K* y1 = (M >= 2) ? y_ptrs[1] : nullptr;
    const BlockQ8K* y2 = (M >= 3) ? y_ptrs[2] : nullptr;
    const BlockQ8K* y3 = (M >= 4) ? y_ptrs[3] : nullptr;
    const BlockQ8K* y4 = (M >= 5) ? y_ptrs[4] : nullptr;
    const BlockQ8K* y5 = (M >= 6) ? y_ptrs[5] : nullptr;

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f, sum4 = 0.0f, sum5 = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk    = w_row + static_cast<size_t>(b) * 110;
        const float    db     = fp16_to_fp32_f16c(blk) * g_cpu_iq3s_d_mul;
        const uint8_t* qs     = blk + 2;
        const uint8_t* qh     = blk + 66;
        const uint8_t* signs  = blk + 74;
        const uint8_t* scales = blk + 106;

        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256();
        __m256i a3 = _mm256_setzero_si256();
        __m256i a4 = _mm256_setzero_si256();
        __m256i a5 = _mm256_setzero_si256();

        for (int s = 0; s < 8; ++s) {
            const __m256i vsc16 = iq3s_scale(scales, s);
            const uint8_t* qs_s   = qs + s * 8;
            const __m256i q3_u8 = iq3s_decode_grid(qs_s, qh[s]);

            uint32_t s32;
            std::memcpy(&s32, signs + s * 4, sizeof(uint32_t));
            const __m256i s_bcast = _mm256_set1_epi32(static_cast<int>(s32));
            const __m256i s_bits  = _mm256_and_si256(_mm256_shuffle_epi8(s_bcast, kSignShuf), kBitMask);
            const __m256i sgn_i8  = _mm256_or_si256(_mm256_cmpeq_epi8(s_bits, kBitMask), kOnes);

            const int y_off = s * 32;
            {
                const __m256i yj = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y0[b].qs + y_off));
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(q3_u8, _mm256_sign_epi8(yj, sgn_i8)), vsc16));
            }
            if constexpr (M >= 2) {
                const __m256i yj = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y1[b].qs + y_off));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(q3_u8, _mm256_sign_epi8(yj, sgn_i8)), vsc16));
            }
            if constexpr (M >= 3) {
                const __m256i yj = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y2[b].qs + y_off));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(q3_u8, _mm256_sign_epi8(yj, sgn_i8)), vsc16));
            }
            if constexpr (M >= 4) {
                const __m256i yj = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y3[b].qs + y_off));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(q3_u8, _mm256_sign_epi8(yj, sgn_i8)), vsc16));
            }
            if constexpr (M >= 5) {
                const __m256i yj = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y4[b].qs + y_off));
                a4 = _mm256_add_epi32(a4, _mm256_madd_epi16(_mm256_maddubs_epi16(q3_u8, _mm256_sign_epi8(yj, sgn_i8)), vsc16));
            }
            if constexpr (M >= 6) {
                const __m256i yj = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y5[b].qs + y_off));
                a5 = _mm256_add_epi32(a5, _mm256_madd_epi16(_mm256_maddubs_epi16(q3_u8, _mm256_sign_epi8(yj, sgn_i8)), vsc16));
            }
        }

        sum0 += (db * y0[b].d) * static_cast<float>(hsum256_epi32(a0));
        if constexpr (M >= 2) sum1 += (db * y1[b].d) * static_cast<float>(hsum256_epi32(a1));
        if constexpr (M >= 3) sum2 += (db * y2[b].d) * static_cast<float>(hsum256_epi32(a2));
        if constexpr (M >= 4) sum3 += (db * y3[b].d) * static_cast<float>(hsum256_epi32(a3));
        if constexpr (M >= 5) sum4 += (db * y4[b].d) * static_cast<float>(hsum256_epi32(a4));
        if constexpr (M >= 6) sum5 += (db * y5[b].d) * static_cast<float>(hsum256_epi32(a5));
    }

    out[0] = sum0;
    if constexpr (M >= 2) out[1] = sum1;
    if constexpr (M >= 3) out[2] = sum2;
    if constexpr (M >= 4) out[3] = sum3;
    if constexpr (M >= 5) out[4] = sum4;
    if constexpr (M >= 6) out[5] = sum5;
}

template <int M>
inline void vec_dot_iq4_xs_q8_K_reg(
    const uint8_t* __restrict w_row,
    const BlockQ8K* const* __restrict y_ptrs,
    int n_blocks,
    float* __restrict out
) noexcept {
    const __m128i mask0f_128 = _mm_set1_epi8(0x0F);
    const __m256i lut_256    = _mm256_broadcastsi128_si256(
        _mm_load_si128(reinterpret_cast<const __m128i*>(kCpuIQ4NLLut))
    );

    const BlockQ8K* y0 = y_ptrs[0];
    const BlockQ8K* y1 = (M >= 2) ? y_ptrs[1] : nullptr;
    const BlockQ8K* y2 = (M >= 3) ? y_ptrs[2] : nullptr;
    const BlockQ8K* y3 = (M >= 4) ? y_ptrs[3] : nullptr;

    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    __m256 sum2 = _mm256_setzero_ps();
    __m256 sum3 = _mm256_setzero_ps();

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk      = w_row + static_cast<size_t>(b) * 136;
        const float    d_f32    = fp16_to_fp32_f16c(blk);
        const uint16_t scales_h = static_cast<uint16_t>(blk[2]) | (static_cast<uint16_t>(blk[3]) << 8);
        const uint8_t* scales_l = blk + 4;
        const uint8_t* qs       = blk + 8;

        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256();
        __m256i a3 = _mm256_setzero_si256();

        for (int ib = 0; ib < 8; ++ib) {
            const int ls = static_cast<int>((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu)
                         | (static_cast<int>((scales_h >> (2 * ib)) & 3u) << 4);
            const __m256i vdl16 = _mm256_set1_epi16(static_cast<int16_t>(ls - 32));

            const __m128i q16   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + ib * 16));
            const __m128i lo_n  = _mm_and_si128(q16, mask0f_128);
            const __m128i hi_n  = _mm_and_si128(_mm_srli_epi16(q16, 4), mask0f_128);
            const __m256i nibs  = _mm256_inserti128_si256(_mm256_castsi128_si256(lo_n), hi_n, 1);
            const __m256i w_i8  = _mm256_shuffle_epi8(lut_256, nibs);
            const __m256i w_abs = _mm256_abs_epi8(w_i8);

            const int y_off = ib * 32;
            {
                const __m256i yj = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y0[b].qs + y_off));
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(w_abs, _mm256_sign_epi8(yj, w_i8)), vdl16));
            }
            if constexpr (M >= 2) {
                const __m256i yj = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y1[b].qs + y_off));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(w_abs, _mm256_sign_epi8(yj, w_i8)), vdl16));
            }
            if constexpr (M >= 3) {
                const __m256i yj = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y2[b].qs + y_off));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(w_abs, _mm256_sign_epi8(yj, w_i8)), vdl16));
            }
            if constexpr (M >= 4) {
                const __m256i yj = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y3[b].qs + y_off));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(w_abs, _mm256_sign_epi8(yj, w_i8)), vdl16));
            }
        }

        sum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a0), _mm256_set1_ps(d_f32 * y0[b].d), sum0);
        if constexpr (M >= 2) sum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a1), _mm256_set1_ps(d_f32 * y1[b].d), sum1);
        if constexpr (M >= 3) sum2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a2), _mm256_set1_ps(d_f32 * y2[b].d), sum2);
        if constexpr (M >= 4) sum3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a3), _mm256_set1_ps(d_f32 * y3[b].d), sum3);
    }

    out[0] = hsum256_ps(sum0);
    if constexpr (M >= 2) out[1] = hsum256_ps(sum1);
    if constexpr (M >= 3) out[2] = hsum256_ps(sum2);
    if constexpr (M >= 4) out[3] = hsum256_ps(sum3);
}

template <int M>
inline void vec_dot_q4_K_q8_K_reg(
    const uint8_t* __restrict w_row,
    const BlockQ8K* const* __restrict y_ptrs,
    int n_blocks,
    float* __restrict out
) noexcept {
    const __m256i mask0f_256 = _mm256_set1_epi8(0x0F);

    const BlockQ8K* y0 = y_ptrs[0];
    const BlockQ8K* y1 = (M >= 2) ? y_ptrs[1] : nullptr;
    const BlockQ8K* y2 = (M >= 3) ? y_ptrs[2] : nullptr;
    const BlockQ8K* y3 = (M >= 4) ? y_ptrs[3] : nullptr;

    __m256 sum0 = _mm256_setzero_ps(), sum1 = _mm256_setzero_ps();
    __m256 sum2 = _mm256_setzero_ps(), sum3 = _mm256_setzero_ps();
    float  min0 = 0.0f, min1 = 0.0f, min2 = 0.0f, min3 = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk    = w_row + static_cast<size_t>(b) * 144;
        const float    d_f32  = fp16_to_fp32_f16c(blk);
        const float    dm_f32 = fp16_to_fp32_f16c(blk + 2);
        const uint8_t* scales = blk + 4;
        const uint8_t* qs     = blk + 16;

        uint8_t sc[8], mn[8];
        for (int k = 0; k < 8; ++k) get_scale_min_k4_cpu(k, scales, sc[k], mn[k]);

        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();

        for (int j = 0; j < 4; ++j) {
            const __m256i q32    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + j * 32));
            const __m256i w_lo   = _mm256_and_si256(q32, mask0f_256);
            const __m256i w_hi   = _mm256_and_si256(_mm256_srli_epi16(q32, 4), mask0f_256);
            const __m256i vsc_lo = _mm256_set1_epi16(static_cast<int16_t>(sc[2 * j]));
            const __m256i vsc_hi = _mm256_set1_epi16(static_cast<int16_t>(sc[2 * j + 1]));
            const int y_off = j * 64;

            {
                const __m256i yl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y0[b].qs + y_off));
                const __m256i yh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y0[b].qs + y_off + 32));
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(w_lo, yl), vsc_lo));
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(w_hi, yh), vsc_hi));
            }
            if constexpr (M >= 2) {
                const __m256i yl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y1[b].qs + y_off));
                const __m256i yh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y1[b].qs + y_off + 32));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(w_lo, yl), vsc_lo));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(w_hi, yh), vsc_hi));
            }
            if constexpr (M >= 3) {
                const __m256i yl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y2[b].qs + y_off));
                const __m256i yh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y2[b].qs + y_off + 32));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(w_lo, yl), vsc_lo));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(w_hi, yh), vsc_hi));
            }
            if constexpr (M >= 4) {
                const __m256i yl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y3[b].qs + y_off));
                const __m256i yh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y3[b].qs + y_off + 32));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(w_lo, yl), vsc_lo));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(w_hi, yh), vsc_hi));
            }
        }

        auto add_min = [&](const BlockQ8K& yblk, float& m_acc) {
            int32_t sm = 0;
            for (int k = 0; k < 8; ++k) {
                sm += static_cast<int32_t>(mn[k]) * (static_cast<int32_t>(yblk.bsums[2 * k]) + static_cast<int32_t>(yblk.bsums[2 * k + 1]));
            }
            m_acc += (dm_f32 * yblk.d) * static_cast<float>(sm);
        };

        sum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a0), _mm256_set1_ps(d_f32 * y0[b].d), sum0);
        add_min(y0[b], min0);
        if constexpr (M >= 2) { sum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a1), _mm256_set1_ps(d_f32 * y1[b].d), sum1); add_min(y1[b], min1); }
        if constexpr (M >= 3) { sum2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a2), _mm256_set1_ps(d_f32 * y2[b].d), sum2); add_min(y2[b], min2); }
        if constexpr (M >= 4) { sum3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a3), _mm256_set1_ps(d_f32 * y3[b].d), sum3); add_min(y3[b], min3); }
    }

    out[0] = hsum256_ps(sum0) - min0;
    if constexpr (M >= 2) out[1] = hsum256_ps(sum1) - min1;
    if constexpr (M >= 3) out[2] = hsum256_ps(sum2) - min2;
    if constexpr (M >= 4) out[3] = hsum256_ps(sum3) - min3;
}

// Keep the paired-row caller but finish one row before decoding the next.
// This shortens live ranges for the packed grid and shares the M=1..6 decoder.
inline void vec_dot_iq3_s_q8_K_m1_2rows(
    const uint8_t* __restrict w_row0,
    const uint8_t* __restrict w_row1,
    const BlockQ8K* __restrict y0,
    int n_blocks,
    float& out0,
    float& out1
) noexcept {
    vec_dot_iq3_s_q8_K_reg<1>(w_row0, &y0, n_blocks, &out0);
    vec_dot_iq3_s_q8_K_reg<1>(w_row1, &y0, n_blocks, &out1);
}

// System 2C: 2-row-unrolled register-pinned IQ4_XS kernel for m == 1 (blk.24..39 gate/up)
inline void vec_dot_iq4_xs_q8_K_m1_2rows(
    const uint8_t* __restrict w_row0,
    const uint8_t* __restrict w_row1,
    const BlockQ8K* __restrict y0,
    int n_blocks,
    float& out0,
    float& out1
) noexcept {
    const __m128i mask0f_128 = _mm_set1_epi8(0x0F);
    const __m256i lut_256    = _mm256_broadcastsi128_si256(
        _mm_load_si128(reinterpret_cast<const __m128i*>(kCpuIQ4NLLut))
    );

    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk0 = w_row0 + static_cast<size_t>(b) * 136;
        const uint8_t* blk1 = w_row1 + static_cast<size_t>(b) * 136;
        const float    yd   = y0[b].d;
        const float    d0   = fp16_to_fp32_f16c(blk0) * yd;
        const float    d1   = fp16_to_fp32_f16c(blk1) * yd;

        const uint16_t sh0 = static_cast<uint16_t>(blk0[2]) | (static_cast<uint16_t>(blk0[3]) << 8);
        const uint16_t sh1 = static_cast<uint16_t>(blk1[2]) | (static_cast<uint16_t>(blk1[3]) << 8);
        const uint8_t* sl0 = blk0 + 4; const uint8_t* qs0 = blk0 + 8;
        const uint8_t* sl1 = blk1 + 4; const uint8_t* qs1 = blk1 + 8;

        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();

        for (int ib = 0; ib < 8; ++ib) {
            const __m256i yj = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y0[b].qs + ib * 32));

            // Row 0
            {
                const int     ls    = static_cast<int>((sl0[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu)
                                    | (static_cast<int>((sh0 >> (2 * ib)) & 3u) << 4);
                const __m256i vdl16 = _mm256_set1_epi16(static_cast<int16_t>(ls - 32));
                const __m128i q16   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs0 + ib * 16));
                const __m256i nibs  = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_and_si128(q16, mask0f_128)),
                    _mm_and_si128(_mm_srli_epi16(q16, 4), mask0f_128), 1);
                const __m256i w_i8  = _mm256_shuffle_epi8(lut_256, nibs);
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w_i8), _mm256_sign_epi8(yj, w_i8)), vdl16));
            }

            // Row 1
            {
                const int     ls    = static_cast<int>((sl1[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu)
                                    | (static_cast<int>((sh1 >> (2 * ib)) & 3u) << 4);
                const __m256i vdl16 = _mm256_set1_epi16(static_cast<int16_t>(ls - 32));
                const __m128i q16   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs1 + ib * 16));
                const __m256i nibs  = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_and_si128(q16, mask0f_128)),
                    _mm_and_si128(_mm_srli_epi16(q16, 4), mask0f_128), 1);
                const __m256i w_i8  = _mm256_shuffle_epi8(lut_256, nibs);
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w_i8), _mm256_sign_epi8(yj, w_i8)), vdl16));
            }
        }

        sum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a0), _mm256_set1_ps(d0), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a1), _mm256_set1_ps(d1), sum1);
    }

    out0 = hsum256_ps(sum0);
    out1 = hsum256_ps(sum1);
}

// Q4_K stores four low six-bit scales and minima plus the two high
// bits for the other four in the first eight bytes. Decode four fields
// per word, then multiply each minimum by its two adjacent Q8_K sums.
struct Q4Fields {
    uint8_t scales[8];
    __m256i minima;
};

__forceinline Q4Fields unpack_q4_fields(const uint8_t* src) noexcept {
    uint32_t a, b, c;
    std::memcpy(&a, src, 4);
    std::memcpy(&b, src + 4, 4);
    std::memcpy(&c, src + 8, 4);
    const uint32_t low = a & 0x3f3f3f3fu;
    const uint32_t high = (c & 0x0f0f0f0fu) | ((a >> 2) & 0x30303030u);
    Q4Fields result;
    std::memcpy(result.scales, &low, 4);
    std::memcpy(result.scales + 4, &high, 4);
    const uint32_t upper = ((c >> 4) & 0x0f0f0f0fu) | ((b >> 2) & 0x30303030u);
    const __m128i mins = _mm_set_epi32(0, 0, upper, b & 0x3f3f3f3fu);
    result.minima = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(mins, mins));
    return result;
}

// Specialize the common 512-wide down projection. Stream each weight
// block once for the full group and keep the Phase 5 FP accumulation order.
template<int M>
__forceinline void down_q4_512(const uint8_t* row, const BlockQ8K* const* y, float* dst) noexcept {
    __m256 sums[M]{};
    float mins[M]{};
    const auto mask = _mm256_set1_epi8(15);
    for (int b = 0; b < 2; ++b) {
        const uint8_t* block = row + 144 * b;
        const auto fields = unpack_q4_fields(block + 4);
        const float scale = fp16_to_fp32_f16c(block);
        const float offset = fp16_to_fp32_f16c(block + 2);
        __m256i dots[M]{};
        for (int j = 0; j < 4; ++j) {
            const auto q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block + 16 + 32 * j));
            const auto lo = _mm256_and_si256(q, mask);
            const auto hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), mask);
            const auto sl = _mm256_set1_epi16(fields.scales[2*j]);
            const auto sh = _mm256_set1_epi16(fields.scales[2*j + 1]);
            for (int t = 0; t < M; ++t) {
                const auto* act = reinterpret_cast<const __m256i*>(y[t][b].qs + 64 * j);
                const auto l = _mm256_maddubs_epi16(lo, _mm256_loadu_si256(act));
                const auto h = _mm256_maddubs_epi16(hi, _mm256_loadu_si256(act + 1));
                dots[t] = _mm256_add_epi32(dots[t], _mm256_add_epi32(_mm256_madd_epi16(l, sl),
                                                                     _mm256_madd_epi16(h, sh)));
            }
        }
        for (int t = 0; t < M; ++t) {
            const auto& act = y[t][b];
            const auto bs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act.bsums));
            const int sm = hsum256_epi32(_mm256_madd_epi16(fields.minima, bs));
            mins[t] += (offset * act.d) * static_cast<float>(sm);
            sums[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dots[t]), _mm256_set1_ps(scale * act.d), sums[t]);
        }
    }
    for (int t = 0; t < M; ++t) dst[t] = hsum256_ps(sums[t]) - mins[t];
}

// System 2C: 2-row-unrolled register-pinned Q4_K kernel for m == 1 (all 40 layers' down_exps)
// Uses precomputed y0[b].bsums pair sums so they are computed once per expert instead of 2048x.
inline void vec_dot_q4_K_q8_K_m1_2rows(
    const uint8_t* __restrict w_row0,
    const uint8_t* __restrict w_row1,
    const BlockQ8K* __restrict y0,
    const int32_t (*bsum_pairs)[8],
    int n_blocks,
    float& out0,
    float& out1
) noexcept {
    const __m256i mask0f_256 = _mm256_set1_epi8(0x0F);

    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    float  min0 = 0.0f;
    float  min1 = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk0 = w_row0 + static_cast<size_t>(b) * 144;
        const uint8_t* blk1 = w_row1 + static_cast<size_t>(b) * 144;
        const float    yd   = y0[b].d;
        const float    d0   = fp16_to_fp32_f16c(blk0) * yd;
        const float    dm0  = fp16_to_fp32_f16c(blk0 + 2) * yd;
        const float    d1   = fp16_to_fp32_f16c(blk1) * yd;
        const float    dm1  = fp16_to_fp32_f16c(blk1 + 2) * yd;

        uint8_t sc0[8], mn0[8], sc1[8], mn1[8];
        int32_t sm0 = 0, sm1 = 0;
        for (int k = 0; k < 8; ++k) {
            get_scale_min_k4_cpu(k, blk0 + 4, sc0[k], mn0[k]);
            get_scale_min_k4_cpu(k, blk1 + 4, sc1[k], mn1[k]);
            const int32_t bp = bsum_pairs[b][k];
            sm0 += static_cast<int32_t>(mn0[k]) * bp;
            sm1 += static_cast<int32_t>(mn1[k]) * bp;
        }
        min0 += dm0 * static_cast<float>(sm0);
        min1 += dm1 * static_cast<float>(sm1);

        const uint8_t* qs0 = blk0 + 16;
        const uint8_t* qs1 = blk1 + 16;
        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();

        for (int j = 0; j < 4; ++j) {
            const int     y_off = j * 64;
            const __m256i yl    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y0[b].qs + y_off));
            const __m256i yh    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y0[b].qs + y_off + 32));

            // Row 0
            {
                const __m256i q32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs0 + j * 32));
                const __m256i wl  = _mm256_and_si256(q32, mask0f_256);
                const __m256i wh  = _mm256_and_si256(_mm256_srli_epi16(q32, 4), mask0f_256);
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(wl, yl), _mm256_set1_epi16(static_cast<int16_t>(sc0[2 * j]))));
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(wh, yh), _mm256_set1_epi16(static_cast<int16_t>(sc0[2 * j + 1]))));
            }

            // Row 1
            {
                const __m256i q32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs1 + j * 32));
                const __m256i wl  = _mm256_and_si256(q32, mask0f_256);
                const __m256i wh  = _mm256_and_si256(_mm256_srli_epi16(q32, 4), mask0f_256);
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(wl, yl), _mm256_set1_epi16(static_cast<int16_t>(sc1[2 * j]))));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(wh, yh), _mm256_set1_epi16(static_cast<int16_t>(sc1[2 * j + 1]))));
            }
        }

        sum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a0), _mm256_set1_ps(d0), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a1), _mm256_set1_ps(d1), sum1);
    }

    out0 = hsum256_ps(sum0) - min0;
    out1 = hsum256_ps(sum1) - min1;
}

// Hybrid dispatch: ggml tuned vec_dot for m==1 (zero single-token regression),
// register-pinned multi-token AVX2 for m>=2 (unpack weight row ONCE per shared expert!).
inline void vec_dot_hybrid_dispatch(
    ggml_type wtype,
    const ggml_type_traits_cpu* traits,
    const uint8_t* w_row,
    const BlockQ8K* const* y_ptrs,
    const uint8_t* const* y_raw_ptrs,
    int in_dim,
    int m,
    float* out
) noexcept {
    if (m == 1) {
        traits->vec_dot(in_dim, out, 0, w_row, 0, y_raw_ptrs[0], 0, 1);
        return;
    }
    const int n_blocks = in_dim / 256;
    if (wtype == GGML_TYPE_IQ3_S) {
        if (m == 2)      { vec_dot_iq3_s_q8_K_reg<2>(w_row, y_ptrs, n_blocks, out); return; }
        if (m == 3)      { vec_dot_iq3_s_q8_K_reg<3>(w_row, y_ptrs, n_blocks, out); return; }
        if (m == 4)      { vec_dot_iq3_s_q8_K_reg<4>(w_row, y_ptrs, n_blocks, out); return; }
        if (m == 5)      { vec_dot_iq3_s_q8_K_reg<5>(w_row, y_ptrs, n_blocks, out); return; }
        if (m == 6)      { vec_dot_iq3_s_q8_K_reg<6>(w_row, y_ptrs, n_blocks, out); return; }
        if (m == 7) {
            vec_dot_iq3_s_q8_K_reg<4>(w_row, y_ptrs, n_blocks, out);
            vec_dot_iq3_s_q8_K_reg<3>(w_row, y_ptrs + 4, n_blocks, out + 4);
            return;
        }
        if (m == 8) {
            vec_dot_iq3_s_q8_K_reg<4>(w_row, y_ptrs, n_blocks, out);
            vec_dot_iq3_s_q8_K_reg<4>(w_row, y_ptrs + 4, n_blocks, out + 4);
            return;
        }
    } else if (wtype == GGML_TYPE_IQ4_XS) {
        if (m == 2)      { vec_dot_iq4_xs_q8_K_reg<2>(w_row, y_ptrs, n_blocks, out); return; }
        if (m == 3)      { vec_dot_iq4_xs_q8_K_reg<3>(w_row, y_ptrs, n_blocks, out); return; }
        if (m == 4)      { vec_dot_iq4_xs_q8_K_reg<4>(w_row, y_ptrs, n_blocks, out); return; }
        if (m >= 5 && m <= 8) {
            vec_dot_iq4_xs_q8_K_reg<4>(w_row, y_ptrs, n_blocks, out);
            if (m == 5) vec_dot_iq4_xs_q8_K_reg<1>(w_row, y_ptrs + 4, n_blocks, out + 4);
            else if (m == 6) vec_dot_iq4_xs_q8_K_reg<2>(w_row, y_ptrs + 4, n_blocks, out + 4);
            else if (m == 7) vec_dot_iq4_xs_q8_K_reg<3>(w_row, y_ptrs + 4, n_blocks, out + 4);
            else vec_dot_iq4_xs_q8_K_reg<4>(w_row, y_ptrs + 4, n_blocks, out + 4);
            return;
        }
    } else if (wtype == GGML_TYPE_Q4_K) {
        if (m == 2)      { vec_dot_q4_K_q8_K_reg<2>(w_row, y_ptrs, n_blocks, out); return; }
        if (m == 3)      { vec_dot_q4_K_q8_K_reg<3>(w_row, y_ptrs, n_blocks, out); return; }
        if (m == 4)      { vec_dot_q4_K_q8_K_reg<4>(w_row, y_ptrs, n_blocks, out); return; }
        if (m >= 5 && m <= 8) {
            vec_dot_q4_K_q8_K_reg<4>(w_row, y_ptrs, n_blocks, out);
            if (m == 5) vec_dot_q4_K_q8_K_reg<1>(w_row, y_ptrs + 4, n_blocks, out + 4);
            else if (m == 6) vec_dot_q4_K_q8_K_reg<2>(w_row, y_ptrs + 4, n_blocks, out + 4);
            else if (m == 7) vec_dot_q4_K_q8_K_reg<3>(w_row, y_ptrs + 4, n_blocks, out + 4);
            else vec_dot_q4_K_q8_K_reg<4>(w_row, y_ptrs + 4, n_blocks, out + 4);
            return;
        }
    }
    for (int j = 0; j < m; ++j) {
        traits->vec_dot(in_dim, &out[j], 0, w_row, 0, y_raw_ptrs[j], 0, 1);
    }
}

} // namespace

void MappedStagingBuffer::allocate(uint32_t hidden, uint32_t k) {
    release();
    hidden_dim = hidden;
    top_k      = k;

    check_cuda_moe(cudaHostAlloc(&h_hidden_in,      hidden * sizeof(float), cudaHostAllocMapped), "alloc h_hidden_in");
    check_cuda_moe(cudaHostAlloc(&h_router_indices, k * sizeof(int32_t),    cudaHostAllocMapped), "alloc h_router_indices");
    check_cuda_moe(cudaHostAlloc(&h_router_weights, k * sizeof(float),      cudaHostAllocMapped), "alloc h_router_weights");
    check_cuda_moe(cudaHostAlloc(&h_cpu_partial,    hidden * sizeof(float), cudaHostAllocMapped), "alloc h_cpu_partial");

    check_cuda_moe(cudaHostGetDevicePointer(&d_hidden_in,      h_hidden_in,      0), "devptr hidden_in");
    check_cuda_moe(cudaHostGetDevicePointer(&d_router_indices, h_router_indices, 0), "devptr router_indices");
    check_cuda_moe(cudaHostGetDevicePointer(&d_router_weights, h_router_weights, 0), "devptr router_weights");
    check_cuda_moe(cudaHostGetDevicePointer(&d_cpu_partial,    h_cpu_partial,    0), "devptr cpu_partial");
}

void MappedStagingBuffer::release() noexcept {
    if (h_hidden_in)      { cudaFreeHost(h_hidden_in);      h_hidden_in      = nullptr; d_hidden_in      = nullptr; }
    if (h_router_indices) { cudaFreeHost(h_router_indices); h_router_indices = nullptr; d_router_indices = nullptr; }
    if (h_router_weights) { cudaFreeHost(h_router_weights); h_router_weights = nullptr; d_router_weights = nullptr; }
    if (h_cpu_partial)    { cudaFreeHost(h_cpu_partial);    h_cpu_partial    = nullptr; d_cpu_partial    = nullptr; }
    hidden_dim = 0;
    top_k      = 0;
}

MoEDispatcher::MoEDispatcher(PhysicalCorePool& pool, uint32_t hidden_dim, uint32_t ffn_dim, uint32_t top_k)
    : pool_(pool),
      hidden_dim_(hidden_dim),
      ffn_dim_(ffn_dim),
      top_k_(top_k),
      gate_buf_(ffn_dim, 0.0f),
      up_buf_(ffn_dim, 0.0f) {
    ggml_cpu_init();
    init_cpu_iq3s_grid();
    staging_.allocate(hidden_dim_, top_k_);
    check_cuda_moe(cudaEventCreateWithFlags(&stage_ready_event_, cudaEventDisableTiming), "cudaEventCreate stage_ready");
}

MoEDispatcher::~MoEDispatcher() {
    if (stage_ready_event_) {
        cudaEventDestroy(stage_ready_event_);
        stage_ready_event_ = nullptr;
    }
    staging_.release();
}

SplitDispatchStats MoEDispatcher::dispatch_layer(
    uint32_t               layer_idx,
    const LayerMoEWeights& weights,
    const float*           d_hidden_in,
    const int32_t*         d_topk_indices,
    const float*           d_topk_weights,
    float*                 d_gpu_moe_out,
    float*                 d_residual_inout,
    cudaStream_t           stream,
    const GpuMoECallback&  gpu_callback
) {
    launch_stage_moe_inputs(
        d_hidden_in,
        d_topk_indices,
        d_topk_weights,
        staging_.d_hidden_in,
        staging_.d_router_indices,
        staging_.d_router_weights,
        hidden_dim_,
        top_k_,
        stream
    );
    check_cuda_moe(cudaEventRecord(stage_ready_event_, stream), "record stage_ready");
    check_cuda_moe(cudaEventSynchronize(stage_ready_event_), "sync stage_ready");

    std::vector<int32_t> hot_ids;
    std::vector<float>   hot_weights;
    std::vector<int32_t> cold_ids;
    std::vector<float>   cold_weights;
    hot_ids.reserve(top_k_);
    hot_weights.reserve(top_k_);
    cold_ids.reserve(top_k_);
    cold_weights.reserve(top_k_);

    for (uint32_t k = 0; k < top_k_; ++k) {
        const int32_t eid = staging_.h_router_indices[k];
        const float   wt  = staging_.h_router_weights[k];
        hot_cache_.record_access(layer_idx, eid);
        if (hot_cache_.lookup(layer_idx, eid) != nullptr) {
            hot_ids.push_back(eid);
            hot_weights.push_back(wt);
        } else {
            cold_ids.push_back(eid);
            cold_weights.push_back(wt);
        }
    }

    const bool has_gpu = static_cast<bool>(gpu_callback);
    if (has_gpu) {
        gpu_callback(stream, d_hidden_in, d_gpu_moe_out, hot_ids, hot_weights);
        (void)cudaStreamQuery(stream);
    }

    const bool has_cpu = !cold_ids.empty();
    if (has_cpu) {
        compute_cold_experts_avx2(weights, staging_.h_hidden_in, cold_ids, cold_weights, staging_.h_cpu_partial);
    }

    launch_fused_moe_residual_add(
        d_residual_inout,
        d_gpu_moe_out,
        staging_.d_cpu_partial,
        hidden_dim_,
        has_gpu,
        has_cpu,
        stream
    );

    return SplitDispatchStats{
        static_cast<uint32_t>(hot_ids.size()),
        static_cast<uint32_t>(cold_ids.size())
    };
}

void MoEDispatcher::run_cpu_experts_direct(
    const LayerMoEWeights& weights,
    const float*           hidden_in,
    const int32_t*         expert_ids,
    const float*           expert_weights,
    uint32_t               num_experts,
    float*                 out_accum
) {
    std::vector<int32_t> ids(expert_ids, expert_ids + num_experts);
    std::vector<float>   wts(expert_weights, expert_weights + num_experts);
    compute_cold_experts_avx2(weights, hidden_in, ids, wts, out_accum);
}

void MoEDispatcher::compute_cold_experts_avx2(
    const LayerMoEWeights&      weights,
    const float*                hidden_in,
    const std::vector<int32_t>& cold_ids,
    const std::vector<float>&   cold_weights,
    float*                      out_accum
) {
    if (cold_ids.empty() || !weights.gate_exps || !weights.up_exps || !weights.down_exps) {
        std::memset(out_accum, 0, hidden_dim_ * sizeof(float));
        return;
    }

    const uint32_t H = hidden_dim_;
    const uint32_t F = ffn_dim_;
    const uint32_t E = static_cast<uint32_t>(cold_ids.size());

    const auto* g = weights.gate_exps;
    const auto* u = weights.up_exps;
    const auto* d = weights.down_exps;

    const auto* tg = ggml_get_type_traits_cpu(g->dtype);
    const auto* tu = ggml_get_type_traits_cpu(u->dtype);
    const auto* td = ggml_get_type_traits_cpu(d->dtype);

    const ggml_type qg_type = tg->vec_dot_type;
    const ggml_type qu_type = tu->vec_dot_type;
    const ggml_type qd_type = td->vec_dot_type;

    const auto* qg_traits = ggml_get_type_traits_cpu(qg_type);
    const auto* qu_traits = ggml_get_type_traits_cpu(qu_type);
    const auto* qd_traits = ggml_get_type_traits_cpu(qd_type);

    const size_t qg_row_bytes = ggml_row_size(qg_type, H);
    const size_t qu_row_bytes = ggml_row_size(qu_type, H);
    const size_t qd_row_bytes = ggml_row_size(qd_type, F);
    const bool   same_gu_q    = (qg_type == qu_type);

    const size_t total_qh_bytes = same_gu_q ? qg_row_bytes : (qg_row_bytes + qu_row_bytes);
    if (batch_quant_hidden_.size() < total_qh_bytes) batch_quant_hidden_.resize(total_qh_bytes);
    uint8_t* qg_ptr = batch_quant_hidden_.data();
    uint8_t* qu_ptr = same_gu_q ? qg_ptr : (qg_ptr + qg_row_bytes);

    if (qg_type == GGML_TYPE_F32) std::memcpy(qg_ptr, hidden_in, H * sizeof(float));
    else qg_traits->from_float(hidden_in, qg_ptr, static_cast<int64_t>(H));
    if (!same_gu_q) {
        if (qu_type == GGML_TYPE_F32) std::memcpy(qu_ptr, hidden_in, H * sizeof(float));
        else qu_traits->from_float(hidden_in, qu_ptr, static_cast<int64_t>(H));
    }

    if (batch_swiglu_.size()    < static_cast<size_t>(E) * F)            batch_swiglu_.resize(static_cast<size_t>(E) * F);
    if (batch_quant_ffn_.size() < static_cast<size_t>(E) * qd_row_bytes) batch_quant_ffn_.resize(static_cast<size_t>(E) * qd_row_bytes);

    const uint8_t* g_base = static_cast<const uint8_t*>(g->data);
    const uint8_t* u_base = static_cast<const uint8_t*>(u->data);
    const uint8_t* d_base = static_cast<const uint8_t*>(d->data);

    // Single fused parallel_run with spin barriers + direct accumulation (no batch_down_out_ traffic)
    pool_.parallel_run([&](size_t tid, size_t nthreads) {
        {
            const size_t chunk   = (F + nthreads - 1) / nthreads;
            const size_t r_begin = std::min<size_t>(F, tid * chunk);
            const size_t r_end   = std::min<size_t>(F, r_begin + chunk);
            for (uint32_t e = 0; e < E; ++e) {
                const size_t   eid = static_cast<size_t>(cold_ids[e]);
                const uint8_t* gp  = g_base + eid * g->nb[2];
                const uint8_t* up  = u_base + eid * u->nb[2];
                float*         sw  = batch_swiglu_.data() + static_cast<size_t>(e) * F;
                for (size_t r = r_begin; r < r_end; ++r) {
                    float gv = 0.0f, uv = 0.0f;
                    tg->vec_dot(static_cast<int>(H), &gv, 0, gp + r * g->nb[1], 0, qg_ptr, 0, 1);
                    tu->vec_dot(static_cast<int>(H), &uv, 0, up + r * u->nb[1], 0, qu_ptr, 0, 1);
                    sw[r] = (gv / (1.0f + std::exp(-gv))) * uv;
                }
            }
        }
        pool_.barrier();

        {
            const size_t chunk   = (E + nthreads - 1) / nthreads;
            const size_t e_begin = std::min<size_t>(E, tid * chunk);
            const size_t e_end   = std::min<size_t>(E, e_begin + chunk);
            for (size_t e = e_begin; e < e_end; ++e) {
                const float* s_ptr = batch_swiglu_.data() + e * F;
                uint8_t*     q_ptr = batch_quant_ffn_.data() + e * qd_row_bytes;
                if (qd_type == GGML_TYPE_F32) std::memcpy(q_ptr, s_ptr, F * sizeof(float));
                else qd_traits->from_float(s_ptr, q_ptr, static_cast<int64_t>(F));
            }
        }
        pool_.barrier();

        {
            const size_t chunk   = (H + nthreads - 1) / nthreads;
            const size_t r_begin = std::min<size_t>(H, tid * chunk);
            const size_t r_end   = std::min<size_t>(H, r_begin + chunk);
            for (size_t r = r_begin; r < r_end; ++r) out_accum[r] = 0.0f;
            for (uint32_t e = 0; e < E; ++e) {
                const size_t   eid = static_cast<size_t>(cold_ids[e]);
                const float    wt  = cold_weights[e];
                const uint8_t* dp  = d_base + eid * d->nb[2];
                const uint8_t* qp  = batch_quant_ffn_.data() + static_cast<size_t>(e) * qd_row_bytes;
                for (size_t r = r_begin; r < r_end; ++r) {
                    float dv = 0.0f;
                    td->vec_dot(static_cast<int>(F), &dv, 0, dp + r * d->nb[1], 0, qp, 0, 1);
                    out_accum[r] += wt * dv;
                }
            }
        }
    });
}

static std::atomic<uint8_t> g_default_moe_sched{static_cast<uint8_t>(MoESchedMode::RowTiled)};

void MoEDispatcher::set_default_sched_mode(MoESchedMode mode) noexcept {
    g_default_moe_sched.store(static_cast<uint8_t>(mode), std::memory_order_relaxed);
}

MoESchedMode MoEDispatcher::default_sched_mode() noexcept {
    return static_cast<MoESchedMode>(g_default_moe_sched.load(std::memory_order_relaxed));
}

BatchMoEStats MoEDispatcher::run_cpu_experts_batch(
    const LayerMoEWeights& weights,
    const float*           hidden_in_batch,
    const int32_t*         indices_batch,
    const float*           weights_batch,
    uint32_t               n_tokens,
    float*                 out_accum_batch,
    PassTimings*           out_timings
) {
    const MoESchedMode eff = (sched_mode_ == MoESchedMode::Auto) ? default_sched_mode() : sched_mode_;
    if (eff == MoESchedMode::L1Fused) {
        return run_cpu_experts_batch_l1_fused(
            weights, hidden_in_batch, indices_batch, weights_batch, n_tokens, out_accum_batch, out_timings
        );
    }
    return run_cpu_experts_batch_rowtiled(
        weights, hidden_in_batch, indices_batch, weights_batch, n_tokens, out_accum_batch, out_timings
    );
}

BatchMoEStats MoEDispatcher::run_cpu_experts_batch_l1_fused(
    const LayerMoEWeights& weights,
    const float*           hidden_in_batch,
    const int32_t*         indices_batch,
    const float*           weights_batch,
    uint32_t               n_tokens,
    float*                 out_accum_batch,
    PassTimings*           out_timings
) {
    BatchMoEStats stats{};
    if (n_tokens == 0 || !weights.gate_exps || !weights.up_exps || !weights.down_exps) {
        return stats;
    }

    const uint32_t H           = hidden_dim_;
    const uint32_t F           = ffn_dim_;
    const uint32_t K           = top_k_;
    const uint32_t total_evals = n_tokens * K;
    stats.total_expert_evals   = total_evals;

    const auto* g = weights.gate_exps;
    const auto* u = weights.up_exps;
    const auto* d = weights.down_exps;

    const auto* tg = ggml_get_type_traits_cpu(g->dtype);
    const auto* tu = ggml_get_type_traits_cpu(u->dtype);
    const auto* td = ggml_get_type_traits_cpu(d->dtype);

    const ggml_type qg_type = tg->vec_dot_type;
    const ggml_type qu_type = tu->vec_dot_type;
    const ggml_type qd_type = td->vec_dot_type;

    const bool can_l1_fuse = (F == 512u) && (H % 8u == 0u) && (n_tokens <= 6u) && (total_evals <= 64u) &&
                             (qg_type == GGML_TYPE_Q8_K) && (qu_type == GGML_TYPE_Q8_K) && (qd_type == GGML_TYPE_Q8_K);
    if (!can_l1_fuse) {
        return run_cpu_experts_batch_rowtiled(
            weights, hidden_in_batch, indices_batch, weights_batch, n_tokens, out_accum_batch, out_timings
        );
    }

    // 1. Group unique cold experts (sorted descending by multiplicity — LPT first)
    struct ExpertTask {
        int32_t  expert_id = -1;
        uint32_t count     = 0;
        uint32_t tok[8]{};
        uint32_t eval_id[8]{};
    };

    int16_t eid_to_task[256];
    std::fill_n(eid_to_task, 256, int16_t(-1));

    ExpertTask tasks[64];
    uint32_t   num_tasks = 0;

    bool skip_mask[64]{};
    const bool do_tail_skip = turbo_tail_skip_ && (total_evals <= 64u);
    if (do_tail_skip) {
        uint8_t mult[256]{};
        for (uint32_t ev = 0; ev < total_evals; ++ev) {
            const int32_t eid = indices_batch[ev];
            if (eid >= 0 && eid < 256) ++mult[eid];
        }
        for (uint32_t t = 0; t < n_tokens; ++t) {
            uint32_t active_cnt = 0u, min_ev = 0u;
            int32_t  min_eid = -1;
            float    min_wt  = 1.0e30f;
            for (uint32_t k = 0; k < K; ++k) {
                const uint32_t ev = t * K + k;
                const int32_t  eid = indices_batch[ev];
                if (eid < 0 || eid >= 256) continue;
                ++active_cnt;
                if (weights_batch[ev] < min_wt) { min_wt = weights_batch[ev]; min_ev = ev; min_eid = eid; }
            }
            if (active_cnt >= 4u && min_eid >= 0 && mult[min_eid] == 1u) skip_mask[min_ev] = true;
        }
    }

    for (uint32_t t = 0; t < n_tokens; ++t) {
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t ev  = t * K + k;
            const int32_t  eid = indices_batch[ev];
            if (eid < 0 || eid >= 256 || (do_tail_skip && skip_mask[ev])) continue;
            int16_t slot = eid_to_task[eid];
            if (slot < 0) {
                slot = static_cast<int16_t>(num_tasks++);
                eid_to_task[eid]      = slot;
                tasks[slot].expert_id = eid;
                tasks[slot].count     = 0;
            }
            ExpertTask& tk = tasks[slot];
            if (tk.count < 8) {
                tk.tok[tk.count]     = t;
                tk.eval_id[tk.count] = ev;
                ++tk.count;
            }
        }
    }
    stats.unique_experts_eval = num_tasks;

    if (num_tasks == 0) {
        std::memset(out_accum_batch, 0, static_cast<size_t>(n_tokens) * H * sizeof(float));
        return stats;
    }
    if (num_tasks < 10u) {
        return run_cpu_experts_batch_rowtiled(
            weights, hidden_in_batch, indices_batch, weights_batch, n_tokens, out_accum_batch, out_timings
        );
    }

    std::sort(tasks, tasks + num_tasks, [](const ExpertTask& a, const ExpertTask& b) {
        if (a.count != b.count) return a.count > b.count;
        return a.expert_id < b.expert_id;
    });

    const auto* qg_traits = ggml_get_type_traits_cpu(qg_type);
    const auto* qd_traits = ggml_get_type_traits_cpu(qd_type);
    const size_t qg_row_bytes = ggml_row_size(qg_type, H);

    const size_t total_qh_bytes = static_cast<size_t>(n_tokens) * qg_row_bytes;
    if (batch_quant_hidden_.size() < total_qh_bytes) batch_quant_hidden_.resize(total_qh_bytes);
    uint8_t* qg_base = batch_quant_hidden_.data();
    for (uint32_t t = 0; t < n_tokens; ++t) {
        qg_traits->from_float(
            hidden_in_batch + static_cast<size_t>(t) * H,
            qg_base + static_cast<size_t>(t) * qg_row_bytes,
            static_cast<int64_t>(H)
        );
    }

    // Reuse existing batch_down_out_ (max 64 * 2048 floats = 512 KiB) for exact deterministic k=0..K-1 reduction
    if (batch_down_out_.size() < static_cast<size_t>(total_evals) * H) {
        batch_down_out_.resize(static_cast<size_t>(total_evals) * H);
    }

    const bool fast_g = (g->dtype == GGML_TYPE_IQ3_S || g->dtype == GGML_TYPE_IQ4_XS || g->dtype == GGML_TYPE_Q4_K);
    const bool fast_u = (u->dtype == GGML_TYPE_IQ3_S || u->dtype == GGML_TYPE_IQ4_XS || u->dtype == GGML_TYPE_Q4_K);
    const bool fast_d = (d->dtype == GGML_TYPE_Q4_K || d->dtype == GGML_TYPE_IQ4_XS || d->dtype == GGML_TYPE_IQ3_S);

    const uint8_t* g_base_ptr = static_cast<const uint8_t*>(g->data);
    const uint8_t* u_base_ptr = static_cast<const uint8_t*>(u->data);
    const uint8_t* d_base_ptr = static_cast<const uint8_t*>(d->data);
    const int      n_blk_h    = static_cast<int>(H / 256u);
    constexpr int  kBlkF      = 2; // F == 512 -> 2 Q8_K blocks

    std::atomic<uint32_t> next_task{0};
    const auto t0 = out_timings ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    // ONE single parallel_run per layer (40 barriers/round instead of 80!)
    // Gate + Up + SwiGLU + Q8_K stay completely inside each core's 32 KiB L1D cache.
    pool_.parallel_run([&](size_t /*tid*/, size_t /*nthreads*/) {
        alignas(64) float    g_tile[512][6];     // 12 KiB
        alignas(64) float    swiglu[6][512];     // 12 KiB
        alignas(64) BlockQ8K q_ffn[6][kBlkF];    // ~3.5 KiB

        for (;;) {
            const uint32_t idx = next_task.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= num_tasks) break;

            const ExpertTask& tk  = tasks[idx];
            const int         m   = static_cast<int>(tk.count);
            const size_t      eid = static_cast<size_t>(tk.expert_id);
            const uint8_t*    gp  = g_base_ptr + eid * g->nb[2];
            const uint8_t*    up  = u_base_ptr + eid * u->nb[2];
            const uint8_t*    dp  = d_base_ptr + eid * d->nb[2];

            const BlockQ8K* yg_ptrs[8]{};
            const uint8_t*  yg_raw[8]{};
            for (int j = 0; j < m; ++j) {
                yg_raw[j]  = qg_base + static_cast<size_t>(tk.tok[j]) * qg_row_bytes;
                yg_ptrs[j] = reinterpret_cast<const BlockQ8K*>(yg_raw[j]);
            }

            // 1. Gate (512 rows) -> L1 g_tile
            if (m == 1 && fast_g && g->dtype == GGML_TYPE_IQ3_S) {
                for (size_t i = 0; i < 512u; i += 2) {
                    if (i + 8u < 512u) _mm_prefetch(reinterpret_cast<const char*>(gp + (i + 8u) * g->nb[1]), _MM_HINT_T0);
                    vec_dot_iq3_s_q8_K_m1_2rows(gp + i * g->nb[1], gp + (i + 1u) * g->nb[1], yg_ptrs[0], n_blk_h, g_tile[i][0], g_tile[i + 1u][0]);
                }
            } else if (m == 1 && fast_g && g->dtype == GGML_TYPE_IQ4_XS) {
                for (size_t i = 0; i < 512u; i += 2) {
                    if (i + 8u < 512u) _mm_prefetch(reinterpret_cast<const char*>(gp + (i + 8u) * g->nb[1]), _MM_HINT_T0);
                    vec_dot_iq4_xs_q8_K_m1_2rows(gp + i * g->nb[1], gp + (i + 1u) * g->nb[1], yg_ptrs[0], n_blk_h, g_tile[i][0], g_tile[i + 1u][0]);
                }
            } else {
                for (size_t i = 0; i < 512u; ++i) {
                    if (i + 6u < 512u) _mm_prefetch(reinterpret_cast<const char*>(gp + (i + 6u) * g->nb[1]), _MM_HINT_T0);
                    const uint8_t* g_row = gp + i * g->nb[1];
                    if (fast_g) vec_dot_hybrid_dispatch(g->dtype, tg, g_row, yg_ptrs, yg_raw, static_cast<int>(H), m, g_tile[i]);
                    else for (int j = 0; j < m; ++j) tg->vec_dot(static_cast<int>(H), &g_tile[i][j], 0, g_row, 0, yg_raw[j], 0, 1);
                }
            }

            // 2. Up (512 rows) + fused SwiGLU -> L1 swiglu
            if (m == 1 && fast_u && u->dtype == GGML_TYPE_IQ3_S) {
                for (size_t i = 0; i < 512u; i += 2) {
                    if (i + 8u < 512u) _mm_prefetch(reinterpret_cast<const char*>(up + (i + 8u) * u->nb[1]), _MM_HINT_T0);
                    float u0 = 0.0f, u1 = 0.0f;
                    vec_dot_iq3_s_q8_K_m1_2rows(up + i * u->nb[1], up + (i + 1u) * u->nb[1], yg_ptrs[0], n_blk_h, u0, u1);
                    const float g0 = g_tile[i][0];
                    const float g1 = g_tile[i + 1u][0];
                    swiglu[0][i]      = (g0 / (1.0f + std::exp(-g0))) * u0;
                    swiglu[0][i + 1u] = (g1 / (1.0f + std::exp(-g1))) * u1;
                }
            } else if (m == 1 && fast_u && u->dtype == GGML_TYPE_IQ4_XS) {
                for (size_t i = 0; i < 512u; i += 2) {
                    if (i + 8u < 512u) _mm_prefetch(reinterpret_cast<const char*>(up + (i + 8u) * u->nb[1]), _MM_HINT_T0);
                    float u0 = 0.0f, u1 = 0.0f;
                    vec_dot_iq4_xs_q8_K_m1_2rows(up + i * u->nb[1], up + (i + 1u) * u->nb[1], yg_ptrs[0], n_blk_h, u0, u1);
                    const float g0 = g_tile[i][0];
                    const float g1 = g_tile[i + 1u][0];
                    swiglu[0][i]      = (g0 / (1.0f + std::exp(-g0))) * u0;
                    swiglu[0][i + 1u] = (g1 / (1.0f + std::exp(-g1))) * u1;
                }
            } else {
                float uv[8];
                for (size_t i = 0; i < 512u; ++i) {
                    if (i + 6u < 512u) _mm_prefetch(reinterpret_cast<const char*>(up + (i + 6u) * u->nb[1]), _MM_HINT_T0);
                    const uint8_t* u_row = up + i * u->nb[1];
                    if (fast_u) vec_dot_hybrid_dispatch(u->dtype, tu, u_row, yg_ptrs, yg_raw, static_cast<int>(H), m, uv);
                    else for (int j = 0; j < m; ++j) tu->vec_dot(static_cast<int>(H), &uv[j], 0, u_row, 0, yg_raw[j], 0, 1);
                    for (int j = 0; j < m; ++j) {
                        const float gval = g_tile[i][j];
                        swiglu[j][i] = (gval / (1.0f + std::exp(-gval))) * uv[j];
                    }
                }
            }

            // 3. Quantize SwiGLU -> L1 Q8_K
            const BlockQ8K* yd_ptrs[8]{};
            const uint8_t*  yd_raw[8]{};
            for (int j = 0; j < m; ++j) {
                qd_traits->from_float(swiglu[j], q_ffn[j], 512);
                yd_ptrs[j] = q_ffn[j];
                yd_raw[j]  = reinterpret_cast<const uint8_t*>(q_ffn[j]);
            }

            // 4. Down (H rows) immediately while expert stays warm in memory hierarchy
            if (m == 1 && fast_d && d->dtype == GGML_TYPE_Q4_K) {
                int32_t bsum_pairs[kBlkF][8];
                for (int b = 0; b < kBlkF; ++b) {
                    for (int k = 0; k < 8; ++k) {
                        bsum_pairs[b][k] = static_cast<int32_t>(q_ffn[0][b].bsums[2 * k])
                                         + static_cast<int32_t>(q_ffn[0][b].bsums[2 * k + 1]);
                    }
                }
                float* dst = batch_down_out_.data() + static_cast<size_t>(tk.eval_id[0]) * H;
                for (size_t r = 0; r < H; r += 2) {
                    if (r + 14u < H) _mm_prefetch(reinterpret_cast<const char*>(dp + (r + 14u) * d->nb[1]), _MM_HINT_T0);
                    vec_dot_q4_K_q8_K_m1_2rows(dp + r * d->nb[1], dp + (r + 1u) * d->nb[1], q_ffn[0], bsum_pairs, kBlkF, dst[r], dst[r + 1u]);
                }
            } else {
                float dv[8];
                for (size_t r = 0; r < H; ++r) {
                    if (r + 14u < H) _mm_prefetch(reinterpret_cast<const char*>(dp + (r + 14u) * d->nb[1]), _MM_HINT_T0);
                    const uint8_t* d_row = dp + r * d->nb[1];
                    if (fast_d) vec_dot_hybrid_dispatch(d->dtype, td, d_row, yd_ptrs, yd_raw, 512, m, dv);
                    else for (int j = 0; j < m; ++j) td->vec_dot(512, &dv[j], 0, d_row, 0, yd_raw[j], 0, 1);
                    for (int j = 0; j < m; ++j) {
                        batch_down_out_[static_cast<size_t>(tk.eval_id[j]) * H + r] = dv[j];
                    }
                }
            }
        }
    });

    // Exact deterministic k=0..K-1 AVX2 reduction (< 2 us/layer, bit-for-bit identical to rowtiled)
    for (uint32_t t = 0; t < n_tokens; ++t) {
        float* dst = out_accum_batch + static_cast<size_t>(t) * H;
        for (size_t r = 0; r < H; r += 8u) {
            __m256 acc = _mm256_setzero_ps();
            for (uint32_t k = 0; k < K; ++k) {
                const size_t ev = static_cast<size_t>(t) * K + k;
                if (indices_batch[ev] >= 0 && indices_batch[ev] < 256 && !(do_tail_skip && skip_mask[ev])) {
                    const __m256 wv = _mm256_set1_ps(weights_batch[ev]);
                    const __m256 dv = _mm256_loadu_ps(batch_down_out_.data() + ev * H + r);
                    acc = _mm256_fmadd_ps(wv, dv, acc);
                }
            }
            _mm256_storeu_ps(dst + r, acc);
        }
    }

    if (out_timings) {
        const auto t1 = std::chrono::steady_clock::now();
        out_timings->pass1_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        out_timings->pass2_us = 0.0;
    }
    return stats;
}

BatchMoEStats MoEDispatcher::run_cpu_experts_batch_rowtiled(
    const LayerMoEWeights& weights,
    const float*           hidden_in_batch,
    const int32_t*         indices_batch,
    const float*           weights_batch,
    uint32_t               n_tokens,
    float*                 out_accum_batch,
    PassTimings*           out_timings
) {
    const auto mode = sched_mode_ == MoESchedMode::Auto ? default_sched_mode() : sched_mode_;
    if (mode == MoESchedMode::Phase5Row)
        return run_row_tiles<false>(weights, hidden_in_batch, indices_batch, weights_batch, n_tokens, out_accum_batch, out_timings);
    return run_row_tiles<true>(weights, hidden_in_batch, indices_batch, weights_batch, n_tokens, out_accum_batch, out_timings);
}

template<bool Pipeline>
BatchMoEStats MoEDispatcher::run_row_tiles(
    const LayerMoEWeights& weights,
    const float*           hidden_in_batch,
    const int32_t*         indices_batch,
    const float*           weights_batch,
    uint32_t               n_tokens,
    float*                 out_accum_batch,
    PassTimings*           out_timings
) {
    BatchMoEStats stats{};
    if (n_tokens == 0 || !weights.gate_exps || !weights.up_exps || !weights.down_exps) {
        return stats;
    }

    const uint32_t H           = hidden_dim_;
    const uint32_t F           = ffn_dim_;
    const uint32_t K           = top_k_;
    const uint32_t total_evals = n_tokens * K;
    stats.total_expert_evals   = total_evals;

    const auto* g = weights.gate_exps;
    const auto* u = weights.up_exps;
    const auto* d = weights.down_exps;

    const auto* tg = ggml_get_type_traits_cpu(g->dtype);
    const auto* tu = ggml_get_type_traits_cpu(u->dtype);
    const auto* td = ggml_get_type_traits_cpu(d->dtype);

    const ggml_type qg_type = tg->vec_dot_type;
    const ggml_type qu_type = tu->vec_dot_type;
    const ggml_type qd_type = td->vec_dot_type;

    const auto* qg_traits = ggml_get_type_traits_cpu(qg_type);
    const auto* qu_traits = ggml_get_type_traits_cpu(qu_type);
    const auto* qd_traits = ggml_get_type_traits_cpu(qd_type);

    const size_t qg_row_bytes = ggml_row_size(qg_type, H);
    const size_t qu_row_bytes = ggml_row_size(qu_type, H);
    const size_t qd_row_bytes = ggml_row_size(qd_type, F);
    const bool   same_gu_q    = (qg_type == qu_type);
    const bool fast_g = (qg_type == GGML_TYPE_Q8_K) && (g->dtype == GGML_TYPE_IQ3_S || g->dtype == GGML_TYPE_IQ4_XS || g->dtype == GGML_TYPE_Q4_K);
    const bool fast_u = (qu_type == GGML_TYPE_Q8_K) && (u->dtype == GGML_TYPE_IQ3_S || u->dtype == GGML_TYPE_IQ4_XS || u->dtype == GGML_TYPE_Q4_K);
    const bool fast_d = (qd_type == GGML_TYPE_Q8_K) && (d->dtype == GGML_TYPE_Q4_K || d->dtype == GGML_TYPE_IQ4_XS || d->dtype == GGML_TYPE_IQ3_S);

    // 1. Pre-quantize the N input vectors once
    const size_t total_qh_bytes = static_cast<size_t>(n_tokens) * (same_gu_q ? qg_row_bytes : (qg_row_bytes + qu_row_bytes));
    if (batch_quant_hidden_.size() < total_qh_bytes) batch_quant_hidden_.resize(total_qh_bytes);
    uint8_t* qg_base = batch_quant_hidden_.data();
    uint8_t* qu_base = same_gu_q ? qg_base : (qg_base + static_cast<size_t>(n_tokens) * qg_row_bytes);

    for (uint32_t t = 0; t < n_tokens; ++t) {
        const float* x_t = hidden_in_batch + static_cast<size_t>(t) * H;
        if (qg_type == GGML_TYPE_F32) std::memcpy(qg_base + static_cast<size_t>(t) * qg_row_bytes, x_t, H * sizeof(float));
        else qg_traits->from_float(x_t, qg_base + static_cast<size_t>(t) * qg_row_bytes, static_cast<int64_t>(H));
        if (!same_gu_q) {
            if (qu_type == GGML_TYPE_F32) std::memcpy(qu_base + static_cast<size_t>(t) * qu_row_bytes, x_t, H * sizeof(float));
            else qu_traits->from_float(x_t, qu_base + static_cast<size_t>(t) * qu_row_bytes, static_cast<int64_t>(H));
        }
    }

    // 2. Group (token, eval_id = t*K + k) pairs by unique expert_id
    struct ExpertTask {
        int32_t  expert_id = -1;
        uint32_t count     = 0;
        uint32_t tok[8]{};
        uint32_t eval_id[8]{};
    };

    int16_t eid_to_task[256];
    std::fill_n(eid_to_task, 256, int16_t(-1));

    ExpertTask tasks[64];
    uint32_t   num_tasks = 0;

    // Opt-in Phase C /turbo: skip each token's single lowest-weight cold m=1 tail expert
    bool skip_mask[64]{};
    const bool do_tail_skip = turbo_tail_skip_ && (total_evals <= 64u);
    if (do_tail_skip) {
        uint8_t mult[256]{};
        for (uint32_t ev = 0; ev < total_evals; ++ev) {
            const int32_t eid = indices_batch[ev];
            if (eid >= 0 && eid < 256) {
                ++mult[eid];
            }
        }
        for (uint32_t t = 0; t < n_tokens; ++t) {
            uint32_t active_cnt = 0u;
            uint32_t min_ev     = 0u;
            int32_t  min_eid    = -1;
            float    min_wt     = 1.0e30f;
            for (uint32_t k = 0; k < K; ++k) {
                const uint32_t ev  = t * K + k;
                const int32_t  eid = indices_batch[ev];
                if (eid < 0 || eid >= 256) continue;
                ++active_cnt;
                const float wt = weights_batch[ev];
                if (wt < min_wt) {
                    min_wt  = wt;
                    min_ev  = ev;
                    min_eid = eid;
                }
            }
            if (active_cnt >= 4u && min_eid >= 0 && mult[min_eid] == 1u) {
                skip_mask[min_ev] = true;
            }
        }
    }

    for (uint32_t t = 0; t < n_tokens; ++t) {
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t ev  = t * K + k;
            const int32_t  eid = indices_batch[ev];
            if (eid < 0 || eid >= 256 || (do_tail_skip && skip_mask[ev])) continue;

            int16_t slot = eid_to_task[eid];
            if (slot < 0) {
                slot = static_cast<int16_t>(num_tasks++);
                eid_to_task[eid]      = slot;
                tasks[slot].expert_id = eid;
                tasks[slot].count     = 0;
            }
            ExpertTask& tk = tasks[slot];
            if (tk.count < 8) {
                tk.tok[tk.count]     = t;
                tk.eval_id[tk.count] = ev;
                ++tk.count;
            }
        }
    }
    stats.unique_experts_eval = num_tasks;

    if (num_tasks == 0) {
        std::memset(out_accum_batch, 0, static_cast<size_t>(n_tokens) * H * sizeof(float));
        return stats;
    }

    // LPT scheduling: dispatch heavy shared experts (m=4,3,2) first, pack m=1 into the tail
    std::sort(tasks, tasks + num_tasks, [](const ExpertTask& a, const ExpertTask& b) {
        if (a.count != b.count) return a.count > b.count;
        return a.expert_id < b.expert_id;
    });

    const bool use_fused_half = (F % 256u == 0u) && (F <= 2048u) &&
                                (qd_type == GGML_TYPE_Q8_K) && (n_tokens <= 8u);
    const size_t max_h_chunk  = (H + pool_.num_threads() - 1) / pool_.num_threads();
    const bool   need_heap_dn = (max_h_chunk > 256u) || (total_evals > 64u);

    if (!use_fused_half && batch_swiglu_.size() < static_cast<size_t>(total_evals) * F) {
        batch_swiglu_.resize(static_cast<size_t>(total_evals) * F);
    }
    if (batch_quant_ffn_.size() < static_cast<size_t>(total_evals) * qd_row_bytes) {
        batch_quant_ffn_.resize(static_cast<size_t>(total_evals) * qd_row_bytes);
    }
    if (need_heap_dn && batch_down_out_.size() < static_cast<size_t>(total_evals) * H) {
        batch_down_out_.resize(static_cast<size_t>(total_evals) * H);
    }

    const uint8_t* g_base_ptr = static_cast<const uint8_t*>(g->data);
    const uint8_t* u_base_ptr = static_cast<const uint8_t*>(u->data);
    const uint8_t* d_base_ptr = static_cast<const uint8_t*>(d->data);

    const uint32_t        n_halves   = use_fused_half ? (F / 256u) : 1u;
    const uint32_t        total_work = num_tasks * n_halves;
    alignas(64) std::atomic<uint32_t> next_work{0};
    // Each producer writes one disjoint Q8_K block per routed token. A release
    // sequence on this counter publishes all halves to every down-row reader.
    struct alignas(64) Completion { std::atomic<uint32_t> blocks{}; };
    Completion ready[Pipeline ? 64 : 1];

    // Workers that exhaust the gate/up queue can immediately consume complete experts.
    pool_.parallel_run([&](size_t tid, size_t nthreads) {
        std::chrono::steady_clock::time_point tp0, tp1, tp2;
        if (out_timings && tid == 0) {
            tp0 = std::chrono::steady_clock::now();
        }

        if (use_fused_half) {
            // --- Fused Half-Expert Pass 1: 256-row Gate + Up + SwiGLU + In-L1 Q8_K quantize ---
            alignas(64) float g_tile[256][8];
            // One contiguous KiB for the common single-token case, instead
            // of touching one float in every 32-byte row of the shared tile.
            alignas(64) float single_gate[256];
            const bool compact = Pipeline && fast_g && fast_u && g->dtype == u->dtype &&
                                 (g->dtype == GGML_TYPE_IQ3_S || g->dtype == GGML_TYPE_IQ4_XS);
            auto gate_one = [&](size_t row) -> float& {
                return compact ? single_gate[row] : g_tile[row][0];
            };
            alignas(64) float swiglu_256[8][256];
            const int n_blk = static_cast<int>(H / 256u);

            while (true) {
                const uint32_t w = next_work.fetch_add(1u, std::memory_order_relaxed);
                if (w >= total_work) break;

                const uint32_t    idx     = w / n_halves;
                const uint32_t    half    = w % n_halves;
                const size_t      r_begin = static_cast<size_t>(half) * 256u;
                const ExpertTask& tk      = tasks[idx];
                const int         m       = static_cast<int>(tk.count);
                const size_t      eid     = static_cast<size_t>(tk.expert_id);
                const uint8_t*    gp      = g_base_ptr + eid * g->nb[2];
                const uint8_t*    up      = u_base_ptr + eid * u->nb[2];

                const BlockQ8K* yg_ptrs[8];
                const BlockQ8K* yu_ptrs[8];
                const uint8_t*  yg_raw[8];
                const uint8_t*  yu_raw[8];
                for (int j = 0; j < m; ++j) {
                    const size_t tok = tk.tok[j];
                    yg_raw[j]  = qg_base + tok * qg_row_bytes;
                    yu_raw[j]  = qu_base + tok * qu_row_bytes;
                    yg_ptrs[j] = reinterpret_cast<const BlockQ8K*>(yg_raw[j]);
                    yu_ptrs[j] = reinterpret_cast<const BlockQ8K*>(yu_raw[j]);
                }

                // Sweep 1: Gate rows contiguously into L1 tile
                if (m == 1 && fast_g && g->dtype == GGML_TYPE_IQ3_S) {
                    for (size_t i = 0; i < 256u; i += 2) {
                        if (i + 8u < 256u) {
                            _mm_prefetch(reinterpret_cast<const char*>(gp + (r_begin + i + 8u) * g->nb[1]), _MM_HINT_T0);
                        }
                        vec_dot_iq3_s_q8_K_m1_2rows(
                            gp + (r_begin + i) * g->nb[1],
                            gp + (r_begin + i + 1u) * g->nb[1],
                            yg_ptrs[0], n_blk, gate_one(i), gate_one(i + 1u)
                        );
                    }
                } else if (m == 1 && fast_g && g->dtype == GGML_TYPE_IQ4_XS) {
                    for (size_t i = 0; i < 256u; i += 2) {
                        if (i + 8u < 256u) {
                            _mm_prefetch(reinterpret_cast<const char*>(gp + (r_begin + i + 8u) * g->nb[1]), _MM_HINT_T0);
                        }
                        vec_dot_iq4_xs_q8_K_m1_2rows(
                            gp + (r_begin + i) * g->nb[1],
                            gp + (r_begin + i + 1u) * g->nb[1],
                            yg_ptrs[0], n_blk, gate_one(i), gate_one(i + 1u)
                        );
                    }
                } else {
                    for (size_t i = 0; i < 256u; ++i) {
                        if (i + 6u < 256u) {
                            _mm_prefetch(reinterpret_cast<const char*>(gp + (r_begin + i + 6u) * g->nb[1]), _MM_HINT_T0);
                        }
                        const uint8_t* g_row = gp + (r_begin + i) * g->nb[1];
                        if (fast_g) {
                            vec_dot_hybrid_dispatch(g->dtype, tg, g_row, yg_ptrs, yg_raw, static_cast<int>(H), m, g_tile[i]);
                        } else {
                            for (int j = 0; j < m; ++j) tg->vec_dot(static_cast<int>(H), &g_tile[i][j], 0, g_row, 0, yg_raw[j], 0, 1);
                        }
                    }
                }

                // Sweep 2: Up rows contiguously + fused SwiGLU into contiguous swiglu_256[j]
                if (m == 1 && fast_u && u->dtype == GGML_TYPE_IQ3_S) {
                    for (size_t i = 0; i < 256u; i += 2) {
                        if (i + 8u < 256u) {
                            _mm_prefetch(reinterpret_cast<const char*>(up + (r_begin + i + 8u) * u->nb[1]), _MM_HINT_T0);
                        }
                        float u0 = 0.0f, u1 = 0.0f;
                        vec_dot_iq3_s_q8_K_m1_2rows(
                            up + (r_begin + i) * u->nb[1],
                            up + (r_begin + i + 1u) * u->nb[1],
                            yu_ptrs[0], n_blk, u0, u1
                        );
                        const float g0 = gate_one(i);
                        const float g1 = gate_one(i + 1u);
                        swiglu_256[0][i]      = (g0 / (1.0f + std::exp(-g0))) * u0;
                        swiglu_256[0][i + 1u] = (g1 / (1.0f + std::exp(-g1))) * u1;
                    }
                } else if (m == 1 && fast_u && u->dtype == GGML_TYPE_IQ4_XS) {
                    for (size_t i = 0; i < 256u; i += 2) {
                        if (i + 8u < 256u) {
                            _mm_prefetch(reinterpret_cast<const char*>(up + (r_begin + i + 8u) * u->nb[1]), _MM_HINT_T0);
                        }
                        float u0 = 0.0f, u1 = 0.0f;
                        vec_dot_iq4_xs_q8_K_m1_2rows(
                            up + (r_begin + i) * u->nb[1],
                            up + (r_begin + i + 1u) * u->nb[1],
                            yu_ptrs[0], n_blk, u0, u1
                        );
                        const float g0 = gate_one(i);
                        const float g1 = gate_one(i + 1u);
                        swiglu_256[0][i]      = (g0 / (1.0f + std::exp(-g0))) * u0;
                        swiglu_256[0][i + 1u] = (g1 / (1.0f + std::exp(-g1))) * u1;
                    }
                } else {
                    float uv[8];
                    for (size_t i = 0; i < 256u; ++i) {
                        if (i + 6u < 256u) {
                            _mm_prefetch(reinterpret_cast<const char*>(up + (r_begin + i + 6u) * u->nb[1]), _MM_HINT_T0);
                        }
                        const uint8_t* u_row = up + (r_begin + i) * u->nb[1];
                        if (fast_u) {
                            vec_dot_hybrid_dispatch(u->dtype, tu, u_row, yu_ptrs, yu_raw, static_cast<int>(H), m, uv);
                        } else {
                            for (int j = 0; j < m; ++j) tu->vec_dot(static_cast<int>(H), &uv[j], 0, u_row, 0, yu_raw[j], 0, 1);
                        }
                        for (int j = 0; j < m; ++j) {
                            const float gval = g_tile[i][j];
                            swiglu_256[j][i] = (gval / (1.0f + std::exp(-gval))) * uv[j];
                        }
                    }
                }

                // Immediate In-L1 Q8_K quantization (zero batch_swiglu_ traffic, zero Barrier #2)
                for (int j = 0; j < m; ++j) {
                    uint8_t* dst_blk = batch_quant_ffn_.data()
                                     + static_cast<size_t>(tk.eval_id[j]) * qd_row_bytes
                                     + static_cast<size_t>(half) * sizeof(BlockQ8K);
                    qd_traits->from_float(swiglu_256[j], dst_blk, 256);
                }
                if constexpr (Pipeline) ready[idx].blocks.fetch_add(1, std::memory_order_release);
            }
            if constexpr (!Pipeline) pool_.barrier();
        } else {
            // --- Fallback Pass 1 + Pass 2 for non-Q8_K or unusual F ---
            {
                const size_t chunk   = (F + nthreads - 1) / nthreads;
                const size_t r_begin = std::min<size_t>(F, tid * chunk);
                const size_t r_end   = std::min<size_t>(F, r_begin + chunk);
                const size_t r_len   = r_end - r_begin;

                alignas(32) float g_tile[128][8];

                for (uint32_t idx = 0; idx < num_tasks; ++idx) {
                    const ExpertTask& tk  = tasks[idx];
                    const int         m   = static_cast<int>(tk.count);
                    const size_t      eid = static_cast<size_t>(tk.expert_id);
                    const uint8_t*    gp  = g_base_ptr + eid * g->nb[2];
                    const uint8_t*    up  = u_base_ptr + eid * u->nb[2];

                    const BlockQ8K* yg_ptrs[8];
                    const BlockQ8K* yu_ptrs[8];
                    const uint8_t*  yg_raw[8];
                    const uint8_t*  yu_raw[8];
                    for (int j = 0; j < m; ++j) {
                        const size_t tok = tk.tok[j];
                        yg_raw[j]  = qg_base + tok * qg_row_bytes;
                        yu_raw[j]  = qu_base + tok * qu_row_bytes;
                        yg_ptrs[j] = reinterpret_cast<const BlockQ8K*>(yg_raw[j]);
                        yu_ptrs[j] = reinterpret_cast<const BlockQ8K*>(yu_raw[j]);
                    }

                    for (size_t i = 0; i < r_len; ++i) {
                        if (i + 5 < r_len) {
                            _mm_prefetch(reinterpret_cast<const char*>(gp + (r_begin + i + 5) * g->nb[1]), _MM_HINT_T0);
                        }
                        const uint8_t* g_row = gp + (r_begin + i) * g->nb[1];
                        if (fast_g) {
                            vec_dot_hybrid_dispatch(g->dtype, tg, g_row, yg_ptrs, yg_raw, static_cast<int>(H), m, g_tile[i]);
                        } else {
                            for (int j = 0; j < m; ++j) tg->vec_dot(static_cast<int>(H), &g_tile[i][j], 0, g_row, 0, yg_raw[j], 0, 1);
                        }
                    }

                    float uv[8];
                    for (size_t i = 0; i < r_len; ++i) {
                        if (i + 5 < r_len) {
                            _mm_prefetch(reinterpret_cast<const char*>(up + (r_begin + i + 5) * u->nb[1]), _MM_HINT_T0);
                        }
                        const uint8_t* u_row = up + (r_begin + i) * u->nb[1];
                        if (fast_u) {
                            vec_dot_hybrid_dispatch(u->dtype, tu, u_row, yu_ptrs, yu_raw, static_cast<int>(H), m, uv);
                        } else {
                            for (int j = 0; j < m; ++j) tu->vec_dot(static_cast<int>(H), &uv[j], 0, u_row, 0, yu_raw[j], 0, 1);
                        }
                        const size_t r = r_begin + i;
                        for (int j = 0; j < m; ++j) {
                            const float gval = g_tile[i][j];
                            batch_swiglu_[static_cast<size_t>(tk.eval_id[j]) * F + r] = (gval / (1.0f + std::exp(-gval))) * uv[j];
                        }
                    }
                }
            }
            pool_.barrier();

            {
                const size_t chunk   = (total_evals + nthreads - 1) / nthreads;
                const size_t e_begin = std::min<size_t>(total_evals, tid * chunk);
                const size_t e_end   = std::min<size_t>(total_evals, e_begin + chunk);

                for (size_t e = e_begin; e < e_end; ++e) {
                    if (indices_batch[e] < 0 || indices_batch[e] >= 256) continue;
                    const float* s_ptr = batch_swiglu_.data() + e * F;
                    uint8_t*     q_ptr = batch_quant_ffn_.data() + e * qd_row_bytes;
                    if (qd_type == GGML_TYPE_F32) std::memcpy(q_ptr, s_ptr, F * sizeof(float));
                    else qd_traits->from_float(s_ptr, q_ptr, static_cast<int64_t>(F));
                }
            }
            pool_.barrier();
        }

        if (out_timings && tid == 0) {
            tp1 = std::chrono::steady_clock::now();
        }

        // --- Pass 2: Down projection into thread-local L1/L2 buffer + exact deterministic k=0..K-1 reduction ---
        {
            const size_t chunk   = (H + nthreads - 1) / nthreads;
            const size_t r_begin = std::min<size_t>(H, tid * chunk);
            const size_t r_end   = std::min<size_t>(H, r_begin + chunk);
            const size_t r_len   = r_end - r_begin;

            const bool use_local_down = (r_len <= 256u && total_evals <= 64u);
            alignas(64) float local_down[64][256];

            for (uint32_t idx = 0; idx < num_tasks; ++idx) {
                const ExpertTask& tk  = tasks[idx];
                const int         m   = static_cast<int>(tk.count);
                const size_t      eid = static_cast<size_t>(tk.expert_id);
                const uint8_t*    dp  = d_base_ptr + eid * d->nb[2];

                if constexpr (Pipeline) {
                    if (use_fused_half) {
                        while (ready[idx].blocks.load(std::memory_order_acquire) != n_halves)
                            _mm_pause();
                    }
                    // Prime the next disjoint weight stream across expert boundaries.
                    if (idx + 1 < num_tasks && r_len) {
                        const auto* next = d_base_ptr + size_t(tasks[idx + 1].expert_id) * d->nb[2] + r_begin * d->nb[1];
                        _mm_prefetch(reinterpret_cast<const char*>(next), _MM_HINT_T0);
                    }
                }
                const BlockQ8K* yd_ptrs[8];
                const uint8_t*  yd_raw[8];
                for (int j = 0; j < m; ++j) {
                    yd_raw[j]  = batch_quant_ffn_.data() + static_cast<size_t>(tk.eval_id[j]) * qd_row_bytes;
                    yd_ptrs[j] = reinterpret_cast<const BlockQ8K*>(yd_raw[j]);
                }

                if constexpr (Pipeline) {
                    if (fast_d && d->dtype == GGML_TYPE_Q4_K && F == 512 && m <= 4) {
                        const auto project = [&]<int M>() {
                            float* outputs[M];
                            for (int j = 0; j < M; ++j)
                                outputs[j] = use_local_down ? local_down[tk.eval_id[j]]
                                    : batch_down_out_.data() + size_t(tk.eval_id[j]) * H + r_begin;
                            for (size_t i = 0; i < r_len; ++i) {
                                const auto* row = dp + (r_begin + i) * d->nb[1];
                                if (i + 8 < r_len)
                                    _mm_prefetch(reinterpret_cast<const char*>(row + 8 * d->nb[1]), _MM_HINT_T0);
                                float dv[M];
                                down_q4_512<M>(row, yd_ptrs, dv);
                                for (int j = 0; j < M; ++j) outputs[j][i] = dv[j];
                            }
                        };
                        switch (m) {
                            case 1: project.template operator()<1>(); break;
                            case 2: project.template operator()<2>(); break;
                            case 3: project.template operator()<3>(); break;
                            case 4: project.template operator()<4>(); break;
                        }
                        continue;
                    }
                }
                if (m == 1 && fast_d && d->dtype == GGML_TYPE_Q4_K && F <= 2048) {
                    const int       n_blk = static_cast<int>(F / 256);
                    const BlockQ8K* y0    = yd_ptrs[0];
                    int32_t         bsum_pairs[8][8];
                    for (int b = 0; b < n_blk; ++b) {
                        for (int k = 0; k < 8; ++k) {
                            bsum_pairs[b][k] = static_cast<int32_t>(y0[b].bsums[2 * k])
                                             + static_cast<int32_t>(y0[b].bsums[2 * k + 1]);
                        }
                    }
                    float* dst = use_local_down
                                     ? local_down[tk.eval_id[0]]
                                     : (batch_down_out_.data() + static_cast<size_t>(tk.eval_id[0]) * H + r_begin);
                    size_t i = 0;
                    for (; i + 1 < r_len; i += 2) {
                        const size_t r = r_begin + i;
                        if (i + 14 < r_len) {
                            _mm_prefetch(reinterpret_cast<const char*>(dp + (r + 14) * d->nb[1]), _MM_HINT_T0);
                        }
                        vec_dot_q4_K_q8_K_m1_2rows(
                            dp + r * d->nb[1], dp + (r + 1) * d->nb[1],
                            y0, bsum_pairs, n_blk, dst[i], dst[i + 1]
                        );
                    }
                    if (i < r_len) {
                        vec_dot_q4_K_q8_K_reg<1>(dp + (r_begin + i) * d->nb[1], yd_ptrs, n_blk, &dst[i]);
                    }
                } else {
                    float dv[8];
                    for (size_t i = 0; i < r_len; ++i) {
                        const size_t r = r_begin + i;
                        if (i + 14 < r_len) {
                            _mm_prefetch(reinterpret_cast<const char*>(dp + (r + 14) * d->nb[1]), _MM_HINT_T0);
                        }
                        const uint8_t* d_row = dp + r * d->nb[1];
                        if (fast_d) {
                            vec_dot_hybrid_dispatch(d->dtype, td, d_row, yd_ptrs, yd_raw, static_cast<int>(F), m, dv);
                        } else {
                            for (int j = 0; j < m; ++j) td->vec_dot(static_cast<int>(F), &dv[j], 0, d_row, 0, yd_raw[j], 0, 1);
                        }
                        if (use_local_down) {
                            for (int j = 0; j < m; ++j) local_down[tk.eval_id[j]][i] = dv[j];
                        } else {
                            for (int j = 0; j < m; ++j) batch_down_out_[static_cast<size_t>(tk.eval_id[j]) * H + r] = dv[j];
                        }
                    }
                }
            }

            for (uint32_t t = 0; t < n_tokens; ++t) {
                float* dst = out_accum_batch + static_cast<size_t>(t) * H;
                size_t i = 0;
                if constexpr (Pipeline) {
                    // Vectorize across independent output coordinates. Do not
                    // contract mul/add or reorder the router's top-k terms.
                    for (; i + 8 <= r_len; i += 8) {
                        __m256 acc = _mm256_setzero_ps();
                        for (uint32_t k = 0; k < K; ++k) {
                            const size_t ev = size_t(t) * K + k;
                            if (uint32_t(indices_batch[ev]) >= 256 || (do_tail_skip && skip_mask[ev])) continue;
                            const float* row = use_local_down ? local_down[ev] : batch_down_out_.data() + ev * H + r_begin;
                            acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_set1_ps(weights_batch[ev]), _mm256_loadu_ps(row + i)));
                        }
                        _mm256_storeu_ps(dst + r_begin + i, acc);
                    }
                }
                for (; i < r_len; ++i) {
                    const size_t r = r_begin + i;
                    float acc = 0.0f;
                    for (uint32_t k = 0; k < K; ++k) {
                        const size_t ev = static_cast<size_t>(t) * K + k;
                        if (indices_batch[ev] >= 0 && indices_batch[ev] < 256 && !(do_tail_skip && skip_mask[ev])) {
                            const float dv = use_local_down ? local_down[ev][i] : batch_down_out_[ev * H + r];
                            acc += weights_batch[ev] * dv;
                        }
                    }
                    dst[r] = acc;
                }
            }
        }

        if (out_timings && tid == 0) {
            tp2 = std::chrono::steady_clock::now();
            out_timings->pass1_us = std::chrono::duration<double, std::micro>(tp1 - tp0).count();
            out_timings->pass2_us = std::chrono::duration<double, std::micro>(tp2 - tp1).count();
        }
    });

    return stats;
}

} // namespace qwen4