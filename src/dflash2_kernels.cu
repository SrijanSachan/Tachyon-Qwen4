#include "dflash2_drafter.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <stdexcept>

namespace qwen4 {
namespace {

constexpr uint32_t kWarpSize = 32u;

__device__ __forceinline__ float load_half_unaligned_df2(const uint8_t* ptr) {
    const uint16_t bits = static_cast<uint16_t>(__ldg(ptr)) |
                          (static_cast<uint16_t>(__ldg(ptr + 1)) << 8);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float warp_sum_df2(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__global__ void fp32_to_fp16_batch_kernel(
    const float* __restrict__ X,
    __half*      __restrict__ Y,
    uint32_t                  elems
) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elems) {
        Y[i] = __float2half(__ldg(X + i));
    }
}

// SoA-aligned Q8_0 x FP16 batch GEMM.
// 4 warps/block (128 threads), 1 warp per output row, 4 lanes per 32-element block
// (1 warp processes 8 contiguous blocks = 256 elements/iter, ZERO __syncthreads()!).
// Each lane loads 8 consecutive int8 weights in ONE aligned int2 load and 8 FP16
// activations per token in ONE aligned uint4 load.
template <uint32_t B_CAP>
__global__ void matmul_q8_0_soa_fp16_batch_kernel(
    const int8_t* __restrict__ W_qs,
    const __half* __restrict__ W_scales,
    const __half* __restrict__ X_fp16,
    float*        __restrict__ Y,
    uint32_t                   in_dim,
    uint32_t                   out_dim,
    uint32_t                   batch_b
) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = blockIdx.x * 4u + warp_id;
    if (row >= out_dim) return;

    const uint32_t blk_in_warp = lane >> 2; // 0..7
    const uint32_t sub         = lane & 3u; // 0..3 (8 int8s / 8 fp16s per lane)

    const uint32_t n_blocks  = in_dim >> 5;
    const int8_t*  row_qs    = W_qs + static_cast<size_t>(row) * in_dim;
    const __half*  row_sc    = W_scales + static_cast<size_t>(row) * n_blocks;

    float acc[B_CAP];
    #pragma unroll
    for (uint32_t b = 0u; b < B_CAP; ++b) acc[b] = 0.0f;

    for (uint32_t blk_i = blk_in_warp; blk_i < n_blocks; blk_i += 8u) {
        const uint32_t elem_off = (blk_i << 5) + (sub << 3);
        const float    d_w      = __half2float(__ldg(row_sc + blk_i));

        // 1 aligned 8-byte load for 8 consecutive int8 weights
        const int2     wq2 = __ldg(reinterpret_cast<const int2*>(row_qs + elem_off));
        const uint32_t u0  = static_cast<uint32_t>(wq2.x);
        const uint32_t u1  = static_cast<uint32_t>(wq2.y);

        const float w0 = static_cast<float>(static_cast<int8_t>(u0 & 0xFFu));
        const float w1 = static_cast<float>(static_cast<int8_t>((u0 >> 8) & 0xFFu));
        const float w2 = static_cast<float>(static_cast<int8_t>((u0 >> 16) & 0xFFu));
        const float w3 = static_cast<float>(static_cast<int8_t>((u0 >> 24) & 0xFFu));
        const float w4 = static_cast<float>(static_cast<int8_t>(u1 & 0xFFu));
        const float w5 = static_cast<float>(static_cast<int8_t>((u1 >> 8) & 0xFFu));
        const float w6 = static_cast<float>(static_cast<int8_t>((u1 >> 16) & 0xFFu));
        const float w7 = static_cast<float>(static_cast<int8_t>((u1 >> 24) & 0xFFu));

        #pragma unroll
        for (uint32_t b = 0u; b < B_CAP; ++b) {
            if (b < batch_b) {
                // 1 aligned 16-byte load for 8 consecutive FP16 activations
                const uint4 xq = __ldg(reinterpret_cast<const uint4*>(
                    X_fp16 + static_cast<size_t>(b) * in_dim + elem_off));
                const float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&xq.x));
                const float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&xq.y));
                const float2 x45 = __half22float2(*reinterpret_cast<const __half2*>(&xq.z));
                const float2 x67 = __half22float2(*reinterpret_cast<const __half2*>(&xq.w));

                float blk_dot = 0.0f;
                blk_dot = fmaf(w0, x01.x, blk_dot);
                blk_dot = fmaf(w1, x01.y, blk_dot);
                blk_dot = fmaf(w2, x23.x, blk_dot);
                blk_dot = fmaf(w3, x23.y, blk_dot);
                blk_dot = fmaf(w4, x45.x, blk_dot);
                blk_dot = fmaf(w5, x45.y, blk_dot);
                blk_dot = fmaf(w6, x67.x, blk_dot);
                blk_dot = fmaf(w7, x67.y, blk_dot);
                acc[b]  = fmaf(d_w, blk_dot, acc[b]);
            }
        }
    }

    #pragma unroll
    for (uint32_t b = 0u; b < B_CAP; ++b) {
        if (b < batch_b) {
            const float s = warp_sum_df2(acc[b]);
            if (lane == 0u) {
                Y[static_cast<size_t>(b) * out_dim + row] = s;
            }
        }
    }
}

// 4 warps/block (128 threads), 1 warp per output row, ZERO __syncthreads()!
// Coalesced layout: 8 threads per block_q8_0 (1 warp processes 4 contiguous blocks = 128 elements/iter).
// Each thread reads 4 contiguous int8 weights via alignment-safe uint16_t loads and accumulates across all B tokens.
template <uint32_t B_CAP>
__global__ void matmul_q8_0_batch_coalesced_kernel(
    const uint8_t* __restrict__ W,
    const float*   __restrict__ X,
    float*         __restrict__ Y,
    uint32_t                    in_dim,
    uint32_t                    out_dim,
    uint32_t                    batch_b
) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = blockIdx.x * 4u + warp_id;
    if (row >= out_dim) return;

    const uint32_t blk_in_warp = lane >> 3; // 0..3
    const uint32_t sub         = lane & 7u; // 0..7 (4 int8s per thread)

    const uint32_t n_blocks   = in_dim >> 5;
    const size_t   row_stride = static_cast<size_t>(n_blocks) * 34u;
    const uint8_t* row_ptr    = W + static_cast<size_t>(row) * row_stride;

    float acc[B_CAP];
    #pragma unroll
    for (uint32_t b = 0u; b < B_CAP; ++b) acc[b] = 0.0f;

    for (uint32_t blk_i = blk_in_warp; blk_i < n_blocks; blk_i += 4u) {
        const uint8_t*  blk   = row_ptr + static_cast<size_t>(blk_i) * 34u;
        const uint16_t* w_u16 = reinterpret_cast<const uint16_t*>(blk);
        const float     d     = __half2float(__ushort_as_half(__ldg(w_u16)));
        const uint16_t  q01   = __ldg(w_u16 + 1u + sub * 2u);
        const uint16_t  q23   = __ldg(w_u16 + 2u + sub * 2u);

        const float w0 = d * static_cast<float>(static_cast<int8_t>(q01 & 0xFFu));
        const float w1 = d * static_cast<float>(static_cast<int8_t>(q01 >> 8));
        const float w2 = d * static_cast<float>(static_cast<int8_t>(q23 & 0xFFu));
        const float w3 = d * static_cast<float>(static_cast<int8_t>(q23 >> 8));

        const uint32_t xi = (blk_i << 5) + (sub << 2);
        #pragma unroll
        for (uint32_t b = 0u; b < B_CAP; ++b) {
            if (b < batch_b) {
                const float* xb = X + static_cast<size_t>(b) * in_dim + xi;
                acc[b] = fmaf(w0, __ldg(xb + 0u), acc[b]);
                acc[b] = fmaf(w1, __ldg(xb + 1u), acc[b]);
                acc[b] = fmaf(w2, __ldg(xb + 2u), acc[b]);
                acc[b] = fmaf(w3, __ldg(xb + 3u), acc[b]);
            }
        }
    }

    #pragma unroll
    for (uint32_t b = 0u; b < B_CAP; ++b) {
        if (b < batch_b) {
            const float s = warp_sum_df2(acc[b]);
            if (lane == 0u) {
                Y[static_cast<size_t>(b) * out_dim + row] = s;
            }
        }
    }
}

// Vectorized __nv_bfloat162 barrier-free L1-cached BF16 GEMM (4 warps/block, 1 warp per row).
template <uint32_t B_CAP>
__global__ void matmul_bf16_batch_l1_kernel(
    const __nv_bfloat16* __restrict__ W,
    const float*         __restrict__ X,
    float*               __restrict__ Y,
    uint32_t                          in_dim,
    uint32_t                          out_dim,
    uint32_t                          batch_b
) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = blockIdx.x * 4u + warp_id;
    if (row >= out_dim) return;

    const auto*    row_bf2 = reinterpret_cast<const __nv_bfloat162*>(W + static_cast<size_t>(row) * in_dim);
    const uint32_t n_pairs = in_dim >> 1;

    float acc[B_CAP];
    #pragma unroll
    for (uint32_t b = 0u; b < B_CAP; ++b) acc[b] = 0.0f;

    for (uint32_t i = lane; i < n_pairs; i += kWarpSize) {
        const __nv_bfloat162 wp = __ldg(row_bf2 + i);
        const float2         wf = __bfloat1622float2(wp);
        const uint32_t       xi = i << 1;
        #pragma unroll
        for (uint32_t b = 0u; b < B_CAP; ++b) {
            if (b < batch_b) {
                const float* xb = X + static_cast<size_t>(b) * in_dim + xi;
                acc[b] = fmaf(wf.x, __ldg(xb + 0u), acc[b]);
                acc[b] = fmaf(wf.y, __ldg(xb + 1u), acc[b]);
            }
        }
    }

    #pragma unroll
    for (uint32_t b = 0u; b < B_CAP; ++b) {
        if (b < batch_b) {
            const float s = warp_sum_df2(acc[b]);
            if (lane == 0u) {
                Y[static_cast<size_t>(b) * out_dim + row] = s;
            }
        }
    }
}

// FP32 multi-row matmul for candidate_selector.hidden_projection [256, 2048].
template <uint32_t B_CAP>
__global__ void matmul_f32_batch_kernel(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float*       __restrict__ Y,
    uint32_t                  in_dim,
    uint32_t                  out_dim,
    uint32_t                  batch_b
) {
    const uint32_t row  = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    if (row >= out_dim) return;

    const float* row_ptr = W + static_cast<size_t>(row) * in_dim;

    float acc[B_CAP];
    #pragma unroll
    for (uint32_t b = 0u; b < B_CAP; ++b) acc[b] = 0.0f;

    for (uint32_t i = lane; i < in_dim; i += kWarpSize) {
        const float w = row_ptr[i];
        #pragma unroll
        for (uint32_t b = 0u; b < B_CAP; ++b) {
            if (b < batch_b) {
                acc[b] = fmaf(w, X[static_cast<size_t>(b) * in_dim + i], acc[b]);
            }
        }
    }

    #pragma unroll
    for (uint32_t b = 0u; b < B_CAP; ++b) {
        if (b < batch_b) {
            const float s = warp_sum_df2(acc[b]);
            if (lane == 0u) {
                Y[static_cast<size_t>(b) * out_dim + row] = s;
            }
        }
    }
}

// Multi-row indexed Q6_K draft LM head (reads each active Q6_K row ONCE across S <= 7 slots).
struct BlockQ6KDF2 {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
};
static_assert(sizeof(BlockQ6KDF2) == 210, "BlockQ6KDF2 must be 210 bytes");

template <uint32_t S_CAP>
__global__ void q6k_indexed_matvec_batch_kernel(
    const uint8_t* __restrict__ d_weight,
    size_t                      row_stride_bytes,
    const int32_t* __restrict__ d_active_ids,
    const float*   __restrict__ d_x_batch,
    float*         __restrict__ d_y_logits,
    uint32_t                    in_dim,
    uint32_t                    v_active,
    uint32_t                    num_slots
) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t out_idx = blockIdx.x * 4u + warp_id;
    if (out_idx >= v_active) return;

    const int32_t row_id = __ldg(d_active_ids + out_idx);
    if (row_id < 0) {
        if (lane == 0u) {
            #pragma unroll
            for (uint32_t s = 0u; s < S_CAP; ++s) {
                if (s < num_slots) {
                    d_y_logits[static_cast<size_t>(s) * v_active + out_idx] = -1.0e30f;
                }
            }
        }
        return;
    }

    const uint8_t* row_ptr  = d_weight + static_cast<size_t>(row_id) * row_stride_bytes;
    const uint32_t n_blocks = in_dim >> 8;
    const uint32_t is       = lane >> 4;

    float acc[S_CAP];
    #pragma unroll
    for (uint32_t s = 0u; s < S_CAP; ++s) acc[s] = 0.0f;

    for (uint32_t b = 0u; b < n_blocks; ++b) {
        const auto* blk = reinterpret_cast<const BlockQ6KDF2*>(
            row_ptr + static_cast<size_t>(b) * sizeof(BlockQ6KDF2));
        const float d = load_half_unaligned_df2(reinterpret_cast<const uint8_t*>(&blk->d));

        float blk_acc[S_CAP];
        #pragma unroll
        for (uint32_t s = 0u; s < S_CAP; ++s) blk_acc[s] = 0.0f;

        #pragma unroll
        for (uint32_t half_idx = 0u; half_idx < 2u; ++half_idx) {
            const uint8_t* ql = blk->ql     + half_idx * 64u;
            const uint8_t* qh = blk->qh     + half_idx * 32u;
            const int8_t*  sc = blk->scales + half_idx * 8u;

            const uint8_t ql0 = __ldg(ql + lane);
            const uint8_t ql1 = __ldg(ql + lane + 32u);
            const uint8_t qh0 = __ldg(qh + lane);

            const float w0 = static_cast<float>(__ldg(sc + is + 0u)) * static_cast<float>(static_cast<int>((ql0 & 0x0Fu) | ((qh0 & 0x03u) << 4)) - 32);
            const float w1 = static_cast<float>(__ldg(sc + is + 2u)) * static_cast<float>(static_cast<int>((ql1 & 0x0Fu) | (((qh0 >> 2) & 0x03u) << 4)) - 32);
            const float w2 = static_cast<float>(__ldg(sc + is + 4u)) * static_cast<float>(static_cast<int>((ql0 >> 4)    | (((qh0 >> 4) & 0x03u) << 4)) - 32);
            const float w3 = static_cast<float>(__ldg(sc + is + 6u)) * static_cast<float>(static_cast<int>((ql1 >> 4)    | (((qh0 >> 6) & 0x03u) << 4)) - 32);

            const uint32_t x_off = b * 256u + half_idx * 128u + lane;
            #pragma unroll
            for (uint32_t s = 0u; s < S_CAP; ++s) {
                if (s < num_slots) {
                    const float* xn = d_x_batch + static_cast<size_t>(s) * in_dim + x_off;
                    blk_acc[s] = fmaf(w0, __ldg(xn + 0u),  blk_acc[s]);
                    blk_acc[s] = fmaf(w1, __ldg(xn + 32u), blk_acc[s]);
                    blk_acc[s] = fmaf(w2, __ldg(xn + 64u), blk_acc[s]);
                    blk_acc[s] = fmaf(w3, __ldg(xn + 96u), blk_acc[s]);
                }
            }
        }
        #pragma unroll
        for (uint32_t s = 0u; s < S_CAP; ++s) {
            acc[s] = fmaf(d, blk_acc[s], acc[s]);
        }
    }

    #pragma unroll
    for (uint32_t s = 0u; s < S_CAP; ++s) {
        if (s < num_slots) {
            const float sum = warp_sum_df2(acc[s]);
            if (lane == 0u) {
                d_y_logits[static_cast<size_t>(s) * v_active + out_idx] = sum;
            }
        }
    }
}

// Batch RMSNorm: 1 block (256 threads) per row.
__global__ void rmsnorm_batch_kernel(
    const float* __restrict__ X,
    const float* __restrict__ W,
    float*       __restrict__ Y,
    uint32_t                  dim,
    float                     eps
) {
    const uint32_t row  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const float* xr = X + static_cast<size_t>(row) * dim;
    float*       yr = Y + static_cast<size_t>(row) * dim;

    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        const float v = xr[i];
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum_df2(ss);

    __shared__ float s_warps[8];
    if (lane == 0u) s_warps[warp] = ss;
    __syncthreads();

    if (warp == 0u) {
        float tot = (lane < 8u) ? s_warps[lane] : 0.0f;
        tot = warp_sum_df2(tot);
        if (lane == 0u) {
            s_warps[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
        }
    }
    __syncthreads();
    const float inv_rms = s_warps[0];

    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        yr[i] = xr[i] * inv_rms * W[i];
    }
}

// 2-tap grouped dynamic causal conv matching tools/convert_dflash2.py.
__global__ void grouped_conv_batch_kernel(
    const float* __restrict__ X,
    const float* __restrict__ base_k,
    const float* __restrict__ coeffs,
    const float* __restrict__ residual,
    float*       __restrict__ Y,
    uint32_t                  hidden_dim,
    uint32_t                  group_size,
    uint32_t                  n_groups,
    uint32_t                  batch_b,
    int                       side,
    bool                      add_residual
) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t tot = batch_b * hidden_dim;
    if (idx >= tot) return;

    const uint32_t b     = idx / hidden_dim;
    const uint32_t c     = idx - b * hidden_dim;
    const uint32_t group = c / group_size;

    const uint32_t coeff_stride = 4u * n_groups;
    const uint32_t base_off0    = static_cast<uint32_t>(side) * (2u * hidden_dim) + c;
    const uint32_t base_off1    = base_off0 + hidden_dim;
    const uint32_t c_off0       = b * coeff_stride + static_cast<uint32_t>(side) * (2u * n_groups) + group;
    const uint32_t c_off1       = c_off0 + n_groups;

    const float w0 = base_k[base_off0] + coeffs[c_off0];
    const float w1 = base_k[base_off1] + coeffs[c_off1];

    float val = w0 * X[idx];
    if (b > 0u) {
        val = fmaf(w1, X[idx - hidden_dim], val);
    }
    if (add_residual && residual != nullptr) {
        val += residual[idx];
    }
    Y[idx] = val;
}

__global__ void qk_norm_rope_batch_kernel(
    float*          __restrict__ qk,
    const float*    __restrict__ norm_w,
    uint32_t                     n_heads,
    uint32_t                     head_dim,
    uint32_t                     pos0_imm,
    const uint32_t* __restrict__ d_pos_ctx,
    float                        rope_theta,
    float                        eps
) {
    const uint32_t h    = blockIdx.x;
    const uint32_t b    = blockIdx.y;
    const uint32_t i    = threadIdx.x;
    const uint32_t pos0 = d_pos_ctx ? d_pos_ctx[0] : pos0_imm;
    const uint32_t pos  = pos0 + b;

    float* vec = qk + (static_cast<size_t>(b) * n_heads + h) * head_dim;

    const float v = (i < head_dim) ? vec[i] : 0.0f;
    float ss = warp_sum_df2(v * v);

    __shared__ float s_warps[8];
    const uint32_t warp = i >> 5;
    const uint32_t lane = i & 31u;
    if (lane == 0u) s_warps[warp] = ss;
    __syncthreads();

    if (warp == 0u) {
        const uint32_t n_warps = (head_dim + 31u) >> 5;
        float tot = (lane < n_warps) ? s_warps[lane] : 0.0f;
        tot = warp_sum_df2(tot);
        if (lane == 0u) s_warps[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    __shared__ float s_normed[256];
    if (i < head_dim) {
        s_normed[i] = v * s_warps[0] * norm_w[i];
    }
    __syncthreads();

    if (i < head_dim) {
        const uint32_t half_d = head_dim >> 1;
        const uint32_t pair   = (i < half_d) ? i : (i - half_d);
        const double   freq   = pow(static_cast<double>(rope_theta),
                                    -2.0 * static_cast<double>(pair) / static_cast<double>(head_dim));
        const double   ang    = static_cast<double>(pos) * freq;
        const float    c      = static_cast<float>(cos(ang));
        const float    s      = static_cast<float>(sin(ang));
        if (i < half_d) {
            vec[i] = s_normed[i] * c - s_normed[i + half_d] * s;
        } else {
            vec[i] = s_normed[i - half_d] * s + s_normed[i] * c;
        }
    }
}

__global__ void write_ctx_kv_ring_kernel(
    const float* __restrict__ k_ctx,
    const float* __restrict__ v_ctx,
    __half*      __restrict__ k_ring,
    __half*      __restrict__ v_ring,
    uint32_t*    __restrict__ pos_ring,
    uint32_t                  n_kv,
    uint32_t                  head_dim,
    uint32_t                  ring_size,
    uint32_t                  start_pos
) {
    const uint32_t t    = blockIdx.x;
    const uint32_t pos  = start_pos + t;
    const uint32_t slot = pos % ring_size;
    const uint32_t kv_d = n_kv * head_dim;

    if (threadIdx.x == 0u) {
        pos_ring[slot] = pos;
    }

    const float*  ks = k_ctx + static_cast<size_t>(t) * kv_d;
    const float*  vs = v_ctx + static_cast<size_t>(t) * kv_d;
    __half*       kd = k_ring + static_cast<size_t>(slot) * kv_d;
    __half*       vd = v_ring + static_cast<size_t>(slot) * kv_d;

    for (uint32_t i = threadIdx.x; i < kv_d; i += blockDim.x) {
        kd[i] = __float2half(ks[i]);
        vd[i] = __float2half(vs[i]);
    }
}

__global__ void swa_gqa_attend_batch_kernel(
    const float*    __restrict__ q_blk,
    const float*    __restrict__ k_blk,
    const float*    __restrict__ v_blk,
    const __half*   __restrict__ k_ring,
    const __half*   __restrict__ v_ring,
    const uint32_t* __restrict__ pos_ring,
    float*          __restrict__ out,
    uint32_t                     n_q,
    uint32_t                     n_kv,
    uint32_t                     head_dim,
    uint32_t                     batch_b,
    uint32_t                     ctx_len_imm,
    uint32_t                     pos_anchor_imm,
    const uint32_t* __restrict__ d_pos_ctx,
    uint32_t                     sliding_window,
    uint32_t                     ring_size,
    bool                         is_causal
) {
    const uint32_t qh   = blockIdx.x;
    const uint32_t b    = blockIdx.y;
    const uint32_t d    = threadIdx.x;
    const uint32_t kvh  = qh / (n_q / n_kv);
    const uint32_t kv_d = n_kv * head_dim;

    const uint32_t pos_anchor = d_pos_ctx ? d_pos_ctx[0] : pos_anchor_imm;
    const uint32_t ctx_len    = d_pos_ctx ? d_pos_ctx[1] : ctx_len_imm;

    const float scale = rsqrtf(static_cast<float>(head_dim));
    const float q_val = q_blk[(static_cast<size_t>(b) * n_q + qh) * head_dim + d];

    __shared__ float s_warps[4];
    __shared__ float s_dot;
    const uint32_t warp = d >> 5;
    const uint32_t lane = d & 31u;

    const uint32_t q_pos  = pos_anchor + b;
    const uint32_t k_lo   = (q_pos + 1u > sliding_window) ? (q_pos + 1u - sliding_window) : 0u;
    const uint32_t ctx_hi = (ctx_len < pos_anchor) ? ctx_len : pos_anchor;
    const uint32_t blk_hi = is_causal ? (b + 1u) : batch_b;

    float m_run = -FLT_MAX;
    float l_run = 0.0f;
    float o_acc = 0.0f;

    auto attend_step = [&](float k_val, float v_val) {
        float part = warp_sum_df2(q_val * k_val);
        if (lane == 0u) s_warps[warp] = part;
        __syncthreads();
        if (warp == 0u) {
            float tot = (lane < 4u) ? s_warps[lane] : 0.0f;
            tot = warp_sum_df2(tot);
            if (lane == 0u) s_dot = tot * scale;
        }
        __syncthreads();

        const float score = s_dot;
        const float m_new = fmaxf(m_run, score);
        const float alpha = (m_run == -FLT_MAX) ? 0.0f : expf(m_run - m_new);
        const float beta  = expf(score - m_new);
        o_acc = o_acc * alpha + beta * v_val;
        l_run = l_run * alpha + beta;
        m_run = m_new;
    };

    for (uint32_t kp = k_lo; kp < ctx_hi; ++kp) {
        const uint32_t slot = kp % ring_size;
        if (pos_ring[slot] != kp) continue;
        const size_t off = static_cast<size_t>(slot) * kv_d + kvh * head_dim + d;
        attend_step(__half2float(k_ring[off]), __half2float(v_ring[off]));
    }

    for (uint32_t j = 0u; j < blk_hi; ++j) {
        const size_t off = (static_cast<size_t>(j) * n_kv + kvh) * head_dim + d;
        attend_step(k_blk[off], v_blk[off]);
    }

    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    out[(static_cast<size_t>(b) * n_q + qh) * head_dim + d] = o_acc * inv_l;
}

__global__ void scatter_tap_batch_kernel(
    const float* __restrict__ branch_in,
    float*       __restrict__ taps_out,
    uint32_t                  n_tokens,
    uint32_t                  tap_idx,
    uint32_t                  hidden_dim
) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t tot = n_tokens * hidden_dim;
    if (idx >= tot) return;
    const uint32_t t = idx / hidden_dim;
    const uint32_t c = idx - t * hidden_dim;
    taps_out[static_cast<size_t>(t) * (5u * hidden_dim) + static_cast<size_t>(tap_idx) * hidden_dim + c] =
        branch_in[idx];
}

__global__ void fill_block_mask_embd_kernel(
    const float* __restrict__ anchor_embd,
    const float* __restrict__ mask_embd,
    float*       __restrict__ blk_embd_out,
    uint32_t                  hidden_dim,
    uint32_t                  block_len
) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t tot = block_len * hidden_dim;
    if (idx >= tot) return;
    const uint32_t b = idx / hidden_dim;
    const uint32_t c = idx - b * hidden_dim;
    blk_embd_out[idx] = (b == 0u) ? anchor_embd[c] : mask_embd[c];
}

__global__ void swiglu_batch_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float*       __restrict__ out,
    uint32_t                  n
) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
}

// 2-Stage Parallel Top-16 Extraction + exact full-vocab logsumexp (64 blocks/row -> 1,024 candidates -> final 16).
__global__ void topk16_stage1_kernel(
    const float* __restrict__ logits,
    int32_t*     __restrict__ stage_ids,
    float*       __restrict__ stage_vals,
    float*       __restrict__ stage_lse_m,
    float*       __restrict__ stage_lse_s,
    uint32_t                  vocab_n
) {
    constexpr uint32_t kChunks = 64u;
    const uint32_t chunk = blockIdx.x;
    const uint32_t row   = blockIdx.y;
    const uint32_t tid   = threadIdx.x;

    const uint32_t slice = (vocab_n + kChunks - 1u) / kChunks;
    const uint32_t i_beg = chunk * slice;
    const uint32_t i_end = min(vocab_n, i_beg + slice);
    const float*   lr    = logits + static_cast<size_t>(row) * vocab_n;

    float   lv[16];
    int32_t li[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) { lv[k] = -FLT_MAX; li[k] = 0; }

    float m_loc = -FLT_MAX;
    float s_loc = 0.0f;

    for (uint32_t i = i_beg + tid; i < i_end; i += blockDim.x) {
        const float v = __ldg(lr + i);
        if (stage_lse_m && stage_lse_s && v > -1.0e20f) {
            if (v > m_loc) {
                s_loc = s_loc * expf(m_loc - v) + 1.0f;
                m_loc = v;
            } else {
                s_loc += expf(v - m_loc);
            }
        }
        if (v > lv[15]) {
            int pos = 15;
            while (pos > 0 && v > lv[pos - 1]) {
                lv[pos] = lv[pos - 1];
                li[pos] = li[pos - 1];
                --pos;
            }
            lv[pos] = v;
            li[pos] = static_cast<int32_t>(i);
        }
    }

    __shared__ float   s_val[8];
    __shared__ float   s_lse_s[8];
    __shared__ int32_t s_tid[8];
    __shared__ int32_t s_win_tid;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (stage_lse_m && stage_lse_s) {
        float wm = m_loc;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            wm = fmaxf(wm, __shfl_xor_sync(0xFFFFFFFFu, wm, off));
        }
        float ws = (m_loc > -1.0e20f) ? (s_loc * expf(m_loc - wm)) : 0.0f;
        ws = warp_sum_df2(ws);
        if (lane == 0u) {
            s_val[warp]   = wm;
            s_lse_s[warp] = ws;
        }
        __syncthreads();
        if (warp == 0u) {
            float bm = (lane < 8u) ? s_val[lane] : -FLT_MAX;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, off));
            }
            float bs = (lane < 8u && s_val[lane] > -1.0e20f) ? (s_lse_s[lane] * expf(s_val[lane] - bm)) : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                bs += __shfl_down_sync(0xFFFFFFFFu, bs, off);
            }
            if (lane == 0u) {
                stage_lse_m[static_cast<size_t>(row) * kChunks + chunk] = bm;
                stage_lse_s[static_cast<size_t>(row) * kChunks + chunk] = bs;
            }
        }
        __syncthreads();
    }

    int ptr = 0;
    const size_t out_base = (static_cast<size_t>(row) * kChunks + chunk) * 16u;

    for (int k = 0; k < 16; ++k) {
        float   mv = (ptr < 16) ? lv[ptr] : -FLT_MAX;
        int32_t mt = static_cast<int32_t>(tid);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_down_sync(0xFFFFFFFFu, mv, off);
            const int32_t ot = __shfl_down_sync(0xFFFFFFFFu, mt, off);
            if (ov > mv) { mv = ov; mt = ot; }
        }
        if (lane == 0u) { s_val[warp] = mv; s_tid[warp] = mt; }
        __syncthreads();
        if (warp == 0u) {
            float   wv = (lane < 8u) ? s_val[lane] : -FLT_MAX;
            int32_t wt = (lane < 8u) ? s_tid[lane] : 0;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float   ov = __shfl_down_sync(0xFFFFFFFFu, wv, off);
                const int32_t ot = __shfl_down_sync(0xFFFFFFFFu, wt, off);
                if (ov > wv) { wv = ov; wt = ot; }
            }
            if (lane == 0u) s_win_tid = wt;
        }
        __syncthreads();
        if (static_cast<int32_t>(tid) == s_win_tid) {
            stage_ids[out_base + k]  = li[ptr];
            stage_vals[out_base + k] = lv[ptr];
            ++ptr;
        }
        __syncthreads();
    }
}

__global__ void topk16_stage2_kernel(
    const int32_t* __restrict__ stage_ids,
    const float*   __restrict__ stage_vals,
    const float*   __restrict__ stage_lse_m,
    const float*   __restrict__ stage_lse_s,
    const int32_t* __restrict__ vocab_map,
    int32_t*       __restrict__ out_ids,
    float*         __restrict__ out_vals,
    float*         __restrict__ out_row_lse
) {
    constexpr uint32_t kChunks = 64u;
    constexpr uint32_t kCand   = kChunks * 16u; // 1024
    const uint32_t row = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const size_t base  = static_cast<size_t>(row) * kCand;

    // Exact full-vocab logsumexp merge across the 64 chunks (warps 0 & 1)
    __shared__ float lm_f[2], ls_f[2];
    if (out_row_lse && stage_lse_m && stage_lse_s && tid < 64u) {
        const uint32_t warp = tid >> 5;
        const uint32_t lane = tid & 31u;
        const float m0 = stage_lse_m[static_cast<size_t>(row) * kChunks + tid];
        const float s0 = stage_lse_s[static_cast<size_t>(row) * kChunks + tid];
        float wm = m0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xFFFFFFFFu, wm, off));
        float ws = (m0 > -1.0e20f) ? (s0 * expf(m0 - wm)) : 0.0f;
        ws = warp_sum_df2(ws);
        if (lane == 0u) { lm_f[warp] = wm; ls_f[warp] = ws; }
    }
    __syncthreads();
    if (out_row_lse && stage_lse_m && stage_lse_s && tid == 0u) {
        const float gm = fmaxf(lm_f[0], lm_f[1]);
        const float gs = ((lm_f[0] > -1.0e20f) ? ls_f[0] * expf(lm_f[0] - gm) : 0.0f) +
                         ((lm_f[1] > -1.0e20f) ? ls_f[1] * expf(lm_f[1] - gm) : 0.0f);
        out_row_lse[row] = (gs > 0.0f) ? (gm + logf(gs)) : gm;
    }

    float   lv[16];
    int32_t li[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) { lv[k] = -FLT_MAX; li[k] = 0; }

    for (uint32_t i = tid; i < kCand; i += blockDim.x) {
        const float v = stage_vals[base + i];
        if (v > lv[15]) {
            const int32_t id = stage_ids[base + i];
            int pos = 15;
            while (pos > 0 && v > lv[pos - 1]) {
                lv[pos] = lv[pos - 1];
                li[pos] = li[pos - 1];
                --pos;
            }
            lv[pos] = v;
            li[pos] = id;
        }
    }

    __shared__ float   s_val[8];
    __shared__ int32_t s_tid[8];
    __shared__ int32_t s_win_tid;
    int ptr = 0;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    for (int k = 0; k < 16; ++k) {
        float   mv = (ptr < 16) ? lv[ptr] : -FLT_MAX;
        int32_t mt = static_cast<int32_t>(tid);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_down_sync(0xFFFFFFFFu, mv, off);
            const int32_t ot = __shfl_down_sync(0xFFFFFFFFu, mt, off);
            if (ov > mv) { mv = ov; mt = ot; }
        }
        if (lane == 0u) { s_val[warp] = mv; s_tid[warp] = mt; }
        __syncthreads();
        if (warp == 0u) {
            float   wv = (lane < 8u) ? s_val[lane] : -FLT_MAX;
            int32_t wt = (lane < 8u) ? s_tid[lane] : 0;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float   ov = __shfl_down_sync(0xFFFFFFFFu, wv, off);
                const int32_t ot = __shfl_down_sync(0xFFFFFFFFu, wt, off);
                if (ov > wv) { wv = ov; wt = ot; }
            }
            if (lane == 0u) s_win_tid = wt;
        }
        __syncthreads();
        if (static_cast<int32_t>(tid) == s_win_tid) {
            const int32_t local_id  = li[ptr];
            out_ids[row * 16u + k]  = vocab_map ? vocab_map[local_id] : local_id;
            out_vals[row * 16u + k] = lv[ptr];
            ++ptr;
        }
        __syncthreads();
    }
}

__global__ void topk16_rows_kernel(
    const float*   __restrict__ logits,
    const int32_t* __restrict__ vocab_map,
    int32_t*       __restrict__ out_ids,
    float*         __restrict__ out_vals,
    uint32_t                    vocab_n
) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float*   lr  = logits + static_cast<size_t>(row) * vocab_n;

    float   lv[16];
    int32_t li[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        lv[k] = -FLT_MAX;
        li[k] = 0;
    }

    for (uint32_t i = tid; i < vocab_n; i += blockDim.x) {
        const float v = lr[i];
        if (v > lv[15]) {
            int pos = 15;
            while (pos > 0 && v > lv[pos - 1]) {
                lv[pos] = lv[pos - 1];
                li[pos] = li[pos - 1];
                --pos;
            }
            lv[pos] = v;
            li[pos] = static_cast<int32_t>(i);
        }
    }

    __shared__ float   s_val[8];
    __shared__ int32_t s_tid[8];
    __shared__ int32_t s_win_tid;
    int ptr = 0;

    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    for (int k = 0; k < 16; ++k) {
        float   mv = (ptr < 16) ? lv[ptr] : -FLT_MAX;
        int32_t mt = static_cast<int32_t>(tid);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_down_sync(0xFFFFFFFFu, mv, off);
            const int32_t ot = __shfl_down_sync(0xFFFFFFFFu, mt, off);
            if (ov > mv) { mv = ov; mt = ot; }
        }
        if (lane == 0u) {
            s_val[warp] = mv;
            s_tid[warp] = mt;
        }
        __syncthreads();

        if (warp == 0u) {
            float   wv = (lane < 8u) ? s_val[lane] : -FLT_MAX;
            int32_t wt = (lane < 8u) ? s_tid[lane] : 0;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float   ov = __shfl_down_sync(0xFFFFFFFFu, wv, off);
                const int32_t ot = __shfl_down_sync(0xFFFFFFFFu, wt, off);
                if (ov > wv) { wv = ov; wt = ot; }
            }
            if (lane == 0u) s_win_tid = wt;
        }
        __syncthreads();

        if (static_cast<int32_t>(tid) == s_win_tid) {
            const int32_t local_id = li[ptr];
            out_ids[row * 16u + k]  = vocab_map ? vocab_map[local_id] : local_id;
            out_vals[row * 16u + k] = lv[ptr];
            ++ptr;
        }
        __syncthreads();
    }
}

} // namespace

// ---------- Public Launchers ----------

void dflash2_fp32_to_fp16_batch(
    const float* d_x,
    __half*      d_x_fp16,
    uint32_t     elems,
    cudaStream_t stream
) {
    if (elems == 0u) return;
    fp32_to_fp16_batch_kernel<<<(elems + 255u) / 256u, 256u, 0, stream>>>(d_x, d_x_fp16, elems);
}

void dflash2_matmul_q8_0_soa_fp16_batch(
    const DFlash2Q8SoA& W,
    const __half*       d_x_fp16,
    float*              d_y,
    uint32_t            in_dim,
    uint32_t            out_dim,
    uint32_t            batch_b,
    cudaStream_t        stream
) {
    if (batch_b == 0u || out_dim == 0u) return;
    const uint32_t grid = (out_dim + 3u) / 4u;
    if (batch_b <= 4u) {
        matmul_q8_0_soa_fp16_batch_kernel<4u><<<grid, 128u, 0, stream>>>(
            W.qs, W.scales, d_x_fp16, d_y, in_dim, out_dim, batch_b);
    } else {
        matmul_q8_0_soa_fp16_batch_kernel<8u><<<grid, 128u, 0, stream>>>(
            W.qs, W.scales, d_x_fp16, d_y, in_dim, out_dim, batch_b);
    }
}

void dflash2_matmul_q8_0_batch(
    const void*  d_w_q8_0,
    const float* d_x,
    float*       d_y,
    uint32_t     in_dim,
    uint32_t     out_dim,
    uint32_t     batch_b,
    cudaStream_t stream
) {
    if (batch_b == 0u || out_dim == 0u) return;
    const uint32_t grid = (out_dim + 3u) / 4u;
    if (batch_b <= 4u) {
        matmul_q8_0_batch_coalesced_kernel<4u><<<grid, 128u, 0, stream>>>(
            static_cast<const uint8_t*>(d_w_q8_0), d_x, d_y, in_dim, out_dim, batch_b);
    } else {
        matmul_q8_0_batch_coalesced_kernel<8u><<<grid, 128u, 0, stream>>>(
            static_cast<const uint8_t*>(d_w_q8_0), d_x, d_y, in_dim, out_dim, batch_b);
    }
}

void dflash2_matmul_bf16_batch(
    const void*  d_w_bf16,
    const float* d_x,
    float*       d_y,
    uint32_t     in_dim,
    uint32_t     out_dim,
    uint32_t     batch_b,
    cudaStream_t stream
) {
    if (batch_b == 0u || out_dim == 0u) return;
    const uint32_t grid = (out_dim + 3u) / 4u;
    if (batch_b <= 4u) {
        matmul_bf16_batch_l1_kernel<4u><<<grid, 128u, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(d_w_bf16), d_x, d_y, in_dim, out_dim, batch_b);
    } else {
        matmul_bf16_batch_l1_kernel<8u><<<grid, 128u, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(d_w_bf16), d_x, d_y, in_dim, out_dim, batch_b);
    }
}

void dflash2_rmsnorm_batch(
    const float* d_x,
    const float* d_w,
    float*       d_y,
    uint32_t     dim,
    uint32_t     batch_b,
    float        eps,
    cudaStream_t stream
) {
    if (batch_b == 0u) return;
    rmsnorm_batch_kernel<<<batch_b, 256u, 0, stream>>>(d_x, d_w, d_y, dim, eps);
}

void dflash2_grouped_conv_batch(
    const float* d_x,
    const float* d_base_kernel,
    const float* d_coeffs,
    const float* d_residual,
    float*       d_y,
    uint32_t     hidden_dim,
    uint32_t     group_size,
    uint32_t     batch_b,
    int          side,
    bool         add_residual,
    cudaStream_t stream
) {
    if (batch_b == 0u) return;
    const uint32_t tot      = batch_b * hidden_dim;
    const uint32_t grid     = (tot + 255u) / 256u;
    const uint32_t n_groups = hidden_dim / group_size;
    grouped_conv_batch_kernel<<<grid, 256u, 0, stream>>>(
        d_x, d_base_kernel, d_coeffs, d_residual, d_y,
        hidden_dim, group_size, n_groups, batch_b, side, add_residual
    );
}

void dflash2_qk_norm_rope_batch(
    float*       d_qk,
    const float* d_norm_w,
    uint32_t     n_heads,
    uint32_t     head_dim,
    uint32_t     batch_b,
    uint32_t     pos0,
    float        rope_theta,
    float        eps,
    cudaStream_t stream
) {
    if (batch_b == 0u || n_heads == 0u) return;
    const dim3 grid(n_heads, batch_b);
    qk_norm_rope_batch_kernel<<<grid, head_dim, 0, stream>>>(
        d_qk, d_norm_w, n_heads, head_dim, pos0, nullptr, rope_theta, eps
    );
}

void dflash2_qk_norm_rope_batch_dpos(
    float*          d_qk,
    const float*    d_norm_w,
    uint32_t        n_heads,
    uint32_t        head_dim,
    uint32_t        batch_b,
    const uint32_t* d_pos_ctx,
    float           rope_theta,
    float           eps,
    cudaStream_t    stream
) {
    if (batch_b == 0u || n_heads == 0u) return;
    const dim3 grid(n_heads, batch_b);
    qk_norm_rope_batch_kernel<<<grid, head_dim, 0, stream>>>(
        d_qk, d_norm_w, n_heads, head_dim, 0u, d_pos_ctx, rope_theta, eps
    );
}

void dflash2_write_ctx_kv_ring(
    const float* d_k_ctx,
    const float* d_v_ctx,
    __half*      d_k_ring,
    __half*      d_v_ring,
    uint32_t*    d_pos_ring,
    uint32_t     n_kv,
    uint32_t     head_dim,
    uint32_t     ring_size,
    uint32_t     num_tokens,
    uint32_t     start_pos,
    cudaStream_t stream
) {
    if (num_tokens == 0u) return;
    write_ctx_kv_ring_kernel<<<num_tokens, 256u, 0, stream>>>(
        d_k_ctx, d_v_ctx, d_k_ring, d_v_ring, d_pos_ring,
        n_kv, head_dim, ring_size, start_pos
    );
}

void dflash2_swa_gqa_attend_batch(
    const float*    d_q_blk,
    const float*    d_k_blk,
    const float*    d_v_blk,
    const __half*   d_k_ring,
    const __half*   d_v_ring,
    const uint32_t* d_pos_ring,
    float*          d_out,
    uint32_t        n_q,
    uint32_t        n_kv,
    uint32_t        head_dim,
    uint32_t        batch_b,
    uint32_t        ctx_len,
    uint32_t        pos_anchor,
    uint32_t        sliding_window,
    bool            is_causal,
    cudaStream_t    stream
) {
    if (batch_b == 0u || n_q == 0u) return;
    const dim3 grid(n_q, batch_b);
    swa_gqa_attend_batch_kernel<<<grid, head_dim, 0, stream>>>(
        d_q_blk, d_k_blk, d_v_blk, d_k_ring, d_v_ring, d_pos_ring, d_out,
        n_q, n_kv, head_dim, batch_b, ctx_len, pos_anchor, nullptr, sliding_window, sliding_window, is_causal
    );
}

void dflash2_swa_gqa_attend_batch_dpos(
    const float*    d_q_blk,
    const float*    d_k_blk,
    const float*    d_v_blk,
    const __half*   d_k_ring,
    const __half*   d_v_ring,
    const uint32_t* d_pos_ring,
    float*          d_out,
    uint32_t        n_q,
    uint32_t        n_kv,
    uint32_t        head_dim,
    uint32_t        batch_b,
    const uint32_t* d_pos_ctx,
    uint32_t        sliding_window,
    bool            is_causal,
    cudaStream_t    stream
) {
    if (batch_b == 0u || n_q == 0u) return;
    const dim3 grid(n_q, batch_b);
    swa_gqa_attend_batch_kernel<<<grid, head_dim, 0, stream>>>(
        d_q_blk, d_k_blk, d_v_blk, d_k_ring, d_v_ring, d_pos_ring, d_out,
        n_q, n_kv, head_dim, batch_b, 0u, 0u, d_pos_ctx, sliding_window, sliding_window, is_causal
    );
}

void dflash2_scatter_tap_batch(
    const float* d_branch_in,
    float*       d_taps_out,
    uint32_t     n_tokens,
    uint32_t     tap_idx,
    uint32_t     hidden_dim,
    cudaStream_t stream
) {
    const uint32_t tot  = n_tokens * hidden_dim;
    const uint32_t grid = (tot + 255u) / 256u;
    scatter_tap_batch_kernel<<<grid, 256u, 0, stream>>>(
        d_branch_in, d_taps_out, n_tokens, tap_idx, hidden_dim
    );
}

void dflash2_fill_block_mask_embd(
    const float* d_anchor_embd,
    const float* d_mask_embd,
    float*       d_blk_embd_out,
    uint32_t     hidden_dim,
    uint32_t     block_len,
    cudaStream_t stream
) {
    const uint32_t tot  = block_len * hidden_dim;
    const uint32_t grid = (tot + 255u) / 256u;
    fill_block_mask_embd_kernel<<<grid, 256u, 0, stream>>>(
        d_anchor_embd, d_mask_embd, d_blk_embd_out, hidden_dim, block_len
    );
}

void gpu_q6k_indexed_matvec_batch(
    const void*    d_weight_q6_K,
    size_t         row_stride_bytes,
    const int32_t* d_active_ids,
    const float*   d_x_batch,
    float*         d_y_logits,
    uint32_t       in_dim,
    uint32_t       v_active,
    uint32_t       num_slots,
    cudaStream_t   stream
) {
    if (v_active == 0u || num_slots == 0u) return;
    const uint32_t grid = (v_active + 3u) / 4u;
    if (num_slots <= 3u) {
        q6k_indexed_matvec_batch_kernel<3u><<<grid, 128u, 0, stream>>>(
            static_cast<const uint8_t*>(d_weight_q6_K), row_stride_bytes,
            d_active_ids, d_x_batch, d_y_logits, in_dim, v_active, num_slots
        );
    } else {
        q6k_indexed_matvec_batch_kernel<7u><<<grid, 128u, 0, stream>>>(
            static_cast<const uint8_t*>(d_weight_q6_K), row_stride_bytes,
            d_active_ids, d_x_batch, d_y_logits, in_dim, v_active, num_slots
        );
    }
}

void dflash2_swiglu_batch(
    const float* d_gate,
    const float* d_up,
    float*       d_out,
    uint32_t     dim,
    uint32_t     batch_b,
    cudaStream_t stream
) {
    const uint32_t n    = dim * batch_b;
    const uint32_t grid = (n + 255u) / 256u;
    swiglu_batch_kernel<<<grid, 256u, 0, stream>>>(d_gate, d_up, d_out, n);
}

void dflash2_project_selector_hidden(
    const float* d_h_final_slots,
    const float* d_hidden_proj,
    float*       d_h_sel,
    uint32_t     hidden_dim,
    uint32_t     selector_rank,
    uint32_t     num_slots,
    cudaStream_t stream
) {
    if (num_slots == 0u || selector_rank == 0u) return;
    const uint32_t grid = (selector_rank + 3u) / 4u;
    matmul_f32_batch_kernel<8u><<<grid, 128u, 0, stream>>>(
        d_hidden_proj, d_h_final_slots, d_h_sel, hidden_dim, selector_rank, num_slots
    );
}

void dflash2_topk16_rows(
    const float*   d_logits,
    const int32_t* d_vocab_map,
    int32_t*       d_out_ids,
    float*         d_out_vals,
    uint32_t       vocab_n,
    uint32_t       num_rows,
    cudaStream_t   stream,
    int32_t*       d_stage_ids,
    float*         d_stage_vals,
    float*         d_stage_lse_m,
    float*         d_stage_lse_s,
    float*         d_out_row_lse
) {
    if (num_rows == 0u || vocab_n == 0u) return;
    if (d_stage_ids && d_stage_vals) {
        topk16_stage1_kernel<<<dim3(64u, num_rows), 256u, 0, stream>>>(
            d_logits, d_stage_ids, d_stage_vals, d_stage_lse_m, d_stage_lse_s, vocab_n
        );
        topk16_stage2_kernel<<<dim3(1u, num_rows), 256u, 0, stream>>>(
            d_stage_ids, d_stage_vals, d_stage_lse_m, d_stage_lse_s,
            d_vocab_map, d_out_ids, d_out_vals, d_out_row_lse
        );
    } else {
        topk16_rows_kernel<<<num_rows, 256u, 0, stream>>>(
            d_logits, d_vocab_map, d_out_ids, d_out_vals, vocab_n
        );
    }
}

} // namespace qwen4
