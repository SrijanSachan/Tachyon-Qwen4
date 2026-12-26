#include "moe_dispatcher.hpp"
#include "gpu_ops.hpp"

#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace qwen4 {

namespace {

__device__ __forceinline__ float warp_reduce_sum_moe(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__global__ void stage_moe_inputs_kernel(
    const float*   __restrict__ d_hidden_in,
    const int32_t* __restrict__ d_topk_indices,
    const float*   __restrict__ d_topk_weights,
    float*         __restrict__ d_mapped_hidden_out,
    int32_t*       __restrict__ d_mapped_indices_out,
    float*         __restrict__ d_mapped_weights_out,
    uint32_t                    hidden_dim,
    uint32_t                    top_k
) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < hidden_dim) {
        d_mapped_hidden_out[idx] = d_hidden_in[idx];
    }
    if (idx < top_k) {
        d_mapped_indices_out[idx] = d_topk_indices[idx];
        d_mapped_weights_out[idx] = d_topk_weights[idx];
    }
}

__global__ void fused_moe_residual_add_kernel(
    float*       __restrict__ d_residual_inout,
    const float* __restrict__ d_gpu_moe_out,
    const float* __restrict__ d_mapped_cpu_partial,
    uint32_t                  hidden_dim,
    bool                      has_gpu_out,
    bool                      has_cpu_out
) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= hidden_dim) {
        return;
    }

    float acc = d_residual_inout[idx];
    if (has_gpu_out) {
        acc += d_gpu_moe_out[idx];
    }
    if (has_cpu_out) {
        acc += d_mapped_cpu_partial[idx];
    }
    d_residual_inout[idx] = acc;
}

__global__ void grouped_rmsnorm_batch_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float*       __restrict__ out,
    uint32_t                  stream_dim,
    uint32_t                  n_streams,
    float                     eps
) {
    const uint32_t s    = blockIdx.x;
    const uint32_t t    = blockIdx.y;
    const size_t   base = (static_cast<size_t>(t) * n_streams + s) * stream_dim;
    const float*   xs   = x + base;
    const float*   ws   = w + static_cast<size_t>(s) * stream_dim;
    float*         os   = out + base;

    __shared__ float s_sum[32];
    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31;
    const uint32_t warp  = tid >> 5;
    const uint32_t nwarp = blockDim.x >> 5;

    float sum_sq = 0.0f;
    for (uint32_t i = tid; i < stream_dim; i += blockDim.x) {
        const float v = xs[i];
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = warp_reduce_sum_moe(sum_sq);
    if (lane == 0) s_sum[warp] = sum_sq;
    __syncthreads();

    float total = (tid < nwarp) ? s_sum[tid] : 0.0f;
    if (warp == 0) {
        total = warp_reduce_sum_moe(total);
        if (lane == 0) s_sum[0] = rsqrtf(total / static_cast<float>(stream_dim) + eps);
    }
    __syncthreads();

    const float inv_rms = s_sum[0];
    for (uint32_t i = tid; i < stream_dim; i += blockDim.x) {
        os[i] = xs[i] * inv_rms * ws[i];
    }
}

__global__ void silu_inplace_strided_batch_kernel(
    float* __restrict__ x, uint32_t dim, uint32_t stride
) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (i < dim) {
        float*      xt = x + static_cast<size_t>(t) * stride;
        const float v  = xt[i];
        xt[i] = v / (1.0f + expf(-v));
    }
}

__global__ void hc_gated_mix_batch_kernel(
    const float* __restrict__ xn_4x,
    const float* __restrict__ hc_up_4x,
    float*       __restrict__ branch_in,
    uint32_t                  hidden_dim,
    float                     mix_scale
) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (i >= hidden_dim) return;

    const float* xn_t = xn_4x    + static_cast<size_t>(t) * (4u * hidden_dim);
    const float* up_t = hc_up_4x + static_cast<size_t>(t) * (4u * hidden_dim);

    float acc = 0.0f;
    #pragma unroll
    for (uint32_t s = 0; s < 4; ++s) {
        const uint32_t idx = s * hidden_dim + i;
        const float    g   = 1.0f / (1.0f + expf(-up_t[idx]));
        acc = fmaf(xn_t[idx], g, acc);
    }
    branch_in[static_cast<size_t>(t) * hidden_dim + i] = acc * mix_scale;
}

__global__ void hc_post_scatter_batch_kernel(
    float*       __restrict__ streams_4x,
    const float* __restrict__ branch_out,
    const float* __restrict__ hc_down_strided,
    uint32_t                  hidden_dim,
    uint32_t                  inj_stride,
    uint32_t                  inj_offset,
    float                     inject_scale
) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (i >= hidden_dim) return;

    float*       st_t  = streams_4x      + static_cast<size_t>(t) * (4u * hidden_dim);
    const float* inj_t = hc_down_strided + static_cast<size_t>(t) * inj_stride + inj_offset;
    const float  bo    = branch_out[static_cast<size_t>(t) * hidden_dim + i];

    #pragma unroll
    for (uint32_t s = 0; s < 4; ++s) {
        const float w = 2.0f / (1.0f + expf(-(inj_t[s] * inject_scale)));
        st_t[s * hidden_dim + i] += w * bo;
    }
}

__global__ void hc_post_scatter_moe_batch_kernel(
    float*       __restrict__ streams_4x,
    const float* __restrict__ cpu_out,
    const float* __restrict__ gpu_moe_out,
    const float* __restrict__ hc_down_strided,
    uint32_t                  hidden_dim,
    uint32_t                  inj_stride,
    uint32_t                  inj_offset,
    float                     inject_scale
) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (i >= hidden_dim) return;

    const size_t off   = static_cast<size_t>(t) * hidden_dim + i;
    float*       st_t  = streams_4x      + static_cast<size_t>(t) * (4u * hidden_dim);
    const float* inj_t = hc_down_strided + static_cast<size_t>(t) * inj_stride + inj_offset;
    const float  bo    = (cpu_out ? cpu_out[off] : 0.0f) + gpu_moe_out[off];

    #pragma unroll
    for (uint32_t s = 0; s < 4; ++s) {
        const float w = 2.0f / (1.0f + expf(-(inj_t[s] * inject_scale)));
        st_t[s * hidden_dim + i] += w * bo;
    }
}

__global__ void scale_by_sigmoid_scalar_batch_kernel(
    float*       __restrict__ vec,
    const float* __restrict__ gate_scalars,
    uint32_t                  dim
) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (i >= dim) return;

    const float s = 1.0f / (1.0f + expf(-gate_scalars[t]));
    vec[static_cast<size_t>(t) * dim + i] *= s;
}

__global__ void stage_moe_batch_kernel(
    const float*   __restrict__ d_hidden_in,
    const int32_t* __restrict__ d_topk_idx,
    const float*   __restrict__ d_topk_wt,
    float*         __restrict__ d_mapped_hidden,
    int32_t*       __restrict__ d_mapped_idx,
    float*         __restrict__ d_mapped_wt,
    uint32_t                    total_hidden,
    uint32_t                    total_topk
) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_hidden) {
        d_mapped_hidden[idx] = d_hidden_in[idx];
    }
    if (idx < total_topk) {
        d_mapped_idx[idx] = d_topk_idx[idx];
        d_mapped_wt[idx]  = d_topk_wt[idx];
    }
}

__global__ void bandwidth_read_int4_kernel(
    const int4* __restrict__ src,
    size_t                   n_vec4,
    uint32_t*   __restrict__ d_sink
) {
    uint32_t acc = 0;
    const size_t idx    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_vec4; i += stride) {
        const int4 v = src[i];
        acc ^= static_cast<uint32_t>(v.x ^ v.y ^ v.z ^ v.w);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc ^= __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if ((threadIdx.x & 31) == 0 && acc == 0xDEADBEEFu) {
        d_sink[0] = acc;
    }
}

__device__ __forceinline__ void get_scale_min_k4_moe(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = __ldg(q + j) & 63u;
        m = __ldg(q + j + 4) & 63u;
    } else {
        d = (__ldg(q + j + 4) & 0x0Fu) | ((__ldg(q + j - 4) >> 6) << 4);
        m = (__ldg(q + j + 4) >> 4)    | ((__ldg(q + j)     >> 6) << 4);
    }
}

__global__ void mtp_moe_gate_up_swiglu_q4_K_kernel(
    const uint8_t* __restrict__ d_gate_exps,
    const uint8_t* __restrict__ d_up_exps,
    size_t                      gate_stride,
    size_t                      up_stride,
    const int32_t* __restrict__ d_topk_idx,
    const float*   __restrict__ d_x,
    float*         __restrict__ d_swiglu_out,
    uint32_t                    in_dim,
    uint32_t                    out_dim
) {
    const uint32_t row  = blockIdx.x * (blockDim.x / 32u) + (threadIdx.x >> 5);
    const uint32_t k    = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    if (row >= out_dim) return;

    const int32_t  eid        = d_topk_idx[k];
    const uint32_t n_blocks   = in_dim / 256u;
    const size_t   row_stride = static_cast<size_t>(n_blocks) * 144u;
    const uint8_t* g_row      = d_gate_exps + static_cast<size_t>(eid) * gate_stride + static_cast<size_t>(row) * row_stride;
    const uint8_t* u_row      = d_up_exps   + static_cast<size_t>(eid) * up_stride   + static_cast<size_t>(row) * row_stride;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (uint32_t b = 0; b < n_blocks; ++b) {
        const uint8_t* gb = g_row + static_cast<size_t>(b) * 144u;
        const uint8_t* ub = u_row + static_cast<size_t>(b) * 144u;
        const half2 gdm   = __ldg(reinterpret_cast<const half2*>(gb));
        const half2 udm   = __ldg(reinterpret_cast<const half2*>(ub));
        const float gd = __low2float(gdm), gmin = __high2float(gdm);
        const float ud = __low2float(udm), umin = __high2float(udm);

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t c_lo = b * 256u + j * 64u + lane;
            const float x_lo = __ldg(d_x + c_lo);
            const float x_hi = __ldg(d_x + c_lo + 32u);

            uint8_t gsc1, gm1, gsc2, gm2;
            get_scale_min_k4_moe(j * 2 + 0, gb + 4, gsc1, gm1);
            get_scale_min_k4_moe(j * 2 + 1, gb + 4, gsc2, gm2);
            const uint8_t gq = __ldg(gb + 16 + j * 32 + lane);
            acc_g = fmaf(fmaf(gd * gsc1, static_cast<float>(gq & 0x0Fu), -gmin * gm1), x_lo, acc_g);
            acc_g = fmaf(fmaf(gd * gsc2, static_cast<float>(gq >> 4),    -gmin * gm2), x_hi, acc_g);

            uint8_t usc1, um1, usc2, um2;
            get_scale_min_k4_moe(j * 2 + 0, ub + 4, usc1, um1);
            get_scale_min_k4_moe(j * 2 + 1, ub + 4, usc2, um2);
            const uint8_t uq = __ldg(ub + 16 + j * 32 + lane);
            acc_u = fmaf(fmaf(ud * usc1, static_cast<float>(uq & 0x0Fu), -umin * um1), x_lo, acc_u);
            acc_u = fmaf(fmaf(ud * usc2, static_cast<float>(uq >> 4),    -umin * um2), x_hi, acc_u);
        }
    }

    acc_g = warp_reduce_sum_moe(acc_g);
    acc_u = warp_reduce_sum_moe(acc_u);
    if (lane == 0) {
        d_swiglu_out[static_cast<size_t>(k) * out_dim + row] = (acc_g / (1.0f + expf(-acc_g))) * acc_u;
    }
}

__global__ void mtp_moe_down_reduce_q4_K_kernel(
    const uint8_t* __restrict__ d_down_exps,
    size_t                      down_stride,
    const int32_t* __restrict__ d_topk_idx,
    const float*   __restrict__ d_topk_wt,
    const float*   __restrict__ d_swiglu_in,
    float*         __restrict__ d_y_accum,
    uint32_t                    in_dim,
    uint32_t                    out_dim,
    uint32_t                    top_k
) {
    const uint32_t row  = blockIdx.x * (blockDim.x / 32u) + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    if (row >= out_dim) return;

    const uint32_t n_blocks   = in_dim / 256u;
    const size_t   row_stride = static_cast<size_t>(n_blocks) * 144u;
    float total = 0.0f;

    for (uint32_t k = 0; k < top_k; ++k) {
        const int32_t  eid   = d_topk_idx[k];
        const float    wt    = d_topk_wt[k];
        const uint8_t* d_row = d_down_exps + static_cast<size_t>(eid) * down_stride + static_cast<size_t>(row) * row_stride;
        const float*   xk    = d_swiglu_in + static_cast<size_t>(k) * in_dim;

        float acc = 0.0f;
        for (uint32_t b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = d_row + static_cast<size_t>(b) * 144u;
            const half2    dm  = __ldg(reinterpret_cast<const half2*>(blk));
            const float    d   = __low2float(dm);
            const float    dmin = __high2float(dm);

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint8_t sc1, m1, sc2, m2;
                get_scale_min_k4_moe(j * 2 + 0, blk + 4, sc1, m1);
                get_scale_min_k4_moe(j * 2 + 1, blk + 4, sc2, m2);
                const uint8_t qbyte = __ldg(blk + 16 + j * 32 + lane);
                const uint32_t c_lo = b * 256u + j * 64u + lane;
                acc = fmaf(fmaf(d * sc1, static_cast<float>(qbyte & 0x0Fu), -dmin * m1), __ldg(xk + c_lo),        acc);
                acc = fmaf(fmaf(d * sc2, static_cast<float>(qbyte >> 4),    -dmin * m2), __ldg(xk + c_lo + 32u),  acc);
            }
        }
        acc = warp_reduce_sum_moe(acc);
        if (lane == 0) total += wt * acc;
    }

    if (lane == 0) {
        d_y_accum[row] += total;
    }
}

template<bool Stage>
__global__ void router_topk_softmax_batch_kernel(
    const float* __restrict__ d_logits_batch,
    uint32_t                  num_experts,
    uint32_t                  top_k,
    int32_t*     __restrict__ d_out_idx_batch,
    float*       __restrict__ d_out_wt_batch,
    bool                      norm_topk_prob,
    uint32_t                  batch_n, uint32_t hidden_dim,
    const float* __restrict__ hidden, float* __restrict__ mapped_hidden,
    int32_t* __restrict__ mapped_ids, float* __restrict__ mapped_weights
) {
    const uint32_t t   = blockIdx.x;
    const uint32_t tid = threadIdx.x;

    // Independent blocks stream activations to mapped host memory while the
    // first batch_n blocks choose routes. One completion event covers both.
    if constexpr (Stage) {
        if (t >= batch_n) {
            const uint32_t i = (t - batch_n) * blockDim.x + tid;
            if (i < batch_n * hidden_dim) mapped_hidden[i] = hidden[i];
            return;
        }
    }

    __shared__ float s_vals[256];
    __shared__ float s_red[8];
    __shared__ float row_max;

    const float* logits = d_logits_batch + static_cast<size_t>(t) * num_experts;
    float v = (tid < num_experts) ? logits[tid] : -1e30f;

    float mx = v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xFFFFFFFFu, mx, off));
    if ((tid & 31u) == 0) s_red[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0) {
        float gmx = s_red[0];
        for (int w = 1; w < 8; ++w) gmx = fmaxf(gmx, s_red[w]);
        // Keep the maximum live until every warp has computed its exponential.
        row_max = gmx;
    }
    __syncthreads();

    float p = (tid < num_experts) ? expf(v - row_max) : 0.0f;
    float sm = warp_reduce_sum_moe(p);
    if ((tid & 31u) == 0) s_red[tid >> 5] = sm;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_red[0] = 1.0f / fmaxf(tot, 1e-12f);
    }
    __syncthreads();

    s_vals[tid] = p * s_red[0];
    __syncthreads();

    if constexpr (Stage) {
        if (tid >= 32u) return;
        // One warp owns eight candidates per lane. Compare probabilities
        // after softmax so rounded ties follow the serial lowest-ID rule.
        float scores[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) scores[j] = s_vals[tid + j * 32];
        float wsum = 0.0f, selected = 0.0f;
        int selected_id = 0;
        for (int k = 0; k < 8; ++k) {
            float best = -1.0f;
            int id = 0; // Same fallback as the serial scan for non-finite rows.
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (scores[j] > best) {
                    best = scores[j];
                    id = int(tid) + j * 32;
                }
            }
#if __CUDA_ARCH__ >= 800
            // Nonnegative FP32 bits have the same ordering as signed ints.
            const int bits = __reduce_max_sync(0xffffffffu, __float_as_int(best));
            id = __reduce_min_sync(0xffffffffu, __float_as_int(best) == bits ? id : 256);
            best = __int_as_float(bits);
#else
            #pragma unroll
            for (int off = 16; off; off >>= 1) {
                const float v2 = __shfl_xor_sync(0xffffffffu, best, off);
                const int i2 = __shfl_xor_sync(0xffffffffu, id, off);
                if (v2 > best || (v2 == best && i2 < id)) { best = v2; id = i2; }
            }
#endif
            if (tid == k) { selected = best; selected_id = id; }
            wsum += best;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (int(tid) + j * 32 == id) scores[j] = -1.0f;
            }
        }
        if (tid < 8) {
            const uint32_t at = 8 * t + tid;
            if (norm_topk_prob && wsum > 1e-12f) selected *= 1.0f / wsum;
            d_out_idx_batch[at] = selected_id;
            d_out_wt_batch[at] = selected;
            mapped_ids[at] = selected_id;
            mapped_weights[at] = selected;
        }
    } else if (tid == 0) {
        int32_t* out_i = d_out_idx_batch + static_cast<size_t>(t) * top_k;
        float*   out_w = d_out_wt_batch  + static_cast<size_t>(t) * top_k;
        float    wsum  = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) {
            int32_t best_i = 0;
            float   best_v = -1.0f;
            for (uint32_t e = 0; e < num_experts; ++e) {
                if (s_vals[e] > best_v) {
                    best_v = s_vals[e];
                    best_i = static_cast<int32_t>(e);
                }
            }
            out_i[k] = best_i;
            out_w[k] = best_v;
            wsum += best_v;
            s_vals[best_i] = -2.0f;
        }
        if (norm_topk_prob && wsum > 1e-12f) {
            const float inv = 1.0f / wsum;
            for (uint32_t k = 0; k < top_k; ++k) out_w[k] *= inv;
        }
    }
}

__global__ void argmax_batch_kernel(
    const float* __restrict__ d_logits_batch,
    uint32_t                  vocab_size,
    int32_t*     __restrict__ d_out_tokens
) {
    const uint32_t t   = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float*   row = d_logits_batch + static_cast<size_t>(t) * vocab_size;

    float   best_v = -1e38f;
    int32_t best_i = 0;
    for (uint32_t i = tid; i < vocab_size; i += blockDim.x) {
        const float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = static_cast<int32_t>(i);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float   s_v[32];
    __shared__ int32_t s_i[32];
    if ((tid & 31u) == 0) {
        s_v[tid >> 5] = best_v;
        s_i[tid >> 5] = best_i;
    }
    __syncthreads();

    if (tid == 0) {
        const uint32_t nwarps = blockDim.x >> 5;
        float   gv = s_v[0];
        int32_t gi = s_i[0];
        for (uint32_t w = 1; w < nwarps; ++w) {
            if (s_v[w] > gv || (s_v[w] == gv && s_i[w] < gi)) {
                gv = s_v[w];
                gi = s_i[w];
            }
        }
        d_out_tokens[t] = gi;
    }
}

// A replay window consists of four saved conv rows followed by the verified
// inputs. All blocks read the immutable window and write disjoint state.
__device__ __forceinline__ float replay_row(const DeltaNetReplayPlan::Layer& l, uint32_t r, uint32_t i) {
    return r < 4 ? l.pre_conv[r * 8192u + i] : l.qkv[(r - 4u) * 8192u + i];
}

__device__ __forceinline__ float replay_conv(const DeltaNetReplayPlan::Layer& l,
                                             uint32_t t, uint32_t i, bool rev) {
    const float* w = l.conv_w + i * 4u;
    // Match conv1d_silu's rounding even when the compiler reorders loads.
    float x = __fmul_rn(replay_row(l, t + 2u, i), w[rev ? 2 : 1]);
    x = fmaf(replay_row(l, t + 1u, i), w[rev ? 3 : 0], x);
    x = fmaf(replay_row(l, t + 3u, i), w[rev ? 1 : 2], x);
    x = fmaf(replay_row(l, t + 4u, i), w[rev ? 0 : 3], x);
    return x / (1.f + expf(-x));
}

// One block per (layer, head). Rollback needs only the recurrent state,
// so skip the query, output projection, normalization and output gate.
__global__ void deltanet_replay_kernel(const __grid_constant__ DeltaNetReplayPlan plan,
                                       uint32_t kept, float eps, bool rev, bool tiled, bool swap_ba) {
    const auto& l = plan.layers[blockIdx.y];
    const uint32_t h = blockIdx.x;
    const uint32_t g = tiled ? (h & 15u) : (h >> 1);
    const uint32_t j = threadIdx.x & 127u;
    const bool upper = threadIdx.x >= 128u;
    const uint32_t base = upper ? 64u : 0u;
    const uint32_t col = (h * 128u + base) * 128u + j;
    // 32 heads x 256 threads cover all channels, including unused queries.
    const uint32_t i = h * 256u + threadIdx.x;
    #pragma unroll
    for (uint32_t r = 0; r < 4u; ++r) l.conv[r * 8192u + i] = replay_row(l, kept + r, i);

    __shared__ float key[128], half_pred[128], delta[128], red[4];
    float state[64];
    #pragma unroll
    for (uint32_t r = 0; r < 64u; ++r) state[r] = l.pre_ssm[col + r * 128u];
    for (uint32_t t = 0; t < kept; ++t) {
        const float* ba = l.ba + t * 64u;
        const float beta = 1.f / (1.f + expf(-ba[(swap_ba ? 32u : 0u) + h]));
        const float alpha = ba[(swap_ba ? 0u : 32u) + h] + l.dt_bias[h];
        const float decay = expf(l.a[h] * (alpha > 20.f ? alpha : log1pf(expf(alpha))));
        float k = 0.f, v = 0.f;
        if (!upper) {
            k = replay_conv(l, t, 2048u + g * 128u + j, rev);
            v = replay_conv(l, t, 4096u + h * 128u + j, rev);
            const float sum = warp_reduce_sum_moe(k * k);
            if ((j & 31u) == 0u) red[j >> 5] = sum;
        }
        __syncthreads();
        if (threadIdx.x == 0) red[0] = rsqrtf(red[0] + red[1] + red[2] + red[3] + eps);
        __syncthreads();
        if (!upper) key[j] = k * red[0];
        __syncthreads();

        // Match the regular recurrence's two 64-row dot products exactly.
        float pred = 0.f;
        #pragma unroll
        for (uint32_t r = 0; r < 64u; ++r) {
            state[r] *= decay;
            pred = fmaf(state[r], key[base + r], pred);
        }
        if (upper) half_pred[j] = pred;
        __syncthreads();
        if (!upper) delta[j] = beta * (v - (pred + half_pred[j]));
        __syncthreads();
        const float d = delta[j];
        #pragma unroll
        for (uint32_t r = 0; r < 64u; ++r) state[r] = fmaf(key[base + r], d, state[r]);
        __syncthreads();
    }
    #pragma unroll
    for (uint32_t r = 0; r < 64u; ++r) l.ssm[col + r * 128u] = state[r];
}

__global__ void deltanet_recurrence_batch_kernel(
    const float* __restrict__ qkv_conv_batch,
    const float* __restrict__ qkv_gate_batch,
    const float* __restrict__ beta_alpha_batch,
    const float* __restrict__ ssm_a_32,
    const float* __restrict__ ssm_dt_bias_32,
    const float* __restrict__ ssm_norm_128,
    float*       __restrict__ ssm_state,
    float*       __restrict__ out_batch,
    float*       __restrict__ snap0_ssm,
    float*       __restrict__ snap1_ssm,
    float*       __restrict__ snap2_ssm,
    float*       __restrict__ snap3_ssm,
    float*       __restrict__ snap4_ssm,
    float*       __restrict__ snap5_ssm,
    float*       __restrict__ snap6_ssm,
    uint32_t                  batch_n,
    float                     eps,
    bool                      tiled_qk,
    bool                      use_sigmoid_gate,
    bool                      swap_ba
) {
    const uint32_t h        = blockIdx.x;        // 0..31 heads
    const uint32_t j        = threadIdx.x & 127u; // 0..127 column
    const uint32_t c        = threadIdx.x >> 7;   // 0 or 1 (64 rows each)
    const uint32_t row_base = c * 64u;
    if (h >= 32u) return;

    const uint32_t g = tiled_qk ? (h & 15u) : (h >> 1);

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_out[128];
    __shared__ float s_half[128];
    __shared__ float s_delta[128];
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];

    // Load 64 floats of S_h into registers ONCE
    float* S_h = ssm_state + static_cast<size_t>(h) * (128u * 128u);
    float s_reg[64];
    #pragma unroll
    for (uint32_t r = 0; r < 64u; ++r) {
        s_reg[r] = S_h[(row_base + r) * 128u + j];
    }

    const float ssm_a_h   = ssm_a_32[h];
    const float dt_bias_h = ssm_dt_bias_32[h];
    const float norm_j    = ssm_norm_128[j];

    for (uint32_t t = 0; t < batch_n; ++t) {
        const float* qkv_t = qkv_conv_batch   + static_cast<size_t>(t) * 8192u;
        const float* q_ptr = qkv_t            + g * 128u;
        const float* k_ptr = qkv_t            + 2048u + g * 128u;
        const float* v_ptr = qkv_t            + 4096u + h * 128u;
        const float* z_ptr = qkv_gate_batch   + static_cast<size_t>(t) * 12288u + 8192u + h * 128u;
        const float* ba_t  = beta_alpha_batch + static_cast<size_t>(t) * 64u;
        float*       out_t = out_batch        + static_cast<size_t>(t) * 4096u;

        float qv = 0.0f;
        float kv = 0.0f;
        if (c == 0u) {
            qv = q_ptr[j];
            kv = k_ptr[j];
            const float q_sq = warp_reduce_sum_moe(qv * qv);
            const float k_sq = warp_reduce_sum_moe(kv * kv);
            if ((j & 31u) == 0u) {
                s_red_q[j >> 5] = q_sq;
                s_red_k[j >> 5] = k_sq;
            }
        }
        __syncthreads();
        if (threadIdx.x == 0u) {
            s_red_q[0] = rsqrtf(s_red_q[0] + s_red_q[1] + s_red_q[2] + s_red_q[3] + eps);
            s_red_k[0] = rsqrtf(s_red_k[0] + s_red_k[1] + s_red_k[2] + s_red_k[3] + eps);
        }
        __syncthreads();
        if (c == 0u) {
            s_q[j] = qv * s_red_q[0] * (1.0f / sqrtf(128.0f));
            s_k[j] = kv * s_red_k[0];
        }
        __syncthreads();

        const float b_raw      = swap_ba ? ba_t[32u + h] : ba_t[h];
        const float a_raw      = swap_ba ? ba_t[h]       : ba_t[32u + h];
        const float beta       = 1.0f / (1.0f + expf(-b_raw));
        const float alpha      = a_raw + dt_bias_h;
        const float softplus_a = (alpha > 20.0f) ? alpha : log1pf(expf(alpha));
        const float decay      = expf(ssm_a_h * softplus_a);

        // Pass 1 (in registers): decay S and compute pred = S^T k
        float pred_part = 0.0f;
        #pragma unroll
        for (uint32_t r = 0; r < 64u; ++r) {
            const float s_ij = s_reg[r] * decay;
            s_reg[r]  = s_ij;
            pred_part = fmaf(s_ij, s_k[row_base + r], pred_part);
        }
        if (c == 1u) s_half[j] = pred_part;
        __syncthreads();
        if (c == 0u) {
            s_delta[j] = beta * (v_ptr[j] - (pred_part + s_half[j]));
        }
        __syncthreads();
        const float delta = s_delta[j];

        // Pass 2 (in registers): rank-1 update S += k * delta^T and compute y = S^T q
        float y_part = 0.0f;
        #pragma unroll
        for (uint32_t r = 0; r < 64u; ++r) {
            const float s_new = fmaf(s_k[row_base + r], delta, s_reg[r]);
            s_reg[r] = s_new;
            y_part   = fmaf(s_new, s_q[row_base + r], y_part);
        }
        if (c == 1u) s_half[j] = y_part;
        __syncthreads();

        // Write rollback snapshot straight from registers (replaces cudaMemcpyAsync D2D!)
        if (t + 1u < batch_n) {
            float* snap_t = nullptr;
            switch (t) {
                case 0u: snap_t = snap0_ssm; break;
                case 1u: snap_t = snap1_ssm; break;
                case 2u: snap_t = snap2_ssm; break;
                case 3u: snap_t = snap3_ssm; break;
                case 4u: snap_t = snap4_ssm; break;
                case 5u: snap_t = snap5_ssm; break;
                case 6u: snap_t = snap6_ssm; break;
                default: snap_t = nullptr;   break;
            }
            if (snap_t) {
                float* snap_h = snap_t + static_cast<size_t>(h) * (128u * 128u);
                #pragma unroll
                for (uint32_t r = 0; r < 64u; ++r) {
                    snap_h[(row_base + r) * 128u + j] = s_reg[r];
                }
            }
        }

        if (c == 0u) {
            const float y_j  = y_part + s_half[j];
            s_out[j]         = y_j;
            const float y_sq = warp_reduce_sum_moe(y_j * y_j);
            if ((j & 31u) == 0u) s_red_q[j >> 5] = y_sq;
        }
        __syncthreads();
        if (threadIdx.x == 0u) {
            s_red_q[0] = rsqrtf((s_red_q[0] + s_red_q[1] + s_red_q[2] + s_red_q[3]) / 128.0f + eps);
        }
        __syncthreads();
        if (c == 0u) {
            const float z    = z_ptr[j];
            const float gate = use_sigmoid_gate ? (1.0f / (1.0f + expf(-z))) : (z / (1.0f + expf(-z)));
            out_t[h * 128u + j] = (s_out[j] * s_red_q[0] * norm_j) * gate;
        }
        __syncthreads();
    }

    // Store final S_h back to VRAM ONCE
    #pragma unroll
    for (uint32_t r = 0; r < 64u; ++r) {
        S_h[(row_base + r) * 128u + j] = s_reg[r];
    }
}

struct BlockQ6KDev {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
};
static_assert(sizeof(BlockQ6KDev) == 210, "BlockQ6KDev must be 210 bytes");

// Strike #2: 8 half-warps/block (128 threads), 16 threads per shortlisted vocab row.
// Shared-memory activation tile + alignment-safe uint16_t __ldg loads (210-byte blocks are 2-byte aligned).
// Unused dynamic context slots (row_id < 0) emit -1e30f with zero weight traffic.
__global__ void matvec_q6_K_indexed_rows_kernel(
    const uint8_t* __restrict__ d_weight,
    size_t                      row_stride_bytes,
    const int32_t* __restrict__ d_row_ids,
    const float*   __restrict__ d_x,
    float*         __restrict__ d_y,
    uint32_t                    in_dim,
    uint32_t                    n_rows
) {
    __shared__ float s_x[256];

    const uint32_t hw_id   = threadIdx.x >> 4;   // 0..7 half-warps per block
    const uint32_t l       = threadIdx.x & 15u;  // 0..15 lane inside half-warp
    const uint32_t out_idx = blockIdx.x * 8u + hw_id;
    const bool     active  = (out_idx < n_rows);
    const int32_t  row_id  = active ? __ldg(d_row_ids + out_idx) : -1;

    if (active && row_id < 0) {
        if (l == 0u) d_y[out_idx] = -1.0e30f;
    }

    const uint8_t* row_ptr  = (row_id >= 0) ? (d_weight + static_cast<size_t>(row_id) * row_stride_bytes) : nullptr;
    const uint32_t n_blocks = in_dim >> 8;
    const uint32_t is       = l >> 3;  // 0 for l=0..7, 1 for l=8..15 (each scale covers 16 elems)
    float          sum      = 0.0f;

    for (uint32_t b = 0u; b < n_blocks; ++b) {
        const float* xb = d_x + static_cast<size_t>(b) * 256u;
        s_x[threadIdx.x]        = xb[threadIdx.x];
        s_x[threadIdx.x + 128u] = xb[threadIdx.x + 128u];
        __syncthreads();

        if (row_ptr != nullptr) {
            const auto* blk = reinterpret_cast<const BlockQ6KDev*>(row_ptr + static_cast<size_t>(b) * sizeof(BlockQ6KDev));
            const float d   = __half2float(*reinterpret_cast<const __half*>(&blk->d));

            float blk_sum = 0.0f;
            #pragma unroll
            for (uint32_t half_idx = 0u; half_idx < 2u; ++half_idx) {
                const uint8_t* ql = blk->ql     + half_idx * 64u;
                const uint8_t* qh = blk->qh     + half_idx * 32u;
                const int8_t*  sc = blk->scales + half_idx * 8u;
                const float*   xs = s_x         + half_idx * 128u;

                const uint16_t ql0_16 = __ldg(reinterpret_cast<const uint16_t*>(ql + 2u * l));
                const uint16_t ql1_16 = __ldg(reinterpret_cast<const uint16_t*>(ql + 32u + 2u * l));
                const uint16_t qh0_16 = __ldg(reinterpret_cast<const uint16_t*>(qh + 2u * l));

                const float s0 = static_cast<float>(__ldg(sc + is + 0u));
                const float s2 = static_cast<float>(__ldg(sc + is + 2u));
                const float s4 = static_cast<float>(__ldg(sc + is + 4u));
                const float s6 = static_cast<float>(__ldg(sc + is + 6u));

                const uint32_t ql0_a = ql0_16 & 0xFFu;
                const uint32_t ql1_a = ql1_16 & 0xFFu;
                const uint32_t qh0_a = qh0_16 & 0xFFu;
                const int q1_a = static_cast<int>((ql0_a & 0x0Fu) | ((qh0_a & 0x03u) << 4)) - 32;
                const int q2_a = static_cast<int>((ql1_a & 0x0Fu) | (((qh0_a >> 2) & 0x03u) << 4)) - 32;
                const int q3_a = static_cast<int>((ql0_a >> 4)    | (((qh0_a >> 4) & 0x03u) << 4)) - 32;
                const int q4_a = static_cast<int>((ql1_a >> 4)    | (((qh0_a >> 6) & 0x03u) << 4)) - 32;

                const uint32_t ql0_b = ql0_16 >> 8;
                const uint32_t ql1_b = ql1_16 >> 8;
                const uint32_t qh0_b = qh0_16 >> 8;
                const int q1_b = static_cast<int>((ql0_b & 0x0Fu) | ((qh0_b & 0x03u) << 4)) - 32;
                const int q2_b = static_cast<int>((ql1_b & 0x0Fu) | (((qh0_b >> 2) & 0x03u) << 4)) - 32;
                const int q3_b = static_cast<int>((ql0_b >> 4)    | (((qh0_b >> 4) & 0x03u) << 4)) - 32;
                const int q4_b = static_cast<int>((ql1_b >> 4)    | (((qh0_b >> 6) & 0x03u) << 4)) - 32;

                const uint32_t base = 2u * l;
                blk_sum = fmaf(s0, fmaf(static_cast<float>(q1_a), xs[base],       static_cast<float>(q1_b) * xs[base + 1u]),  blk_sum);
                blk_sum = fmaf(s2, fmaf(static_cast<float>(q2_a), xs[base + 32u], static_cast<float>(q2_b) * xs[base + 33u]), blk_sum);
                blk_sum = fmaf(s4, fmaf(static_cast<float>(q3_a), xs[base + 64u], static_cast<float>(q3_b) * xs[base + 65u]), blk_sum);
                blk_sum = fmaf(s6, fmaf(static_cast<float>(q4_a), xs[base + 96u], static_cast<float>(q4_b) * xs[base + 97u]), blk_sum);
            }
            sum = fmaf(d, blk_sum, sum);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
    }
    if (row_ptr != nullptr && l == 0u) {
        d_y[out_idx] = sum;
    }
}

} // namespace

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
) {
    constexpr uint32_t kBlock = 256;
    const uint32_t     total  = hidden_dim > top_k ? hidden_dim : top_k;
    const uint32_t     grid   = (total + kBlock - 1) / kBlock;

    stage_moe_inputs_kernel<<<grid, kBlock, 0, stream>>>(
        d_hidden_in,
        d_topk_indices,
        d_topk_weights,
        d_mapped_hidden_out,
        d_mapped_indices_out,
        d_mapped_weights_out,
        hidden_dim,
        top_k
    );
}

void launch_fused_moe_residual_add(
    float*       d_residual_inout,
    const float* d_gpu_moe_out,
    const float* d_mapped_cpu_partial,
    uint32_t     hidden_dim,
    bool         has_gpu_out,
    bool         has_cpu_out,
    cudaStream_t stream
) {
    constexpr uint32_t kBlock = 256;
    const uint32_t     grid   = (hidden_dim + kBlock - 1) / kBlock;

    fused_moe_residual_add_kernel<<<grid, kBlock, 0, stream>>>(
        d_residual_inout,
        d_gpu_moe_out,
        d_mapped_cpu_partial,
        hidden_dim,
        has_gpu_out,
        has_cpu_out
    );
}

void gpu_grouped_rmsnorm_batch(
    const float* d_x, const float* d_weight, float* d_out,
    uint32_t stream_dim, uint32_t n_streams, uint32_t batch_n,
    float eps, cudaStream_t stream
) {
    dim3 grid(n_streams, batch_n);
    grouped_rmsnorm_batch_kernel<<<grid, 256, 0, stream>>>(d_x, d_weight, d_out, stream_dim, n_streams, eps);
}

void gpu_silu_inplace_strided_batch(
    float* d_x, uint32_t dim, uint32_t stride, uint32_t batch_n, cudaStream_t stream
) {
    dim3 grid((dim + 255u) / 256u, batch_n);
    silu_inplace_strided_batch_kernel<<<grid, 256, 0, stream>>>(d_x, dim, stride);
}

void gpu_hc_gated_mix_batch(
    const float* d_xn_4x, const float* d_hc_up_4x, float* d_branch_in,
    uint32_t hidden_dim, uint32_t batch_n, float mix_scale, cudaStream_t stream
) {
    dim3 grid((hidden_dim + 255u) / 256u, batch_n);
    hc_gated_mix_batch_kernel<<<grid, 256, 0, stream>>>(d_xn_4x, d_hc_up_4x, d_branch_in, hidden_dim, mix_scale);
}

void gpu_hc_post_scatter_batch(
    float* d_streams_4x, const float* d_branch_out, const float* d_hc_down_strided,
    uint32_t hidden_dim, uint32_t inj_stride, uint32_t inj_offset,
    uint32_t batch_n, float inject_scale, cudaStream_t stream
) {
    dim3 grid((hidden_dim + 255u) / 256u, batch_n);
    hc_post_scatter_batch_kernel<<<grid, 256, 0, stream>>>(
        d_streams_4x, d_branch_out, d_hc_down_strided, hidden_dim, inj_stride, inj_offset, inject_scale);
}

void gpu_hc_post_scatter_moe_batch(
    float* d_streams_4x, const float* d_cpu_out, const float* d_gpu_moe_out,
    const float* d_hc_down_strided, uint32_t hidden_dim,
    uint32_t inj_stride, uint32_t inj_offset,
    uint32_t batch_n, float inject_scale, cudaStream_t stream
) {
    dim3 grid((hidden_dim + 255u) / 256u, batch_n);
    hc_post_scatter_moe_batch_kernel<<<grid, 256, 0, stream>>>(
        d_streams_4x, d_cpu_out, d_gpu_moe_out, d_hc_down_strided, hidden_dim, inj_stride, inj_offset, inject_scale);
}

void gpu_scale_by_sigmoid_scalar_batch(
    float* d_vec, const float* d_gate_scalars, uint32_t dim, uint32_t batch_n, cudaStream_t stream
) {
    dim3 grid((dim + 255u) / 256u, batch_n);
    scale_by_sigmoid_scalar_batch_kernel<<<grid, 256, 0, stream>>>(d_vec, d_gate_scalars, dim);
}

void gpu_stage_moe_batch(
    const float* d_hidden_in, const int32_t* d_topk_idx, const float* d_topk_wt,
    float* d_mapped_hidden, int32_t* d_mapped_idx, float* d_mapped_wt,
    uint32_t total_hidden, uint32_t total_topk, cudaStream_t stream
) {
    const uint32_t total = total_hidden > total_topk ? total_hidden : total_topk;
    stage_moe_batch_kernel<<<(total + 255u) / 256u, 256, 0, stream>>>(
        d_hidden_in, d_topk_idx, d_topk_wt, d_mapped_hidden, d_mapped_idx, d_mapped_wt, total_hidden, total_topk);
}

double gpu_probe_read_bandwidth_gbs(
    const void* d_buf, size_t n_bytes, cudaStream_t stream
) {
    if (!d_buf || n_bytes < 16) return 0.0;
    const size_t n_vec4 = n_bytes / 16;

    uint32_t* d_sink = nullptr;
    if (cudaMalloc(&d_sink, sizeof(uint32_t)) != cudaSuccess) return 0.0;

    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    constexpr int kBlocks  = 160;
    constexpr int kThreads = 256;
    constexpr int kIters   = 8;

    bandwidth_read_int4_kernel<<<kBlocks, kThreads, 0, stream>>>(
        static_cast<const int4*>(d_buf), n_vec4, d_sink);
    cudaStreamSynchronize(stream);

    cudaEventRecord(ev0, stream);
    for (int it = 0; it < kIters; ++it) {
        bandwidth_read_int4_kernel<<<kBlocks, kThreads, 0, stream>>>(
            static_cast<const int4*>(d_buf), n_vec4, d_sink);
    }
    cudaEventRecord(ev1, stream);
    cudaEventSynchronize(ev1);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_sink);

    if (ms <= 0.0f) return 0.0;
    const double total_bytes = static_cast<double>(n_vec4 * 16) * kIters;
    return (total_bytes / 1e9) / (static_cast<double>(ms) * 1e-3);
}

void gpu_mtp_moe_q4_K_fused(
    const void* d_gate_exps, const void* d_up_exps, const void* d_down_exps,
    size_t gate_stride_bytes, size_t up_stride_bytes, size_t down_stride_bytes,
    const int32_t* d_topk_idx, const float* d_topk_wt,
    const float* d_x, float* d_swiglu_scratch, float* d_y_accum,
    uint32_t hidden_dim, uint32_t ffn_dim, uint32_t top_k, cudaStream_t stream
) {
    constexpr uint32_t kWarps = 4;
    dim3 g1((ffn_dim + kWarps - 1u) / kWarps, top_k);
    mtp_moe_gate_up_swiglu_q4_K_kernel<<<g1, kWarps * 32u, 0, stream>>>(
        static_cast<const uint8_t*>(d_gate_exps), static_cast<const uint8_t*>(d_up_exps),
        gate_stride_bytes, up_stride_bytes, d_topk_idx, d_x, d_swiglu_scratch, hidden_dim, ffn_dim);

    const uint32_t g2 = (hidden_dim + kWarps - 1u) / kWarps;
    mtp_moe_down_reduce_q4_K_kernel<<<g2, kWarps * 32u, 0, stream>>>(
        static_cast<const uint8_t*>(d_down_exps), down_stride_bytes,
        d_topk_idx, d_topk_wt, d_swiglu_scratch, d_y_accum, ffn_dim, hidden_dim, top_k);
}

void gpu_router_topk_softmax_batch(
    const float* d_logits_batch, uint32_t num_experts, uint32_t top_k, uint32_t batch_n,
    int32_t* d_out_indices_batch, float* d_out_weights_batch, bool norm_topk_prob, cudaStream_t stream
) {
    router_topk_softmax_batch_kernel<false><<<batch_n, 256, 0, stream>>>(
        d_logits_batch, num_experts, top_k, d_out_indices_batch, d_out_weights_batch, norm_topk_prob,
        batch_n, 0, nullptr, nullptr, nullptr, nullptr);
}

void gpu_router_top8_stage_batch(
    const float* logits, const float* hidden, uint32_t hidden_dim, uint32_t batch_n,
    int32_t* ids, float* weights, float* mapped_hidden, int32_t* mapped_ids,
    float* mapped_weights, bool norm_topk_prob, cudaStream_t stream
) {
    const uint32_t blocks = batch_n + (batch_n * hidden_dim + 255u) / 256u;
    router_topk_softmax_batch_kernel<true><<<blocks, 256, 0, stream>>>(
        logits, 256, 8, ids, weights, norm_topk_prob,
        batch_n, hidden_dim, hidden, mapped_hidden, mapped_ids, mapped_weights);
}

void gpu_argmax_batch(
    const float* d_logits_batch, uint32_t vocab_size, uint32_t batch_n,
    int32_t* d_out_tokens, cudaStream_t stream
) {
    argmax_batch_kernel<<<batch_n, 1024, 0, stream>>>(d_logits_batch, vocab_size, d_out_tokens);
}

void gpu_deltanet_replay(const DeltaNetReplayPlan& plan, uint32_t kept, float eps,
                         bool rev_conv, bool tiled_qk, bool swap_ba, cudaStream_t stream) {
    if (plan.count) {
        deltanet_replay_kernel<<<dim3(32u, plan.count), 256, 0, stream>>>(
            plan, kept, eps, rev_conv, tiled_qk, swap_ba);
    }
}

void gpu_deltanet_recurrence_batch(
    const float* d_qkv_conv_batch, const float* d_qkv_gate_batch, const float* d_beta_alpha_batch,
    const float* d_ssm_a_32, const float* d_ssm_dt_bias_32, const float* d_ssm_norm_128,
    float* d_ssm_state, float* d_out_batch,
    float* d_snap0_ssm, float* d_snap1_ssm, float* d_snap2_ssm,
    uint32_t batch_n, float eps, bool tiled_qk, bool use_sigmoid_gate, bool swap_ba,
    cudaStream_t stream, float* d_snap3_ssm, float* d_snap4_ssm, float* d_snap5_ssm, float* d_snap6_ssm
) {
    deltanet_recurrence_batch_kernel<<<32, 256, 0, stream>>>(
        d_qkv_conv_batch, d_qkv_gate_batch, d_beta_alpha_batch,
        d_ssm_a_32, d_ssm_dt_bias_32, d_ssm_norm_128,
        d_ssm_state, d_out_batch, d_snap0_ssm, d_snap1_ssm, d_snap2_ssm, d_snap3_ssm, d_snap4_ssm, d_snap5_ssm, d_snap6_ssm,
        batch_n, eps, tiled_qk, use_sigmoid_gate, swap_ba
    );
}

void gpu_matvec_q6_K_indexed_rows(
    const void*    d_weight_q6_K,
    size_t         row_stride_bytes,
    const int32_t* d_row_ids,
    const float*   d_x,
    float*         d_y,
    uint32_t       in_dim,
    uint32_t       n_rows,
    cudaStream_t   stream
) {
    if (n_rows == 0u) return;
    constexpr uint32_t kRowsPerBlock = 8u;
    const uint32_t     grid          = (n_rows + kRowsPerBlock - 1u) / kRowsPerBlock;
    matvec_q6_K_indexed_rows_kernel<<<grid, 128u, 0, stream>>>(
        static_cast<const uint8_t*>(d_weight_q6_K),
        row_stride_bytes,
        d_row_ids,
        d_x,
        d_y,
        in_dim,
        n_rows
    );
}

// Strike E3.5: 2-kernel fused device-side static hot MoE (IQ4_XS gate/up + Q4_K down) for blk.24..39.
__device__ __constant__ int8_t c_iq4nl_hot_lut[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __forceinline__ float load_half_unaligned_moe(const uint8_t* ptr) {
    const uint16_t bits = static_cast<uint16_t>(__ldg(ptr)) | (static_cast<uint16_t>(__ldg(ptr + 1)) << 8);
    return __half2float(__ushort_as_half(bits));
}

__global__ void static_hot_moe_gate_up_swiglu_iq4xs_kernel(
    const uint8_t* __restrict__ d_hot_gate,
    const uint8_t* __restrict__ d_hot_up,
    size_t                      gate_expert_bytes,
    size_t                      up_expert_bytes,
    const int32_t* __restrict__ d_layer_hot_slot,
    const int32_t* __restrict__ d_topk_idx,
    const float*   __restrict__ d_branch_in,
    float*         __restrict__ d_swiglu_tmp,
    uint32_t                    hidden_dim,
    uint32_t                    ffn_dim,
    uint32_t                    top_k
) {
    const uint32_t row  = blockIdx.x * (blockDim.x / 32u) + (threadIdx.x >> 5);
    const uint32_t k    = blockIdx.y;
    const uint32_t t    = blockIdx.z;
    const uint32_t lane = threadIdx.x & 31u;
    if (row >= ffn_dim) return;

    const size_t  ev   = static_cast<size_t>(t) * top_k + k;
    const int32_t eid  = __ldg(d_topk_idx + ev);
    const int32_t slot = (eid >= 0 && eid < 256) ? __ldg(d_layer_hot_slot + eid) : -1;
    if (slot < 0) return;

    const uint32_t n_blocks   = hidden_dim / 256u;
    const size_t   row_stride = static_cast<size_t>(n_blocks) * 136u;
    const uint8_t* g_row      = d_hot_gate + static_cast<size_t>(slot) * gate_expert_bytes + static_cast<size_t>(row) * row_stride;
    const uint8_t* u_row      = d_hot_up   + static_cast<size_t>(slot) * up_expert_bytes   + static_cast<size_t>(row) * row_stride;
    const float*   x_t        = d_branch_in + static_cast<size_t>(t) * hidden_dim;

    const uint32_t sub = lane >> 4;   // 0 or 1
    const uint32_t j   = lane & 15u;  // 0..15

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (uint32_t b = 0; b < n_blocks; ++b) {
        const uint8_t* gb       = g_row + static_cast<size_t>(b) * 136u;
        const uint8_t* ub       = u_row + static_cast<size_t>(b) * 136u;
        const float    gd       = load_half_unaligned_moe(gb);
        const float    ud       = load_half_unaligned_moe(ub);
        const uint16_t gsh      = static_cast<uint16_t>(__ldg(gb + 2)) | (static_cast<uint16_t>(__ldg(gb + 3)) << 8);
        const uint16_t ush      = static_cast<uint16_t>(__ldg(ub + 2)) | (static_cast<uint16_t>(__ldg(ub + 3)) << 8);
        const uint8_t* gsl      = gb + 4;
        const uint8_t* usl      = ub + 4;
        const uint8_t* gqs      = gb + 8;
        const uint8_t* uqs      = ub + 8;

        #pragma unroll
        for (uint32_t pair = 0; pair < 4u; ++pair) {
            const uint32_t ib   = pair * 2u + sub;
            const uint32_t c_lo = b * 256u + ib * 32u + j;
            const float    x_lo = __ldg(x_t + c_lo);
            const float    x_hi = __ldg(x_t + c_lo + 16u);

            const int gls = static_cast<int>((__ldg(gsl + (ib >> 1)) >> (4u * (ib & 1u))) & 0x0Fu)
                          | (static_cast<int>((gsh >> (2u * ib)) & 3u) << 4);
            const float   gdl = gd * static_cast<float>(gls - 32);
            const uint8_t gqb = __ldg(gqs + ib * 16u + j);
            acc_g = fmaf(gdl * static_cast<float>(c_iq4nl_hot_lut[gqb & 0x0Fu]), x_lo, acc_g);
            acc_g = fmaf(gdl * static_cast<float>(c_iq4nl_hot_lut[gqb >> 4]),    x_hi, acc_g);

            const int uls = static_cast<int>((__ldg(usl + (ib >> 1)) >> (4u * (ib & 1u))) & 0x0Fu)
                          | (static_cast<int>((ush >> (2u * ib)) & 3u) << 4);
            const float   udl = ud * static_cast<float>(uls - 32);
            const uint8_t uqb = __ldg(uqs + ib * 16u + j);
            acc_u = fmaf(udl * static_cast<float>(c_iq4nl_hot_lut[uqb & 0x0Fu]), x_lo, acc_u);
            acc_u = fmaf(udl * static_cast<float>(c_iq4nl_hot_lut[uqb >> 4]),    x_hi, acc_u);
        }
    }

    acc_g = warp_reduce_sum_moe(acc_g);
    acc_u = warp_reduce_sum_moe(acc_u);
    if (lane == 0u) {
        d_swiglu_tmp[ev * ffn_dim + row] = (acc_g / (1.0f + expf(-acc_g))) * acc_u;
    }
}

__global__ void static_hot_moe_down_reduce_q4k_moe_kernel(
    const uint8_t* __restrict__ d_hot_down,
    size_t                      down_expert_bytes,
    const int32_t* __restrict__ d_layer_hot_slot,
    const int32_t* __restrict__ d_topk_idx,
    const float*   __restrict__ d_topk_wt,
    const float*   __restrict__ d_swiglu_tmp,
    float*         __restrict__ d_gpu_moe_out_inout,
    uint32_t                    hidden_dim,
    uint32_t                    ffn_dim,
    uint32_t                    top_k
) {
    const uint32_t row  = blockIdx.x * (blockDim.x / 32u) + (threadIdx.x >> 5);
    const uint32_t t    = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    if (row >= hidden_dim) return;

    const uint32_t n_blocks   = ffn_dim / 256u;
    const size_t   row_stride = static_cast<size_t>(n_blocks) * 144u;
    float total = 0.0f;

    for (uint32_t k = 0; k < top_k; ++k) {
        const size_t  ev   = static_cast<size_t>(t) * top_k + k;
        const int32_t eid  = __ldg(d_topk_idx + ev);
        const int32_t slot = (eid >= 0 && eid < 256) ? __ldg(d_layer_hot_slot + eid) : -1;
        if (slot < 0) continue;

        const float    wt    = __ldg(d_topk_wt + ev);
        const uint8_t* d_row = d_hot_down + static_cast<size_t>(slot) * down_expert_bytes + static_cast<size_t>(row) * row_stride;
        const float*   xk    = d_swiglu_tmp + ev * ffn_dim;

        float acc = 0.0f;
        for (uint32_t b = 0; b < n_blocks; ++b) {
            const uint8_t* blk  = d_row + static_cast<size_t>(b) * 144u;
            const half2    dm   = __ldg(reinterpret_cast<const half2*>(blk));
            const float    d    = __low2float(dm);
            const float    dmin = __high2float(dm);

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint8_t sc1, m1, sc2, m2;
                get_scale_min_k4_moe(j * 2 + 0, blk + 4, sc1, m1);
                get_scale_min_k4_moe(j * 2 + 1, blk + 4, sc2, m2);
                const uint8_t  qbyte = __ldg(blk + 16 + j * 32 + lane);
                const uint32_t c_lo  = b * 256u + j * 64u + lane;
                acc = fmaf(fmaf(d * static_cast<float>(sc1), static_cast<float>(qbyte & 0x0Fu), -dmin * static_cast<float>(m1)), __ldg(xk + c_lo),        acc);
                acc = fmaf(fmaf(d * static_cast<float>(sc2), static_cast<float>(qbyte >> 4),    -dmin * static_cast<float>(m2)), __ldg(xk + c_lo + 32u),  acc);
            }
        }
        acc = warp_reduce_sum_moe(acc);
        if (lane == 0u) total += wt * acc;
    }

    if (lane == 0u) {
        d_gpu_moe_out_inout[static_cast<size_t>(t) * hidden_dim + row] += total;
    }
}

void gpu_static_hot_moe_iq4xs_q4k_fused(
    const void*    d_hot_gate_iq4xs,
    const void*    d_hot_up_iq4xs,
    const void*    d_hot_down_q4k,
    size_t         gate_expert_bytes,
    size_t         up_expert_bytes,
    size_t         down_expert_bytes,
    const int32_t* d_layer_hot_slot_256,
    const int32_t* d_topk_idx,
    const float*   d_topk_wt,
    const float*   d_branch_in,
    float*         d_swiglu_tmp,
    float*         d_gpu_moe_out_inout,
    uint32_t       hidden_dim,
    uint32_t       ffn_dim,
    uint32_t       top_k,
    uint32_t       batch_n,
    cudaStream_t   stream
) {
    if (batch_n == 0u || top_k == 0u) return;
    constexpr uint32_t kWarps = 4u;
    dim3 g1((ffn_dim + kWarps - 1u) / kWarps, top_k, batch_n);
    static_hot_moe_gate_up_swiglu_iq4xs_kernel<<<g1, kWarps * 32u, 0, stream>>>(
        static_cast<const uint8_t*>(d_hot_gate_iq4xs),
        static_cast<const uint8_t*>(d_hot_up_iq4xs),
        gate_expert_bytes,
        up_expert_bytes,
        d_layer_hot_slot_256,
        d_topk_idx,
        d_branch_in,
        d_swiglu_tmp,
        hidden_dim,
        ffn_dim,
        top_k
    );

    dim3 g2((hidden_dim + kWarps - 1u) / kWarps, batch_n);
    static_hot_moe_down_reduce_q4k_moe_kernel<<<g2, kWarps * 32u, 0, stream>>>(
        static_cast<const uint8_t*>(d_hot_down_q4k),
        down_expert_bytes,
        d_layer_hot_slot_256,
        d_topk_idx,
        d_topk_wt,
        d_swiglu_tmp,
        d_gpu_moe_out_inout,
        hidden_dim,
        ffn_dim,
        top_k
    );
}

} // namespace qwen4