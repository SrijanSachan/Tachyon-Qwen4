#include "gpu_ops.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <stdexcept>
#include <string>

namespace qwen4 {

__device__ __constant__ int8_t   c_iq4xs_lut[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};
__device__ __constant__ uint32_t c_iq3s_grid[512];
__device__ __constant__ float    c_iq3s_d_mul;

namespace {

constexpr uint32_t kWarpSize = 32;

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

// Strike E3.2: Exact FP32-activation SoA Q8_0 reference kernel (for self-test & fallback)
template <int B>
__global__ void matvec_q8_0_soa_ref_batch_kernel(
    const uint8_t* __restrict__ W_soa, const float* __restrict__ x, float* __restrict__ y,
    uint32_t in_dim, uint32_t in_stride, uint32_t out_dim, float scale, bool accumulate
) {
    const uint32_t row  = blockIdx.x * (blockDim.x / kWarpSize) + (threadIdx.x / kWarpSize);
    const uint32_t lane = threadIdx.x & (kWarpSize - 1);
    if (row >= out_dim) return;

    const uint32_t n_blocks = in_dim >> 5;
    const int8_t*  row_qs   = reinterpret_cast<const int8_t*>(W_soa) + static_cast<size_t>(row) * in_dim;
    const __half*  row_sc   = reinterpret_cast<const __half*>(W_soa + static_cast<size_t>(out_dim) * in_dim)
                              + static_cast<size_t>(row) * n_blocks;

    float acc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (uint32_t b = 0; b < n_blocks; ++b) {
        const float  d = __half2float(__ldg(row_sc + b));
        const float  w = d * static_cast<float>(__ldg(row_qs + b * 32u + lane));
        const uint32_t col = b * 32u + lane;
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            acc[t] = fmaf(w, __ldg(x + static_cast<size_t>(t) * in_stride + col), acc[t]);
        }
    }

    #pragma unroll
    for (int t = 0; t < B; ++t) {
        acc[t] = warp_reduce_sum(acc[t]);
        if (lane == 0u) {
            const float  val  = acc[t] * scale;
            const size_t oidx = static_cast<size_t>(t) * out_dim + row;
            y[oidx] = accumulate ? (y[oidx] + val) : val;
        }
    }
}

// Strike E3.3: Fast 16B-aligned SoA Q8_0 x direct FP32 batch GEMV (zero fp32_to_fp16 launch!).
// 4 warps/block (128 threads), 1 warp per output row, 4 lanes per 32-element block
// (1 warp processes 8 contiguous blocks = 256 elements/iter, ZERO __syncthreads()!).
template <int B>
__launch_bounds__(128, 4)
__global__ void matvec_q8_0_soa_fp32_batch_kernel(
    const uint8_t* __restrict__ W_soa,
    const float*   __restrict__ x,
    float*         __restrict__ y,
    uint32_t in_dim,
    uint32_t in_stride,
    uint32_t out_dim,
    float scale,
    bool accumulate
) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = blockIdx.x * 4u + warp_id;
    if (row >= out_dim) return;

    const uint32_t blk_in_warp = lane >> 2; // 0..7
    const uint32_t sub         = lane & 3u; // 0..3 (8 int8s / 2x float4 per lane)

    const uint32_t n_blocks = in_dim >> 5;
    const int8_t*  row_qs   = reinterpret_cast<const int8_t*>(W_soa) + static_cast<size_t>(row) * in_dim;
    const __half*  row_sc   = reinterpret_cast<const __half*>(W_soa + static_cast<size_t>(out_dim) * in_dim)
                              + static_cast<size_t>(row) * n_blocks;

    float acc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (uint32_t blk_i = blk_in_warp; blk_i < n_blocks; blk_i += 8u) {
        const uint32_t elem_off = (blk_i << 5) + (sub << 3);
        const float    d_w      = __half2float(__ldg(row_sc + blk_i));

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
        for (int t = 0; t < B; ++t) {
            const float* xt = x + static_cast<size_t>(t) * in_stride + elem_off;
            float blk_dot = 0.0f;
            {
                const float4 x0 = __ldg(reinterpret_cast<const float4*>(xt));
                blk_dot = fmaf(w0, x0.x, blk_dot);
                blk_dot = fmaf(w1, x0.y, blk_dot);
                blk_dot = fmaf(w2, x0.z, blk_dot);
                blk_dot = fmaf(w3, x0.w, blk_dot);
            }
            {
                const float4 x1 = __ldg(reinterpret_cast<const float4*>(xt + 4u));
                blk_dot = fmaf(w4, x1.x, blk_dot);
                blk_dot = fmaf(w5, x1.y, blk_dot);
                blk_dot = fmaf(w6, x1.z, blk_dot);
                blk_dot = fmaf(w7, x1.w, blk_dot);
            }
            acc[t]  = fmaf(d_w, blk_dot, acc[t]);
        }
    }

    #pragma unroll
    for (int t = 0; t < B; ++t) {
        acc[t] = warp_reduce_sum(acc[t]);
        if (lane == 0u) {
            const float  val  = acc[t] * scale;
            const size_t oidx = static_cast<size_t>(t) * out_dim + row;
            y[oidx] = accumulate ? (y[oidx] + val) : val;
        }
    }
}

__device__ __constant__ int8_t kValuesIQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

__device__ __forceinline__ float load_half_unaligned(const uint8_t* ptr) {
    const uint16_t bits = static_cast<uint16_t>(ptr[0]) | (static_cast<uint16_t>(ptr[1]) << 8);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)   | ((q[j - 0] >> 6) << 4);
    }
}

// ---------- Quantized / FP Matvec Kernels ----------

__global__ void matvec_f32_kernel(
    const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
    uint32_t in_dim, uint32_t out_dim, float scale, bool accumulate
) {
    const uint32_t row  = blockIdx.x * (blockDim.x / kWarpSize) + (threadIdx.x / kWarpSize);
    const uint32_t lane = threadIdx.x & (kWarpSize - 1);
    if (row >= out_dim) return;

    const float* w_row = W + static_cast<size_t>(row) * in_dim;
    float acc = 0.0f;
    for (uint32_t i = lane; i < in_dim; i += kWarpSize) acc = fmaf(w_row[i], x[i], acc);
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        const float val = acc * scale;
        y[row] = accumulate ? (y[row] + val) : val;
    }
}

__global__ void matvec_bf16_kernel(
    const __nv_bfloat16* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
    uint32_t in_dim, uint32_t out_dim, float scale, bool accumulate
) {
    const uint32_t row  = blockIdx.x * (blockDim.x / kWarpSize) + (threadIdx.x / kWarpSize);
    const uint32_t lane = threadIdx.x & (kWarpSize - 1);
    if (row >= out_dim) return;

    const __nv_bfloat16* w_row = W + static_cast<size_t>(row) * in_dim;
    float acc = 0.0f;
    for (uint32_t i = lane; i < in_dim; i += kWarpSize) acc = fmaf(__bfloat162float(w_row[i]), x[i], acc);
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        const float val = acc * scale;
        y[row] = accumulate ? (y[row] + val) : val;
    }
}

__global__ void matvec_q8_0_kernel(
    const uint8_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
    uint32_t in_dim, uint32_t out_dim, float scale, bool accumulate
) {
    const uint32_t row  = blockIdx.x * (blockDim.x / kWarpSize) + (threadIdx.x / kWarpSize);
    const uint32_t lane = threadIdx.x & (kWarpSize - 1);
    if (row >= out_dim) return;

    const uint32_t n_blocks   = in_dim / 32;
    const size_t   row_stride = static_cast<size_t>(n_blocks) * 34;
    const uint8_t* row_ptr    = W + static_cast<size_t>(row) * row_stride;

    float acc = 0.0f;
    for (uint32_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 34;
        const float    d   = load_half_unaligned(blk);
        const int8_t   q   = static_cast<int8_t>(blk[2 + lane]);
        acc = fmaf(d * static_cast<float>(q), x[b * 32 + lane], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        const float val = acc * scale;
        y[row] = accumulate ? (y[row] + val) : val;
    }
}

__global__ void matvec_q4_K_kernel(
    const uint8_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
    uint32_t in_dim, uint32_t out_dim, float scale, bool accumulate
) {
    const uint32_t row  = blockIdx.x * (blockDim.x / kWarpSize) + (threadIdx.x / kWarpSize);
    const uint32_t lane = threadIdx.x & (kWarpSize - 1);
    if (row >= out_dim) return;

    const uint32_t n_blocks   = in_dim / 256;
    const size_t   row_stride = static_cast<size_t>(n_blocks) * 144;
    const uint8_t* row_ptr    = W + static_cast<size_t>(row) * row_stride;

    float acc = 0.0f;
    for (uint32_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk    = row_ptr + static_cast<size_t>(b) * 144;
        const float    d      = load_half_unaligned(blk);
        const float    dmin   = load_half_unaligned(blk + 2);
        const uint8_t* scales = blk + 4;
        const uint8_t* qs     = blk + 16;
        const float*   xb     = x + b * 256;

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(j * 2 + 0, scales, sc1, m1);
            get_scale_min_k4(j * 2 + 1, scales, sc2, m2);

            const float d1 = d * static_cast<float>(sc1);
            const float n1 = dmin * static_cast<float>(m1);
            const float d2 = d * static_cast<float>(sc2);
            const float n2 = dmin * static_cast<float>(m2);

            const uint8_t qbyte = qs[j * 32 + lane];
            const float   v_lo  = d1 * static_cast<float>(qbyte & 0x0F) - n1;
            const float   v_hi  = d2 * static_cast<float>(qbyte >> 4)   - n2;

            acc = fmaf(v_lo, xb[j * 64 + lane], acc);
            acc = fmaf(v_hi, xb[j * 64 + 32 + lane], acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        const float val = acc * scale;
        y[row] = accumulate ? (y[row] + val) : val;
    }
}

__global__ void matvec_q6_K_kernel(
    const uint8_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
    uint32_t in_dim, uint32_t out_dim, float scale, bool accumulate
) {
    const uint32_t row  = blockIdx.x * (blockDim.x / kWarpSize) + (threadIdx.x / kWarpSize);
    const uint32_t lane = threadIdx.x & (kWarpSize - 1);
    if (row >= out_dim) return;

    const uint32_t n_blocks   = in_dim / 256;
    const size_t   row_stride = static_cast<size_t>(n_blocks) * 210;
    const uint8_t* row_ptr    = W + static_cast<size_t>(row) * row_stride;

    const int is = static_cast<int>(lane / 16);
    float acc = 0.0f;

    for (uint32_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 210;
        const uint8_t* ql  = blk;
        const uint8_t* qh  = blk + 128;
        const int8_t*  sc  = reinterpret_cast<const int8_t*>(blk + 192);
        const float    d   = load_half_unaligned(blk + 208);
        const float*   xb  = x + b * 256;

        #pragma unroll
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            const uint8_t* ql_h = ql + half_idx * 64;
            const uint8_t* qh_h = qh + half_idx * 32;
            const int8_t*  sc_h = sc + half_idx * 8;
            const float*   x_h  = xb + half_idx * 128;

            const uint8_t qh_v = qh_h[lane];
            const int8_t q1 = static_cast<int8_t>((ql_h[lane]      & 0x0F) | (((qh_v >> 0) & 3) << 4)) - 32;
            const int8_t q2 = static_cast<int8_t>((ql_h[lane + 32] & 0x0F) | (((qh_v >> 2) & 3) << 4)) - 32;
            const int8_t q3 = static_cast<int8_t>((ql_h[lane]      >> 4)   | (((qh_v >> 4) & 3) << 4)) - 32;
            const int8_t q4 = static_cast<int8_t>((ql_h[lane + 32] >> 4)   | (((qh_v >> 6) & 3) << 4)) - 32;

            acc = fmaf(d * static_cast<float>(sc_h[is + 0]) * static_cast<float>(q1), x_h[lane +  0], acc);
            acc = fmaf(d * static_cast<float>(sc_h[is + 2]) * static_cast<float>(q2), x_h[lane + 32], acc);
            acc = fmaf(d * static_cast<float>(sc_h[is + 4]) * static_cast<float>(q3), x_h[lane + 64], acc);
            acc = fmaf(d * static_cast<float>(sc_h[is + 6]) * static_cast<float>(q4), x_h[lane + 96], acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        const float val = acc * scale;
        y[row] = accumulate ? (y[row] + val) : val;
    }
}

template <int B>
__global__ void matvec_f32_batch_kernel(
    const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
    uint32_t in_dim, uint32_t in_stride, uint32_t out_dim, float scale, bool accumulate
) {
    const uint32_t row  = blockIdx.x * (blockDim.x / kWarpSize) + (threadIdx.x / kWarpSize);
    const uint32_t lane = threadIdx.x & (kWarpSize - 1);
    if (row >= out_dim) return;

    const float* w_row = W + static_cast<size_t>(row) * in_dim;
    float acc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (uint32_t i = lane; i < in_dim; i += kWarpSize) {
        const float w = w_row[i];
        #pragma unroll
        for (int t = 0; t < B; ++t) acc[t] = fmaf(w, x[static_cast<size_t>(t) * in_stride + i], acc[t]);
    }
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        acc[t] = warp_reduce_sum(acc[t]);
        if (lane == 0) {
            const float val = acc[t] * scale;
            const size_t oidx = static_cast<size_t>(t) * out_dim + row;
            y[oidx] = accumulate ? (y[oidx] + val) : val;
        }
    }
}

template <int B>
__global__ void matvec_bf16_batch_kernel(
    const __nv_bfloat16* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
    uint32_t in_dim, uint32_t in_stride, uint32_t out_dim, float scale, bool accumulate
) {
    const uint32_t row  = blockIdx.x * (blockDim.x / kWarpSize) + (threadIdx.x / kWarpSize);
    const uint32_t lane = threadIdx.x & (kWarpSize - 1);
    if (row >= out_dim) return;

    const __nv_bfloat16* w_row = W + static_cast<size_t>(row) * in_dim;
    float acc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (uint32_t i = lane; i < in_dim; i += kWarpSize) {
        const float w = __bfloat162float(w_row[i]);
        #pragma unroll
        for (int t = 0; t < B; ++t) acc[t] = fmaf(w, x[static_cast<size_t>(t) * in_stride + i], acc[t]);
    }
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        acc[t] = warp_reduce_sum(acc[t]);
        if (lane == 0) {
            const float val = acc[t] * scale;
            const size_t oidx = static_cast<size_t>(t) * out_dim + row;
            y[oidx] = accumulate ? (y[oidx] + val) : val;
        }
    }
}

template <int B>
__global__ void matvec_q8_0_batch_kernel(
    const uint8_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
    uint32_t in_dim, uint32_t in_stride, uint32_t out_dim, float scale, bool accumulate
) {
    const uint32_t row  = blockIdx.x * (blockDim.x / kWarpSize) + (threadIdx.x / kWarpSize);
    const uint32_t lane = threadIdx.x & (kWarpSize - 1);
    if (row >= out_dim) return;

    const uint32_t n_blocks   = in_dim / 32;
    const size_t   row_stride = static_cast<size_t>(n_blocks) * 34;
    const uint8_t* row_ptr    = W + static_cast<size_t>(row) * row_stride;

    // 4 sub-warps of 8 lanes process 4 Q8_0 blocks in parallel; each lane loads 4 int8s + float4 x
    const uint32_t sub = lane >> 3;
    const uint32_t q   = lane & 7;

    float acc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (uint32_t b = sub; b < n_blocks; b += 4) {
        const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 34;
        const float    d   = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
        const uint16_t p01 = __ldg(reinterpret_cast<const uint16_t*>(blk + 2 + q * 4));
        const uint16_t p23 = __ldg(reinterpret_cast<const uint16_t*>(blk + 4 + q * 4));

        const float w0 = static_cast<float>(static_cast<int8_t>(p01 & 0xFFu));
        const float w1 = static_cast<float>(static_cast<int8_t>(p01 >> 8));
        const float w2 = static_cast<float>(static_cast<int8_t>(p23 & 0xFFu));
        const float w3 = static_cast<float>(static_cast<int8_t>(p23 >> 8));
        const uint32_t col = b * 32 + q * 4;

        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float4 xv = __ldg(reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * in_stride + col));
            const float dot = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, w3 * xv.w)));
            acc[t] = fmaf(d, dot, acc[t]);
        }
    }

    #pragma unroll
    for (int t = 0; t < B; ++t) {
        acc[t] = warp_reduce_sum(acc[t]);
        if (lane == 0) {
            const float  val  = acc[t] * scale;
            const size_t oidx = static_cast<size_t>(t) * out_dim + row;
            y[oidx] = accumulate ? (y[oidx] + val) : val;
        }
    }
}

template <int B>
__global__ void matvec_q4_K_batch_kernel(
    const uint8_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
    uint32_t in_dim, uint32_t in_stride, uint32_t out_dim, float scale, bool accumulate
) {
    const uint32_t row  = blockIdx.x * (blockDim.x / kWarpSize) + (threadIdx.x / kWarpSize);
    const uint32_t lane = threadIdx.x & (kWarpSize - 1);
    if (row >= out_dim) return;

    const uint32_t n_blocks   = in_dim / 256;
    const size_t   row_stride = static_cast<size_t>(n_blocks) * 144;
    const uint8_t* row_ptr    = W + static_cast<size_t>(row) * row_stride;

    float acc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (uint32_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk    = row_ptr + static_cast<size_t>(b) * 144;
        const half2    dm     = __ldg(reinterpret_cast<const half2*>(blk));
        const float    d      = __low2float(dm);
        const float    dmin   = __high2float(dm);
        const uint8_t* scales = blk + 4;
        const uint8_t* qs     = blk + 16;

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(j * 2 + 0, scales, sc1, m1);
            get_scale_min_k4(j * 2 + 1, scales, sc2, m2);

            const uint8_t qbyte = __ldg(qs + j * 32 + lane);
            const float   v_lo  = fmaf(d * static_cast<float>(sc1), static_cast<float>(qbyte & 0x0Fu), -dmin * static_cast<float>(m1));
            const float   v_hi  = fmaf(d * static_cast<float>(sc2), static_cast<float>(qbyte >> 4),    -dmin * static_cast<float>(m2));
            const uint32_t c_lo = b * 256 + j * 64 + lane;
            const uint32_t c_hi = c_lo + 32;

            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const float* xt = x + static_cast<size_t>(t) * in_stride;
                acc[t] = fmaf(v_lo, __ldg(xt + c_lo), acc[t]);
                acc[t] = fmaf(v_hi, __ldg(xt + c_hi), acc[t]);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < B; ++t) {
        acc[t] = warp_reduce_sum(acc[t]);
        if (lane == 0) {
            const float  val  = acc[t] * scale;
            const size_t oidx = static_cast<size_t>(t) * out_dim + row;
            y[oidx] = accumulate ? (y[oidx] + val) : val;
        }
    }
}

template <int B>
__global__ void matvec_q6_K_batch_kernel(
    const uint8_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
    uint32_t in_dim, uint32_t in_stride, uint32_t out_dim, float scale, bool accumulate
) {
    const uint32_t row  = blockIdx.x * (blockDim.x / kWarpSize) + (threadIdx.x / kWarpSize);
    const uint32_t lane = threadIdx.x & (kWarpSize - 1);
    if (row >= out_dim) return;

    const uint32_t n_blocks   = in_dim / 256;
    const size_t   row_stride = static_cast<size_t>(n_blocks) * 210;
    const uint8_t* row_ptr    = W + static_cast<size_t>(row) * row_stride;
    const int      is         = static_cast<int>(lane >> 4);

    float acc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (uint32_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 210;
        const uint8_t* ql  = blk;
        const uint8_t* qh  = blk + 128;
        const int8_t*  sc  = reinterpret_cast<const int8_t*>(blk + 192);
        const float    d   = __half2float(__ldg(reinterpret_cast<const half*>(blk + 208)));

        float b_acc[B];
        #pragma unroll
        for (int t = 0; t < B; ++t) b_acc[t] = 0.0f;

        #pragma unroll
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            const uint8_t* ql_h = ql + half_idx * 64;
            const uint8_t* qh_h = qh + half_idx * 32;
            const int8_t*  sc_h = sc + half_idx * 8;

            const uint8_t ql0  = __ldg(ql_h + lane);
            const uint8_t ql1  = __ldg(ql_h + lane + 32);
            const uint8_t qh_v = __ldg(qh_h + lane);

            const int q1 = static_cast<int>((ql0 & 0x0Fu) | (((qh_v >> 0) & 3u) << 4)) - 32;
            const int q2 = static_cast<int>((ql1 & 0x0Fu) | (((qh_v >> 2) & 3u) << 4)) - 32;
            const int q3 = static_cast<int>((ql0 >> 4)    | (((qh_v >> 4) & 3u) << 4)) - 32;
            const int q4 = static_cast<int>((ql1 >> 4)    | (((qh_v >> 6) & 3u) << 4)) - 32;

            const float w1 = static_cast<float>(__ldg(sc_h + is + 0) * q1);
            const float w2 = static_cast<float>(__ldg(sc_h + is + 2) * q2);
            const float w3 = static_cast<float>(__ldg(sc_h + is + 4) * q3);
            const float w4 = static_cast<float>(__ldg(sc_h + is + 6) * q4);
            const uint32_t base_col = b * 256 + half_idx * 128 + lane;

            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const float* xt = x + static_cast<size_t>(t) * in_stride + base_col;
                b_acc[t] = fmaf(w1, __ldg(xt + 0),  b_acc[t]);
                b_acc[t] = fmaf(w2, __ldg(xt + 32), b_acc[t]);
                b_acc[t] = fmaf(w3, __ldg(xt + 64), b_acc[t]);
                b_acc[t] = fmaf(w4, __ldg(xt + 96), b_acc[t]);
            }
        }

        #pragma unroll
        for (int t = 0; t < B; ++t) acc[t] = fmaf(d, b_acc[t], acc[t]);
    }

    #pragma unroll
    for (int t = 0; t < B; ++t) {
        acc[t] = warp_reduce_sum(acc[t]);
        if (lane == 0) {
            const float  val  = acc[t] * scale;
            const size_t oidx = static_cast<size_t>(t) * out_dim + row;
            y[oidx] = accumulate ? (y[oidx] + val) : val;
        }
    }
}

template <int B>
__global__ void matvec_iq4_xs_batch_kernel(
    const uint8_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
    uint32_t in_dim, uint32_t in_stride, uint32_t out_dim, float scale, bool accumulate
) {
    const uint32_t row  = blockIdx.x * (blockDim.x / kWarpSize) + (threadIdx.x / kWarpSize);
    const uint32_t lane = threadIdx.x & (kWarpSize - 1);
    if (row >= out_dim) return;

    const uint32_t n_blocks   = in_dim / 256;
    const size_t   row_stride = static_cast<size_t>(n_blocks) * 136;
    const uint8_t* row_ptr    = W + static_cast<size_t>(row) * row_stride;

    const uint32_t sub = lane >> 4;   // 0 or 1
    const uint32_t j   = lane & 15u;  // 0..15

    float acc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (uint32_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk      = row_ptr + static_cast<size_t>(b) * 136;
        const float    d        = load_half_unaligned(blk);
        const uint16_t scales_h = static_cast<uint16_t>(blk[2]) | (static_cast<uint16_t>(blk[3]) << 8);
        const uint8_t* scales_l = blk + 4;
        const uint8_t* qs       = blk + 8;

        #pragma unroll
        for (uint32_t pair = 0; pair < 4; ++pair) {
            const uint32_t ib = pair * 2u + sub;
            const int ls = static_cast<int>((scales_l[ib >> 1] >> (4u * (ib & 1u))) & 0x0Fu)
                         | (static_cast<int>((scales_h >> (2u * ib)) & 3u) << 4);
            const float   dl    = d * static_cast<float>(ls - 32);
            const uint8_t qbyte = qs[ib * 16u + j];
            const float   w_lo  = dl * static_cast<float>(c_iq4xs_lut[qbyte & 0x0Fu]);
            const float   w_hi  = dl * static_cast<float>(c_iq4xs_lut[qbyte >> 4]);
            const uint32_t c_lo = b * 256u + ib * 32u + j;
            const uint32_t c_hi = c_lo + 16u;

            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const float* xt = x + static_cast<size_t>(t) * in_stride;
                acc[t] = fmaf(w_lo, xt[c_lo], acc[t]);
                acc[t] = fmaf(w_hi, xt[c_hi], acc[t]);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < B; ++t) {
        acc[t] = warp_reduce_sum(acc[t]);
        if (lane == 0) {
            const float  val  = acc[t] * scale;
            const size_t oidx = static_cast<size_t>(t) * out_dim + row;
            y[oidx] = accumulate ? (y[oidx] + val) : val;
        }
    }
}

template <int B>
__global__ void matvec_iq3_s_batch_kernel(
    const uint8_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
    uint32_t in_dim, uint32_t in_stride, uint32_t out_dim, float scale, bool accumulate
) {
    const uint32_t row  = blockIdx.x * (blockDim.x / kWarpSize) + (threadIdx.x / kWarpSize);
    const uint32_t lane = threadIdx.x & (kWarpSize - 1);
    if (row >= out_dim) return;

    const uint32_t n_blocks   = in_dim / 256;
    const size_t   row_stride = static_cast<size_t>(n_blocks) * 110;
    const uint8_t* row_ptr    = W + static_cast<size_t>(row) * row_stride;

    const uint32_t s = lane >> 2;  // 0..7 (32-weight sub-block)
    const uint32_t l = lane & 3u;  // 0..3 (8-weight group inside sub-block)

    float acc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (uint32_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk    = row_ptr + static_cast<size_t>(b) * 110;
        const float    d      = load_half_unaligned(blk);
        const uint8_t* qs     = blk + 2;
        const uint8_t* qh     = blk + 66;
        const uint8_t* signs  = blk + 74;
        const uint8_t* scales = blk + 106;

        const uint8_t sc_byte = scales[s >> 1];
        const uint8_t sc_nib  = (s & 1u) ? (sc_byte >> 4) : (sc_byte & 0x0Fu);
        const float   db      = d * c_iq3s_d_mul * static_cast<float>(1 + 2 * static_cast<int>(sc_nib));

        const uint8_t  qh_byte = qh[s];
        const uint32_t idx1    = static_cast<uint32_t>(qs[s * 8u + 2u * l + 0u])
                               | (((static_cast<uint32_t>(qh_byte) >> (2u * l + 0u)) & 1u) << 8);
        const uint32_t idx2    = static_cast<uint32_t>(qs[s * 8u + 2u * l + 1u])
                               | (((static_cast<uint32_t>(qh_byte) >> (2u * l + 1u)) & 1u) << 8);
        const uint32_t g1      = c_iq3s_grid[idx1];
        const uint32_t g2      = c_iq3s_grid[idx2];
        const uint8_t  sgn     = signs[s * 4u + l];

        float w[8];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float m1 = static_cast<float>((g1 >> (c * 8)) & 0xFFu);
            const float m2 = static_cast<float>((g2 >> (c * 8)) & 0xFFu);
            w[c]     = ((sgn & (1u << c))       ? -db : db) * m1;
            w[c + 4] = ((sgn & (1u << (c + 4))) ? -db : db) * m2;
        }

        const uint32_t base_col = b * 256u + s * 32u + l * 8u;
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float* xt = x + static_cast<size_t>(t) * in_stride + base_col;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                acc[t] = fmaf(w[c], xt[c], acc[t]);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < B; ++t) {
        acc[t] = warp_reduce_sum(acc[t]);
        if (lane == 0) {
            const float  val  = acc[t] * scale;
            const size_t oidx = static_cast<size_t>(t) * out_dim + row;
            y[oidx] = accumulate ? (y[oidx] + val) : val;
        }
    }
}

__global__ void gather_rows_kernel(
    const float* __restrict__ src, float* __restrict__ dst,
    uint32_t dim, uint32_t m, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3
) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dim) return;
    const uint32_t toks[4] = {t0, t1, t2, t3};
    for (uint32_t j = 0; j < m; ++j) {
        dst[static_cast<size_t>(j) * dim + idx] = src[static_cast<size_t>(toks[j]) * dim + idx];
    }
}

__global__ void scatter_weighted_add_kernel(
    const float* __restrict__ src, float* __restrict__ dst,
    uint32_t dim, uint32_t m,
    uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
    float w0, float w1, float w2, float w3
) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dim) return;
    const uint32_t toks[4] = {t0, t1, t2, t3};
    const float    wts[4]  = {w0, w1, w2, w3};
    for (uint32_t j = 0; j < m; ++j) {
        dst[static_cast<size_t>(toks[j]) * dim + idx] += wts[j] * src[static_cast<size_t>(j) * dim + idx];
    }
}

// Alignment-safe uint16_t pack for Q8_0 (34-byte blocks are 2-byte aligned, NOT 4-byte aligned).
__device__ __forceinline__ int32_t load_q8_0_i32_safe(const uint8_t* qs_base, uint32_t sub) {
    const uint16_t* w16 = reinterpret_cast<const uint16_t*>(qs_base) + sub * 2u;
    const uint16_t  lo  = __ldg(w16);
    const uint16_t  hi  = __ldg(w16 + 1u);
    return static_cast<int32_t>(static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16));
}

template <int B>
__global__ void matvec_q8_0_fp32_widek_kernel(
    const uint8_t* __restrict__ W,
    const float*   __restrict__ x,
    float*         __restrict__ y,
    uint32_t in_dim,
    uint32_t in_stride,
    uint32_t out_dim,
    float scale,
    bool accumulate
) {
    const uint32_t row = blockIdx.x;
    if (row >= out_dim) return;

    const uint32_t n_blocks   = in_dim >> 5;
    const size_t   row_stride = static_cast<size_t>(n_blocks) * 34u;
    const uint8_t* row_ptr    = W + static_cast<size_t>(row) * row_stride;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t grp  = lane >> 3;
    const uint32_t sub  = lane & 7u;

    float acc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (uint32_t b = warp * 4u + grp; b < n_blocks; b += 16u) {
        const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 34u;
        const float    d_w = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
        const int32_t  w4  = load_q8_0_i32_safe(blk + 2u, sub);
        const float    w0  = static_cast<float>(static_cast<int8_t>( w4        & 0xFF));
        const float    w1  = static_cast<float>(static_cast<int8_t>((w4 >> 8)  & 0xFF));
        const float    w2  = static_cast<float>(static_cast<int8_t>((w4 >> 16) & 0xFF));
        const float    w3  = static_cast<float>(static_cast<int8_t>((w4 >> 24) & 0xFF));
        const uint32_t col = b * 32u + sub * 4u;

        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float4 xv = __ldg(reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * in_stride + col));
            const float  dp = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, w3 * xv.w)));
            acc[t] = fmaf(d_w, dp, acc[t]);
        }
    }

    __shared__ float s_red[B][4];
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        acc[t] = warp_reduce_sum(acc[t]);
        if (lane == 0u) s_red[t][warp] = acc[t];
    }
    __syncthreads();

    if (threadIdx.x == 0u) {
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float  val  = (s_red[t][0] + s_red[t][1] + s_red[t][2] + s_red[t][3]) * scale;
            const size_t oidx = static_cast<size_t>(t) * out_dim + row;
            y[oidx] = accumulate ? (y[oidx] + val) : val;
        }
    }
}

// Strike E5.1: Low-register-pressure alignment-safe uint16_t + float2 Q6_K batch matvec.
// Processes one 32-weight sub-group at a time (2 live weights instead of 8) to eliminate register spills at B=4..6.
// 4 warps/block (128 threads), 1 warp (32 lanes) per output row, ZERO __syncthreads().
template <int B>
__launch_bounds__(128)
__global__ void matvec_q6_K_vec_batch_kernel(
    const uint8_t* __restrict__ W,
    const float*   __restrict__ x,
    float*         __restrict__ y,
    uint32_t in_dim,
    uint32_t in_stride,
    uint32_t out_dim,
    float scale,
    bool accumulate
) {
    const uint32_t warp_id = threadIdx.x >> 5;   // 0..3
    const uint32_t lane    = threadIdx.x & 31u;  // 0..31
    const uint32_t row     = blockIdx.x * 4u + warp_id;
    if (row >= out_dim) return;

    const uint32_t half_idx   = lane >> 4;       // 0..1
    const uint32_t l          = lane & 15u;      // 0..15
    const uint32_t is         = l >> 3;          // 0..1
    const uint32_t n_blocks   = in_dim >> 8;
    const size_t   row_stride = static_cast<size_t>(n_blocks) * 210u;
    const uint8_t* row_ptr    = W + static_cast<size_t>(row) * row_stride;

    float acc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (uint32_t b = 0u; b < n_blocks; ++b) {
        const uint8_t* blk  = row_ptr + static_cast<size_t>(b) * 210u;
        const uint8_t* ql_h = blk + half_idx * 64u;
        const uint8_t* qh_h = blk + 128u + half_idx * 32u;
        const int8_t*  sc_h = reinterpret_cast<const int8_t*>(blk + 192u) + half_idx * 8u;
        const float    d    = __half2float(__ldg(reinterpret_cast<const half*>(blk + 208u)));

        const uint16_t ql0_16 = __ldg(reinterpret_cast<const uint16_t*>(ql_h + 2u * l));
        const uint16_t ql1_16 = __ldg(reinterpret_cast<const uint16_t*>(ql_h + 32u + 2u * l));
        const uint16_t qh0_16 = __ldg(reinterpret_cast<const uint16_t*>(qh_h + 2u * l));

        const uint32_t ql0_a = ql0_16 & 0xFFu, ql0_b = ql0_16 >> 8;
        const uint32_t ql1_a = ql1_16 & 0xFFu, ql1_b = ql1_16 >> 8;
        const uint32_t qh0_a = qh0_16 & 0xFFu, qh0_b = qh0_16 >> 8;
        const uint32_t base  = b * 256u + half_idx * 128u + 2u * l;

        {
            const float s0   = d * static_cast<float>(__ldg(sc_h + is + 0u));
            const float w1_a = s0 * static_cast<float>(static_cast<int>((ql0_a & 0x0Fu) | ((qh0_a & 0x03u) << 4)) - 32);
            const float w1_b = s0 * static_cast<float>(static_cast<int>((ql0_b & 0x0Fu) | ((qh0_b & 0x03u) << 4)) - 32);
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const float2 xv = __ldg(reinterpret_cast<const float2*>(x + static_cast<size_t>(t) * in_stride + base + 0u));
                acc[t] = fmaf(w1_a, xv.x, fmaf(w1_b, xv.y, acc[t]));
            }
        }
        {
            const float s2   = d * static_cast<float>(__ldg(sc_h + is + 2u));
            const float w2_a = s2 * static_cast<float>(static_cast<int>((ql1_a & 0x0Fu) | (((qh0_a >> 2) & 0x03u) << 4)) - 32);
            const float w2_b = s2 * static_cast<float>(static_cast<int>((ql1_b & 0x0Fu) | (((qh0_b >> 2) & 0x03u) << 4)) - 32);
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const float2 xv = __ldg(reinterpret_cast<const float2*>(x + static_cast<size_t>(t) * in_stride + base + 32u));
                acc[t] = fmaf(w2_a, xv.x, fmaf(w2_b, xv.y, acc[t]));
            }
        }
        {
            const float s4   = d * static_cast<float>(__ldg(sc_h + is + 4u));
            const float w3_a = s4 * static_cast<float>(static_cast<int>((ql0_a >> 4) | (((qh0_a >> 4) & 0x03u) << 4)) - 32);
            const float w3_b = s4 * static_cast<float>(static_cast<int>((ql0_b >> 4) | (((qh0_b >> 4) & 0x03u) << 4)) - 32);
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const float2 xv = __ldg(reinterpret_cast<const float2*>(x + static_cast<size_t>(t) * in_stride + base + 64u));
                acc[t] = fmaf(w3_a, xv.x, fmaf(w3_b, xv.y, acc[t]));
            }
        }
        {
            const float s6   = d * static_cast<float>(__ldg(sc_h + is + 6u));
            const float w4_a = s6 * static_cast<float>(static_cast<int>((ql1_a >> 4) | (((qh0_a >> 6) & 0x03u) << 4)) - 32);
            const float w4_b = s6 * static_cast<float>(static_cast<int>((ql1_b >> 4) | (((qh0_b >> 6) & 0x03u) << 4)) - 32);
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const float2 xv = __ldg(reinterpret_cast<const float2*>(x + static_cast<size_t>(t) * in_stride + base + 96u));
                acc[t] = fmaf(w4_a, xv.x, fmaf(w4_b, xv.y, acc[t]));
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < B; ++t) {
        acc[t] = warp_reduce_sum(acc[t]);
        if (lane == 0u) {
            const float  val  = acc[t] * scale;
            const size_t oidx = static_cast<size_t>(t) * out_dim + row;
            y[oidx] = accumulate ? (y[oidx] + val) : val;
        }
    }
}

// Strike E3.2: Fused HC up + SiLU + gated mix reading 16B-aligned SoA Q8_0 (4 warps/block, 1 warp per i).
__global__ void hc_up_gated_mix_q8_0_batch_kernel(
    const uint8_t* __restrict__ d_hc_up_q8_0,
    const float*   __restrict__ d_hc_norm_4x,
    const float*   __restrict__ d_hc_down_strided,
    float*         __restrict__ d_branch_in_out,
    uint32_t hidden_dim,
    uint32_t hc_count,
    uint32_t down_stride,
    float mix_scale
) {
    __shared__ float s_down[256];

    const uint32_t t = blockIdx.y;
    const float* down_t = d_hc_down_strided + static_cast<size_t>(t) * down_stride;
    for (uint32_t k = threadIdx.x; k < 256u; k += blockDim.x) {
        const float v = __ldg(down_t + k);
        s_down[k] = v / (1.0f + expf(-v));
    }
    __syncthreads();

    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t i       = blockIdx.x * 4u + warp_id;
    if (i >= hidden_dim) return;

    const uint32_t n_rows  = hc_count * hidden_dim;
    const int8_t*  qs_base = reinterpret_cast<const int8_t*>(d_hc_up_q8_0);
    const __half*  sc_base = reinterpret_cast<const __half*>(d_hc_up_q8_0 + static_cast<size_t>(n_rows) * 256u);

    const uint32_t b_blk = lane >> 2;   // 0..7 block index (8 blocks of 32 = 256)
    const uint32_t sub   = lane & 3u;   // 0..3 8-element slice inside block
    const uint32_t elem_off = (b_blk << 5) + (sub << 3);

    float acc = 0.0f;
    for (uint32_t s = 0; s < hc_count; ++s) {
        const uint32_t out_row = s * hidden_dim + i;
        const int8_t*  row_qs  = qs_base + static_cast<size_t>(out_row) * 256u;
        const __half*  row_sc  = sc_base + static_cast<size_t>(out_row) * 8u;
        const float    d_w     = __half2float(__ldg(row_sc + b_blk));
        const int2     wq2     = __ldg(reinterpret_cast<const int2*>(row_qs + elem_off));
        const uint32_t u0      = static_cast<uint32_t>(wq2.x);
        const uint32_t u1      = static_cast<uint32_t>(wq2.y);

        const float* xs = s_down + elem_off;
        float dot = 0.0f;
        dot = fmaf(static_cast<float>(static_cast<int8_t>( u0        & 0xFFu)), xs[0], dot);
        dot = fmaf(static_cast<float>(static_cast<int8_t>((u0 >> 8)  & 0xFFu)), xs[1], dot);
        dot = fmaf(static_cast<float>(static_cast<int8_t>((u0 >> 16) & 0xFFu)), xs[2], dot);
        dot = fmaf(static_cast<float>(static_cast<int8_t>((u0 >> 24) & 0xFFu)), xs[3], dot);
        dot = fmaf(static_cast<float>(static_cast<int8_t>( u1        & 0xFFu)), xs[4], dot);
        dot = fmaf(static_cast<float>(static_cast<int8_t>((u1 >> 8)  & 0xFFu)), xs[5], dot);
        dot = fmaf(static_cast<float>(static_cast<int8_t>((u1 >> 16) & 0xFFu)), xs[6], dot);
        dot = fmaf(static_cast<float>(static_cast<int8_t>((u1 >> 24) & 0xFFu)), xs[7], dot);

        float up_s = warp_reduce_sum(d_w * dot);
        if (lane == 0u) {
            const float g  = 1.0f / (1.0f + expf(-up_s));
            const float xn = __ldg(d_hc_norm_4x + (static_cast<size_t>(t) * hc_count + s) * hidden_dim + i);
            acc = fmaf(xn, g, acc);
        }
    }

    if (lane == 0u) {
        d_branch_in_out[static_cast<size_t>(t) * hidden_dim + i] = acc * mix_scale;
    }
}

// Strike E3.3: Fused shared-expert gate + up + SwiGLU reading 16B-aligned SoA Q8_0 x direct FP32.
// 4 warps/block (128 threads), 1 warp per output row, 4 lanes per 32-element block, ZERO __syncthreads()!
template <int B>
__global__ void fused_gate_up_swiglu_q8_0_soa_fp32_batch_kernel(
    const uint8_t* __restrict__ d_gate_soa,
    const uint8_t* __restrict__ d_up_soa,
    const float*   __restrict__ x,
    float*         __restrict__ d_swiglu_out,
    uint32_t in_dim,
    uint32_t out_dim
) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = blockIdx.x * 4u + warp_id;
    if (row >= out_dim) return;

    const uint32_t blk_in_warp = lane >> 2;
    const uint32_t sub         = lane & 3u;
    const uint32_t n_blocks    = in_dim >> 5;
    const size_t   qs_bytes    = static_cast<size_t>(out_dim) * in_dim;

    const int8_t* g_qs = reinterpret_cast<const int8_t*>(d_gate_soa) + static_cast<size_t>(row) * in_dim;
    const __half* g_sc = reinterpret_cast<const __half*>(d_gate_soa + qs_bytes) + static_cast<size_t>(row) * n_blocks;
    const int8_t* u_qs = reinterpret_cast<const int8_t*>(d_up_soa) + static_cast<size_t>(row) * in_dim;
    const __half* u_sc = reinterpret_cast<const __half*>(d_up_soa + qs_bytes) + static_cast<size_t>(row) * n_blocks;

    float g_acc[B], u_acc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) { g_acc[t] = 0.0f; u_acc[t] = 0.0f; }

    for (uint32_t blk_i = blk_in_warp; blk_i < n_blocks; blk_i += 8u) {
        const uint32_t elem_off = (blk_i << 5) + (sub << 3);
        const float    gd       = __half2float(__ldg(g_sc + blk_i));
        const float    ud       = __half2float(__ldg(u_sc + blk_i));

        const int2     gq2 = __ldg(reinterpret_cast<const int2*>(g_qs + elem_off));
        const int2     uq2 = __ldg(reinterpret_cast<const int2*>(u_qs + elem_off));
        const uint32_t gu0 = static_cast<uint32_t>(gq2.x), gu1 = static_cast<uint32_t>(gq2.y);
        const uint32_t uu0 = static_cast<uint32_t>(uq2.x), uu1 = static_cast<uint32_t>(uq2.y);

        const float g0 = static_cast<float>(static_cast<int8_t>(gu0 & 0xFFu));
        const float g1 = static_cast<float>(static_cast<int8_t>((gu0 >> 8) & 0xFFu));
        const float g2 = static_cast<float>(static_cast<int8_t>((gu0 >> 16) & 0xFFu));
        const float g3 = static_cast<float>(static_cast<int8_t>((gu0 >> 24) & 0xFFu));
        const float g4 = static_cast<float>(static_cast<int8_t>(gu1 & 0xFFu));
        const float g5 = static_cast<float>(static_cast<int8_t>((gu1 >> 8) & 0xFFu));
        const float g6 = static_cast<float>(static_cast<int8_t>((gu1 >> 16) & 0xFFu));
        const float g7 = static_cast<float>(static_cast<int8_t>((gu1 >> 24) & 0xFFu));

        const float u0 = static_cast<float>(static_cast<int8_t>(uu0 & 0xFFu));
        const float u1 = static_cast<float>(static_cast<int8_t>((uu0 >> 8) & 0xFFu));
        const float u2 = static_cast<float>(static_cast<int8_t>((uu0 >> 16) & 0xFFu));
        const float u3 = static_cast<float>(static_cast<int8_t>((uu0 >> 24) & 0xFFu));
        const float u4 = static_cast<float>(static_cast<int8_t>(uu1 & 0xFFu));
        const float u5 = static_cast<float>(static_cast<int8_t>((uu1 >> 8) & 0xFFu));
        const float u6 = static_cast<float>(static_cast<int8_t>((uu1 >> 16) & 0xFFu));
        const float u7 = static_cast<float>(static_cast<int8_t>((uu1 >> 24) & 0xFFu));

        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float* xt = x + static_cast<size_t>(t) * in_dim + elem_off;
            const float4 x0 = __ldg(reinterpret_cast<const float4*>(xt));
            const float4 x1 = __ldg(reinterpret_cast<const float4*>(xt + 4u));

            float gd_dot = 0.0f;
            gd_dot = fmaf(g0, x0.x, gd_dot); gd_dot = fmaf(g1, x0.y, gd_dot);
            gd_dot = fmaf(g2, x0.z, gd_dot); gd_dot = fmaf(g3, x0.w, gd_dot);
            gd_dot = fmaf(g4, x1.x, gd_dot); gd_dot = fmaf(g5, x1.y, gd_dot);
            gd_dot = fmaf(g6, x1.z, gd_dot); gd_dot = fmaf(g7, x1.w, gd_dot);
            g_acc[t] = fmaf(gd, gd_dot, g_acc[t]);

            float ud_dot = 0.0f;
            ud_dot = fmaf(u0, x0.x, ud_dot); ud_dot = fmaf(u1, x0.y, ud_dot);
            ud_dot = fmaf(u2, x0.z, ud_dot); ud_dot = fmaf(u3, x0.w, ud_dot);
            ud_dot = fmaf(u4, x1.x, ud_dot); ud_dot = fmaf(u5, x1.y, ud_dot);
            ud_dot = fmaf(u6, x1.z, ud_dot); ud_dot = fmaf(u7, x1.w, ud_dot);
            u_acc[t] = fmaf(ud, ud_dot, u_acc[t]);
        }
    }

    #pragma unroll
    for (int t = 0; t < B; ++t) {
        g_acc[t] = warp_reduce_sum(g_acc[t]);
        u_acc[t] = warp_reduce_sum(u_acc[t]);
        if (lane == 0u) {
            const float gv = g_acc[t];
            const float uv = u_acc[t];
            d_swiglu_out[static_cast<size_t>(t) * out_dim + row] = (gv / (1.0f + expf(-gv))) * uv;
        }
    }
}

// Strike #2: Graph-capturable QSA kernels reading start_pos from a 4-byte device pointer.
__global__ void qsa_prep_qk_cache_dpos_kernel(
    const float*    __restrict__ q_and_gate_batch,
    const float*    __restrict__ k_batch,
    const float*    __restrict__ v_batch,
    const float*    __restrict__ q_norm_256,
    const float*    __restrict__ k_norm_256,
    half*           __restrict__ k_cache,
    half*           __restrict__ v_cache,
    float*          __restrict__ q_out_batch,
    const uint32_t*       __restrict__ d_start_pos,
    uint32_t max_seq,
    uint32_t rope_dim,
    float rope_freq_base,
    float eps,
    bool rope_interleaved,
    const VerifyTreeMeta* __restrict__ d_tree_meta = nullptr
) {
    const uint32_t t        = blockIdx.y;
    const uint32_t base_p   = d_start_pos[0];
    const uint32_t pos      = base_p + t;
    const uint32_t rope_pos = base_p + (d_tree_meta ? static_cast<uint32_t>(d_tree_meta->depth[t]) : t);
    if (pos >= max_seq) return;

    const uint32_t b = blockIdx.x;
    const uint32_t i = threadIdx.x;
    if (i >= 256u) return;

    __shared__ float s_vec[256];
    __shared__ float s_red[8];

    const bool     is_q = (b < 16u);
    const uint32_t h    = is_q ? b : (b - 16u);

    const float* qg_t = q_and_gate_batch + static_cast<size_t>(t) * 8192u;
    const float* k_t  = k_batch          + static_cast<size_t>(t) * 512u;
    const float* v_t  = v_batch          + static_cast<size_t>(t) * 512u;
    float*       qo_t = q_out_batch      + static_cast<size_t>(t) * 4096u;

    const float raw = is_q ? qg_t[h * 512u + i] : k_t[h * 256u + i];
    float sq = warp_reduce_sum(raw * raw);
    if ((i & 31u) == 0u) s_red[i >> 5] = sq;
    __syncthreads();
    if (i == 0u) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_red[0] = rsqrtf(tot / 256.0f + eps);
    }
    __syncthreads();

    s_vec[i] = raw * s_red[0] * (is_q ? q_norm_256[i] : k_norm_256[i]);
    __syncthreads();

    float val = s_vec[i];
    if (i < rope_dim) {
        if (rope_interleaved) {
            const uint32_t pair = i >> 1;
            const float    freq = 1.0f / powf(rope_freq_base, static_cast<float>(2 * pair) / static_cast<float>(rope_dim));
            const float    ang  = static_cast<float>(rope_pos) * freq;
            const float    c    = cosf(ang);
            const float    s    = sinf(ang);
            const float    x0   = s_vec[pair * 2];
            const float    x1   = s_vec[pair * 2 + 1];
            val = ((i & 1u) == 0u) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        } else {
            const uint32_t half_r = rope_dim / 2u;
            const uint32_t pair   = (i < half_r) ? i : (i - half_r);
            const float    freq   = 1.0f / powf(rope_freq_base, static_cast<float>(2 * pair) / static_cast<float>(rope_dim));
            const float    ang    = static_cast<float>(rope_pos) * freq;
            const float    c      = cosf(ang);
            const float    s      = sinf(ang);
            val = (i < half_r) ? (s_vec[i] * c - s_vec[i + half_r] * s)
                               : (s_vec[i] * c + s_vec[i - half_r] * s);
        }
    }

    if (is_q) {
        qo_t[h * 256u + i] = val;
    } else {
        const size_t slot = (static_cast<size_t>(pos) * 2u + h) * 256u + i;
        k_cache[slot] = __float2half(val);
        v_cache[slot] = __float2half(v_t[h * 256u + i]);
    }
}

__global__ void qsa_attend_gated_dpos_kernel(
    const float*          __restrict__ q_batch,
    const float*          __restrict__ q_and_gate_batch,
    const half*           __restrict__ k_cache,
    const half*           __restrict__ v_cache,
    float*                __restrict__ out_batch,
    const uint32_t*       __restrict__ d_start_pos,
    uint32_t max_seq,
    bool kv_mod,
    const VerifyTreeMeta* __restrict__ d_tree_meta = nullptr
) {
    const uint32_t t       = blockIdx.y;
    const uint32_t base_p  = d_start_pos[0];
    const bool     is_tree = (d_tree_meta && d_tree_meta->branch_b_idx > 0);
    const uint32_t b_span  = (d_tree_meta && d_tree_meta->branch_b_len > 1) ? static_cast<uint32_t>(d_tree_meta->branch_b_len) : 1u;
    const uint32_t max_t   = is_tree ? (static_cast<uint32_t>(d_tree_meta->branch_b_idx) + b_span) : (t + 1u);
    const uint32_t seq_len = (base_p + max_t <= max_seq) ? (base_p + max_t) : max_seq;
    const uint8_t  amask   = is_tree ? d_tree_meta->ancestor_mask[t] : static_cast<uint8_t>((1u << (t + 1u)) - 1u);
    const uint32_t h       = blockIdx.x;
    const uint32_t i       = threadIdx.x;
    const uint32_t kv      = kv_mod ? (h & 1u) : (h >> 3);

    const float* q_t  = q_batch          + static_cast<size_t>(t) * 4096u;
    const float* qg_t = q_and_gate_batch + static_cast<size_t>(t) * 8192u;
    float*       o_t  = out_batch        + static_cast<size_t>(t) * 4096u;

    const float q_i   = q_t[h * 256u + i];
    const float scale = 1.0f / sqrtf(256.0f);

    __shared__ float s_red[8];
    __shared__ float s_score;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float o_acc = 0.0f;

    for (uint32_t s = 0; s < seq_len; ++s) {
        if (s >= base_p && (((amask >> (s - base_p)) & 1u) == 0u)) continue;
        const size_t slot = (static_cast<size_t>(s) * 2u + kv) * 256u + i;
        const float  k_i  = __half2float(k_cache[slot]);
        const float  v_i  = __half2float(v_cache[slot]);

        float dot = warp_reduce_sum(q_i * k_i);
        if ((i & 31u) == 0u) s_red[i >> 5] = dot;
        __syncthreads();
        if (i == 0u) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_red[w];
            s_score = tot * scale;
        }
        __syncthreads();

        const float score = s_score;
        const float m_new = (s == 0u) ? score : fmaxf(m_max, score);
        const float alpha = (s == 0u) ? 0.0f  : expf(m_max - m_new);
        const float p     = expf(score - m_new);
        o_acc             = o_acc * alpha + p * v_i;
        l_sum             = l_sum * alpha + p;
        m_max             = m_new;
    }

    const float g     = qg_t[h * 512u + 256u + i];
    const float sig_g = 1.0f / (1.0f + expf(-g));
    o_t[h * 256u + i] = (o_acc / (l_sum + 1e-9f)) * sig_g;
}

template <int B>
void launch_matvec_batch_t(
    const void* d_weight, ggml_type wtype, const float* d_x, float* d_y,
    uint32_t in_dim, uint32_t in_stride, uint32_t out_dim, float scale, bool accumulate, cudaStream_t stream
) {
    constexpr uint32_t kWarpsPerBlock = 4;
    constexpr uint32_t kThreads       = kWarpsPerBlock * kWarpSize;
    const uint32_t     grid           = (out_dim + kWarpsPerBlock - 1) / kWarpsPerBlock;

    switch (wtype) {
        case GGML_TYPE_F32:
            matvec_f32_batch_kernel<B><<<grid, kThreads, 0, stream>>>(
                static_cast<const float*>(d_weight), d_x, d_y, in_dim, in_stride, out_dim, scale, accumulate);
            break;
        case GGML_TYPE_BF16:
            matvec_bf16_batch_kernel<B><<<grid, kThreads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(d_weight), d_x, d_y, in_dim, in_stride, out_dim, scale, accumulate);
            break;
        case GGML_TYPE_Q8_0:
            if ((in_dim % 32u == 0u) && (in_stride % 4u == 0u)) {
                matvec_q8_0_soa_fp32_batch_kernel<B><<<grid, kThreads, 0, stream>>>(
                    static_cast<const uint8_t*>(d_weight), d_x, d_y, in_dim, in_stride, out_dim, scale, accumulate);
            } else {
                matvec_q8_0_soa_ref_batch_kernel<B><<<grid, kThreads, 0, stream>>>(
                    static_cast<const uint8_t*>(d_weight), d_x, d_y, in_dim, in_stride, out_dim, scale, accumulate);
            }
            break;
        case GGML_TYPE_Q4_K:
            matvec_q4_K_batch_kernel<B><<<grid, kThreads, 0, stream>>>(
                static_cast<const uint8_t*>(d_weight), d_x, d_y, in_dim, in_stride, out_dim, scale, accumulate);
            break;
        case GGML_TYPE_Q6_K:
            if ((in_dim % 256u == 0u) && in_dim >= 256u) {
                matvec_q6_K_vec_batch_kernel<B><<<grid, kThreads, 0, stream>>>(
                    static_cast<const uint8_t*>(d_weight), d_x, d_y, in_dim, in_stride, out_dim, scale, accumulate);
            } else {
                matvec_q6_K_batch_kernel<B><<<grid, kThreads, 0, stream>>>(
                    static_cast<const uint8_t*>(d_weight), d_x, d_y, in_dim, in_stride, out_dim, scale, accumulate);
            }
            break;
        case GGML_TYPE_IQ4_XS:
            matvec_iq4_xs_batch_kernel<B><<<grid, kThreads, 0, stream>>>(
                static_cast<const uint8_t*>(d_weight), d_x, d_y, in_dim, in_stride, out_dim, scale, accumulate);
            break;
        case GGML_TYPE_IQ3_S:
            matvec_iq3_s_batch_kernel<B><<<grid, kThreads, 0, stream>>>(
                static_cast<const uint8_t*>(d_weight), d_x, d_y, in_dim, in_stride, out_dim, scale, accumulate);
            break;
        default:
            throw std::runtime_error(std::string("Unsupported batched GPU matvec ggml_type: ") + ggml_type_name(wtype));
    }
}

// ---------- Embedding Lookup ----------

__global__ void embed_iq4_nl_kernel(
    const uint8_t* __restrict__ table, int32_t token_id, uint32_t hidden_dim, float* __restrict__ out
) {
    const uint32_t n_blocks   = hidden_dim / 32;
    const size_t   row_stride = static_cast<size_t>(n_blocks) * 18;
    const uint8_t* row        = table + static_cast<size_t>(token_id) * row_stride;

    const uint32_t b = blockIdx.x;
    const uint32_t j = threadIdx.x;
    if (b >= n_blocks || j >= 16) return;

    const uint8_t* blk = row + static_cast<size_t>(b) * 18;
    const float    d   = load_half_unaligned(blk);
    const uint8_t  qb  = blk[2 + j];

    out[b * 32 + j]      = d * static_cast<float>(kValuesIQ4NL[qb & 0x0F]);
    out[b * 32 + j + 16] = d * static_cast<float>(kValuesIQ4NL[qb >> 4]);
}

__global__ void embed_f32_kernel(
    const float* __restrict__ table, int32_t token_id, uint32_t hidden_dim, float* __restrict__ out
) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden_dim) out[i] = table[static_cast<size_t>(token_id) * hidden_dim + i];
}

// ---------- Norms, Hyper-Connections, PLE, Activations, Router ----------

__global__ void hc_init_streams_kernel(
    const float* __restrict__ hidden, float* __restrict__ streams_4x, uint32_t hidden_dim
) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden_dim) return;
    const float v = hidden[i];
    streams_4x[0 * hidden_dim + i] = v;
    streams_4x[1 * hidden_dim + i] = v;
    streams_4x[2 * hidden_dim + i] = v;
    streams_4x[3 * hidden_dim + i] = v;
}

__global__ void grouped_rmsnorm_kernel(
    const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
    uint32_t stream_dim, float eps
) {
    const uint32_t s  = blockIdx.x;
    const float*   xs = x   + static_cast<size_t>(s) * stream_dim;
    const float*   ws = w   + static_cast<size_t>(s) * stream_dim;
    float*         os = out + static_cast<size_t>(s) * stream_dim;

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
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) s_sum[warp] = sum_sq;
    __syncthreads();

    float total = (tid < nwarp) ? s_sum[tid] : 0.0f;
    if (warp == 0) {
        total = warp_reduce_sum(total);
        if (lane == 0) s_sum[0] = rsqrtf(total / static_cast<float>(stream_dim) + eps);
    }
    __syncthreads();

    const float inv_rms = s_sum[0];
    for (uint32_t i = tid; i < stream_dim; i += blockDim.x) {
        os[i] = xs[i] * inv_rms * ws[i];
    }
}

__global__ void silu_inplace_kernel(float* __restrict__ x, uint32_t dim) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) {
        const float v = x[i];
        x[i] = v / (1.0f + expf(-v));
    }
}

__global__ void hc_gated_mix_kernel(
    const float* __restrict__ xn_4x, const float* __restrict__ hc_up_4x,
    float* __restrict__ branch_in, uint32_t hidden_dim, float mix_scale
) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden_dim) return;

    float acc = 0.0f;
    #pragma unroll
    for (uint32_t s = 0; s < 4; ++s) {
        const uint32_t idx = s * hidden_dim + i;
        const float    g   = 1.0f / (1.0f + expf(-hc_up_4x[idx]));
        acc = fmaf(xn_4x[idx], g, acc);
    }
    branch_in[i] = acc * mix_scale;
}

__global__ void hc_post_scatter_kernel(
    float* __restrict__ streams_4x, const float* __restrict__ branch_out,
    const float* __restrict__ inject_raw_4, uint32_t hidden_dim, float inject_scale
) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden_dim) return;

    const float bo = branch_out[i];
    #pragma unroll
    for (uint32_t s = 0; s < 4; ++s) {
        const float w = 2.0f / (1.0f + expf(-inject_raw_4[s] * inject_scale));
        streams_4x[s * hidden_dim + i] += w * bo;
    }
}

__global__ void ple_gate_kernel(
    const float* __restrict__ q_norm_4x, const float* __restrict__ k_norm_4x,
    const float* __restrict__ v_hidden, float* __restrict__ gated_4x,
    uint32_t hidden_dim, bool sqrt_signed_gate
) {
    const uint32_t s  = blockIdx.x;
    const float*   qs = q_norm_4x + static_cast<size_t>(s) * hidden_dim;
    const float*   ks = k_norm_4x + static_cast<size_t>(s) * hidden_dim;
    float*         gs = gated_4x  + static_cast<size_t>(s) * hidden_dim;

    __shared__ float s_sum[32];
    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31;
    const uint32_t warp  = tid >> 5;
    const uint32_t nwarp = blockDim.x >> 5;

    float dot = 0.0f;
    for (uint32_t i = tid; i < hidden_dim; i += blockDim.x) dot = fmaf(qs[i], ks[i], dot);
    dot = warp_reduce_sum(dot);
    if (lane == 0) s_sum[warp] = dot;
    __syncthreads();

    float total = (tid < nwarp) ? s_sum[tid] : 0.0f;
    if (warp == 0) {
        total = warp_reduce_sum(total);
        if (lane == 0) {
            float scaled = total * rsqrtf(static_cast<float>(hidden_dim));
            if (sqrt_signed_gate) {
                scaled = copysignf(sqrtf(fabsf(scaled) + 1e-6f), scaled);
            }
            s_sum[0] = 1.0f / (1.0f + expf(-scaled));
        }
    }
    __syncthreads();

    const float gate_s = s_sum[0];
    for (uint32_t i = tid; i < hidden_dim; i += blockDim.x) gs[i] = gate_s * v_hidden[i];
}

__global__ void ple_dilated_conv_add_kernel(
    const float* __restrict__ gated_4x, const float* __restrict__ gated_norm_4x,
    const half* __restrict__ conv_w_f16, float* __restrict__ conv_ring_10x,
    float* __restrict__ streams_4x_inout, uint32_t hc_dim, uint32_t pos,
    bool disable_conv, bool rev_conv
) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;

    constexpr uint32_t kRingLen = 10;
    conv_ring_10x[static_cast<size_t>(pos % kRingLen) * hc_dim + c] = gated_norm_4x[c];

    if (disable_conv) {
        streams_4x_inout[c] += gated_4x[c];
        return;
    }

    float acc = 0.0f;
    #pragma unroll
    for (uint32_t k = 0; k < 4; ++k) {
        const uint32_t lookback = (3u - k) * 3u;
        if (pos >= lookback) {
            const uint32_t slot = (pos - lookback) % kRingLen;
            const float    x_k  = conv_ring_10x[static_cast<size_t>(slot) * hc_dim + c];
            const uint32_t wk_i = rev_conv ? (3u - k) : k;
            const float    w_k  = __half2float(conv_w_f16[static_cast<size_t>(c) * 4 + wk_i]);
            acc = fmaf(x_k, w_k, acc);
        }
    }

    const float silu_conv = acc / (1.0f + expf(-acc));
    streams_4x_inout[c] += gated_4x[c] + silu_conv;
}

__global__ void swiglu_inplace_kernel(float* __restrict__ gate, const float* __restrict__ up, uint32_t dim) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    const float g = gate[i];
    gate[i] = (g / (1.0f + expf(-g))) * up[i];
}

__global__ void scale_by_sigmoid_scalar_kernel(float* __restrict__ vec, const float* __restrict__ scalar_ptr, uint32_t dim) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    const float s = 1.0f / (1.0f + expf(-scalar_ptr[0]));
    vec[i] *= s;
}

__global__ void router_topk_softmax_kernel(
    const float* __restrict__ logits, uint32_t num_experts, uint32_t top_k,
    int32_t* __restrict__ out_indices, float* __restrict__ out_weights, bool norm_topk_prob
) {
    __shared__ float   s_val[256];
    __shared__ int32_t s_idx[256];

    const uint32_t tid = threadIdx.x;
    if (tid < num_experts) {
        s_val[tid] = logits[tid];
        s_idx[tid] = static_cast<int32_t>(tid);
    } else if (tid < 256) {
        s_val[tid] = -FLT_MAX;
        s_idx[tid] = -1;
    }
    __syncthreads();

    if (tid == 0) {
        float all_max = -FLT_MAX;
        for (uint32_t j = 0; j < num_experts; ++j) {
            if (s_val[j] > all_max) all_max = s_val[j];
        }
        float all_sum = 0.0f;
        if (!norm_topk_prob) {
            for (uint32_t j = 0; j < num_experts; ++j) all_sum += expf(s_val[j] - all_max);
        }

        for (uint32_t k = 0; k < top_k; ++k) {
            uint32_t best = k;
            float    bv   = s_val[k];
            for (uint32_t j = k + 1; j < num_experts; ++j) {
                if (s_val[j] > bv) { bv = s_val[j]; best = j; }
            }
            if (best != k) {
                const float   tv = s_val[k]; s_val[k] = s_val[best]; s_val[best] = tv;
                const int32_t ti = s_idx[k]; s_idx[k] = s_idx[best]; s_idx[best] = ti;
            }
        }

        float denom = all_sum;
        if (norm_topk_prob) {
            denom = 0.0f;
            for (uint32_t k = 0; k < top_k; ++k) denom += expf(s_val[k] - all_max);
        }
        const float inv_sum = 1.0f / (denom + 1e-9f);
        for (uint32_t k = 0; k < top_k; ++k) {
            out_indices[k] = s_idx[k];
            out_weights[k] = expf(s_val[k] - all_max) * inv_sum;
        }
    }
}

// ---------- Gated DeltaNet Recurrent Kernels ----------

__global__ void deltanet_conv1d_silu_kernel(
    const float* __restrict__ qkv_in_8192, const float* __restrict__ conv_w,
    float* __restrict__ conv_state, float* __restrict__ qkv_out_8192, bool rev_conv
) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;

    const float s0 = conv_state[1 * 8192 + c];
    const float s1 = conv_state[2 * 8192 + c];
    const float s2 = conv_state[3 * 8192 + c];
    const float s3 = qkv_in_8192[c];

    conv_state[0 * 8192 + c] = s0;
    conv_state[1 * 8192 + c] = s1;
    conv_state[2 * 8192 + c] = s2;
    conv_state[3 * 8192 + c] = s3;

    float acc;
    if (rev_conv) {
        acc = s0 * conv_w[c * 4 + 3] + s1 * conv_w[c * 4 + 2]
            + s2 * conv_w[c * 4 + 1] + s3 * conv_w[c * 4 + 0];
    } else {
        acc = s0 * conv_w[c * 4 + 0] + s1 * conv_w[c * 4 + 1]
            + s2 * conv_w[c * 4 + 2] + s3 * conv_w[c * 4 + 3];
    }
    qkv_out_8192[c] = acc / (1.0f + expf(-acc));
}

__global__ void deltanet_recurrence_kernel(
    const float* __restrict__ qkv_conv_8192, const float* __restrict__ z_gate_4096,
    const float* __restrict__ beta_alpha_64, const float* __restrict__ ssm_a_32,
    const float* __restrict__ ssm_dt_bias_32, const float* __restrict__ ssm_norm_128,
    float* __restrict__ ssm_state, float* __restrict__ out_4096,
    float eps, bool tiled_qk, bool use_sigmoid_gate, bool swap_ba
) {
    const uint32_t h = blockIdx.x;
    const uint32_t j = threadIdx.x;
    if (h >= 32 || j >= 128) return;

    const uint32_t g     = tiled_qk ? (h & 15u) : (h >> 1);
    const float*   q_ptr = qkv_conv_8192 + g * 128;
    const float*   k_ptr = qkv_conv_8192 + 2048 + g * 128;
    const float*   v_ptr = qkv_conv_8192 + 4096 + h * 128;
    const float*   z_ptr = z_gate_4096 + h * 128;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_out[128];
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];

    const float qv   = q_ptr[j];
    const float kv   = k_ptr[j];
    float       q_sq = warp_reduce_sum(qv * qv);
    float       k_sq = warp_reduce_sum(kv * kv);

    if ((j & 31) == 0) {
        s_red_q[j >> 5] = q_sq;
        s_red_k[j >> 5] = k_sq;
    }
    __syncthreads();
    if (j == 0) {
        s_red_q[0] = rsqrtf(s_red_q[0] + s_red_q[1] + s_red_q[2] + s_red_q[3] + eps);
        s_red_k[0] = rsqrtf(s_red_k[0] + s_red_k[1] + s_red_k[2] + s_red_k[3] + eps);
    }
    __syncthreads();

    s_q[j] = qv * s_red_q[0] * (1.0f / sqrtf(128.0f));
    s_k[j] = kv * s_red_k[0];
    __syncthreads();

    const float b_raw      = swap_ba ? beta_alpha_64[32 + h] : beta_alpha_64[h];
    const float a_raw      = swap_ba ? beta_alpha_64[h]      : beta_alpha_64[32 + h];
    const float beta       = 1.0f / (1.0f + expf(-b_raw));
    const float alpha      = a_raw + ssm_dt_bias_32[h];
    const float softplus_a = (alpha > 20.0f) ? alpha : log1pf(expf(alpha));
    const float decay      = expf(ssm_a_32[h] * softplus_a);

    float* S_h = ssm_state + static_cast<size_t>(h) * (128 * 128);

    float pred = 0.0f;
    for (uint32_t i = 0; i < 128; ++i) {
        const float s_ij = S_h[i * 128 + j] * decay;
        S_h[i * 128 + j] = s_ij;
        pred = fmaf(s_ij, s_k[i], pred);
    }

    const float delta = beta * (v_ptr[j] - pred);
    float y_j = 0.0f;
    for (uint32_t i = 0; i < 128; ++i) {
        const float s_new = fmaf(s_k[i], delta, S_h[i * 128 + j]);
        S_h[i * 128 + j]  = s_new;
        y_j = fmaf(s_new, s_q[i], y_j);
    }

    s_out[j] = y_j;
    float y_sq = warp_reduce_sum(y_j * y_j);
    if ((j & 31) == 0) s_red_q[j >> 5] = y_sq;
    __syncthreads();
    if (j == 0) {
        s_red_q[0] = rsqrtf((s_red_q[0] + s_red_q[1] + s_red_q[2] + s_red_q[3]) / 128.0f + eps);
    }
    __syncthreads();

    const float z    = z_ptr[j];
    const float gate = use_sigmoid_gate ? (1.0f / (1.0f + expf(-z))) : (z / (1.0f + expf(-z)));
    out_4096[h * 128 + j] = (s_out[j] * s_red_q[0] * ssm_norm_128[j]) * gate;
}

// ---------- QSA (16-head GQA, 2 KV heads, head_dim=256, partial RoPE=64, output gate) ----------

__global__ void qsa_prep_qk_cache_kernel(
    const float* __restrict__ q_and_gate_8192, const float* __restrict__ k_512,
    const float* __restrict__ v_512, const float* __restrict__ q_norm_256,
    const float* __restrict__ k_norm_256, half* __restrict__ k_cache,
    half* __restrict__ v_cache, float* __restrict__ q_out_4096,
    uint32_t pos, uint32_t rope_dim, float rope_freq_base, float eps, bool rope_interleaved
) {
    const uint32_t b = blockIdx.x;
    const uint32_t i = threadIdx.x;
    if (i >= 256) return;

    __shared__ float s_vec[256];
    __shared__ float s_red[8];

    const bool     is_q = (b < 16);
    const uint32_t h    = is_q ? b : (b - 16);

    const float raw = is_q ? q_and_gate_8192[h * 512 + i] : k_512[h * 256 + i];
    float sq = warp_reduce_sum(raw * raw);
    if ((i & 31) == 0) s_red[i >> 5] = sq;
    __syncthreads();
    if (i == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_red[0] = rsqrtf(tot / 256.0f + eps);
    }
    __syncthreads();

    s_vec[i] = raw * s_red[0] * (is_q ? q_norm_256[i] : k_norm_256[i]);
    __syncthreads();

    float val = s_vec[i];
    if (i < rope_dim) {
        if (rope_interleaved) {
            const uint32_t pair = i >> 1;
            const float    freq = 1.0f / powf(rope_freq_base, static_cast<float>(2 * pair) / static_cast<float>(rope_dim));
            const float    ang  = static_cast<float>(pos) * freq;
            const float    c    = cosf(ang);
            const float    s    = sinf(ang);
            const float    x0   = s_vec[pair * 2];
            const float    x1   = s_vec[pair * 2 + 1];
            val = ((i & 1u) == 0u) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        } else {
            const uint32_t half_r = rope_dim / 2;
            const uint32_t pair   = (i < half_r) ? i : (i - half_r);
            const float    freq   = 1.0f / powf(rope_freq_base, static_cast<float>(2 * pair) / static_cast<float>(rope_dim));
            const float    ang    = static_cast<float>(pos) * freq;
            const float    c      = cosf(ang);
            const float    s      = sinf(ang);
            val = (i < half_r) ? (s_vec[i] * c - s_vec[i + half_r] * s)
                               : (s_vec[i] * c + s_vec[i - half_r] * s);
        }
    }

    if (is_q) {
        q_out_4096[h * 256 + i] = val;
    } else {
        const size_t slot = (static_cast<size_t>(pos) * 2 + h) * 256 + i;
        k_cache[slot] = __float2half(val);
        v_cache[slot] = __float2half(v_512[h * 256 + i]);
    }
}

__global__ void qsa_attend_gated_kernel(
    const float* __restrict__ q_4096, const float* __restrict__ q_and_gate_8192,
    const half* __restrict__ k_cache, const half* __restrict__ v_cache,
    float* __restrict__ out_4096, uint32_t seq_len, bool kv_mod
) {
    const uint32_t h  = blockIdx.x;
    const uint32_t i  = threadIdx.x;
    const uint32_t kv = kv_mod ? (h & 1u) : (h >> 3);

    const float q_i   = q_4096[h * 256 + i];
    const float scale = 1.0f / sqrtf(256.0f);

    __shared__ float s_red[8];
    __shared__ float s_score;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float o_acc = 0.0f;

    for (uint32_t t = 0; t < seq_len; ++t) {
        const size_t slot = (static_cast<size_t>(t) * 2 + kv) * 256 + i;
        const float  k_i  = __half2float(k_cache[slot]);
        const float  v_i  = __half2float(v_cache[slot]);

        float dot = warp_reduce_sum(q_i * k_i);
        if ((i & 31) == 0) s_red[i >> 5] = dot;
        __syncthreads();
        if (i == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_red[w];
            s_score = tot * scale;
        }
        __syncthreads();

        const float score = s_score;
        const float m_new = (t == 0) ? score : fmaxf(m_max, score);
        const float alpha = (t == 0) ? 0.0f  : expf(m_max - m_new);
        const float p     = expf(score - m_new);
        o_acc             = o_acc * alpha + p * v_i;
        l_sum             = l_sum * alpha + p;
        m_max             = m_new;
    }

    const float g     = q_and_gate_8192[h * 512 + 256 + i];
    const float sig_g = 1.0f / (1.0f + expf(-g));
    out_4096[h * 256 + i] = (o_acc / (l_sum + 1e-9f)) * sig_g;
}

__global__ void argmax_kernel(const float* __restrict__ logits, uint32_t n, int32_t* __restrict__ out_id) {
    __shared__ float   s_val[256];
    __shared__ int32_t s_idx[256];

    const uint32_t tid = threadIdx.x;
    float   best_v = -FLT_MAX;
    int32_t best_i = 0;

    for (uint32_t i = tid; i < n; i += blockDim.x) {
        const float v = logits[i];
        if (v > best_v) { best_v = v; best_i = static_cast<int32_t>(i); }
    }

    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();

    for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride && s_val[tid + stride] > s_val[tid]) {
            s_val[tid] = s_val[tid + stride];
            s_idx[tid] = s_idx[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) out_id[0] = s_idx[0];
}

__global__ void matvec_q4_K_indexed_kernel(
    const uint8_t* __restrict__ W_base,
    size_t                      expert_stride,
    const int32_t* __restrict__ d_topk_idx,
    const float*   __restrict__ d_topk_wt,
    uint32_t                    k_slot,
    const float*   __restrict__ x,
    float*         __restrict__ y,
    uint32_t                    in_dim,
    uint32_t                    out_dim,
    bool                        accumulate
) {
    const uint32_t row  = blockIdx.x * (blockDim.x / kWarpSize) + (threadIdx.x / kWarpSize);
    const uint32_t lane = threadIdx.x & (kWarpSize - 1);
    if (row >= out_dim) return;

    const int32_t  eid        = d_topk_idx[k_slot];
    const uint8_t* W          = W_base + static_cast<size_t>(eid) * expert_stride;
    const uint32_t n_blocks   = in_dim / 256;
    const size_t   row_stride = static_cast<size_t>(n_blocks) * 144;
    const uint8_t* row_ptr    = W + static_cast<size_t>(row) * row_stride;

    float acc = 0.0f;
    for (uint32_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk    = row_ptr + static_cast<size_t>(b) * 144;
        const float    d      = load_half_unaligned(blk);
        const float    dmin   = load_half_unaligned(blk + 2);
        const uint8_t* scales = blk + 4;
        const uint8_t* qs     = blk + 16;
        const float*   xb     = x + b * 256;

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(j * 2 + 0, scales, sc1, m1);
            get_scale_min_k4(j * 2 + 1, scales, sc2, m2);

            const float d1 = d * static_cast<float>(sc1);
            const float n1 = dmin * static_cast<float>(m1);
            const float d2 = d * static_cast<float>(sc2);
            const float n2 = dmin * static_cast<float>(m2);

            const uint8_t qbyte = qs[j * 32 + lane];
            const float   v_lo  = d1 * static_cast<float>(qbyte & 0x0F) - n1;
            const float   v_hi  = d2 * static_cast<float>(qbyte >> 4)   - n2;

            acc = fmaf(v_lo, xb[j * 64 + lane], acc);
            acc = fmaf(v_hi, xb[j * 64 + 32 + lane], acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        const float scale = d_topk_wt ? d_topk_wt[k_slot] : 1.0f;
        const float val   = acc * scale;
        y[row] = accumulate ? (y[row] + val) : val;
    }
}

__global__ void mtp_concat_eh_kernel(
    const float* __restrict__ e_norm,
    const float* __restrict__ h_norm_4x,
    float*       __restrict__ eh_4x,
    uint32_t                  hidden_dim,
    bool                      swap_eh
) {
    const uint32_t s   = blockIdx.x;
    float*         out = eh_4x + static_cast<size_t>(s) * (2u * hidden_dim);
    const float*   hs  = h_norm_4x + static_cast<size_t>(s) * hidden_dim;
    for (uint32_t i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        if (swap_eh) {
            out[i]              = hs[i];
            out[hidden_dim + i] = e_norm[i];
        } else {
            out[i]              = e_norm[i];
            out[hidden_dim + i] = hs[i];
        }
    }
}

__global__ void vec_add_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src, uint32_t count) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] += src[i];
}

__global__ void topk_stage1_kernel(
    const float* __restrict__ d_logits,
    uint32_t                  vocab_size,
    uint32_t                  k,
    float*       __restrict__ d_stage_vals,
    int32_t*     __restrict__ d_stage_ids
) {
    __shared__ float   s_val[1024];
    __shared__ int32_t s_idx[1024];
    __shared__ float   s_wval[8];
    __shared__ int32_t s_wloc[8];

    const uint32_t base = blockIdx.x * 1024u;
    for (uint32_t off = threadIdx.x; off < 1024u; off += 256u) {
        const uint32_t gid = base + off;
        if (gid < vocab_size) {
            s_val[off] = d_logits[gid];
            s_idx[off] = static_cast<int32_t>(gid);
        } else {
            s_val[off] = -1.0e38f;
            s_idx[off] = -1;
        }
    }
    __syncthreads();

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    for (uint32_t iter = 0; iter < k; ++iter) {
        float   best_v   = -1.0e38f;
        int32_t best_loc = -1;

        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int32_t loc = static_cast<int32_t>(threadIdx.x) + step * 256;
            const float   v   = s_val[loc];
            if (v > best_v || (v == best_v && (best_loc < 0 || loc < best_loc))) {
                best_v   = v;
                best_loc = loc;
            }
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float   ov   = __shfl_down_sync(0xFFFFFFFFu, best_v, offset);
            const int32_t oloc = __shfl_down_sync(0xFFFFFFFFu, best_loc, offset);
            if (ov > best_v || (ov == best_v && oloc >= 0 && (best_loc < 0 || oloc < best_loc))) {
                best_v   = ov;
                best_loc = oloc;
            }
        }

        if (lane == 0) {
            s_wval[warp] = best_v;
            s_wloc[warp] = best_loc;
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            float   wv   = s_wval[0];
            int32_t wloc = s_wloc[0];
            for (int w = 1; w < 8; ++w) {
                if (s_wval[w] > wv || (s_wval[w] == wv && s_wloc[w] >= 0 && (wloc < 0 || s_wloc[w] < wloc))) {
                    wv   = s_wval[w];
                    wloc = s_wloc[w];
                }
            }
            const size_t out_off  = static_cast<size_t>(blockIdx.x) * k + iter;
            d_stage_vals[out_off] = wv;
            d_stage_ids[out_off]  = (wloc >= 0) ? s_idx[wloc] : -1;
            if (wloc >= 0) {
                s_val[wloc] = -1.0e38f;
            }
        }
        __syncthreads();
    }
}

__global__ void topk_stage2_kernel(
    float*   __restrict__ d_stage_vals,
    int32_t* __restrict__ d_stage_ids,
    uint32_t              n_cand,
    uint32_t              k,
    float*   __restrict__ d_out_vals,
    int32_t* __restrict__ d_out_ids
) {
    __shared__ float   s_wval[8];
    __shared__ int32_t s_wpos[8];
    __shared__ int32_t s_wid[8];

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    for (uint32_t iter = 0; iter < k; ++iter) {
        float   best_v   = -1.0e38f;
        int32_t best_pos = -1;
        int32_t best_id  = -1;

        for (uint32_t p = threadIdx.x; p < n_cand; p += blockDim.x) {
            const int32_t id = d_stage_ids[p];
            if (id < 0) continue;
            const float v = d_stage_vals[p];
            if (v > best_v || (v == best_v && (best_id < 0 || id < best_id))) {
                best_v   = v;
                best_pos = static_cast<int32_t>(p);
                best_id  = id;
            }
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float   ov   = __shfl_down_sync(0xFFFFFFFFu, best_v, offset);
            const int32_t opos = __shfl_down_sync(0xFFFFFFFFu, best_pos, offset);
            const int32_t oid  = __shfl_down_sync(0xFFFFFFFFu, best_id, offset);
            if (ov > best_v || (ov == best_v && oid >= 0 && (best_id < 0 || oid < best_id))) {
                best_v   = ov;
                best_pos = opos;
                best_id  = oid;
            }
        }

        if (lane == 0) {
            s_wval[warp] = best_v;
            s_wpos[warp] = best_pos;
            s_wid[warp]  = best_id;
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            float   wv   = s_wval[0];
            int32_t wpos = s_wpos[0];
            int32_t wid  = s_wid[0];
            for (int w = 1; w < 8; ++w) {
                if (s_wval[w] > wv || (s_wval[w] == wv && s_wid[w] >= 0 && (wid < 0 || s_wid[w] < wid))) {
                    wv   = s_wval[w];
                    wpos = s_wpos[w];
                    wid  = s_wid[w];
                }
            }
            d_out_vals[iter] = wv;
            d_out_ids[iter]  = wid;
            if (wpos >= 0) {
                d_stage_vals[wpos] = -1.0e38f;
                d_stage_ids[wpos]  = -1;
            }
        }
        __syncthreads();
    }
}

// Strike E3.6: Batched 2-stage GPU top-k (Stage 1: grid=(64, N), 16 KiB shared slice, zero global re-reads)
constexpr uint32_t kTopKBatchSlices = 64u;
constexpr uint32_t kTopKBatchMaxChunk = 4096u;

__global__ void topk_batch_stage1_kernel(
    const float* __restrict__ d_logits,
    uint32_t                  vocab_size,
    uint32_t                  k,
    float*       __restrict__ d_stage_vals,
    int32_t*     __restrict__ d_stage_ids
) {
    __shared__ float   s_val[kTopKBatchMaxChunk];
    __shared__ float   s_wval[8];
    __shared__ int32_t s_wloc[8];

    const uint32_t slice = blockIdx.x;
    const uint32_t row   = blockIdx.y;
    const uint32_t chunk = (vocab_size + kTopKBatchSlices - 1u) / kTopKBatchSlices;
    const uint32_t start = slice * chunk;
    const uint32_t end   = (start + chunk < vocab_size) ? (start + chunk) : vocab_size;
    const uint32_t len   = (end > start) ? (end - start) : 0u;

    const float* row_logits = d_logits + static_cast<size_t>(row) * vocab_size;
    for (uint32_t off = threadIdx.x; off < chunk; off += 256u) {
        s_val[off] = (off < len) ? __ldg(row_logits + start + off) : -FLT_MAX;
    }
    __syncthreads();

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const size_t   out_base = (static_cast<size_t>(row) * kTopKBatchSlices + slice) * k;

    for (uint32_t iter = 0u; iter < k; ++iter) {
        float   best_v   = -FLT_MAX;
        int32_t best_loc = -1;

        for (uint32_t off = threadIdx.x; off < chunk; off += 256u) {
            const float v = s_val[off];
            if (v > best_v || (v == best_v && (best_loc < 0 || static_cast<int32_t>(off) < best_loc))) {
                best_v   = v;
                best_loc = static_cast<int32_t>(off);
            }
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float   ov   = __shfl_down_sync(0xFFFFFFFFu, best_v, offset);
            const int32_t oloc = __shfl_down_sync(0xFFFFFFFFu, best_loc, offset);
            if (ov > best_v || (ov == best_v && oloc >= 0 && (best_loc < 0 || oloc < best_loc))) {
                best_v   = ov;
                best_loc = oloc;
            }
        }

        if (lane == 0u) {
            s_wval[warp] = best_v;
            s_wloc[warp] = best_loc;
        }
        __syncthreads();

        if (threadIdx.x == 0u) {
            float   wv   = s_wval[0];
            int32_t wloc = s_wloc[0];
            for (int w = 1; w < 8; ++w) {
                if (s_wval[w] > wv || (s_wval[w] == wv && s_wloc[w] >= 0 && (wloc < 0 || s_wloc[w] < wloc))) {
                    wv   = s_wval[w];
                    wloc = s_wloc[w];
                }
            }
            const bool valid = (wloc >= 0 && static_cast<uint32_t>(wloc) < len && wv > -FLT_MAX);
            d_stage_vals[out_base + iter] = valid ? wv : -FLT_MAX;
            d_stage_ids[out_base + iter]  = valid ? static_cast<int32_t>(start + static_cast<uint32_t>(wloc)) : -1;
            if (valid) {
                s_val[wloc] = -FLT_MAX;
            }
        }
        __syncthreads();
    }
}

__global__ void topk_batch_stage2_kernel(
    float*   __restrict__ d_stage_vals,
    int32_t* __restrict__ d_stage_ids,
    uint32_t              n_cand,
    uint32_t              k,
    float*   __restrict__ d_out_vals,
    int32_t* __restrict__ d_out_ids
) {
    __shared__ float   s_wval[8];
    __shared__ int32_t s_wpos[8];
    __shared__ int32_t s_wid[8];

    const uint32_t row = blockIdx.y;
    float*   sv = d_stage_vals + static_cast<size_t>(row) * n_cand;
    int32_t* si = d_stage_ids  + static_cast<size_t>(row) * n_cand;
    float*   ov_out = d_out_vals + static_cast<size_t>(row) * k;
    int32_t* oi_out = d_out_ids  + static_cast<size_t>(row) * k;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    for (uint32_t iter = 0u; iter < k; ++iter) {
        float   best_v   = -FLT_MAX;
        int32_t best_pos = -1;
        int32_t best_id  = -1;

        for (uint32_t p = threadIdx.x; p < n_cand; p += blockDim.x) {
            const int32_t id = si[p];
            if (id < 0) continue;
            const float v = sv[p];
            if (v > best_v || (v == best_v && (best_id < 0 || id < best_id))) {
                best_v   = v;
                best_pos = static_cast<int32_t>(p);
                best_id  = id;
            }
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float   ov   = __shfl_down_sync(0xFFFFFFFFu, best_v, offset);
            const int32_t opos = __shfl_down_sync(0xFFFFFFFFu, best_pos, offset);
            const int32_t oid  = __shfl_down_sync(0xFFFFFFFFu, best_id, offset);
            if (ov > best_v || (ov == best_v && oid >= 0 && (best_id < 0 || oid < best_id))) {
                best_v   = ov;
                best_pos = opos;
                best_id  = oid;
            }
        }

        if (lane == 0u) {
            s_wval[warp] = best_v;
            s_wpos[warp] = best_pos;
            s_wid[warp]  = best_id;
        }
        __syncthreads();

        if (threadIdx.x == 0u) {
            float   wv   = s_wval[0];
            int32_t wpos = s_wpos[0];
            int32_t wid  = s_wid[0];
            for (int w = 1; w < 8; ++w) {
                if (s_wval[w] > wv || (s_wval[w] == wv && s_wid[w] >= 0 && (wid < 0 || s_wid[w] < wid))) {
                    wv   = s_wval[w];
                    wpos = s_wpos[w];
                    wid  = s_wid[w];
                }
            }
            ov_out[iter] = wv;
            oi_out[iter] = wid;
            if (wpos >= 0) {
                sv[wpos] = -FLT_MAX;
                si[wpos] = -1;
            }
        }
        __syncthreads();
    }
}

} // namespace

// ---------- Public Host Launchers ----------

void gpu_matvec(
    const void* d_weight, ggml_type wtype, const float* d_x, float* d_y,
    uint32_t in_dim, uint32_t out_dim, float scale, bool accumulate, cudaStream_t stream
) {
    constexpr uint32_t kWarpsPerBlock = 4;
    constexpr uint32_t kThreads       = kWarpsPerBlock * kWarpSize;
    const uint32_t     grid           = (out_dim + kWarpsPerBlock - 1) / kWarpsPerBlock;

    switch (wtype) {
        case GGML_TYPE_F32:
            matvec_f32_kernel<<<grid, kThreads, 0, stream>>>(
                static_cast<const float*>(d_weight), d_x, d_y, in_dim, out_dim, scale, accumulate);
            break;
        case GGML_TYPE_BF16:
            matvec_bf16_kernel<<<grid, kThreads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(d_weight), d_x, d_y, in_dim, out_dim, scale, accumulate);
            break;
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q6_K:
            launch_matvec_batch_t<1>(
                d_weight, wtype, d_x, d_y, in_dim, in_dim, out_dim, scale, accumulate, stream
            );
            break;
        case GGML_TYPE_IQ4_XS:
            matvec_iq4_xs_batch_kernel<1><<<grid, kThreads, 0, stream>>>(
                static_cast<const uint8_t*>(d_weight), d_x, d_y, in_dim, in_dim, out_dim, scale, accumulate);
            break;
        case GGML_TYPE_IQ3_S:
            matvec_iq3_s_batch_kernel<1><<<grid, kThreads, 0, stream>>>(
                static_cast<const uint8_t*>(d_weight), d_x, d_y, in_dim, in_dim, out_dim, scale, accumulate);
            break;
        default:
            throw std::runtime_error(std::string("Unsupported GPU matvec ggml_type: ") + ggml_type_name(wtype));
    }
}

void gpu_matvec_batch(
    const void* d_weight, ggml_type wtype, const float* d_x_batch, float* d_y_batch,
    uint32_t in_dim, uint32_t out_dim, uint32_t batch_n, float scale, bool accumulate,
    cudaStream_t stream, uint32_t in_stride
) {
    const uint32_t stride = (in_stride == 0) ? in_dim : in_stride;
    switch (batch_n) {
        case 1: launch_matvec_batch_t<1>(d_weight, wtype, d_x_batch, d_y_batch, in_dim, stride, out_dim, scale, accumulate, stream); break;
        case 2: launch_matvec_batch_t<2>(d_weight, wtype, d_x_batch, d_y_batch, in_dim, stride, out_dim, scale, accumulate, stream); break;
        case 3: launch_matvec_batch_t<3>(d_weight, wtype, d_x_batch, d_y_batch, in_dim, stride, out_dim, scale, accumulate, stream); break;
        case 4: launch_matvec_batch_t<4>(d_weight, wtype, d_x_batch, d_y_batch, in_dim, stride, out_dim, scale, accumulate, stream); break;
        case 5: launch_matvec_batch_t<5>(d_weight, wtype, d_x_batch, d_y_batch, in_dim, stride, out_dim, scale, accumulate, stream); break;
        case 6: launch_matvec_batch_t<6>(d_weight, wtype, d_x_batch, d_y_batch, in_dim, stride, out_dim, scale, accumulate, stream); break;
        case 7:
            launch_matvec_batch_t<4>(d_weight, wtype, d_x_batch, d_y_batch, in_dim, stride, out_dim, scale, accumulate, stream);
            launch_matvec_batch_t<3>(d_weight, wtype, d_x_batch + static_cast<size_t>(4) * stride, d_y_batch + static_cast<size_t>(4) * out_dim, in_dim, stride, out_dim, scale, accumulate, stream);
            break;
        case 8:
            launch_matvec_batch_t<4>(d_weight, wtype, d_x_batch, d_y_batch, in_dim, stride, out_dim, scale, accumulate, stream);
            launch_matvec_batch_t<4>(d_weight, wtype, d_x_batch + static_cast<size_t>(4) * stride, d_y_batch + static_cast<size_t>(4) * out_dim, in_dim, stride, out_dim, scale, accumulate, stream);
            break;
        default:
            for (uint32_t t = 0; t < batch_n; ++t) {
                gpu_matvec(d_weight, wtype, d_x_batch + static_cast<size_t>(t) * stride,
                           d_y_batch + static_cast<size_t>(t) * out_dim, in_dim, out_dim, scale, accumulate, stream);
            }
            break;
    }
}

void gpu_embed_lookup(
    const void* d_embd_table, ggml_type etype, int32_t token_id,
    uint32_t hidden_dim, float* d_out, cudaStream_t stream
) {
    if (etype == GGML_TYPE_IQ4_NL) {
        embed_iq4_nl_kernel<<<hidden_dim / 32, 16, 0, stream>>>(
            static_cast<const uint8_t*>(d_embd_table), token_id, hidden_dim, d_out);
    } else if (etype == GGML_TYPE_F32) {
        embed_f32_kernel<<<(hidden_dim + 255) / 256, 256, 0, stream>>>(
            static_cast<const float*>(d_embd_table), token_id, hidden_dim, d_out);
    } else {
        throw std::runtime_error(std::string("Unsupported embedding ggml_type: ") + ggml_type_name(etype));
    }
}

void gpu_hc_init_streams(const float* d_hidden, float* d_streams_4x, uint32_t hidden_dim, cudaStream_t stream) {
    hc_init_streams_kernel<<<(hidden_dim + 255) / 256, 256, 0, stream>>>(d_hidden, d_streams_4x, hidden_dim);
}

void gpu_grouped_rmsnorm(
    const float* d_x, const float* d_weight, float* d_out,
    uint32_t stream_dim, uint32_t n_streams, float eps, cudaStream_t stream
) {
    grouped_rmsnorm_kernel<<<n_streams, 256, 0, stream>>>(d_x, d_weight, d_out, stream_dim, eps);
}

void gpu_silu_inplace(float* d_x, uint32_t dim, cudaStream_t stream) {
    silu_inplace_kernel<<<(dim + 255) / 256, 256, 0, stream>>>(d_x, dim);
}

void gpu_hc_gated_mix(
    const float* d_xn_4x, const float* d_hc_up_4x, float* d_branch_in,
    uint32_t hidden_dim, float mix_scale, cudaStream_t stream
) {
    hc_gated_mix_kernel<<<(hidden_dim + 255) / 256, 256, 0, stream>>>(d_xn_4x, d_hc_up_4x, d_branch_in, hidden_dim, mix_scale);
}

void gpu_hc_post_scatter(
    float* d_streams_4x, const float* d_branch_out, const float* d_inject_raw_4,
    uint32_t hidden_dim, float inject_scale, cudaStream_t stream
) {
    hc_post_scatter_kernel<<<(hidden_dim + 255) / 256, 256, 0, stream>>>(d_streams_4x, d_branch_out, d_inject_raw_4, hidden_dim, inject_scale);
}

void gpu_ple_gate(
    const float* d_q_norm_4x, const float* d_k_norm_4x, const float* d_v_hidden,
    float* d_gated_4x, uint32_t hidden_dim, bool sqrt_signed_gate, cudaStream_t stream
) {
    ple_gate_kernel<<<4, 256, 0, stream>>>(d_q_norm_4x, d_k_norm_4x, d_v_hidden, d_gated_4x, hidden_dim, sqrt_signed_gate);
}

void gpu_ple_dilated_conv_add(
    const float* d_gated_4x, const float* d_gated_norm_4x, const half* d_conv_w_f16,
    float* d_conv_ring_10x, float* d_streams_4x_inout, uint32_t hc_dim, uint32_t pos,
    bool disable_conv, bool rev_conv, cudaStream_t stream
) {
    ple_dilated_conv_add_kernel<<<(hc_dim + 255) / 256, 256, 0, stream>>>(
        d_gated_4x, d_gated_norm_4x, d_conv_w_f16, d_conv_ring_10x, d_streams_4x_inout,
        hc_dim, pos, disable_conv, rev_conv);
}

void gpu_swiglu_inplace(float* d_gate_inout, const float* d_up, uint32_t dim, cudaStream_t stream) {
    swiglu_inplace_kernel<<<(dim + 255) / 256, 256, 0, stream>>>(d_gate_inout, d_up, dim);
}

void gpu_scale_by_sigmoid_scalar(float* d_vec, const float* d_gate_scalar, uint32_t dim, cudaStream_t stream) {
    scale_by_sigmoid_scalar_kernel<<<(dim + 255) / 256, 256, 0, stream>>>(d_vec, d_gate_scalar, dim);
}

void gpu_router_topk_softmax(
    const float* d_logits,
    uint32_t     num_experts,
    uint32_t     top_k,
    int32_t*     d_out_indices,
    float*       d_out_weights,
    bool         norm_topk_prob,
    cudaStream_t stream
) {
    gpu_router_topk_softmax_batch(
        d_logits, num_experts, top_k, 1, d_out_indices, d_out_weights, norm_topk_prob, stream
    );
}

void gpu_deltanet_step(
    const float* d_qkv_gate_12288, const float* d_beta_alpha_64, const float* d_conv_weight,
    const float* d_ssm_a_32, const float* d_ssm_dt_bias_32, const float* d_ssm_norm_128,
    float* d_conv_state, float* d_ssm_state, float* d_qkv_conv_tmp, float* d_out_4096,
    float eps, bool tiled_qk, bool use_sigmoid_gate, bool swap_ba, bool rev_conv, cudaStream_t stream
) {
    deltanet_conv1d_silu_kernel<<<8192 / 256, 256, 0, stream>>>(
        d_qkv_gate_12288, d_conv_weight, d_conv_state, d_qkv_conv_tmp, rev_conv);
    gpu_deltanet_recurrence_batch(
        d_qkv_conv_tmp, d_qkv_gate_12288, d_beta_alpha_64,
        d_ssm_a_32, d_ssm_dt_bias_32, d_ssm_norm_128,
        d_ssm_state, d_out_4096,
        nullptr, nullptr, nullptr, 1u,
        eps, tiled_qk, use_sigmoid_gate, swap_ba, stream);
}

void gpu_deltanet_conv_only(
    const float* d_qkv_gate_12288,
    const float* d_conv_weight,
    float*       d_conv_state,
    float*       d_qkv_conv_out_8192,
    bool         rev_conv,
    cudaStream_t stream
) {
    deltanet_conv1d_silu_kernel<<<8192 / 256, 256, 0, stream>>>(
        d_qkv_gate_12288, d_conv_weight, d_conv_state, d_qkv_conv_out_8192, rev_conv);
}

void gpu_qsa_decode_step(
    const float* d_q_and_gate_8192, const float* d_k_512, const float* d_v_512,
    const float* d_q_norm_256, const float* d_k_norm_256, half* d_k_cache, half* d_v_cache,
    float* d_q_tmp_4096, float* d_out_4096, uint32_t pos, uint32_t max_seq,
    uint32_t rope_dim, float rope_freq_base, float eps, bool rope_interleaved, bool kv_mod, cudaStream_t stream
) {
    if (pos >= max_seq) throw std::runtime_error("QSA KV cache position exceeded max_seq.");
    qsa_prep_qk_cache_kernel<<<18, 256, 0, stream>>>(
        d_q_and_gate_8192, d_k_512, d_v_512, d_q_norm_256, d_k_norm_256,
        d_k_cache, d_v_cache, d_q_tmp_4096, pos, rope_dim, rope_freq_base, eps, rope_interleaved);
    qsa_attend_gated_kernel<<<16, 256, 0, stream>>>(
        d_q_tmp_4096, d_q_and_gate_8192, d_k_cache, d_v_cache, d_out_4096, pos + 1, kv_mod);
}

void gpu_argmax(const float* d_logits, uint32_t vocab_size, int32_t* d_out_token_id, cudaStream_t stream) {
    argmax_kernel<<<1, 256, 0, stream>>>(d_logits, vocab_size, d_out_token_id);
}

void gpu_matvec_q4_K_indexed(
    const void* d_exps_base, size_t expert_stride_bytes,
    const int32_t* d_topk_idx, const float* d_topk_wt, uint32_t k_slot,
    const float* d_x, float* d_y, uint32_t in_dim, uint32_t out_dim,
    bool accumulate, cudaStream_t stream
) {
    constexpr uint32_t kWarpsPerBlock = 4;
    constexpr uint32_t kThreads       = kWarpsPerBlock * kWarpSize;
    const uint32_t     grid           = (out_dim + kWarpsPerBlock - 1) / kWarpsPerBlock;
    matvec_q4_K_indexed_kernel<<<grid, kThreads, 0, stream>>>(
        static_cast<const uint8_t*>(d_exps_base), expert_stride_bytes,
        d_topk_idx, d_topk_wt, k_slot, d_x, d_y, in_dim, out_dim, accumulate);
}

void gpu_mtp_concat_eh(
    const float* d_e_norm_2048, const float* d_h_norm_8192, float* d_eh_4x4096,
    uint32_t hidden_dim, bool swap_eh, cudaStream_t stream
) {
    mtp_concat_eh_kernel<<<4, 256, 0, stream>>>(d_e_norm_2048, d_h_norm_8192, d_eh_4x4096, hidden_dim, swap_eh);
}

void gpu_vec_add_inplace(float* d_dst, const float* d_src, uint32_t count, cudaStream_t stream) {
    vec_add_inplace_kernel<<<(count + 255) / 256, 256, 0, stream>>>(d_dst, d_src, count);
}

void gpu_topk_logits(
    const float* d_logits, uint32_t vocab_size, uint32_t k,
    float* d_stage_vals, int32_t* d_stage_ids,
    float* d_out_vals, int32_t* d_out_ids, cudaStream_t stream
) {
    const uint32_t kk       = (k > kMaxGpuTopK) ? kMaxGpuTopK : (k == 0 ? 1u : k);
    const uint32_t n_blocks = (vocab_size + 1023u) / 1024u;
    topk_stage1_kernel<<<n_blocks, 256, 0, stream>>>(d_logits, vocab_size, kk, d_stage_vals, d_stage_ids);
    topk_stage2_kernel<<<1, 256, 0, stream>>>(d_stage_vals, d_stage_ids, n_blocks * kk, kk, d_out_vals, d_out_ids);
}

void gpu_topk_logits_batch(
    const float* d_logits, uint32_t batch_n, uint32_t vocab_size, uint32_t k,
    float* d_stage_vals, int32_t* d_stage_ids,
    float* d_out_vals, int32_t* d_out_ids, cudaStream_t stream
) {
    if (batch_n == 0u || vocab_size == 0u) return;
    const uint32_t kk    = (k > kMaxGpuTopK) ? kMaxGpuTopK : (k == 0u ? 1u : k);
    const uint32_t chunk = (vocab_size + kTopKBatchSlices - 1u) / kTopKBatchSlices;
    if (chunk > kTopKBatchMaxChunk) {
        // Fallback for vocab > 262,144
        for (uint32_t t = 0u; t < batch_n; ++t) {
            gpu_topk_logits(
                d_logits + static_cast<size_t>(t) * vocab_size, vocab_size, kk,
                d_stage_vals, d_stage_ids,
                d_out_vals + static_cast<size_t>(t) * kk,
                d_out_ids  + static_cast<size_t>(t) * kk,
                stream
            );
        }
        return;
    }
    dim3 g1(kTopKBatchSlices, batch_n);
    dim3 g2(1u, batch_n);
    topk_batch_stage1_kernel<<<g1, 256u, 0, stream>>>(d_logits, vocab_size, kk, d_stage_vals, d_stage_ids);
    topk_batch_stage2_kernel<<<g2, 256u, 0, stream>>>(d_stage_vals, d_stage_ids, kTopKBatchSlices * kk, kk, d_out_vals, d_out_ids);
}

void gpu_init_iq3s_grid() {
    static bool initialized = false;
    if (initialized) return;

    const auto* traits = ggml_get_type_traits(GGML_TYPE_IQ3_S);
    if (!traits || !traits->to_float) {
        throw std::runtime_error("Missing ggml GGML_TYPE_IQ3_S to_float trait.");
    }

    uint8_t blk[110]{};
    blk[0] = 0x00;
    blk[1] = 0x3C; // FP16 1.0f

    float    out[256]{};
    uint32_t h_grid[512]{};

    // Probe idx = 0 to auto-detect ggml's exact iq3_s base scale factor
    traits->to_float(blk, out, 256);
    const float d_mul = out[0];

    for (uint32_t idx = 0; idx < 512; ++idx) {
        blk[2]  = static_cast<uint8_t>(idx & 0xFFu);
        blk[66] = static_cast<uint8_t>((idx >> 8) & 1u);
        traits->to_float(blk, out, 256);
        uint32_t packed = 0;
        for (int c = 0; c < 4; ++c) {
            const uint32_t v = static_cast<uint32_t>(std::lround(out[c] / d_mul)) & 0xFFu;
            packed |= (v << (c * 8));
        }
        h_grid[idx] = packed;
    }

    cudaMemcpyToSymbol(c_iq3s_grid, h_grid, sizeof(h_grid));
    cudaMemcpyToSymbol(c_iq3s_d_mul, &d_mul, sizeof(float));
    initialized = true;
}

void gpu_gather_rows(
    const float* d_src, float* d_dst, uint32_t dim, uint32_t m,
    uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3, cudaStream_t stream
) {
    gather_rows_kernel<<<(dim + 255u) / 256u, 256u, 0, stream>>>(d_src, d_dst, dim, m, t0, t1, t2, t3);
}

void gpu_scatter_weighted_add(
    const float* d_src, float* d_dst, uint32_t dim, uint32_t m,
    uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
    float w0, float w1, float w2, float w3, cudaStream_t stream
) {
    scatter_weighted_add_kernel<<<(dim + 255u) / 256u, 256u, 0, stream>>>(
        d_src, d_dst, dim, m, t0, t1, t2, t3, w0, w1, w2, w3);
}

// Strike #1B: 2-kernel fused device-side static hot MoE (IQ3_S gate/up + Q4_K down).
// Lives in gpu_kernels.cu to share c_iq3s_grid and c_iq3s_d_mul constant memory directly.
__global__ void static_hot_moe_gate_up_swiglu_iq3s_kernel(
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
    const uint32_t row  = blockIdx.x * (blockDim.x / kWarpSize) + (threadIdx.x >> 5);
    const uint32_t k    = blockIdx.y;
    const uint32_t t    = blockIdx.z;
    const uint32_t lane = threadIdx.x & 31u;
    if (row >= ffn_dim) return;

    const size_t  ev   = static_cast<size_t>(t) * top_k + k;
    const int32_t eid  = __ldg(d_topk_idx + ev);
    const int32_t slot = (eid >= 0 && eid < 256) ? __ldg(d_layer_hot_slot + eid) : -1;
    if (slot < 0) return;

    const uint32_t n_blocks   = hidden_dim / 256u;
    const size_t   row_stride = static_cast<size_t>(n_blocks) * 110u;
    const uint8_t* g_row      = d_hot_gate + static_cast<size_t>(slot) * gate_expert_bytes + static_cast<size_t>(row) * row_stride;
    const uint8_t* u_row      = d_hot_up   + static_cast<size_t>(slot) * up_expert_bytes   + static_cast<size_t>(row) * row_stride;
    const float*   x_t        = d_branch_in + static_cast<size_t>(t) * hidden_dim;

    const uint32_t s = lane >> 2;  // 0..7 (32-weight sub-block)
    const uint32_t l = lane & 3u;  // 0..3 (8-weight group inside sub-block)

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (uint32_t b = 0; b < n_blocks; ++b) {
        const uint32_t base_col = b * 256u + s * 32u + l * 8u;
        float xv[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            xv[c] = __ldg(x_t + base_col + c);
        }

        // Gate block
        {
            const uint8_t* blk    = g_row + static_cast<size_t>(b) * 110u;
            const float    d      = load_half_unaligned(blk);
            const uint8_t* qs     = blk + 2;
            const uint8_t* qh     = blk + 66;
            const uint8_t* signs  = blk + 74;
            const uint8_t* scales = blk + 106;

            const uint8_t  sc_b = scales[s >> 1];
            const uint8_t  sc_n = (s & 1u) ? (sc_b >> 4) : (sc_b & 0x0Fu);
            const float    db   = d * c_iq3s_d_mul * static_cast<float>(1 + 2 * static_cast<int>(sc_n));
            const uint8_t  qhb  = qh[s];
            const uint32_t g1   = c_iq3s_grid[static_cast<uint32_t>(qs[s * 8u + 2u * l + 0u]) | (((static_cast<uint32_t>(qhb) >> (2u * l + 0u)) & 1u) << 8)];
            const uint32_t g2   = c_iq3s_grid[static_cast<uint32_t>(qs[s * 8u + 2u * l + 1u]) | (((static_cast<uint32_t>(qhb) >> (2u * l + 1u)) & 1u) << 8)];
            const uint8_t  sgn  = signs[s * 4u + l];

            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float w1 = ((sgn & (1u << c))       ? -db : db) * static_cast<float>((g1 >> (c * 8)) & 0xFFu);
                const float w2 = ((sgn & (1u << (c + 4))) ? -db : db) * static_cast<float>((g2 >> (c * 8)) & 0xFFu);
                acc_g = fmaf(w1, xv[c],     acc_g);
                acc_g = fmaf(w2, xv[c + 4], acc_g);
            }
        }

        // Up block
        {
            const uint8_t* blk    = u_row + static_cast<size_t>(b) * 110u;
            const float    d      = load_half_unaligned(blk);
            const uint8_t* qs     = blk + 2;
            const uint8_t* qh     = blk + 66;
            const uint8_t* signs  = blk + 74;
            const uint8_t* scales = blk + 106;

            const uint8_t  sc_b = scales[s >> 1];
            const uint8_t  sc_n = (s & 1u) ? (sc_b >> 4) : (sc_b & 0x0Fu);
            const float    db   = d * c_iq3s_d_mul * static_cast<float>(1 + 2 * static_cast<int>(sc_n));
            const uint8_t  qhb  = qh[s];
            const uint32_t g1   = c_iq3s_grid[static_cast<uint32_t>(qs[s * 8u + 2u * l + 0u]) | (((static_cast<uint32_t>(qhb) >> (2u * l + 0u)) & 1u) << 8)];
            const uint32_t g2   = c_iq3s_grid[static_cast<uint32_t>(qs[s * 8u + 2u * l + 1u]) | (((static_cast<uint32_t>(qhb) >> (2u * l + 1u)) & 1u) << 8)];
            const uint8_t  sgn  = signs[s * 4u + l];

            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float w1 = ((sgn & (1u << c))       ? -db : db) * static_cast<float>((g1 >> (c * 8)) & 0xFFu);
                const float w2 = ((sgn & (1u << (c + 4))) ? -db : db) * static_cast<float>((g2 >> (c * 8)) & 0xFFu);
                acc_u = fmaf(w1, xv[c],     acc_u);
                acc_u = fmaf(w2, xv[c + 4], acc_u);
            }
        }
    }

    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0u) {
        d_swiglu_tmp[ev * ffn_dim + row] = (acc_g / (1.0f + expf(-acc_g))) * acc_u;
    }
}

__global__ void static_hot_moe_down_reduce_q4k_kernel(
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
    const uint32_t row  = blockIdx.x * (blockDim.x / kWarpSize) + (threadIdx.x >> 5);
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
                get_scale_min_k4(j * 2 + 0, blk + 4, sc1, m1);
                get_scale_min_k4(j * 2 + 1, blk + 4, sc2, m2);
                const uint8_t  qbyte = __ldg(blk + 16 + j * 32 + lane);
                const uint32_t c_lo  = b * 256u + j * 64u + lane;
                acc = fmaf(fmaf(d * static_cast<float>(sc1), static_cast<float>(qbyte & 0x0Fu), -dmin * static_cast<float>(m1)), __ldg(xk + c_lo),        acc);
                acc = fmaf(fmaf(d * static_cast<float>(sc2), static_cast<float>(qbyte >> 4),    -dmin * static_cast<float>(m2)), __ldg(xk + c_lo + 32u),  acc);
            }
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0u) total += wt * acc;
    }

    if (lane == 0u) {
        d_gpu_moe_out_inout[static_cast<size_t>(t) * hidden_dim + row] += total;
    }
}

void gpu_static_hot_moe_iq3s_q4k_fused(
    const void*    d_hot_gate_iq3s,
    const void*    d_hot_up_iq3s,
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
    static_hot_moe_gate_up_swiglu_iq3s_kernel<<<g1, kWarps * 32u, 0, stream>>>(
        static_cast<const uint8_t*>(d_hot_gate_iq3s),
        static_cast<const uint8_t*>(d_hot_up_iq3s),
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
    static_hot_moe_down_reduce_q4k_kernel<<<g2, kWarps * 32u, 0, stream>>>(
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

void gpu_hc_up_gated_mix_batch(
    const void*  d_hc_up_weight,
    ggml_type    wtype,
    const float* d_hc_norm_4x,
    const float* d_hc_down_strided,
    float*       d_branch_in_out,
    uint32_t     hidden_dim,
    uint32_t     hc_count,
    uint32_t     down_stride,
    uint32_t     batch_n,
    float        mix_scale,
    cudaStream_t stream
) {
    if (wtype == GGML_TYPE_Q8_0 && hc_count == 4u && batch_n >= 1u && batch_n <= 8u) {
        dim3 grid((hidden_dim + 3u) / 4u, batch_n);
        hc_up_gated_mix_q8_0_batch_kernel<<<grid, 128u, 0, stream>>>(
            static_cast<const uint8_t*>(d_hc_up_weight),
            d_hc_norm_4x, d_hc_down_strided, d_branch_in_out,
            hidden_dim, hc_count, down_stride, mix_scale
        );
        return;
    }
    throw std::runtime_error("gpu_hc_up_gated_mix_batch fallback not supported for this dtype/shape");
}

void gpu_fused_gate_up_swiglu_batch(
    const void*  d_gate_w, ggml_type gtype,
    const void*  d_up_w,   ggml_type utype,
    const float* d_x_batch,
    float*       d_swiglu_out,
    uint32_t     in_dim,
    uint32_t     out_dim,
    uint32_t     batch_n,
    cudaStream_t stream
) {
    if (gtype == GGML_TYPE_Q8_0 && utype == GGML_TYPE_Q8_0 &&
        (in_dim % 32u == 0u) && batch_n >= 1u && batch_n <= 8u) {
        const uint32_t grid = (out_dim + 3u) / 4u;
        const auto* gw = static_cast<const uint8_t*>(d_gate_w);
        const auto* uw = static_cast<const uint8_t*>(d_up_w);
        switch (batch_n) {
            case 1: fused_gate_up_swiglu_q8_0_soa_fp32_batch_kernel<1><<<grid, 128u, 0, stream>>>(gw, uw, d_x_batch, d_swiglu_out, in_dim, out_dim); break;
            case 2: fused_gate_up_swiglu_q8_0_soa_fp32_batch_kernel<2><<<grid, 128u, 0, stream>>>(gw, uw, d_x_batch, d_swiglu_out, in_dim, out_dim); break;
            case 3: fused_gate_up_swiglu_q8_0_soa_fp32_batch_kernel<3><<<grid, 128u, 0, stream>>>(gw, uw, d_x_batch, d_swiglu_out, in_dim, out_dim); break;
            case 4: fused_gate_up_swiglu_q8_0_soa_fp32_batch_kernel<4><<<grid, 128u, 0, stream>>>(gw, uw, d_x_batch, d_swiglu_out, in_dim, out_dim); break;
            case 5: fused_gate_up_swiglu_q8_0_soa_fp32_batch_kernel<5><<<grid, 128u, 0, stream>>>(gw, uw, d_x_batch, d_swiglu_out, in_dim, out_dim); break;
            case 6: fused_gate_up_swiglu_q8_0_soa_fp32_batch_kernel<6><<<grid, 128u, 0, stream>>>(gw, uw, d_x_batch, d_swiglu_out, in_dim, out_dim); break;
            case 7:
                fused_gate_up_swiglu_q8_0_soa_fp32_batch_kernel<4><<<grid, 128u, 0, stream>>>(gw, uw, d_x_batch, d_swiglu_out, in_dim, out_dim);
                fused_gate_up_swiglu_q8_0_soa_fp32_batch_kernel<3><<<grid, 128u, 0, stream>>>(gw, uw, d_x_batch + static_cast<size_t>(4) * in_dim, d_swiglu_out + static_cast<size_t>(4) * out_dim, in_dim, out_dim);
                break;
            case 8:
                fused_gate_up_swiglu_q8_0_soa_fp32_batch_kernel<4><<<grid, 128u, 0, stream>>>(gw, uw, d_x_batch, d_swiglu_out, in_dim, out_dim);
                fused_gate_up_swiglu_q8_0_soa_fp32_batch_kernel<4><<<grid, 128u, 0, stream>>>(gw, uw, d_x_batch + static_cast<size_t>(4) * in_dim, d_swiglu_out + static_cast<size_t>(4) * out_dim, in_dim, out_dim);
                break;
        }
        return;
    }
    throw std::runtime_error("gpu_fused_gate_up_swiglu_batch fallback not supported for this dtype/shape");
}

void gpu_qsa_decode_batch_dpos(
    const float*          d_q_and_gate_batch,
    const float*          d_k_batch,
    const float*          d_v_batch,
    const float*          d_q_norm_256,
    const float*          d_k_norm_256,
    half*                 d_k_cache,
    half*                 d_v_cache,
    float*                d_q_tmp_4096,
    float*                d_out_batch,
    const uint32_t*       d_start_pos,
    uint32_t              batch_n,
    uint32_t              max_seq,
    uint32_t              rope_dim,
    float                 rope_freq_base,
    float                 eps,
    bool                  rope_interleaved,
    bool                  kv_mod,
    cudaStream_t          stream,
    const VerifyTreeMeta* d_tree_meta
) {
    if (batch_n == 0u) return;
    dim3 g_prep(18u, batch_n);
    qsa_prep_qk_cache_dpos_kernel<<<g_prep, 256u, 0, stream>>>(
        d_q_and_gate_batch, d_k_batch, d_v_batch, d_q_norm_256, d_k_norm_256,
        d_k_cache, d_v_cache, d_q_tmp_4096, d_start_pos, max_seq,
        rope_dim, rope_freq_base, eps, rope_interleaved, d_tree_meta
    );
    dim3 g_att(16u, batch_n);
    qsa_attend_gated_dpos_kernel<<<g_att, 256u, 0, stream>>>(
        d_q_tmp_4096, d_q_and_gate_batch, d_k_cache, d_v_cache,
        d_out_batch, d_start_pos, max_seq, kv_mod, d_tree_meta
    );
}

// Strike E4.1: Fused HC down (Q8_0 SoA) + SiLU on rows 0..255 (rows 256.. stay raw for post_scatter)
template <int B>
__launch_bounds__(128, 4)
__global__ void hc_down_silu_q8_0_soa_batch_kernel(
    const uint8_t* __restrict__ W_soa,
    const float*   __restrict__ x,
    float*         __restrict__ y,
    uint32_t in_dim,
    uint32_t out_dim,
    float scale
) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = blockIdx.x * 4u + warp_id;
    if (row >= out_dim) return;

    const uint32_t blk_in_warp = lane >> 2;
    const uint32_t sub         = lane & 3u;
    const uint32_t n_blocks    = in_dim >> 5;
    const int8_t*  row_qs      = reinterpret_cast<const int8_t*>(W_soa) + static_cast<size_t>(row) * in_dim;
    const __half*  row_sc      = reinterpret_cast<const __half*>(W_soa + static_cast<size_t>(out_dim) * in_dim)
                                 + static_cast<size_t>(row) * n_blocks;

    float acc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (uint32_t blk_i = blk_in_warp; blk_i < n_blocks; blk_i += 8u) {
        const uint32_t elem_off = (blk_i << 5) + (sub << 3);
        const float    d_w      = __half2float(__ldg(row_sc + blk_i));
        const int2     wq2      = __ldg(reinterpret_cast<const int2*>(row_qs + elem_off));
        const uint32_t u0       = static_cast<uint32_t>(wq2.x);
        const uint32_t u1       = static_cast<uint32_t>(wq2.y);

        const float w0 = static_cast<float>(static_cast<int8_t>(u0 & 0xFFu));
        const float w1 = static_cast<float>(static_cast<int8_t>((u0 >> 8) & 0xFFu));
        const float w2 = static_cast<float>(static_cast<int8_t>((u0 >> 16) & 0xFFu));
        const float w3 = static_cast<float>(static_cast<int8_t>((u0 >> 24) & 0xFFu));
        const float w4 = static_cast<float>(static_cast<int8_t>(u1 & 0xFFu));
        const float w5 = static_cast<float>(static_cast<int8_t>((u1 >> 8) & 0xFFu));
        const float w6 = static_cast<float>(static_cast<int8_t>((u1 >> 16) & 0xFFu));
        const float w7 = static_cast<float>(static_cast<int8_t>((u1 >> 24) & 0xFFu));

        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float* xt = x + static_cast<size_t>(t) * in_dim + elem_off;
            float blk_dot = 0.0f;
            {
                const float4 x0 = __ldg(reinterpret_cast<const float4*>(xt));
                blk_dot = fmaf(w0, x0.x, blk_dot);
                blk_dot = fmaf(w1, x0.y, blk_dot);
                blk_dot = fmaf(w2, x0.z, blk_dot);
                blk_dot = fmaf(w3, x0.w, blk_dot);
            }
            {
                const float4 x1 = __ldg(reinterpret_cast<const float4*>(xt + 4u));
                blk_dot = fmaf(w4, x1.x, blk_dot);
                blk_dot = fmaf(w5, x1.y, blk_dot);
                blk_dot = fmaf(w6, x1.z, blk_dot);
                blk_dot = fmaf(w7, x1.w, blk_dot);
            }
            acc[t] = fmaf(d_w, blk_dot, acc[t]);
        }
    }

    #pragma unroll
    for (int t = 0; t < B; ++t) {
        acc[t] = warp_reduce_sum(acc[t]);
        if (lane == 0u) {
            float val = acc[t] * scale;
            if (row < 256u) {
                val = val / (1.0f + expf(-val));
            }
            y[static_cast<size_t>(t) * out_dim + row] = val;
        }
    }
}

// Strike E5.1: Pre-SiLU'd HC up + gated mix with OPTIONAL inline Q8_1 quantization (0 extra launches!).
__launch_bounds__(128, 4)
__global__ void hc_up_gated_mix_q8_0_presilu_batch_kernel(
    const uint8_t* __restrict__ d_hc_up_q8_0,
    const float*   __restrict__ d_hc_norm_4x,
    const float*   __restrict__ d_hc_down_silued,
    float*         __restrict__ d_branch_in_out,
    uint32_t hidden_dim,
    uint32_t hc_count,
    uint32_t down_stride,
    float mix_scale
) {
    __shared__ float s_down[256];

    const uint32_t t = blockIdx.y;
    const float* down_t = d_hc_down_silued + static_cast<size_t>(t) * down_stride;
    for (uint32_t k = threadIdx.x; k < 256u; k += blockDim.x) {
        s_down[k] = __ldg(down_t + k);
    }
    __syncthreads();

    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t i       = blockIdx.x * 4u + warp_id;
    if (i >= hidden_dim) return;

    const uint32_t n_rows  = hc_count * hidden_dim;
    const int8_t*  qs_base = reinterpret_cast<const int8_t*>(d_hc_up_q8_0);
    const __half*  sc_base = reinterpret_cast<const __half*>(d_hc_up_q8_0 + static_cast<size_t>(n_rows) * 256u);

    const uint32_t b_blk    = lane >> 2;
    const uint32_t sub      = lane & 3u;
    const uint32_t elem_off = (b_blk << 5) + (sub << 3);

    float acc = 0.0f;
    for (uint32_t s = 0; s < hc_count; ++s) {
        const uint32_t out_row = s * hidden_dim + i;
        const int8_t*  row_qs  = qs_base + static_cast<size_t>(out_row) * 256u;
        const __half*  row_sc  = sc_base + static_cast<size_t>(out_row) * 8u;
        const float    d_w     = __half2float(__ldg(row_sc + b_blk));
        const int2     wq2     = __ldg(reinterpret_cast<const int2*>(row_qs + elem_off));
        const uint32_t u0      = static_cast<uint32_t>(wq2.x);
        const uint32_t u1      = static_cast<uint32_t>(wq2.y);

        const float* xs = s_down + elem_off;
        float dot = 0.0f;
        dot = fmaf(static_cast<float>(static_cast<int8_t>( u0        & 0xFFu)), xs[0], dot);
        dot = fmaf(static_cast<float>(static_cast<int8_t>((u0 >> 8)  & 0xFFu)), xs[1], dot);
        dot = fmaf(static_cast<float>(static_cast<int8_t>((u0 >> 16) & 0xFFu)), xs[2], dot);
        dot = fmaf(static_cast<float>(static_cast<int8_t>((u0 >> 24) & 0xFFu)), xs[3], dot);
        dot = fmaf(static_cast<float>(static_cast<int8_t>( u1        & 0xFFu)), xs[4], dot);
        dot = fmaf(static_cast<float>(static_cast<int8_t>((u1 >> 8)  & 0xFFu)), xs[5], dot);
        dot = fmaf(static_cast<float>(static_cast<int8_t>((u1 >> 16) & 0xFFu)), xs[6], dot);
        dot = fmaf(static_cast<float>(static_cast<int8_t>((u1 >> 24) & 0xFFu)), xs[7], dot);

        float up_s = warp_reduce_sum(d_w * dot);
        if (lane == 0u) {
            const float g  = 1.0f / (1.0f + expf(-up_s));
            const float xn = __ldg(d_hc_norm_4x + (static_cast<size_t>(t) * hc_count + s) * hidden_dim + i);
            acc = fmaf(xn, g, acc);
        }
    }

    if (lane == 0u) {
        d_branch_in_out[static_cast<size_t>(t) * hidden_dim + i] = acc * mix_scale;
    }
}

// Strike E5.1: Ada sm_89 native __dp4a Q8_0 SoA x 16B-aligned Q8_1 SoA batch GEMV!
// Both W_soa->qs and x_q8.qs are guaranteed 16B-aligned for every row and 32-element block.
template <int B>
__launch_bounds__(256, 2)
__global__ void matvec_q8_0_soa_dp4a_batch_kernel(
    const uint8_t* __restrict__ W_soa,
    const int8_t*  __restrict__ x_q8_qs,
    const float*   __restrict__ x_q8_d,
    float*         __restrict__ y,
    uint32_t in_dim,
    uint32_t out_dim,
    float scale,
    bool accumulate
) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (row >= out_dim) return;

    const uint32_t blk_in_warp = lane >> 2; // 0..7
    const uint32_t sub         = lane & 3u; // 0..3 (8 int8s = 2x int32 __dp4a per lane)
    const uint32_t n_blocks    = in_dim >> 5;

    const int8_t* row_qs = reinterpret_cast<const int8_t*>(W_soa) + static_cast<size_t>(row) * in_dim;
    const __half* row_sc = reinterpret_cast<const __half*>(W_soa + static_cast<size_t>(out_dim) * in_dim)
                           + static_cast<size_t>(row) * n_blocks;

    float acc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (uint32_t blk_i = blk_in_warp; blk_i < n_blocks; blk_i += 8u) {
        const uint32_t elem_off = (blk_i << 5) + (sub << 3);
        const float    d_w      = __half2float(__ldg(row_sc + blk_i));
        const int2     wq2      = __ldg(reinterpret_cast<const int2*>(row_qs + elem_off));

        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const int2  xq2  = __ldg(reinterpret_cast<const int2*>(x_q8_qs + static_cast<size_t>(t) * in_dim + elem_off));
            const float xd   = __ldg(x_q8_d + static_cast<size_t>(t) * n_blocks + blk_i);
            int idot = __dp4a(wq2.x, xq2.x, 0);
            idot = __dp4a(wq2.y, xq2.y, idot);
            acc[t] = fmaf(d_w * xd, static_cast<float>(idot), acc[t]);
        }
    }

    #pragma unroll
    for (int t = 0; t < B; ++t) {
        acc[t] = warp_reduce_sum(acc[t]);
        if (lane == 0u) {
            const float  val  = acc[t] * scale;
            const size_t oidx = static_cast<size_t>(t) * out_dim + row;
            y[oidx] = accumulate ? (y[oidx] + val) : val;
        }
    }
}

// Strike E5.1: Low-register-pressure indexed Q6_K batch matvec (B=1..6).
// 4 warps/block (128 threads), 1 warp (32 lanes) per output row, ZERO __syncthreads().
template <int B>
__launch_bounds__(128)
__global__ void matvec_q6_K_indexed_vec_batch_kernel(
    const uint8_t* __restrict__ W_q6_K,
    size_t                      row_stride_bytes,
    const int32_t* __restrict__ row_ids,
    const float*   __restrict__ x,
    float*         __restrict__ y,
    uint32_t in_dim,
    uint32_t n_rows
) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t out_r   = blockIdx.x * 4u + warp_id;
    if (out_r >= n_rows) return;

    const int32_t src_row = __ldg(row_ids + out_r);
    if (src_row < 0) {
        if (lane == 0u) {
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                y[static_cast<size_t>(t) * n_rows + out_r] = -1e30f;
            }
        }
        return;
    }

    const uint32_t half_idx = lane >> 4;
    const uint32_t l        = lane & 15u;
    const uint32_t is       = l >> 3;
    const uint32_t n_blocks = in_dim >> 8;
    const uint8_t* row_ptr  = W_q6_K + static_cast<size_t>(src_row) * row_stride_bytes;

    float acc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (uint32_t b = 0u; b < n_blocks; ++b) {
        const uint8_t* blk  = row_ptr + static_cast<size_t>(b) * 210u;
        const uint8_t* ql_h = blk + half_idx * 64u;
        const uint8_t* qh_h = blk + 128u + half_idx * 32u;
        const int8_t*  sc_h = reinterpret_cast<const int8_t*>(blk + 192u) + half_idx * 8u;
        const float    d    = __half2float(__ldg(reinterpret_cast<const half*>(blk + 208u)));

        const uint16_t ql0_16 = __ldg(reinterpret_cast<const uint16_t*>(ql_h + 2u * l));
        const uint16_t ql1_16 = __ldg(reinterpret_cast<const uint16_t*>(ql_h + 32u + 2u * l));
        const uint16_t qh0_16 = __ldg(reinterpret_cast<const uint16_t*>(qh_h + 2u * l));

        const uint32_t ql0_a = ql0_16 & 0xFFu, ql0_b = ql0_16 >> 8;
        const uint32_t ql1_a = ql1_16 & 0xFFu, ql1_b = ql1_16 >> 8;
        const uint32_t qh0_a = qh0_16 & 0xFFu, qh0_b = qh0_16 >> 8;
        const uint32_t base  = b * 256u + half_idx * 128u + 2u * l;

        {
            const float s0   = d * static_cast<float>(__ldg(sc_h + is + 0u));
            const float w1_a = s0 * static_cast<float>(static_cast<int>((ql0_a & 0x0Fu) | ((qh0_a & 0x03u) << 4)) - 32);
            const float w1_b = s0 * static_cast<float>(static_cast<int>((ql0_b & 0x0Fu) | ((qh0_b & 0x03u) << 4)) - 32);
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const float2 xv = __ldg(reinterpret_cast<const float2*>(x + static_cast<size_t>(t) * in_dim + base + 0u));
                acc[t] = fmaf(w1_a, xv.x, fmaf(w1_b, xv.y, acc[t]));
            }
        }
        {
            const float s2   = d * static_cast<float>(__ldg(sc_h + is + 2u));
            const float w2_a = s2 * static_cast<float>(static_cast<int>((ql1_a & 0x0Fu) | (((qh0_a >> 2) & 0x03u) << 4)) - 32);
            const float w2_b = s2 * static_cast<float>(static_cast<int>((ql1_b & 0x0Fu) | (((qh0_b >> 2) & 0x03u) << 4)) - 32);
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const float2 xv = __ldg(reinterpret_cast<const float2*>(x + static_cast<size_t>(t) * in_dim + base + 32u));
                acc[t] = fmaf(w2_a, xv.x, fmaf(w2_b, xv.y, acc[t]));
            }
        }
        {
            const float s4   = d * static_cast<float>(__ldg(sc_h + is + 4u));
            const float w3_a = s4 * static_cast<float>(static_cast<int>((ql0_a >> 4) | (((qh0_a >> 4) & 0x03u) << 4)) - 32);
            const float w3_b = s4 * static_cast<float>(static_cast<int>((ql0_b >> 4) | (((qh0_b >> 4) & 0x03u) << 4)) - 32);
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const float2 xv = __ldg(reinterpret_cast<const float2*>(x + static_cast<size_t>(t) * in_dim + base + 64u));
                acc[t] = fmaf(w3_a, xv.x, fmaf(w3_b, xv.y, acc[t]));
            }
        }
        {
            const float s6   = d * static_cast<float>(__ldg(sc_h + is + 6u));
            const float w4_a = s6 * static_cast<float>(static_cast<int>((ql1_a >> 4) | (((qh0_a >> 6) & 0x03u) << 4)) - 32);
            const float w4_b = s6 * static_cast<float>(static_cast<int>((ql1_b >> 4) | (((qh0_b >> 6) & 0x03u) << 4)) - 32);
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const float2 xv = __ldg(reinterpret_cast<const float2*>(x + static_cast<size_t>(t) * in_dim + base + 96u));
                acc[t] = fmaf(w4_a, xv.x, fmaf(w4_b, xv.y, acc[t]));
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < B; ++t) {
        acc[t] = warp_reduce_sum(acc[t]);
        if (lane == 0u) {
            y[static_cast<size_t>(t) * n_rows + out_r] = acc[t];
        }
    }
}

void gpu_hc_down_silu_batch(
    const void*  d_hc_down_weight,
    ggml_type    wtype,
    const float* d_hc_norm_4x,
    float*       d_hc_down_out,
    uint32_t     in_dim,
    uint32_t     out_dim,
    uint32_t     batch_n,
    float        down_scale,
    cudaStream_t stream
) {
    if (wtype == GGML_TYPE_Q8_0 && (in_dim % 32u == 0u) && batch_n >= 1u && batch_n <= 6u) {
        const uint32_t grid = (out_dim + 3u) / 4u;
        const auto* w = static_cast<const uint8_t*>(d_hc_down_weight);
        switch (batch_n) {
            case 1: hc_down_silu_q8_0_soa_batch_kernel<1><<<grid, 128u, 0, stream>>>(w, d_hc_norm_4x, d_hc_down_out, in_dim, out_dim, down_scale); break;
            case 2: hc_down_silu_q8_0_soa_batch_kernel<2><<<grid, 128u, 0, stream>>>(w, d_hc_norm_4x, d_hc_down_out, in_dim, out_dim, down_scale); break;
            case 3: hc_down_silu_q8_0_soa_batch_kernel<3><<<grid, 128u, 0, stream>>>(w, d_hc_norm_4x, d_hc_down_out, in_dim, out_dim, down_scale); break;
            case 4: hc_down_silu_q8_0_soa_batch_kernel<4><<<grid, 128u, 0, stream>>>(w, d_hc_norm_4x, d_hc_down_out, in_dim, out_dim, down_scale); break;
            case 5: hc_down_silu_q8_0_soa_batch_kernel<5><<<grid, 128u, 0, stream>>>(w, d_hc_norm_4x, d_hc_down_out, in_dim, out_dim, down_scale); break;
            case 6: hc_down_silu_q8_0_soa_batch_kernel<6><<<grid, 128u, 0, stream>>>(w, d_hc_norm_4x, d_hc_down_out, in_dim, out_dim, down_scale); break;
        }
        return;
    }
    gpu_matvec_batch(d_hc_down_weight, wtype, d_hc_norm_4x, d_hc_down_out, in_dim, out_dim, batch_n, down_scale, false, stream);
    gpu_silu_inplace_strided_batch(d_hc_down_out, (out_dim < 256u ? out_dim : 256u), out_dim, batch_n, stream);
}

__global__ void quantize_f32_to_q8_1_soa_batch_kernel(
    const float* __restrict__ x,
    int8_t*      __restrict__ out_qs,
    float*       __restrict__ out_d,
    uint32_t total_blocks
) {
    const uint32_t b    = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    if (b >= total_blocks) return;

    const float v = __ldg(x + static_cast<size_t>(b) * 32u + lane);
    float amax = fabsf(v);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
    }
    const float d   = amax / 127.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    if (lane == 0u) out_d[b] = d;
    out_qs[static_cast<size_t>(b) * 32u + lane] = static_cast<int8_t>(q);
}

void gpu_hc_up_gated_mix_presilu_batch(
    const void*  d_hc_up_weight,
    ggml_type    wtype,
    const float* d_hc_norm_4x,
    const float* d_hc_down_silued,
    float*       d_branch_in_out,
    uint32_t     hidden_dim,
    uint32_t     hc_count,
    uint32_t     down_stride,
    uint32_t     batch_n,
    float        mix_scale,
    cudaStream_t stream,
    Q8_1SoA      d_branch_in_q8_out
) {
    if (wtype == GGML_TYPE_Q8_0 && hc_count == 4u && batch_n >= 1u && batch_n <= 8u) {
        dim3 grid((hidden_dim + 3u) / 4u, batch_n);
        hc_up_gated_mix_q8_0_presilu_batch_kernel<<<grid, 128u, 0, stream>>>(
            static_cast<const uint8_t*>(d_hc_up_weight),
            d_hc_norm_4x, d_hc_down_silued, d_branch_in_out,
            hidden_dim, hc_count, down_stride, mix_scale
        );
        if (d_branch_in_q8_out.qs && d_branch_in_q8_out.d && (hidden_dim % 32u == 0u)) {
            gpu_quantize_q8_1_batch(d_branch_in_out, d_branch_in_q8_out, hidden_dim, batch_n, stream);
        }
        return;
    }
    throw std::runtime_error("gpu_hc_up_gated_mix_presilu_batch fallback not supported for this dtype/shape");
}

void gpu_quantize_q8_1_batch(const float* input, Q8_1SoA output, uint32_t hidden, uint32_t n, cudaStream_t stream) {
    const uint32_t blocks = n * (hidden >> 5);
    quantize_f32_to_q8_1_soa_batch_kernel<<<(blocks + 3u) / 4u, 128u, 0, stream>>>(
        input, output.qs, output.d, blocks);
}

void gpu_matvec_q8_0_soa_dp4a_batch(
    const void*  d_weight_soa,
    Q8_1SoA      d_x_q8,
    float*       d_y_batch,
    uint32_t     in_dim,
    uint32_t     out_dim,
    uint32_t     batch_n,
    float        scale,
    bool         accumulate,
    cudaStream_t stream,
    uint32_t     warps
) {
    if (warps != 2 && warps != 4 && warps != 8) throw std::invalid_argument("invalid DP4A block size");
    const uint32_t grid = (out_dim + warps - 1) / warps;
    const auto* w = static_cast<const uint8_t*>(d_weight_soa);
    switch (batch_n) {
        case 1: matvec_q8_0_soa_dp4a_batch_kernel<1><<<grid, warps * 32u, 0, stream>>>(w, d_x_q8.qs, d_x_q8.d, d_y_batch, in_dim, out_dim, scale, accumulate); break;
        case 2: matvec_q8_0_soa_dp4a_batch_kernel<2><<<grid, warps * 32u, 0, stream>>>(w, d_x_q8.qs, d_x_q8.d, d_y_batch, in_dim, out_dim, scale, accumulate); break;
        case 3: matvec_q8_0_soa_dp4a_batch_kernel<3><<<grid, warps * 32u, 0, stream>>>(w, d_x_q8.qs, d_x_q8.d, d_y_batch, in_dim, out_dim, scale, accumulate); break;
        case 4: matvec_q8_0_soa_dp4a_batch_kernel<4><<<grid, warps * 32u, 0, stream>>>(w, d_x_q8.qs, d_x_q8.d, d_y_batch, in_dim, out_dim, scale, accumulate); break;
        case 5: matvec_q8_0_soa_dp4a_batch_kernel<5><<<grid, warps * 32u, 0, stream>>>(w, d_x_q8.qs, d_x_q8.d, d_y_batch, in_dim, out_dim, scale, accumulate); break;
        case 6: matvec_q8_0_soa_dp4a_batch_kernel<6><<<grid, warps * 32u, 0, stream>>>(w, d_x_q8.qs, d_x_q8.d, d_y_batch, in_dim, out_dim, scale, accumulate); break;
        default: throw std::invalid_argument("unsupported DP4A width");
    }
}

void gpu_matvec_q6_K_indexed_rows_vec(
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
    const uint32_t grid = (n_rows + 3u) / 4u;
    matvec_q6_K_indexed_vec_batch_kernel<1><<<grid, 128u, 0, stream>>>(
        static_cast<const uint8_t*>(d_weight_q6_K), row_stride_bytes, d_row_ids, d_x, d_y, in_dim, n_rows
    );
}

void gpu_q6k_indexed_matvec_batch_vec(
    const void*    d_weight_q6_K,
    size_t         row_stride_bytes,
    const int32_t* d_row_ids,
    const float*   d_x_batch,
    float*         d_y_batch,
    uint32_t       in_dim,
    uint32_t       n_rows,
    uint32_t       batch_n,
    cudaStream_t   stream
) {
    if (n_rows == 0u || batch_n == 0u) return;
    const uint32_t grid = (n_rows + 3u) / 4u;
    const auto* w = static_cast<const uint8_t*>(d_weight_q6_K);
    switch (batch_n) {
        case 1: matvec_q6_K_indexed_vec_batch_kernel<1><<<grid, 128u, 0, stream>>>(w, row_stride_bytes, d_row_ids, d_x_batch, d_y_batch, in_dim, n_rows); break;
        case 2: matvec_q6_K_indexed_vec_batch_kernel<2><<<grid, 128u, 0, stream>>>(w, row_stride_bytes, d_row_ids, d_x_batch, d_y_batch, in_dim, n_rows); break;
        case 3: matvec_q6_K_indexed_vec_batch_kernel<3><<<grid, 128u, 0, stream>>>(w, row_stride_bytes, d_row_ids, d_x_batch, d_y_batch, in_dim, n_rows); break;
        case 4: matvec_q6_K_indexed_vec_batch_kernel<4><<<grid, 128u, 0, stream>>>(w, row_stride_bytes, d_row_ids, d_x_batch, d_y_batch, in_dim, n_rows); break;
        case 5: matvec_q6_K_indexed_vec_batch_kernel<5><<<grid, 128u, 0, stream>>>(w, row_stride_bytes, d_row_ids, d_x_batch, d_y_batch, in_dim, n_rows); break;
        case 6: matvec_q6_K_indexed_vec_batch_kernel<6><<<grid, 128u, 0, stream>>>(w, row_stride_bytes, d_row_ids, d_x_batch, d_y_batch, in_dim, n_rows); break;
        default:
            for (uint32_t t = 0u; t < batch_n; ++t) {
                matvec_q6_K_indexed_vec_batch_kernel<1><<<grid, 128u, 0, stream>>>(
                    w, row_stride_bytes, d_row_ids,
                    d_x_batch + static_cast<size_t>(t) * in_dim,
                    d_y_batch + static_cast<size_t>(t) * n_rows,
                    in_dim, n_rows
                );
            }
            break;
    }
}

// Strike E4.2: Basalt-Ada k8v4 quantized QSA KV cache kernels (block-32 symmetric INT8 K + INT4 V).
// 1 warp (32 threads) = 1 quantization block of 32 elements; 8 warps/block = head_dim 256.
__device__ __forceinline__ float warp_reduce_max_abs(float v) {
    v = fabsf(v);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__global__ void qsa_prep_qk_cache_k8v4_kernel(
    const float* __restrict__ q_and_gate_8192,
    const float* __restrict__ k_512,
    const float* __restrict__ v_512,
    const float* __restrict__ q_norm_256,
    const float* __restrict__ k_norm_256,
    int8_t*      __restrict__ k8_q,
    half*        __restrict__ k8_s,
    uint8_t*     __restrict__ v4_q,
    half*        __restrict__ v4_s,
    float*       __restrict__ q_out_4096,
    uint32_t pos,
    uint32_t rope_dim,
    float rope_freq_base,
    float eps,
    bool rope_interleaved
) {
    const uint32_t b = blockIdx.x;
    const uint32_t i = threadIdx.x;
    if (i >= 256u) return;

    __shared__ float s_vec[256];
    __shared__ float s_red[8];

    const bool     is_q = (b < 16u);
    const uint32_t h    = is_q ? b : (b - 16u);

    const float raw = is_q ? q_and_gate_8192[h * 512u + i] : k_512[h * 256u + i];
    float sq = warp_reduce_sum(raw * raw);
    if ((i & 31u) == 0u) s_red[i >> 5] = sq;
    __syncthreads();
    if (i == 0u) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_red[0] = rsqrtf(tot / 256.0f + eps);
    }
    __syncthreads();

    s_vec[i] = raw * s_red[0] * (is_q ? q_norm_256[i] : k_norm_256[i]);
    __syncthreads();

    float val = s_vec[i];
    if (i < rope_dim) {
        if (rope_interleaved) {
            const uint32_t pair = i >> 1;
            const float    freq = 1.0f / powf(rope_freq_base, static_cast<float>(2u * pair) / static_cast<float>(rope_dim));
            const float    ang  = static_cast<float>(pos) * freq;
            const float    c    = cosf(ang);
            const float    s    = sinf(ang);
            const float    x0   = s_vec[pair * 2u];
            const float    x1   = s_vec[pair * 2u + 1u];
            val = ((i & 1u) == 0u) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        } else {
            const uint32_t half_r = rope_dim >> 1;
            const uint32_t pair   = (i < half_r) ? i : (i - half_r);
            const float    freq   = 1.0f / powf(rope_freq_base, static_cast<float>(2u * pair) / static_cast<float>(rope_dim));
            const float    ang    = static_cast<float>(pos) * freq;
            const float    c      = cosf(ang);
            const float    s      = sinf(ang);
            val = (i < half_r) ? (s_vec[i] * c - s_vec[i + half_r] * s)
                               : (s_vec[i] * c + s_vec[i - half_r] * s);
        }
    }

    if (is_q) {
        q_out_4096[h * 256u + i] = val;
    } else {
        const uint32_t blk    = i >> 5;   // 0..7
        const uint32_t lane   = i & 31u;  // 0..31
        const size_t   slot_h = static_cast<size_t>(pos) * 2u + h;

        // K8 symmetric INT8
        const float k_amax = warp_reduce_max_abs(val);
        const float k_s    = k_amax / 127.0f;
        const float k_inv  = (k_amax > 0.0f) ? (127.0f / k_amax) : 0.0f;
        int k_q = __float2int_rn(val * k_inv);
        if (k_q > 127) k_q = 127;
        if (k_q < -127) k_q = -127;
        k8_q[slot_h * 256u + i] = static_cast<int8_t>(k_q);
        if (lane == 0u) k8_s[slot_h * 8u + blk] = __float2half(k_s);

        // V4 symmetric INT4 ([-8..7] stored as +8 unsigned nibble)
        const float vv     = v_512[h * 256u + i];
        const float v_amax = warp_reduce_max_abs(vv);
        const float v_s    = v_amax / 7.0f;
        const float v_inv  = (v_amax > 0.0f) ? (7.0f / v_amax) : 0.0f;
        int v_q = __float2int_rn(vv * v_inv);
        if (v_q > 7) v_q = 7;
        if (v_q < -8) v_q = -8;
        const int v_peer = __shfl_xor_sync(0xFFFFFFFFu, v_q, 1);
        if ((lane & 1u) == 0u) {
            const uint8_t lo = static_cast<uint8_t>((v_q + 8) & 0x0F);
            const uint8_t hi = static_cast<uint8_t>((v_peer + 8) & 0x0F);
            v4_q[slot_h * 128u + blk * 16u + (lane >> 1)] = static_cast<uint8_t>(lo | (hi << 4));
        }
        if (lane == 0u) v4_s[slot_h * 8u + blk] = __float2half(v_s);
    }
}

__global__ void qsa_attend_gated_k8v4_kernel(
    const float*   __restrict__ q_4096,
    const float*   __restrict__ q_and_gate_8192,
    const int8_t*  __restrict__ k8_q,
    const half*    __restrict__ k8_s,
    const uint8_t* __restrict__ v4_q,
    const half*    __restrict__ v4_s,
    float*         __restrict__ out_4096,
    uint32_t seq_len,
    bool kv_mod
) {
    const uint32_t h      = blockIdx.x;
    const uint32_t i      = threadIdx.x;
    const uint32_t blk    = i >> 5;
    const uint32_t in_blk = i & 31u;
    const uint32_t kv     = kv_mod ? (h & 1u) : (h >> 3);

    const float q_i   = q_4096[h * 256u + i];
    const float scale = 1.0f / sqrtf(256.0f);

    __shared__ float s_red[8];
    __shared__ float s_score;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float o_acc = 0.0f;

    for (uint32_t t = 0u; t < seq_len; ++t) {
        const size_t  slot_h = static_cast<size_t>(t) * 2u + kv;
        const float   ks     = __half2float(__ldg(k8_s + slot_h * 8u + blk));
        const float   k_i    = static_cast<float>(__ldg(k8_q + slot_h * 256u + i)) * ks;

        const float   vs     = __half2float(__ldg(v4_s + slot_h * 8u + blk));
        const uint8_t vb     = __ldg(v4_q + slot_h * 128u + blk * 16u + (in_blk >> 1));
        const int     vq     = (in_blk & 1u) ? (static_cast<int>(vb >> 4) - 8)
                                             : (static_cast<int>(vb & 0x0Fu) - 8);
        const float   v_i    = static_cast<float>(vq) * vs;

        float dot = warp_reduce_sum(q_i * k_i);
        if ((i & 31u) == 0u) s_red[i >> 5] = dot;
        __syncthreads();
        if (i == 0u) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_red[w];
            s_score = tot * scale;
        }
        __syncthreads();

        const float score = s_score;
        const float m_new = (t == 0u) ? score : fmaxf(m_max, score);
        const float alpha = (t == 0u) ? 0.0f  : expf(m_max - m_new);
        const float p     = expf(score - m_new);
        o_acc             = o_acc * alpha + p * v_i;
        l_sum             = l_sum * alpha + p;
        m_max             = m_new;
    }

    const float g     = q_and_gate_8192[h * 512u + 256u + i];
    const float sig_g = 1.0f / (1.0f + expf(-g));
    out_4096[h * 256u + i] = (o_acc / (l_sum + 1e-9f)) * sig_g;
}

__global__ void qsa_prep_qk_cache_dpos_k8v4_kernel(
    const float*    __restrict__ q_and_gate_batch,
    const float*    __restrict__ k_batch,
    const float*    __restrict__ v_batch,
    const float*    __restrict__ q_norm_256,
    const float*    __restrict__ k_norm_256,
    int8_t*         __restrict__ k8_q,
    half*           __restrict__ k8_s,
    uint8_t*        __restrict__ v4_q,
    half*           __restrict__ v4_s,
    float*          __restrict__ q_out_batch,
    const uint32_t*       __restrict__ d_start_pos,
    uint32_t max_seq,
    uint32_t rope_dim,
    float rope_freq_base,
    float eps,
    bool rope_interleaved,
    const VerifyTreeMeta* __restrict__ d_tree_meta = nullptr
) {
    const uint32_t t        = blockIdx.y;
    const uint32_t base_p   = d_start_pos[0];
    const uint32_t pos      = base_p + t;
    const uint32_t rope_pos = base_p + (d_tree_meta ? static_cast<uint32_t>(d_tree_meta->depth[t]) : t);
    if (pos >= max_seq) return;

    const uint32_t b = blockIdx.x;
    const uint32_t i = threadIdx.x;
    if (i >= 256u) return;

    __shared__ float s_vec[256];
    __shared__ float s_red[8];

    const bool     is_q = (b < 16u);
    const uint32_t h    = is_q ? b : (b - 16u);

    const float* qg_t = q_and_gate_batch + static_cast<size_t>(t) * 8192u;
    const float* k_t  = k_batch          + static_cast<size_t>(t) * 512u;
    const float* v_t  = v_batch          + static_cast<size_t>(t) * 512u;
    float*       qo_t = q_out_batch      + static_cast<size_t>(t) * 4096u;

    const float raw = is_q ? qg_t[h * 512u + i] : k_t[h * 256u + i];
    float sq = warp_reduce_sum(raw * raw);
    if ((i & 31u) == 0u) s_red[i >> 5] = sq;
    __syncthreads();
    if (i == 0u) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_red[0] = rsqrtf(tot / 256.0f + eps);
    }
    __syncthreads();

    s_vec[i] = raw * s_red[0] * (is_q ? q_norm_256[i] : k_norm_256[i]);
    __syncthreads();

    float val = s_vec[i];
    if (i < rope_dim) {
        if (rope_interleaved) {
            const uint32_t pair = i >> 1;
            const float    freq = 1.0f / powf(rope_freq_base, static_cast<float>(2u * pair) / static_cast<float>(rope_dim));
            const float    ang  = static_cast<float>(rope_pos) * freq;
            const float    c    = cosf(ang);
            const float    s    = sinf(ang);
            const float    x0   = s_vec[pair * 2u];
            const float    x1   = s_vec[pair * 2u + 1u];
            val = ((i & 1u) == 0u) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        } else {
            const uint32_t half_r = rope_dim >> 1;
            const uint32_t pair   = (i < half_r) ? i : (i - half_r);
            const float    freq   = 1.0f / powf(rope_freq_base, static_cast<float>(2u * pair) / static_cast<float>(rope_dim));
            const float    ang    = static_cast<float>(rope_pos) * freq;
            const float    c      = cosf(ang);
            const float    s      = sinf(ang);
            val = (i < half_r) ? (s_vec[i] * c - s_vec[i + half_r] * s)
                               : (s_vec[i] * c + s_vec[i - half_r] * s);
        }
    }

    if (is_q) {
        qo_t[h * 256u + i] = val;
    } else {
        const uint32_t blk    = i >> 5;
        const uint32_t lane   = i & 31u;
        const size_t   slot_h = static_cast<size_t>(pos) * 2u + h;

        const float k_amax = warp_reduce_max_abs(val);
        const float k_s    = k_amax / 127.0f;
        const float k_inv  = (k_amax > 0.0f) ? (127.0f / k_amax) : 0.0f;
        int k_q = __float2int_rn(val * k_inv);
        if (k_q > 127) k_q = 127;
        if (k_q < -127) k_q = -127;
        k8_q[slot_h * 256u + i] = static_cast<int8_t>(k_q);
        if (lane == 0u) k8_s[slot_h * 8u + blk] = __float2half(k_s);

        const float vv     = v_t[h * 256u + i];
        const float v_amax = warp_reduce_max_abs(vv);
        const float v_s    = v_amax / 7.0f;
        const float v_inv  = (v_amax > 0.0f) ? (7.0f / v_amax) : 0.0f;
        int v_q = __float2int_rn(vv * v_inv);
        if (v_q > 7) v_q = 7;
        if (v_q < -8) v_q = -8;
        const int v_peer = __shfl_xor_sync(0xFFFFFFFFu, v_q, 1);
        if ((lane & 1u) == 0u) {
            const uint8_t lo = static_cast<uint8_t>((v_q + 8) & 0x0F);
            const uint8_t hi = static_cast<uint8_t>((v_peer + 8) & 0x0F);
            v4_q[slot_h * 128u + blk * 16u + (lane >> 1)] = static_cast<uint8_t>(lo | (hi << 4));
        }
        if (lane == 0u) v4_s[slot_h * 8u + blk] = __float2half(v_s);
    }
}

__global__ void qsa_attend_gated_dpos_k8v4_kernel(
    const float*          __restrict__ q_batch,
    const float*          __restrict__ q_and_gate_batch,
    const int8_t*         __restrict__ k8_q,
    const half*           __restrict__ k8_s,
    const uint8_t*        __restrict__ v4_q,
    const half*           __restrict__ v4_s,
    float*                __restrict__ out_batch,
    const uint32_t*       __restrict__ d_start_pos,
    uint32_t max_seq,
    bool kv_mod,
    const VerifyTreeMeta* __restrict__ d_tree_meta = nullptr
) {
    const uint32_t t       = blockIdx.y;
    const uint32_t base_p  = d_start_pos[0];
    const bool     is_tree = (d_tree_meta && d_tree_meta->branch_b_idx > 0);
    const uint32_t b_span  = (d_tree_meta && d_tree_meta->branch_b_len > 1) ? static_cast<uint32_t>(d_tree_meta->branch_b_len) : 1u;
    const uint32_t max_t   = is_tree ? (static_cast<uint32_t>(d_tree_meta->branch_b_idx) + b_span) : (t + 1u);
    const uint32_t seq_len = (base_p + max_t <= max_seq) ? (base_p + max_t) : max_seq;
    const uint8_t  amask   = is_tree ? d_tree_meta->ancestor_mask[t] : static_cast<uint8_t>((1u << (t + 1u)) - 1u);
    const uint32_t h       = blockIdx.x;
    const uint32_t i       = threadIdx.x;
    const uint32_t blk     = i >> 5;
    const uint32_t in_blk  = i & 31u;
    const uint32_t kv      = kv_mod ? (h & 1u) : (h >> 3);

    const float* q_t  = q_batch          + static_cast<size_t>(t) * 4096u;
    const float* qg_t = q_and_gate_batch + static_cast<size_t>(t) * 8192u;
    float*       o_t  = out_batch        + static_cast<size_t>(t) * 4096u;

    const float q_i   = q_t[h * 256u + i];
    const float scale = 1.0f / sqrtf(256.0f);

    __shared__ float s_red[8];
    __shared__ float s_score;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float o_acc = 0.0f;

    for (uint32_t s = 0u; s < seq_len; ++s) {
        if (s >= base_p && (((amask >> (s - base_p)) & 1u) == 0u)) continue;
        const size_t  slot_h = static_cast<size_t>(s) * 2u + kv;
        const float   ks     = __half2float(__ldg(k8_s + slot_h * 8u + blk));
        const float   k_i    = static_cast<float>(__ldg(k8_q + slot_h * 256u + i)) * ks;

        const float   vs     = __half2float(__ldg(v4_s + slot_h * 8u + blk));
        const uint8_t vb     = __ldg(v4_q + slot_h * 128u + blk * 16u + (in_blk >> 1));
        const int     vq     = (in_blk & 1u) ? (static_cast<int>(vb >> 4) - 8)
                                             : (static_cast<int>(vb & 0x0Fu) - 8);
        const float   v_i    = static_cast<float>(vq) * vs;

        float dot = warp_reduce_sum(q_i * k_i);
        if ((i & 31u) == 0u) s_red[i >> 5] = dot;
        __syncthreads();
        if (i == 0u) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_red[w];
            s_score = tot * scale;
        }
        __syncthreads();

        const float score = s_score;
        const float m_new = (s == 0u) ? score : fmaxf(m_max, score);
        const float alpha = (s == 0u) ? 0.0f  : expf(m_max - m_new);
        const float p     = expf(score - m_new);
        o_acc             = o_acc * alpha + p * v_i;
        l_sum             = l_sum * alpha + p;
        m_max             = m_new;
    }

    const float g     = qg_t[h * 512u + 256u + i];
    const float sig_g = 1.0f / (1.0f + expf(-g));
    o_t[h * 256u + i] = (o_acc / (l_sum + 1e-9f)) * sig_g;
}

void gpu_qsa_decode_step_k8v4(
    const float* d_q_and_gate_8192, const float* d_k_512, const float* d_v_512,
    const float* d_q_norm_256, const float* d_k_norm_256,
    int8_t* d_k8_q, half* d_k8_s, uint8_t* d_v4_q, half* d_v4_s,
    float* d_q_tmp_4096, float* d_out_4096, uint32_t pos, uint32_t max_seq,
    uint32_t rope_dim, float rope_freq_base, float eps, bool rope_interleaved, bool kv_mod, cudaStream_t stream
) {
    if (pos >= max_seq) throw std::runtime_error("QSA k8v4 KV cache position exceeded max_seq.");
    qsa_prep_qk_cache_k8v4_kernel<<<18u, 256u, 0, stream>>>(
        d_q_and_gate_8192, d_k_512, d_v_512, d_q_norm_256, d_k_norm_256,
        d_k8_q, d_k8_s, d_v4_q, d_v4_s, d_q_tmp_4096, pos, rope_dim, rope_freq_base, eps, rope_interleaved
    );
    qsa_attend_gated_k8v4_kernel<<<16u, 256u, 0, stream>>>(
        d_q_tmp_4096, d_q_and_gate_8192, d_k8_q, d_k8_s, d_v4_q, d_v4_s, d_out_4096, pos + 1u, kv_mod
    );
}

void gpu_qsa_decode_batch_dpos_k8v4(
    const float*          d_q_and_gate_batch,
    const float*          d_k_batch,
    const float*          d_v_batch,
    const float*          d_q_norm_256,
    const float*          d_k_norm_256,
    int8_t*               d_k8_q,
    half*                 d_k8_s,
    uint8_t*              d_v4_q,
    half*                 d_v4_s,
    float*                d_q_tmp_4096,
    float*                d_out_batch,
    const uint32_t*       d_start_pos,
    uint32_t              batch_n,
    uint32_t              max_seq,
    uint32_t              rope_dim,
    float                 rope_freq_base,
    float                 eps,
    bool                  rope_interleaved,
    bool                  kv_mod,
    cudaStream_t          stream,
    const VerifyTreeMeta* d_tree_meta
) {
    if (batch_n == 0u) return;
    dim3 g_prep(18u, batch_n);
    qsa_prep_qk_cache_dpos_k8v4_kernel<<<g_prep, 256u, 0, stream>>>(
        d_q_and_gate_batch, d_k_batch, d_v_batch, d_q_norm_256, d_k_norm_256,
        d_k8_q, d_k8_s, d_v4_q, d_v4_s, d_q_tmp_4096, d_start_pos, max_seq,
        rope_dim, rope_freq_base, eps, rope_interleaved, d_tree_meta
    );
    dim3 g_att(16u, batch_n);
    qsa_attend_gated_dpos_k8v4_kernel<<<g_att, 256u, 0, stream>>>(
        d_q_tmp_4096, d_q_and_gate_batch, d_k8_q, d_k8_s, d_v4_q, d_v4_s,
        d_out_batch, d_start_pos, max_seq, kv_mod, d_tree_meta
    );
}

// Strike E4.3: Copy 1 KV slot (src_pos -> dst_pos) across 2 KV heads
__global__ void qsa_copy_kv_slot_fp16_kernel(
    half* __restrict__ k_cache, half* __restrict__ v_cache,
    uint32_t src_pos, uint32_t dst_pos
) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 512u) return;
    k_cache[static_cast<size_t>(dst_pos) * 512u + i] = k_cache[static_cast<size_t>(src_pos) * 512u + i];
    v_cache[static_cast<size_t>(dst_pos) * 512u + i] = v_cache[static_cast<size_t>(src_pos) * 512u + i];
}

__global__ void qsa_copy_kv_slot_k8v4_kernel(
    int8_t* __restrict__ k8_q, half* __restrict__ k8_s,
    uint8_t* __restrict__ v4_q, half* __restrict__ v4_s,
    uint32_t src_pos, uint32_t dst_pos
) {
    const uint32_t i = threadIdx.x;
    if (i < 512u) {
        k8_q[static_cast<size_t>(dst_pos) * 512u + i] = k8_q[static_cast<size_t>(src_pos) * 512u + i];
    }
    if (i < 256u) {
        v4_q[static_cast<size_t>(dst_pos) * 256u + i] = v4_q[static_cast<size_t>(src_pos) * 256u + i];
    }
    if (i < 16u) {
        k8_s[static_cast<size_t>(dst_pos) * 16u + i] = k8_s[static_cast<size_t>(src_pos) * 16u + i];
        v4_s[static_cast<size_t>(dst_pos) * 16u + i] = v4_s[static_cast<size_t>(src_pos) * 16u + i];
    }
}

void gpu_qsa_copy_kv_slot_fp16(
    half* d_k_cache, half* d_v_cache,
    uint32_t src_pos, uint32_t dst_pos, cudaStream_t stream
) {
    qsa_copy_kv_slot_fp16_kernel<<<2u, 256u, 0, stream>>>(d_k_cache, d_v_cache, src_pos, dst_pos);
}

void gpu_qsa_copy_kv_slot_k8v4(
    int8_t* d_k8_q, half* d_k8_s, uint8_t* d_v4_q, half* d_v4_s,
    uint32_t src_pos, uint32_t dst_pos, cudaStream_t stream
) {
    qsa_copy_kv_slot_k8v4_kernel<<<1u, 512u, 0, stream>>>(d_k8_q, d_k8_s, d_v4_q, d_v4_s, src_pos, dst_pos);
}

// Strike E4.3: Tree-aware DeltaNet Conv1D + Recurrence (1 launch each, 0 extra overhead when branch_b_idx==0)
__global__ void deltanet_conv_tree_batch_kernel(
    const float*          __restrict__ qkv_gate_batch,
    const float*          __restrict__ conv_w,
    float*                __restrict__ conv_state,
    float*                __restrict__ node0_conv_scratch,
    float*                __restrict__ qkv_conv_out_batch,
    uint32_t batch_n,
    bool rev_conv,
    const VerifyTreeMeta* __restrict__ d_tree_meta,
    float* __restrict__ replay_qkv
) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192u) return;

    const int b_idx = d_tree_meta ? d_tree_meta->branch_b_idx : 0;
    const int b_len = (d_tree_meta && b_idx > 0)
                          ? ((d_tree_meta->branch_b_len > 0) ? d_tree_meta->branch_b_len : 1)
                          : 0;
    const float w0 = rev_conv ? conv_w[c * 4u + 3u] : conv_w[c * 4u + 0u];
    const float w1 = rev_conv ? conv_w[c * 4u + 2u] : conv_w[c * 4u + 1u];
    const float w2 = rev_conv ? conv_w[c * 4u + 1u] : conv_w[c * 4u + 2u];
    const float w3 = rev_conv ? conv_w[c * 4u + 0u] : conv_w[c * 4u + 3u];

    float st0 = conv_state[1u * 8192u + c];
    float st1 = conv_state[2u * 8192u + c];
    float st2 = conv_state[3u * 8192u + c];

    float n0_0 = 0.0f, n0_1 = 0.0f, n0_2 = 0.0f;

    for (uint32_t t = 0u; t < batch_n; ++t) {
        const float s3 = qkv_gate_batch[static_cast<size_t>(t) * 12288u + c];
        // Save the raw, pre-convolution input while it is already in a register.
        if (replay_qkv) replay_qkv[static_cast<size_t>(t) * 8192u + c] = s3;
        if (b_len > 0 && static_cast<int>(t) >= b_idx && static_cast<int>(t) < b_idx + b_len) {
            const float acc = n0_0 * w0 + n0_1 * w1 + n0_2 * w2 + s3 * w3;
            qkv_conv_out_batch[static_cast<size_t>(t) * 8192u + c] = acc / (1.0f + expf(-acc));
            // Advance Branch B local history (for b2), NEVER mutating live conv_state
            const float next0 = n0_1;
            const float next1 = n0_2;
            const float next2 = s3;
            n0_0 = next0;
            n0_1 = next1;
            n0_2 = next2;
        } else {
            const float acc = st0 * w0 + st1 * w1 + st2 * w2 + s3 * w3;
            qkv_conv_out_batch[static_cast<size_t>(t) * 8192u + c] = acc / (1.0f + expf(-acc));
            const float next0 = st1;
            const float next1 = st2;
            const float next2 = s3;
            st0 = next0;
            st1 = next1;
            st2 = next2;
            if (b_idx > 0 && t == 0u) {
                n0_0 = st0;
                n0_1 = st1;
                n0_2 = st2;
                if (node0_conv_scratch) {
                    node0_conv_scratch[1u * 8192u + c] = n0_0;
                    node0_conv_scratch[2u * 8192u + c] = n0_1;
                    node0_conv_scratch[3u * 8192u + c] = n0_2;
                }
            }
        }
    }

    conv_state[0u * 8192u + c] = 0.0f;
    conv_state[1u * 8192u + c] = st0;
    conv_state[2u * 8192u + c] = st1;
    conv_state[3u * 8192u + c] = st2;
}

__global__ void deltanet_recurrence_tree_kernel(
    const float*          __restrict__ qkv_conv_batch,
    const float*          __restrict__ qkv_gate_batch,
    const float*          __restrict__ beta_alpha_batch,
    const float*          __restrict__ ssm_a_32,
    const float*          __restrict__ ssm_dt_bias_32,
    const float*          __restrict__ ssm_norm_128,
    float*                __restrict__ ssm_state,
    float*                __restrict__ node0_ssm_scratch,
    float*                __restrict__ out_batch,
    uint32_t batch_n,
    float eps,
    bool tiled_qk,
    bool use_sigmoid_gate,
    bool swap_ba,
    const VerifyTreeMeta* __restrict__ d_tree_meta
) {
    const uint32_t h        = blockIdx.x;
    const uint32_t j        = threadIdx.x & 127u;
    const uint32_t c        = threadIdx.x >> 7;
    const uint32_t row_base = c * 64u;
    if (h >= 32u) return;

    const int      b_idx = d_tree_meta ? d_tree_meta->branch_b_idx : 0;
    const uint32_t g     = tiled_qk ? (h & 15u) : (h >> 1);

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_out[128];
    __shared__ float s_half[128];
    __shared__ float s_delta[128];
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];

    float* S_h  = ssm_state + static_cast<size_t>(h) * (128u * 128u);
    float* N0_h = node0_ssm_scratch ? (node0_ssm_scratch + static_cast<size_t>(h) * (128u * 128u)) : nullptr;

    float s_reg[64];
    #pragma unroll
    for (uint32_t r = 0; r < 64u; ++r) {
        s_reg[r] = S_h[(row_base + r) * 128u + j];
    }

    const float ssm_a_h   = ssm_a_32[h];
    const float dt_bias_h = ssm_dt_bias_32[h];
    const float norm_j    = ssm_norm_128[j];

    auto run_step = [&](uint32_t t) {
        const float* qkv_t = qkv_conv_batch   + static_cast<size_t>(t) * 8192u;
        const float* q_ptr = qkv_t            + g * 128u;
        const float* k_ptr = qkv_t            + 2048u + g * 128u;
        const float* v_ptr = qkv_t            + 4096u + h * 128u;
        const float* z_ptr = qkv_gate_batch   + static_cast<size_t>(t) * 12288u + 8192u + h * 128u;
        const float* ba_t  = beta_alpha_batch + static_cast<size_t>(t) * 64u;
        float*       out_t = out_batch        + static_cast<size_t>(t) * 4096u;

        float qv = 0.0f, kv = 0.0f;
        if (c == 0u) {
            qv = q_ptr[j];
            kv = k_ptr[j];
            const float q_sq = warp_reduce_sum(qv * qv);
            const float k_sq = warp_reduce_sum(kv * kv);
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

        float y_part = 0.0f;
        #pragma unroll
        for (uint32_t r = 0; r < 64u; ++r) {
            const float s_new = fmaf(s_k[row_base + r], delta, s_reg[r]);
            s_reg[r] = s_new;
            y_part   = fmaf(s_new, s_q[row_base + r], y_part);
        }
        if (c == 1u) s_half[j] = y_part;
        __syncthreads();

        if (c == 0u) {
            const float y_j  = y_part + s_half[j];
            s_out[j]         = y_j;
            const float y_sq = warp_reduce_sum(y_j * y_j);
            if ((j & 31u) == 0u) s_red_q[j >> 5] = y_sq;
        }
        __syncthreads();
        if (threadIdx.x == 0u) {
            s_red_q[0] = rsqrtf((s_red_q[0] + s_red_q[1] + s_red_q[2] + s_red_q[3]) / 128.0f + eps);
        }
        __syncthreads();
        if (c == 0u) {
            const float zv   = z_ptr[j];
            const float gate = use_sigmoid_gate ? (1.0f / (1.0f + expf(-zv))) : (zv / (1.0f + expf(-zv)));
            out_t[h * 128u + j] = (s_out[j] * s_red_q[0] * norm_j) * gate;
        }
        __syncthreads();
    };

    // Main Branch A path (0..branch_b_idx-1 when tree, or 0..batch_n-1 when linear)
    const uint32_t main_len = (b_idx > 0 && static_cast<uint32_t>(b_idx) < batch_n)
                                  ? static_cast<uint32_t>(b_idx)
                                  : batch_n;
    for (uint32_t t = 0u; t < main_len; ++t) {
        run_step(t);
        if (t == 0u && b_idx > 0 && N0_h) {
            #pragma unroll
            for (uint32_t r = 0; r < 64u; ++r) {
                N0_h[(row_base + r) * 128u + j] = s_reg[r];
            }
        }
    }

    // Store live Branch A end state
    #pragma unroll
    for (uint32_t r = 0; r < 64u; ++r) {
        S_h[(row_base + r) * 128u + j] = s_reg[r];
    }

    // Optional Branch B path (1 or 2 tokens: reads post-node-0 state, does NOT overwrite live S_h)
    const int b_len = (d_tree_meta && b_idx > 0)
                          ? ((d_tree_meta->branch_b_len > 0) ? d_tree_meta->branch_b_len : 1)
                          : 0;
    if (b_len > 0 && static_cast<uint32_t>(b_idx) < batch_n && N0_h) {
        #pragma unroll
        for (uint32_t r = 0; r < 64u; ++r) {
            s_reg[r] = N0_h[(row_base + r) * 128u + j];
        }
        const uint32_t b_end = (static_cast<uint32_t>(b_idx + b_len) <= batch_n)
                                   ? static_cast<uint32_t>(b_idx + b_len)
                                   : batch_n;
        for (uint32_t tb = static_cast<uint32_t>(b_idx); tb < b_end; ++tb) {
            run_step(tb);
        }
    }
}

void gpu_deltanet_conv_tree_batch(
    const float*          d_qkv_gate_batch,
    const float*          d_conv_weight,
    float*                d_conv_state,
    float*                d_node0_conv_scratch,
    float*                d_qkv_conv_out_batch,
    uint32_t              batch_n,
    bool                  rev_conv,
    const VerifyTreeMeta* d_tree_meta,
    cudaStream_t          stream,
    float*                d_replay_qkv
) {
    deltanet_conv_tree_batch_kernel<<<8192u / 256u, 256u, 0, stream>>>(
        d_qkv_gate_batch, d_conv_weight, d_conv_state, d_node0_conv_scratch,
        d_qkv_conv_out_batch, batch_n, rev_conv, d_tree_meta, d_replay_qkv
    );
}

void gpu_deltanet_recurrence_tree_batch(
    const float*          d_qkv_conv_batch,
    const float*          d_qkv_gate_batch,
    const float*          d_beta_alpha_batch,
    const float*          d_ssm_a_32,
    const float*          d_ssm_dt_bias_32,
    const float*          d_ssm_norm_128,
    float*                d_ssm_state,
    float*                d_node0_ssm_scratch,
    float*                d_out_batch,
    uint32_t              batch_n,
    float                 eps,
    bool                  tiled_qk,
    bool                  use_sigmoid_gate,
    bool                  swap_ba,
    const VerifyTreeMeta* d_tree_meta,
    cudaStream_t          stream
) {
    deltanet_recurrence_tree_kernel<<<32u, 256u, 0, stream>>>(
        d_qkv_conv_batch, d_qkv_gate_batch, d_beta_alpha_batch,
        d_ssm_a_32, d_ssm_dt_bias_32, d_ssm_norm_128,
        d_ssm_state, d_node0_ssm_scratch, d_out_batch,
        batch_n, eps, tiled_qk, use_sigmoid_gate, swap_ba, d_tree_meta
    );
}

void gpu_selftest_q8_0_ref_batch(
    const void* d_weight, const float* d_x, float* d_y,
    uint32_t in_dim, uint32_t out_dim, uint32_t batch_n, float scale, cudaStream_t stream
) {
    const uint32_t grid = (out_dim + 3u) / 4u;
    const auto* w = static_cast<const uint8_t*>(d_weight);
    switch (batch_n) {
        case 1: matvec_q8_0_soa_ref_batch_kernel<1><<<grid, 128u, 0, stream>>>(w, d_x, d_y, in_dim, in_dim, out_dim, scale, false); break;
        case 2: matvec_q8_0_soa_ref_batch_kernel<2><<<grid, 128u, 0, stream>>>(w, d_x, d_y, in_dim, in_dim, out_dim, scale, false); break;
        case 3: matvec_q8_0_soa_ref_batch_kernel<3><<<grid, 128u, 0, stream>>>(w, d_x, d_y, in_dim, in_dim, out_dim, scale, false); break;
        case 4: matvec_q8_0_soa_ref_batch_kernel<4><<<grid, 128u, 0, stream>>>(w, d_x, d_y, in_dim, in_dim, out_dim, scale, false); break;
        case 7:
            matvec_q8_0_soa_ref_batch_kernel<4><<<grid, 128u, 0, stream>>>(w, d_x, d_y, in_dim, in_dim, out_dim, scale, false);
            matvec_q8_0_soa_ref_batch_kernel<3><<<grid, 128u, 0, stream>>>(w, d_x + static_cast<size_t>(4) * in_dim, d_y + static_cast<size_t>(4) * out_dim, in_dim, in_dim, out_dim, scale, false);
            break;
        case 8:
            matvec_q8_0_soa_ref_batch_kernel<4><<<grid, 128u, 0, stream>>>(w, d_x, d_y, in_dim, in_dim, out_dim, scale, false);
            matvec_q8_0_soa_ref_batch_kernel<4><<<grid, 128u, 0, stream>>>(w, d_x + static_cast<size_t>(4) * in_dim, d_y + static_cast<size_t>(4) * out_dim, in_dim, in_dim, out_dim, scale, false);
            break;
    }
}

void gpu_selftest_q6_K_ref_batch(
    const void* d_weight, const float* d_x, float* d_y,
    uint32_t in_dim, uint32_t out_dim, uint32_t batch_n, float scale, cudaStream_t stream
) {
    const uint32_t grid = (out_dim + 3u) / 4u;
    const auto* w = static_cast<const uint8_t*>(d_weight);
    switch (batch_n) {
        case 1: matvec_q6_K_batch_kernel<1><<<grid, 128u, 0, stream>>>(w, d_x, d_y, in_dim, in_dim, out_dim, scale, false); break;
        case 2: matvec_q6_K_batch_kernel<2><<<grid, 128u, 0, stream>>>(w, d_x, d_y, in_dim, in_dim, out_dim, scale, false); break;
        case 3: matvec_q6_K_batch_kernel<3><<<grid, 128u, 0, stream>>>(w, d_x, d_y, in_dim, in_dim, out_dim, scale, false); break;
        case 4: matvec_q6_K_batch_kernel<4><<<grid, 128u, 0, stream>>>(w, d_x, d_y, in_dim, in_dim, out_dim, scale, false); break;
        case 7:
            matvec_q6_K_batch_kernel<4><<<grid, 128u, 0, stream>>>(w, d_x, d_y, in_dim, in_dim, out_dim, scale, false);
            matvec_q6_K_batch_kernel<3><<<grid, 128u, 0, stream>>>(w, d_x + static_cast<size_t>(4) * in_dim, d_y + static_cast<size_t>(4) * out_dim, in_dim, in_dim, out_dim, scale, false);
            break;
        case 8:
            matvec_q6_K_batch_kernel<4><<<grid, 128u, 0, stream>>>(w, d_x, d_y, in_dim, in_dim, out_dim, scale, false);
            matvec_q6_K_batch_kernel<4><<<grid, 128u, 0, stream>>>(w, d_x + static_cast<size_t>(4) * in_dim, d_y + static_cast<size_t>(4) * out_dim, in_dim, in_dim, out_dim, scale, false);
            break;
    }
}

} // namespace qwen4