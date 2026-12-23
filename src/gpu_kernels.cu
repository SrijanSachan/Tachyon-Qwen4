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

__device__ __constant__ int8_t kValuesIQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

__device__ __forceinline__ float load_half_unaligned(const uint8_t* ptr) {
    const uint16_t bits = static_cast<uint16_t>(ptr[0]) | (static_cast<uint16_t>(ptr[1]) << 8);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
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

// Strike #2: Pre-allocated Q8_1 activation scratch (4 * 256 = 1024 blocks = 36,864 bytes).
struct BlockQ8_1Dev {
    float  d;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_1Dev) == 36, "BlockQ8_1Dev must be 36 bytes");
static BlockQ8_1Dev* g_d_q8_1_act = nullptr;

__global__ void quantize_f32_to_q8_1_batch_kernel(
    const float* __restrict__ x,
    BlockQ8_1Dev* __restrict__ out,
    uint32_t in_dim,
    uint32_t in_stride
) {
    const uint32_t b    = blockIdx.x;
    const uint32_t t    = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t n_blocks = in_dim >> 5;

    const float v = __ldg(x + static_cast<size_t>(t) * in_stride + b * 32u + lane);
    float amax = fabsf(v);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
    }
    const float d     = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    BlockQ8_1Dev* dst = out + static_cast<size_t>(t) * n_blocks + b;
    dst->qs[lane] = static_cast<int8_t>(__float2int_rn(v * inv_d));
    if (lane == 0u) dst->d = d;
}

// Alignment-safe uint16_t pack for Q8_0 (34-byte blocks are 2-byte aligned, NOT 4-byte aligned).
__device__ __forceinline__ int32_t load_q8_0_i32_safe(const uint8_t* qs_base, uint32_t sub) {
    const uint16_t* w16 = reinterpret_cast<const uint16_t*>(qs_base) + sub * 2u;
    const uint16_t  lo  = __ldg(w16);
    const uint16_t  hi  = __ldg(w16 + 1u);
    return static_cast<int32_t>(static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16));
}

template <int B>
__global__ void matvec_q8_0_dp4a_widek_kernel(
    const uint8_t* __restrict__ W,
    const BlockQ8_1Dev* __restrict__ xq,
    float* __restrict__ y,
    uint32_t in_dim,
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
    const uint32_t sub  = lane & 7u;
    const uint32_t grp  = lane >> 3;

    float acc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (uint32_t b = warp * 4u + grp; b < n_blocks; b += 16u) {
        const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 34u;
        const float    d_w = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
        const int32_t  w4  = load_q8_0_i32_safe(blk + 2u, sub);

        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const BlockQ8_1Dev* xb = xq + static_cast<size_t>(t) * n_blocks + b;
            const int32_t       x4 = *reinterpret_cast<const int32_t*>(xb->qs + sub * 4u);
            const int32_t       id = __dp4a(w4, x4, 0);
            acc[t] = fmaf(d_w * xb->d, static_cast<float>(id), acc[t]);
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

template <int B>
__global__ void matvec_q8_0_dp4a_batch_kernel(
    const uint8_t* __restrict__ W,
    const BlockQ8_1Dev* __restrict__ xq,
    float* __restrict__ y,
    uint32_t in_dim,
    uint32_t out_dim,
    float scale,
    bool accumulate
) {
    const uint32_t row  = blockIdx.x * (blockDim.x / kWarpSize) + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    if (row >= out_dim) return;

    const uint32_t n_blocks   = in_dim >> 5;
    const size_t   row_stride = static_cast<size_t>(n_blocks) * 34u;
    const uint8_t* row_ptr    = W + static_cast<size_t>(row) * row_stride;

    const uint32_t grp = lane >> 3;
    const uint32_t sub = lane & 7u;

    float acc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (uint32_t b = grp; b < n_blocks; b += 4u) {
        const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 34u;
        const float    d_w = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
        const int32_t  w4  = load_q8_0_i32_safe(blk + 2u, sub);

        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const BlockQ8_1Dev* xb = xq + static_cast<size_t>(t) * n_blocks + b;
            const int32_t       x4 = *reinterpret_cast<const int32_t*>(xb->qs + sub * 4u);
            const int32_t       id = __dp4a(w4, x4, 0);
            acc[t] = fmaf(d_w * xb->d, static_cast<float>(id), acc[t]);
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

// Strike #2: Vectorized uint16_t + shared-memory Q6_K batch matvec (8 half-warps/block, 16 threads/row).
template <int B>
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
    __shared__ float s_x[B][256];

    const uint32_t hw_id = threadIdx.x >> 4;   // 0..7
    const uint32_t l     = threadIdx.x & 15u;  // 0..15
    const uint32_t row   = blockIdx.x * 8u + hw_id;

    const uint32_t n_blocks   = in_dim >> 8;
    const size_t   row_stride = static_cast<size_t>(n_blocks) * 210u;
    const uint8_t* row_ptr    = (row < out_dim) ? (W + static_cast<size_t>(row) * row_stride) : nullptr;
    const uint32_t is         = l >> 3;

    float acc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (uint32_t b = 0u; b < n_blocks; ++b) {
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float* xb = x + static_cast<size_t>(t) * in_stride + static_cast<size_t>(b) * 256u;
            s_x[t][threadIdx.x]        = __ldg(xb + threadIdx.x);
            s_x[t][threadIdx.x + 128u] = __ldg(xb + threadIdx.x + 128u);
        }
        __syncthreads();

        if (row_ptr != nullptr) {
            const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 210u;
            const uint8_t* ql  = blk;
            const uint8_t* qh  = blk + 128u;
            const int8_t*  sc  = reinterpret_cast<const int8_t*>(blk + 192u);
            const float    d   = __half2float(__ldg(reinterpret_cast<const half*>(blk + 208u)));

            float b_acc[B];
            #pragma unroll
            for (int t = 0; t < B; ++t) b_acc[t] = 0.0f;

            #pragma unroll
            for (uint32_t half_idx = 0u; half_idx < 2u; ++half_idx) {
                const uint8_t* ql_h = ql + half_idx * 64u;
                const uint8_t* qh_h = qh + half_idx * 32u;
                const int8_t*  sc_h = sc + half_idx * 8u;

                const uint16_t ql0_16 = __ldg(reinterpret_cast<const uint16_t*>(ql_h + 2u * l));
                const uint16_t ql1_16 = __ldg(reinterpret_cast<const uint16_t*>(ql_h + 32u + 2u * l));
                const uint16_t qh0_16 = __ldg(reinterpret_cast<const uint16_t*>(qh_h + 2u * l));

                const float s0 = static_cast<float>(__ldg(sc_h + is + 0u));
                const float s2 = static_cast<float>(__ldg(sc_h + is + 2u));
                const float s4 = static_cast<float>(__ldg(sc_h + is + 4u));
                const float s6 = static_cast<float>(__ldg(sc_h + is + 6u));

                const uint32_t ql0_a = ql0_16 & 0xFFu;
                const uint32_t ql1_a = ql1_16 & 0xFFu;
                const uint32_t qh0_a = qh0_16 & 0xFFu;
                const float w1_a = s0 * static_cast<float>(static_cast<int>((ql0_a & 0x0Fu) | ((qh0_a & 0x03u) << 4)) - 32);
                const float w2_a = s2 * static_cast<float>(static_cast<int>((ql1_a & 0x0Fu) | (((qh0_a >> 2) & 0x03u) << 4)) - 32);
                const float w3_a = s4 * static_cast<float>(static_cast<int>((ql0_a >> 4)    | (((qh0_a >> 4) & 0x03u) << 4)) - 32);
                const float w4_a = s6 * static_cast<float>(static_cast<int>((ql1_a >> 4)    | (((qh0_a >> 6) & 0x03u) << 4)) - 32);

                const uint32_t ql0_b = ql0_16 >> 8;
                const uint32_t ql1_b = ql1_16 >> 8;
                const uint32_t qh0_b = qh0_16 >> 8;
                const float w1_b = s0 * static_cast<float>(static_cast<int>((ql0_b & 0x0Fu) | ((qh0_b & 0x03u) << 4)) - 32);
                const float w2_b = s2 * static_cast<float>(static_cast<int>((ql1_b & 0x0Fu) | (((qh0_b >> 2) & 0x03u) << 4)) - 32);
                const float w3_b = s4 * static_cast<float>(static_cast<int>((ql0_b >> 4)    | (((qh0_b >> 4) & 0x03u) << 4)) - 32);
                const float w4_b = s6 * static_cast<float>(static_cast<int>((ql1_b >> 4)    | (((qh0_b >> 6) & 0x03u) << 4)) - 32);

                const uint32_t base = half_idx * 128u + 2u * l;
                #pragma unroll
                for (int t = 0; t < B; ++t) {
                    const float* xs = s_x[t] + base;
                    b_acc[t] = fmaf(w1_a, xs[0],  fmaf(w1_b, xs[1],  b_acc[t]));
                    b_acc[t] = fmaf(w2_a, xs[32], fmaf(w2_b, xs[33], b_acc[t]));
                    b_acc[t] = fmaf(w3_a, xs[64], fmaf(w3_b, xs[65], b_acc[t]));
                    b_acc[t] = fmaf(w4_a, xs[96], fmaf(w4_b, xs[97], b_acc[t]));
                }
            }

            #pragma unroll
            for (int t = 0; t < B; ++t) acc[t] = fmaf(d, b_acc[t], acc[t]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int t = 0; t < B; ++t) {
        #pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            acc[t] += __shfl_down_sync(0xFFFFFFFFu, acc[t], offset);
        }
        if (row_ptr != nullptr && l == 0u) {
            const float  val  = acc[t] * scale;
            const size_t oidx = static_cast<size_t>(t) * out_dim + row;
            y[oidx] = accumulate ? (y[oidx] + val) : val;
        }
    }
}

// Strike #2: Fused HC up + SiLU + gated mix (Q8_0, 4 warps/block, 1 warp per i in 0..hidden_dim-1).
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

    const size_t row_stride = 8u * 34u; // 256 / 32 = 8 Q8_0 blocks
    const uint32_t b_blk = lane >> 2;   // 0..7 block index
    const uint32_t q     = lane & 3u;   // 0..3 8-element slice inside block

    float acc = 0.0f;
    for (uint32_t s = 0; s < hc_count; ++s) {
        const uint32_t out_row = s * hidden_dim + i;
        const uint8_t* blk = d_hc_up_q8_0 + static_cast<size_t>(out_row) * row_stride + static_cast<size_t>(b_blk) * 34u;
        const float    d_w = __half2float(__ldg(reinterpret_cast<const half*>(blk)));
        const int32_t  w0  = load_q8_0_i32_safe(blk + 2u, q * 2u);
        const int32_t  w1  = load_q8_0_i32_safe(blk + 2u, q * 2u + 1u);

        const float* xs = s_down + b_blk * 32u + q * 8u;
        float dot = 0.0f;
        dot = fmaf(static_cast<float>(static_cast<int8_t>( w0        & 0xFF)), xs[0], dot);
        dot = fmaf(static_cast<float>(static_cast<int8_t>((w0 >> 8)  & 0xFF)), xs[1], dot);
        dot = fmaf(static_cast<float>(static_cast<int8_t>((w0 >> 16) & 0xFF)), xs[2], dot);
        dot = fmaf(static_cast<float>(static_cast<int8_t>((w0 >> 24) & 0xFF)), xs[3], dot);
        dot = fmaf(static_cast<float>(static_cast<int8_t>( w1        & 0xFF)), xs[4], dot);
        dot = fmaf(static_cast<float>(static_cast<int8_t>((w1 >> 8)  & 0xFF)), xs[5], dot);
        dot = fmaf(static_cast<float>(static_cast<int8_t>((w1 >> 16) & 0xFF)), xs[6], dot);
        dot = fmaf(static_cast<float>(static_cast<int8_t>((w1 >> 24) & 0xFF)), xs[7], dot);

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

// Strike #2: Fused shared-expert gate + up + SwiGLU (Q8_0 __dp4a, 1 output row per block).
template <int B>
__global__ void fused_gate_up_swiglu_q8_0_batch_kernel(
    const uint8_t* __restrict__ d_gate_w,
    const uint8_t* __restrict__ d_up_w,
    const BlockQ8_1Dev* __restrict__ xq,
    float* __restrict__ d_swiglu_out,
    uint32_t in_dim,
    uint32_t out_dim
) {
    const uint32_t row = blockIdx.x;
    if (row >= out_dim) return;

    const uint32_t n_blocks   = in_dim >> 5;
    const size_t   row_stride = static_cast<size_t>(n_blocks) * 34u;
    const uint8_t* g_row      = d_gate_w + static_cast<size_t>(row) * row_stride;
    const uint8_t* u_row      = d_up_w   + static_cast<size_t>(row) * row_stride;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t grp  = lane >> 3;
    const uint32_t sub  = lane & 7u;

    float g_acc[B], u_acc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) { g_acc[t] = 0.0f; u_acc[t] = 0.0f; }

    for (uint32_t b = warp * 4u + grp; b < n_blocks; b += 16u) {
        const uint8_t* gb = g_row + static_cast<size_t>(b) * 34u;
        const uint8_t* ub = u_row + static_cast<size_t>(b) * 34u;
        const float    gd = __half2float(__ldg(reinterpret_cast<const half*>(gb)));
        const float    ud = __half2float(__ldg(reinterpret_cast<const half*>(ub)));
        const int32_t  gw = load_q8_0_i32_safe(gb + 2u, sub);
        const int32_t  uw = load_q8_0_i32_safe(ub + 2u, sub);

        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const BlockQ8_1Dev* xb = xq + static_cast<size_t>(t) * n_blocks + b;
            const int32_t       x4 = *reinterpret_cast<const int32_t*>(xb->qs + sub * 4u);
            const float         xd = xb->d;
            g_acc[t] = fmaf(gd * xd, static_cast<float>(__dp4a(gw, x4, 0)), g_acc[t]);
            u_acc[t] = fmaf(ud * xd, static_cast<float>(__dp4a(uw, x4, 0)), u_acc[t]);
        }
    }

    __shared__ float s_g[B][4];
    __shared__ float s_u[B][4];
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        g_acc[t] = warp_reduce_sum(g_acc[t]);
        u_acc[t] = warp_reduce_sum(u_acc[t]);
        if (lane == 0u) {
            s_g[t][warp] = g_acc[t];
            s_u[t][warp] = u_acc[t];
        }
    }
    __syncthreads();

    if (threadIdx.x == 0u) {
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float gv = s_g[t][0] + s_g[t][1] + s_g[t][2] + s_g[t][3];
            const float uv = s_u[t][0] + s_u[t][1] + s_u[t][2] + s_u[t][3];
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
    const uint32_t* __restrict__ d_start_pos,
    uint32_t max_seq,
    uint32_t rope_dim,
    float rope_freq_base,
    float eps,
    bool rope_interleaved
) {
    const uint32_t t   = blockIdx.y;
    const uint32_t pos = d_start_pos[0] + t;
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
            const float    ang  = static_cast<float>(pos) * freq;
            const float    c    = cosf(ang);
            const float    s    = sinf(ang);
            const float    x0   = s_vec[pair * 2];
            const float    x1   = s_vec[pair * 2 + 1];
            val = ((i & 1u) == 0u) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        } else {
            const uint32_t half_r = rope_dim / 2u;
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
        qo_t[h * 256u + i] = val;
    } else {
        const size_t slot = (static_cast<size_t>(pos) * 2u + h) * 256u + i;
        k_cache[slot] = __float2half(val);
        v_cache[slot] = __float2half(v_t[h * 256u + i]);
    }
}

__global__ void qsa_attend_gated_dpos_kernel(
    const float*    __restrict__ q_batch,
    const float*    __restrict__ q_and_gate_batch,
    const half*     __restrict__ k_cache,
    const half*     __restrict__ v_cache,
    float*          __restrict__ out_batch,
    const uint32_t* __restrict__ d_start_pos,
    uint32_t max_seq,
    bool kv_mod
) {
    const uint32_t t       = blockIdx.y;
    const uint32_t pos     = d_start_pos[0] + t;
    const uint32_t seq_len = (pos + 1u <= max_seq) ? (pos + 1u) : max_seq;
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
            if (g_d_q8_1_act != nullptr && (in_dim % 32u == 0u) && in_dim >= 256u && in_dim <= 8192u) {
                dim3 qgrid(in_dim >> 5, static_cast<uint32_t>(B));
                quantize_f32_to_q8_1_batch_kernel<<<qgrid, 32u, 0, stream>>>(
                    d_x, g_d_q8_1_act, in_dim, in_stride);
                if (out_dim <= 512u && in_dim >= 1024u) {
                    matvec_q8_0_dp4a_widek_kernel<B><<<out_dim, 128u, 0, stream>>>(
                        static_cast<const uint8_t*>(d_weight), g_d_q8_1_act, d_y, in_dim, out_dim, scale, accumulate);
                } else {
                    matvec_q8_0_dp4a_batch_kernel<B><<<grid, kThreads, 0, stream>>>(
                        static_cast<const uint8_t*>(d_weight), g_d_q8_1_act, d_y, in_dim, out_dim, scale, accumulate);
                }
            } else {
                matvec_q8_0_batch_kernel<B><<<grid, kThreads, 0, stream>>>(
                    static_cast<const uint8_t*>(d_weight), d_x, d_y, in_dim, in_stride, out_dim, scale, accumulate);
            }
            break;
        case GGML_TYPE_Q4_K:
            matvec_q4_K_batch_kernel<B><<<grid, kThreads, 0, stream>>>(
                static_cast<const uint8_t*>(d_weight), d_x, d_y, in_dim, in_stride, out_dim, scale, accumulate);
            break;
        case GGML_TYPE_Q6_K:
            if ((in_dim % 256u == 0u) && in_dim >= 256u) {
                const uint32_t grid_hw = (out_dim + 7u) / 8u;
                matvec_q6_K_vec_batch_kernel<B><<<grid_hw, 128u, 0, stream>>>(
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
    if (!g_d_q8_1_act) {
        cudaMalloc(&g_d_q8_1_act, static_cast<size_t>(4u * 256u) * sizeof(BlockQ8_1Dev));
    }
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
    if (wtype == GGML_TYPE_Q8_0 && hc_count == 4u && batch_n >= 1u && batch_n <= 4u) {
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
    if (gtype == GGML_TYPE_Q8_0 && utype == GGML_TYPE_Q8_0 && g_d_q8_1_act != nullptr &&
        (in_dim % 32u == 0u) && in_dim <= 8192u && batch_n >= 1u && batch_n <= 4u) {
        dim3 qgrid(in_dim >> 5, batch_n);
        quantize_f32_to_q8_1_batch_kernel<<<qgrid, 32u, 0, stream>>>(
            d_x_batch, g_d_q8_1_act, in_dim, in_dim);
        switch (batch_n) {
            case 1: fused_gate_up_swiglu_q8_0_batch_kernel<1><<<out_dim, 128u, 0, stream>>>(static_cast<const uint8_t*>(d_gate_w), static_cast<const uint8_t*>(d_up_w), g_d_q8_1_act, d_swiglu_out, in_dim, out_dim); break;
            case 2: fused_gate_up_swiglu_q8_0_batch_kernel<2><<<out_dim, 128u, 0, stream>>>(static_cast<const uint8_t*>(d_gate_w), static_cast<const uint8_t*>(d_up_w), g_d_q8_1_act, d_swiglu_out, in_dim, out_dim); break;
            case 3: fused_gate_up_swiglu_q8_0_batch_kernel<3><<<out_dim, 128u, 0, stream>>>(static_cast<const uint8_t*>(d_gate_w), static_cast<const uint8_t*>(d_up_w), g_d_q8_1_act, d_swiglu_out, in_dim, out_dim); break;
            case 4: fused_gate_up_swiglu_q8_0_batch_kernel<4><<<out_dim, 128u, 0, stream>>>(static_cast<const uint8_t*>(d_gate_w), static_cast<const uint8_t*>(d_up_w), g_d_q8_1_act, d_swiglu_out, in_dim, out_dim); break;
        }
        return;
    }
    throw std::runtime_error("gpu_fused_gate_up_swiglu_batch fallback not supported for this dtype/shape");
}

void gpu_qsa_decode_batch_dpos(
    const float*    d_q_and_gate_batch,
    const float*    d_k_batch,
    const float*    d_v_batch,
    const float*    d_q_norm_256,
    const float*    d_k_norm_256,
    half*           d_k_cache,
    half*           d_v_cache,
    float*          d_q_tmp_4096,
    float*          d_out_batch,
    const uint32_t* d_start_pos,
    uint32_t        batch_n,
    uint32_t        max_seq,
    uint32_t        rope_dim,
    float           rope_freq_base,
    float           eps,
    bool            rope_interleaved,
    bool            kv_mod,
    cudaStream_t    stream
) {
    if (batch_n == 0u) return;
    dim3 g_prep(18u, batch_n);
    qsa_prep_qk_cache_dpos_kernel<<<g_prep, 256u, 0, stream>>>(
        d_q_and_gate_batch, d_k_batch, d_v_batch, d_q_norm_256, d_k_norm_256,
        d_k_cache, d_v_cache, d_q_tmp_4096, d_start_pos, max_seq,
        rope_dim, rope_freq_base, eps, rope_interleaved
    );
    dim3 g_att(16u, batch_n);
    qsa_attend_gated_dpos_kernel<<<g_att, 256u, 0, stream>>>(
        d_q_tmp_4096, d_q_and_gate_batch, d_k_cache, d_v_cache,
        d_out_batch, d_start_pos, max_seq, kv_mod
    );
}

void gpu_selftest_q8_0_ref_batch(
    const void* d_weight, const float* d_x, float* d_y,
    uint32_t in_dim, uint32_t out_dim, uint32_t batch_n, float scale, cudaStream_t stream
) {
    const uint32_t grid = (out_dim + 3u) / 4u;
    switch (batch_n) {
        case 1: matvec_q8_0_batch_kernel<1><<<grid, 128u, 0, stream>>>(static_cast<const uint8_t*>(d_weight), d_x, d_y, in_dim, in_dim, out_dim, scale, false); break;
        case 2: matvec_q8_0_batch_kernel<2><<<grid, 128u, 0, stream>>>(static_cast<const uint8_t*>(d_weight), d_x, d_y, in_dim, in_dim, out_dim, scale, false); break;
        case 3: matvec_q8_0_batch_kernel<3><<<grid, 128u, 0, stream>>>(static_cast<const uint8_t*>(d_weight), d_x, d_y, in_dim, in_dim, out_dim, scale, false); break;
        case 4: matvec_q8_0_batch_kernel<4><<<grid, 128u, 0, stream>>>(static_cast<const uint8_t*>(d_weight), d_x, d_y, in_dim, in_dim, out_dim, scale, false); break;
    }
}

void gpu_selftest_q6_K_ref_batch(
    const void* d_weight, const float* d_x, float* d_y,
    uint32_t in_dim, uint32_t out_dim, uint32_t batch_n, float scale, cudaStream_t stream
) {
    const uint32_t grid = (out_dim + 3u) / 4u;
    switch (batch_n) {
        case 1: matvec_q6_K_batch_kernel<1><<<grid, 128u, 0, stream>>>(static_cast<const uint8_t*>(d_weight), d_x, d_y, in_dim, in_dim, out_dim, scale, false); break;
        case 2: matvec_q6_K_batch_kernel<2><<<grid, 128u, 0, stream>>>(static_cast<const uint8_t*>(d_weight), d_x, d_y, in_dim, in_dim, out_dim, scale, false); break;
        case 3: matvec_q6_K_batch_kernel<3><<<grid, 128u, 0, stream>>>(static_cast<const uint8_t*>(d_weight), d_x, d_y, in_dim, in_dim, out_dim, scale, false); break;
        case 4: matvec_q6_K_batch_kernel<4><<<grid, 128u, 0, stream>>>(static_cast<const uint8_t*>(d_weight), d_x, d_y, in_dim, in_dim, out_dim, scale, false); break;
    }
}

} // namespace qwen4