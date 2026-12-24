#include "dflash2_drafter.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwen4 {
namespace {

inline void check_cuda_df2(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("DFlash2 CUDA error in ") + what + ": " + cudaGetErrorString(err));
    }
}

inline size_t align64(size_t x) noexcept {
    return (x + 63u) & ~size_t(63u);
}

inline float bf16_to_f32_scalar(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

// Fast AVX2 BF16-row dot product against FP32 query vector (len % 8 == 0).
inline float dot_f32_bf16_avx2(const float* q, const uint16_t* w_bf16, uint32_t len) noexcept {
    __m256 acc = _mm256_setzero_ps();
    uint32_t i = 0u;
    for (; i + 8u <= len; i += 8u) {
        const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_bf16 + i));
        const __m256i u32   = _mm256_slli_epi32(_mm256_cvtepu16_epi32(raw16), 16);
        const __m256  wf    = _mm256_castsi256_ps(u32);
        const __m256  qf    = _mm256_loadu_ps(q + i);
        acc = _mm256_fmadd_ps(qf, wf, acc);
    }
    const __m128 lo = _mm256_castps256_ps128(acc);
    const __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float out = _mm_cvtss_f32(s);
    for (; i < len; ++i) {
        out += q[i] * bf16_to_f32_scalar(w_bf16[i]);
    }
    return out;
}

} // namespace

DFlash2Drafter::~DFlash2Drafter() {
    unload();
}

void DFlash2Drafter::unload() noexcept {
    auto free_ptr = [](auto*& p) {
        if (p) { cudaFree(p); p = nullptr; }
    };
    free_ptr(d_weight_slab_);
    weight_slab_bytes_ = 0u;

    for (auto* p : d_k_rings_)   if (p) cudaFree(p);
    for (auto* p : d_v_rings_)   if (p) cudaFree(p);
    for (auto* p : d_pos_rings_) if (p) cudaFree(p);
    d_k_rings_.clear();
    d_v_rings_.clear();
    d_pos_rings_.clear();
    kv_ring_bytes_ = 0u;

    for (auto& g : block_graphs_) {
        if (g) {
            cudaGraphExecDestroy(g);
            g = nullptr;
        }
    }

    free_ptr(d_ctx_feat_);
    free_ptr(d_res_);
    free_ptr(d_x_norm_);
    free_ptr(d_conv_coeff_);
    free_ptr(d_x_prep_);
    free_ptr(d_q_);
    free_ptr(d_k_);
    free_ptr(d_v_);
    free_ptr(d_attn_out_);
    free_ptr(d_proj_out_);
    free_ptr(d_gate_);
    free_ptr(d_up_);
    free_ptr(d_swiglu_);
    free_ptr(d_x_fp16_);
    free_ptr(d_h_final_g_);
    free_ptr(d_h_sel_g_);
    free_ptr(d_pos_ctx_);
    scratch_bytes_ = 0u;

    h_pred_cb_.clear();
    h_succ_cb_.clear();
    layers_.clear();
    d_fc_w_        = DFlash2Q8SoA{};
    d_hidden_norm_ = nullptr;
    d_final_norm_  = nullptr;
    d_sel_hproj_   = nullptr;
    ctx_len_       = 0u;
    loaded_        = false;
}

bool DFlash2Drafter::load(const std::string& bin_path, cudaStream_t stream) {
    unload();

    std::ifstream ifs(bin_path, std::ios::binary);
    if (!ifs.is_open()) {
        std::fprintf(stderr, "[DFlash2] Failed to open '%s'\n", bin_path.c_str());
        return false;
    }

    ifs.read(reinterpret_cast<char*>(&hdr_), sizeof(DFlash2Header));
    if (!ifs || !dflash2_check_magic(hdr_)) {
        std::fprintf(stderr, "[DFlash2] Invalid header/magic in '%s'\n", bin_path.c_str());
        return false;
    }

    std::vector<DFlash2TensorEntry> entries(hdr_.num_tensors);
    ifs.read(reinterpret_cast<char*>(entries.data()),
             static_cast<std::streamsize>(entries.size() * sizeof(DFlash2TensorEntry)));
    if (!ifs) {
        std::fprintf(stderr, "[DFlash2] Failed to read tensor directory\n");
        return false;
    }

    // Compute single contiguous VRAM slab size (Q8_0 unpacked to aligned SoA qs + scales_fp16)
    std::vector<size_t> slab_offsets(entries.size(), 0u);
    std::vector<size_t> scale_offsets(entries.size(), 0u);
    size_t total_slab = 0u;
    for (size_t i = 0; i < entries.size(); ++i) {
        if (entries[i].residency == static_cast<uint32_t>(DFlash2Residency::VRAM)) {
            if (entries[i].dtype == static_cast<uint32_t>(DFlash2Dtype::Q8_0)) {
                const size_t n_blocks   = static_cast<size_t>(entries[i].nbytes) / 34u;
                const size_t qs_bytes   = n_blocks * 32u;
                const size_t sc_bytes   = n_blocks * sizeof(uint16_t);
                slab_offsets[i]  = total_slab;
                total_slab       = align64(total_slab + qs_bytes);
                scale_offsets[i] = total_slab;
                total_slab       = align64(total_slab + sc_bytes);
            } else {
                slab_offsets[i] = total_slab;
                total_slab      = align64(total_slab + static_cast<size_t>(entries[i].nbytes));
            }
        }
    }

    check_cuda_df2(cudaMalloc(&d_weight_slab_, total_slab), "cudaMalloc d_weight_slab_");
    weight_slab_bytes_ = total_slab;

    // Upload VRAM tensors into the single contiguous slab; load codebooks into Host RAM
    std::vector<uint8_t> h_staging;
    layers_.assign(hdr_.num_layers, LayerPtrs{});
    size_t host_bytes = 0u;

    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        const std::string name(e.name);
        ifs.seekg(static_cast<std::streamoff>(e.data_offset), std::ios::beg);

        if (e.residency == static_cast<uint32_t>(DFlash2Residency::HOST_RAM)) {
            const size_t n_u16 = static_cast<size_t>(e.nbytes) / sizeof(uint16_t);
            if (name == "candidate_selector.predecessor_codebook") {
                h_pred_cb_.resize(n_u16);
                ifs.read(reinterpret_cast<char*>(h_pred_cb_.data()), static_cast<std::streamsize>(e.nbytes));
            } else if (name == "candidate_selector.successor_codebook") {
                h_succ_cb_.resize(n_u16);
                ifs.read(reinterpret_cast<char*>(h_succ_cb_.data()), static_cast<std::streamsize>(e.nbytes));
            } else {
                std::fprintf(stderr, "[DFlash2] Unexpected host-RAM tensor: %s\n", name.c_str());
                return false;
            }
            host_bytes += static_cast<size_t>(e.nbytes);
            continue;
        }

        h_staging.resize(static_cast<size_t>(e.nbytes));
        ifs.read(reinterpret_cast<char*>(h_staging.data()), static_cast<std::streamsize>(e.nbytes));
        if (!ifs) {
            std::fprintf(stderr, "[DFlash2] Truncated payload for tensor: %s\n", name.c_str());
            return false;
        }
        uint8_t* dst = d_weight_slab_ + slab_offsets[i];
        DFlash2Q8SoA soa{};
        if (e.dtype == static_cast<uint32_t>(DFlash2Dtype::Q8_0)) {
            const size_t n_blocks = static_cast<size_t>(e.nbytes) / 34u;
            const size_t qs_bytes = n_blocks * 32u;
            const size_t sc_bytes = n_blocks * sizeof(uint16_t);
            std::vector<int8_t>   h_qs(qs_bytes);
            std::vector<uint16_t> h_sc(n_blocks);
            for (size_t b = 0u; b < n_blocks; ++b) {
                const uint8_t* blk = h_staging.data() + b * 34u;
                std::memcpy(&h_sc[b], blk, sizeof(uint16_t));
                std::memcpy(h_qs.data() + b * 32u, blk + 2u, 32u);
            }
            uint8_t* dst_sc = d_weight_slab_ + scale_offsets[i];
            check_cuda_df2(cudaMemcpyAsync(dst, h_qs.data(), qs_bytes, cudaMemcpyHostToDevice, stream), name.c_str());
            check_cuda_df2(cudaMemcpyAsync(dst_sc, h_sc.data(), sc_bytes, cudaMemcpyHostToDevice, stream), name.c_str());
            soa.qs     = reinterpret_cast<const int8_t*>(dst);
            soa.scales = reinterpret_cast<const __half*>(dst_sc);
        } else {
            check_cuda_df2(
                cudaMemcpyAsync(dst, h_staging.data(), static_cast<size_t>(e.nbytes),
                                cudaMemcpyHostToDevice, stream),
                name.c_str()
            );
        }

        // Bind resolved pointers
        if (name == "fc.weight") {
            d_fc_w_ = soa;
        } else if (name == "hidden_norm.weight") {
            d_hidden_norm_ = reinterpret_cast<const float*>(dst);
        } else if (name == "norm.weight") {
            d_final_norm_ = reinterpret_cast<const float*>(dst);
        } else if (name == "candidate_selector.hidden_projection.weight") {
            d_sel_hproj_ = reinterpret_cast<const float*>(dst);
        } else if (name.rfind("layers.", 0) == 0) {
            const size_t dot = name.find('.', 7);
            const uint32_t l = static_cast<uint32_t>(std::stoul(name.substr(7, dot - 7)));
            const std::string sub = name.substr(dot + 1);
            auto& lp = layers_.at(l);
            if      (sub == "self_attn.q_proj.weight")               lp.q_proj         = soa;
            else if (sub == "self_attn.k_proj.weight")               lp.k_proj         = soa;
            else if (sub == "self_attn.v_proj.weight")               lp.v_proj         = soa;
            else if (sub == "self_attn.o_proj.weight")               lp.o_proj         = soa;
            else if (sub == "mlp.gate_proj.weight")                  lp.gate_proj      = soa;
            else if (sub == "mlp.up_proj.weight")                    lp.up_proj        = soa;
            else if (sub == "mlp.down_proj.weight")                  lp.down_proj      = soa;
            else if (sub == "attention_conv.kernel_projection.weight") lp.attn_conv_proj = dst;
            else if (sub == "mlp_conv.kernel_projection.weight")     lp.mlp_conv_proj  = dst;
            else if (sub == "attention_conv.base_kernel")            lp.attn_conv_base = reinterpret_cast<const float*>(dst);
            else if (sub == "mlp_conv.base_kernel")                  lp.mlp_conv_base  = reinterpret_cast<const float*>(dst);
            else if (sub == "input_layernorm.weight")                lp.input_ln       = reinterpret_cast<const float*>(dst);
            else if (sub == "post_attention_layernorm.weight")       lp.post_attn_ln   = reinterpret_cast<const float*>(dst);
            else if (sub == "self_attn.q_norm.weight")               lp.q_norm         = reinterpret_cast<const float*>(dst);
            else if (sub == "self_attn.k_norm.weight")               lp.k_norm         = reinterpret_cast<const float*>(dst);
        }
    }

    // Allocate 5-layer SWA-2048 FP16 KV ring buffers
    const size_t ring_elems = static_cast<size_t>(hdr_.sliding_window) * hdr_.num_kv_heads * hdr_.head_dim;
    const size_t kv_bytes   = ring_elems * sizeof(__half);
    const size_t pos_bytes  = static_cast<size_t>(hdr_.sliding_window) * sizeof(uint32_t);
    d_k_rings_.assign(hdr_.num_layers, nullptr);
    d_v_rings_.assign(hdr_.num_layers, nullptr);
    d_pos_rings_.assign(hdr_.num_layers, nullptr);
    for (uint32_t l = 0u; l < hdr_.num_layers; ++l) {
        check_cuda_df2(cudaMalloc(&d_k_rings_[l], kv_bytes), "cudaMalloc k_ring");
        check_cuda_df2(cudaMalloc(&d_v_rings_[l], kv_bytes), "cudaMalloc v_ring");
        check_cuda_df2(cudaMalloc(&d_pos_rings_[l], pos_bytes), "cudaMalloc pos_ring");
        check_cuda_df2(cudaMemsetAsync(d_pos_rings_[l], 0xFF, pos_bytes, stream), "init pos_ring");
        kv_ring_bytes_ += 2u * kv_bytes + pos_bytes;
    }

    // Allocate reusable FP32 activation scratch buffers (max_b = block_size = 8)
    const size_t max_b = hdr_.block_size;
    const size_t h     = hdr_.hidden_size;
    const size_t inter = hdr_.intermediate_size;
    const size_t kv_d  = hdr_.num_kv_heads * hdr_.head_dim;
    const size_t conv_c = 4u * (h / hdr_.conv_group_size); // 512

    auto alloc_f32 = [&](float*& p, size_t elems, const char* tag) {
        const size_t bytes = elems * sizeof(float);
        check_cuda_df2(cudaMalloc(&p, bytes), tag);
        scratch_bytes_ += bytes;
    };
    alloc_f32(d_ctx_feat_,   max_b * h,      "d_ctx_feat_");
    alloc_f32(d_res_,        max_b * h,      "d_res_");
    alloc_f32(d_x_norm_,     max_b * h,      "d_x_norm_");
    alloc_f32(d_conv_coeff_, max_b * conv_c, "d_conv_coeff_");
    alloc_f32(d_x_prep_,     max_b * h,      "d_x_prep_");
    alloc_f32(d_q_,          max_b * h,      "d_q_");
    alloc_f32(d_k_,          max_b * kv_d,   "d_k_");
    alloc_f32(d_v_,          max_b * kv_d,   "d_v_");
    alloc_f32(d_attn_out_,   max_b * h,      "d_attn_out_");
    alloc_f32(d_proj_out_,   max_b * h,      "d_proj_out_");
    alloc_f32(d_gate_,       max_b * inter,  "d_gate_");
    alloc_f32(d_up_,         max_b * inter,  "d_up_");
    alloc_f32(d_swiglu_,     max_b * inter,  "d_swiglu_");
    {
        const size_t fp16_elems = max_b * std::max<size_t>(hdr_.num_target_layers * h, inter);
        const size_t fp16_bytes = fp16_elems * sizeof(__half);
        check_cuda_df2(cudaMalloc(&d_x_fp16_, fp16_bytes), "d_x_fp16_");
        scratch_bytes_ += fp16_bytes;
    }
    alloc_f32(d_h_final_g_,  max_b * h,      "d_h_final_g_");
    alloc_f32(d_h_sel_g_,    (max_b - 1u) * hdr_.selector_rank, "d_h_sel_g_");
    check_cuda_df2(cudaMalloc(&d_pos_ctx_, 2u * sizeof(uint32_t)), "d_pos_ctx_");
    scratch_bytes_ += 2u * sizeof(uint32_t);

    check_cuda_df2(cudaStreamSynchronize(stream), "sync load");
    loaded_  = true;
    ctx_len_ = 0u;

    constexpr double MiB = 1024.0 * 1024.0;
    std::printf("[DFlash2] Loaded %u tensors | VRAM: %.2f MiB (weights=%.2f + SWA-%u KV=%.2f + scratch=%.2f) | Host RAM: %.2f MiB (selector codebooks)\n",
                hdr_.num_tensors,
                (weight_slab_bytes_ + kv_ring_bytes_ + scratch_bytes_) / MiB,
                weight_slab_bytes_ / MiB,
                hdr_.sliding_window,
                kv_ring_bytes_ / MiB,
                scratch_bytes_ / MiB,
                host_bytes / MiB);
    return true;
}

void DFlash2Drafter::reset_state(cudaStream_t stream) noexcept {
    (void)stream;
    ctx_len_ = 0u;
}

void DFlash2Drafter::ingest_context_taps(
    const float* d_taps_10240,
    uint32_t     num_tokens,
    uint32_t     start_pos,
    cudaStream_t stream
) {
    if (!loaded_ || num_tokens == 0u) return;

    const uint32_t h     = hdr_.hidden_size;
    const uint32_t in_d  = hdr_.num_target_layers * h;
    const uint32_t n_kv  = hdr_.num_kv_heads;
    const uint32_t hd    = hdr_.head_dim;
    const uint32_t kv_d  = n_kv * hd;
    const uint32_t max_b = hdr_.block_size;

    uint32_t offset = 0u;
    while (offset < num_tokens) {
        const uint32_t chunk = std::min(max_b, num_tokens - offset);
        const uint32_t pos0  = start_pos + offset;
        const float*   src   = d_taps_10240 + static_cast<size_t>(offset) * in_d;

        dflash2_fp32_to_fp16_batch(src, d_x_fp16_, chunk * in_d, stream);
        dflash2_matmul_q8_0_soa_fp16_batch(d_fc_w_, d_x_fp16_, d_x_norm_, in_d, h, chunk, stream);
        dflash2_rmsnorm_batch(d_x_norm_, d_hidden_norm_, d_ctx_feat_, h, chunk, hdr_.rms_norm_eps, stream);

        dflash2_fp32_to_fp16_batch(d_ctx_feat_, d_x_fp16_, chunk * h, stream);
        for (uint32_t l = 0u; l < hdr_.num_layers; ++l) {
            const auto& lp = layers_[l];
            dflash2_matmul_q8_0_soa_fp16_batch(lp.k_proj, d_x_fp16_, d_k_, h, kv_d, chunk, stream);
            dflash2_matmul_q8_0_soa_fp16_batch(lp.v_proj, d_x_fp16_, d_v_, h, kv_d, chunk, stream);
            dflash2_qk_norm_rope_batch(d_k_, lp.k_norm, n_kv, hd, chunk, pos0, hdr_.rope_theta, hdr_.rms_norm_eps, stream);
            dflash2_write_ctx_kv_ring(
                d_k_, d_v_, d_k_rings_[l], d_v_rings_[l], d_pos_rings_[l],
                n_kv, hd, hdr_.sliding_window, chunk, pos0, stream
            );
        }
        offset += chunk;
    }

    ctx_len_ = std::max(ctx_len_, start_pos + num_tokens);
}

void DFlash2Drafter::forward_block(
    const float* d_block_embd_2048,
    uint32_t     block_len,
    uint32_t     pos_anchor,
    float*       d_out_h_final,
    float*       d_out_h_sel,
    cudaStream_t stream
) {
    if (!loaded_ || block_len == 0u || block_len > hdr_.block_size) return;

    const uint32_t h      = hdr_.hidden_size;
    const uint32_t inter  = hdr_.intermediate_size;
    const uint32_t n_q    = hdr_.num_q_heads;
    const uint32_t n_kv   = hdr_.num_kv_heads;
    const uint32_t hd     = hdr_.head_dim;
    const uint32_t kv_d   = n_kv * hd;
    const uint32_t conv_c = 4u * (h / hdr_.conv_group_size); // 512

    const uint32_t h_pos_ctx[2] = { pos_anchor, ctx_len_ };
    check_cuda_df2(
        cudaMemcpyAsync(d_pos_ctx_, h_pos_ctx, sizeof(h_pos_ctx), cudaMemcpyHostToDevice, stream),
        "H2D d_pos_ctx_"
    );
    check_cuda_df2(
        cudaMemcpyAsync(d_res_, d_block_embd_2048,
                        static_cast<size_t>(block_len) * h * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream),
        "copy d_res_"
    );

    auto emit_body = [&]() {
        for (uint32_t l = 0u; l < hdr_.num_layers; ++l) {
            const auto& lp = layers_[l];

            // Attention block
            dflash2_rmsnorm_batch(d_res_, lp.input_ln, d_x_norm_, h, block_len, hdr_.rms_norm_eps, stream);
            dflash2_matmul_bf16_batch(lp.attn_conv_proj, d_x_norm_, d_conv_coeff_, h, conv_c, block_len, stream);
            dflash2_grouped_conv_batch(
                d_x_norm_, lp.attn_conv_base, d_conv_coeff_, nullptr, d_x_prep_,
                h, hdr_.conv_group_size, block_len, 0, false, stream
            );

            dflash2_fp32_to_fp16_batch(d_x_prep_, d_x_fp16_, block_len * h, stream);
            dflash2_matmul_q8_0_soa_fp16_batch(lp.q_proj, d_x_fp16_, d_q_, h, h, block_len, stream);
            dflash2_matmul_q8_0_soa_fp16_batch(lp.k_proj, d_x_fp16_, d_k_, h, kv_d, block_len, stream);
            dflash2_matmul_q8_0_soa_fp16_batch(lp.v_proj, d_x_fp16_, d_v_, h, kv_d, block_len, stream);

            dflash2_qk_norm_rope_batch_dpos(d_q_, lp.q_norm, n_q, hd, block_len, d_pos_ctx_, hdr_.rope_theta, hdr_.rms_norm_eps, stream);
            dflash2_qk_norm_rope_batch_dpos(d_k_, lp.k_norm, n_kv, hd, block_len, d_pos_ctx_, hdr_.rope_theta, hdr_.rms_norm_eps, stream);

            dflash2_swa_gqa_attend_batch_dpos(
                d_q_, d_k_, d_v_, d_k_rings_[l], d_v_rings_[l], d_pos_rings_[l], d_attn_out_,
                n_q, n_kv, hd, block_len, d_pos_ctx_, hdr_.sliding_window, hdr_.is_causal != 0u, stream
            );

            dflash2_fp32_to_fp16_batch(d_attn_out_, d_x_fp16_, block_len * h, stream);
            dflash2_matmul_q8_0_soa_fp16_batch(lp.o_proj, d_x_fp16_, d_proj_out_, h, h, block_len, stream);
            dflash2_grouped_conv_batch(
                d_proj_out_, lp.attn_conv_base, d_conv_coeff_, d_res_, d_res_,
                h, hdr_.conv_group_size, block_len, 1, true, stream
            );

            // MLP block
            dflash2_rmsnorm_batch(d_res_, lp.post_attn_ln, d_x_norm_, h, block_len, hdr_.rms_norm_eps, stream);
            dflash2_matmul_bf16_batch(lp.mlp_conv_proj, d_x_norm_, d_conv_coeff_, h, conv_c, block_len, stream);
            dflash2_grouped_conv_batch(
                d_x_norm_, lp.mlp_conv_base, d_conv_coeff_, nullptr, d_x_prep_,
                h, hdr_.conv_group_size, block_len, 0, false, stream
            );

            dflash2_fp32_to_fp16_batch(d_x_prep_, d_x_fp16_, block_len * h, stream);
            dflash2_matmul_q8_0_soa_fp16_batch(lp.gate_proj, d_x_fp16_, d_gate_, h, inter, block_len, stream);
            dflash2_matmul_q8_0_soa_fp16_batch(lp.up_proj, d_x_fp16_, d_up_, h, inter, block_len, stream);
            dflash2_swiglu_batch(d_gate_, d_up_, d_swiglu_, inter, block_len, stream);
            dflash2_fp32_to_fp16_batch(d_swiglu_, d_x_fp16_, block_len * inter, stream);
            dflash2_matmul_q8_0_soa_fp16_batch(lp.down_proj, d_x_fp16_, d_proj_out_, inter, h, block_len, stream);
            dflash2_grouped_conv_batch(
                d_proj_out_, lp.mlp_conv_base, d_conv_coeff_, d_res_, d_res_,
                h, hdr_.conv_group_size, block_len, 1, true, stream
            );
        }

        dflash2_rmsnorm_batch(d_res_, d_final_norm_, d_h_final_g_, h, block_len, hdr_.rms_norm_eps, stream);
        if (block_len > 1u) {
            dflash2_project_selector_hidden(
                d_h_final_g_ + h, d_sel_hproj_, d_h_sel_g_, h, hdr_.selector_rank, block_len - 1u, stream
            );
        }
    };

    if (block_len >= 1u && block_len <= 8u && block_len <= hdr_.block_size) {
        cudaGraphExec_t& g_exec = block_graphs_[block_len];
        if (!g_exec) {
            cudaGraph_t graph = nullptr;
            check_cuda_df2(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "df2 begin capture");
            emit_body();
            check_cuda_df2(cudaStreamEndCapture(stream, &graph), "df2 end capture");
            check_cuda_df2(cudaGraphInstantiateWithFlags(&g_exec, graph, 0), "df2 instantiate");
            check_cuda_df2(cudaGraphDestroy(graph), "df2 destroy template");
        }
        check_cuda_df2(cudaGraphLaunch(g_exec, stream), "df2 graph launch");
    } else {
        emit_body();
    }

    if (d_out_h_final && d_out_h_final != d_h_final_g_) {
        check_cuda_df2(
            cudaMemcpyAsync(d_out_h_final, d_h_final_g_,
                            static_cast<size_t>(block_len) * h * sizeof(float),
                            cudaMemcpyDeviceToDevice, stream),
            "copy d_out_h_final"
        );
    }
    if (d_out_h_sel && d_out_h_sel != d_h_sel_g_ && block_len > 1u) {
        check_cuda_df2(
            cudaMemcpyAsync(d_out_h_sel, d_h_sel_g_,
                            static_cast<size_t>(block_len - 1u) * hdr_.selector_rank * sizeof(float),
                            cudaMemcpyDeviceToDevice, stream),
            "copy d_out_h_sel"
        );
    }
}

void DFlash2Drafter::run_host_selector(
    int32_t        anchor_tok,
    uint32_t       num_slots,
    const float*   h_sel_256,
    const int32_t* cand_ids_16,
    const float*   unary_logits_16,
    int32_t*       out_tokens,
    float*         out_scores_16,
    float*         out_slot_probs,
    float          temperature,
    uint64_t*      rng_state,
    float*         out_q_probs_16,
    const float*   row_lse,
    float          top_p
) const {
    const uint32_t rank  = hdr_.selector_rank;
    const uint32_t top_k = hdr_.selector_top_k;
    alignas(32) float query[256];
    float scores[16];
    float sel_dots[16];
    float probs[16];

    auto next_u01 = [&]() -> float {
        if (!rng_state) return 0.5f;
        uint64_t x = *rng_state;
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        *rng_state = x;
        const uint64_t v = x * 2685821657736338717ULL;
        return static_cast<float>(v >> 40) * (1.0f / 16777216.0f);
    };

    int32_t pred = anchor_tok;
    for (uint32_t slot = 0u; slot < num_slots; ++slot) {
        const uint16_t* pred_row = h_pred_cb_.data() + static_cast<size_t>(pred) * rank;
        const float*    hs       = h_sel_256 + static_cast<size_t>(slot) * rank;
        for (uint32_t r = 0u; r < rank; ++r) {
            query[r] = bf16_to_f32_scalar(pred_row[r]) * hs[r];
        }

        const int32_t* cids = cand_ids_16 + static_cast<size_t>(slot) * top_k;
        const float*   ulog = unary_logits_16 + static_cast<size_t>(slot) * top_k;

        uint32_t best_m = 0u;
        float    best_s = -1.0e30f;
        float    best_scaled = -1.0e30f;
        const float inv_t = (temperature > 0.0f) ? (1.0f / temperature) : 1.0f;

        for (uint32_t m = 0u; m < top_k; ++m) {
            const uint16_t* succ_row = h_succ_cb_.data() + static_cast<size_t>(cids[m]) * rank;
            const float dot = dot_f32_bf16_avx2(query, succ_row, rank);
            const float sc  = ulog[m] + dot;
            sel_dots[m] = dot;
            scores[m]   = sc;
            if (out_scores_16) out_scores_16[static_cast<size_t>(slot) * top_k + m] = sc;
            if (sc > best_s) {
                best_s = sc;
                best_m = m;
            }
            if (temperature > 0.0f) {
                // Do NOT divide unscaled log-bias selector_dot by temperature < 1.0
                const float ssc = ulog[m] * inv_t + dot;
                if (ssc > best_scaled) best_scaled = ssc;
            }
        }

        float sum_exp = 0.0f;
        for (uint32_t m = 0u; m < top_k; ++m) {
            const float val = (temperature > 0.0f)
                ? ((ulog[m] * inv_t + sel_dots[m]) - best_scaled)
                : (scores[m] - best_s);
            const float e = std::exp(val);
            probs[m] = e;
            sum_exp += e;
        }
        const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        for (uint32_t m = 0u; m < top_k; ++m) {
            probs[m] *= inv_sum;
        }

        // Lossless nucleus (top_p) truncation over the 16 candidates when T > 0 and top_p < 1
        if (temperature > 0.0f && top_p > 0.0f && top_p < 1.0f) {
            uint32_t order[16];
            for (uint32_t m = 0u; m < top_k; ++m) order[m] = m;
            std::sort(order, order + top_k, [&](uint32_t a, uint32_t b) {
                return probs[a] > probs[b];
            });
            float cum = 0.0f;
            float kept_sum = 0.0f;
            bool  cut = false;
            for (uint32_t i = 0u; i < top_k; ++i) {
                const uint32_t idx = order[i];
                if (cut) {
                    probs[idx] = 0.0f;
                } else {
                    cum += probs[idx];
                    kept_sum += probs[idx];
                    if (cum >= top_p) cut = true;
                }
            }
            if (kept_sum > 0.0f) {
                const float inv_k = 1.0f / kept_sum;
                for (uint32_t m = 0u; m < top_k; ++m) probs[m] *= inv_k;
            }
        }

        if (out_q_probs_16) {
            for (uint32_t m = 0u; m < top_k; ++m) {
                out_q_probs_16[static_cast<size_t>(slot) * top_k + m] = probs[m];
            }
        }

        uint32_t chosen_m = best_m;
        if (temperature > 0.0f && rng_state != nullptr) {
            const float r = next_u01();
            float cdf = 0.0f;
            chosen_m = top_k - 1u;
            for (uint32_t m = 0u; m < top_k; ++m) {
                cdf += probs[m];
                if (r <= cdf) { chosen_m = m; break; }
            }
        }

        if (out_slot_probs) {
            const float p_cond = probs[chosen_m];
            if (row_lse != nullptr) {
                const float p_un = std::clamp(std::exp(ulog[chosen_m] - row_lse[slot]), 0.0f, 1.0f);
                out_slot_probs[slot] = std::min(p_cond, 0.70f * p_cond + 0.30f * p_un);
            } else {
                out_slot_probs[slot] = p_cond;
            }
        }
        out_tokens[slot] = cids[chosen_m];
        pred = cids[chosen_m];
    }
}

bool DFlash2Drafter::run_oracle_selftest(const std::string& oracle_path, cudaStream_t stream) {
    if (!loaded_) return false;

    std::ifstream ifs(oracle_path, std::ios::binary);
    if (!ifs.is_open()) {
        std::fprintf(stderr, "[DFlash2] Failed to open oracle '%s'\n", oracle_path.c_str());
        return false;
    }

    DFlash2OracleHeader oh{};
    ifs.read(reinterpret_cast<char*>(&oh), sizeof(oh));
    if (!ifs || !dflash2_check_oracle_magic(oh)) {
        std::fprintf(stderr, "[DFlash2] Invalid oracle header in '%s'\n", oracle_path.c_str());
        return false;
    }

    const size_t n_taps_dim = static_cast<size_t>(oh.num_target_layers) * oh.hidden_size;
    const size_t n_slots    = static_cast<size_t>(oh.block_size - 1u);

    std::vector<float>   ctx_taps(static_cast<size_t>(oh.t_ctx) * n_taps_dim);
    std::vector<float>   block_emb(static_cast<size_t>(oh.block_size) * oh.hidden_size);
    std::vector<int32_t> cand_ids(n_slots * oh.selector_top_k);
    std::vector<float>   unary_logits(n_slots * oh.selector_top_k);

    std::vector<float>   ex_ctx(static_cast<size_t>(oh.t_ctx) * oh.hidden_size);
    std::vector<float>   ex_hf(static_cast<size_t>(oh.block_size) * oh.hidden_size);
    std::vector<float>   ex_hs(n_slots * oh.selector_rank);
    std::vector<float>   ex_sc(n_slots * oh.selector_top_k);
    std::vector<int32_t> ex_tok(n_slots);

    std::vector<float>   q8_ctx(ex_ctx.size());
    std::vector<float>   q8_hf(ex_hf.size());
    std::vector<float>   q8_hs(ex_hs.size());
    std::vector<float>   q8_sc(ex_sc.size());
    std::vector<int32_t> q8_tok(ex_tok.size());

    auto rd = [&](auto& v) {
        ifs.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(v[0])));
    };
    rd(ctx_taps); rd(block_emb); rd(cand_ids); rd(unary_logits);
    rd(ex_ctx); rd(ex_hf); rd(ex_hs); rd(ex_sc); rd(ex_tok);
    if (oh.has_q8_outputs) {
        rd(q8_ctx); rd(q8_hf); rd(q8_hs); rd(q8_sc); rd(q8_tok);
    }
    if (!ifs) {
        std::fprintf(stderr, "[DFlash2] Truncated oracle '%s'\n", oracle_path.c_str());
        return false;
    }

    float *d_taps = nullptr, *d_bemb = nullptr, *d_hf = nullptr, *d_hs = nullptr;
    check_cuda_df2(cudaMalloc(&d_taps, ctx_taps.size() * sizeof(float)), "oracle d_taps");
    check_cuda_df2(cudaMalloc(&d_bemb, block_emb.size() * sizeof(float)), "oracle d_bemb");
    check_cuda_df2(cudaMalloc(&d_hf,   ex_hf.size() * sizeof(float)), "oracle d_hf");
    check_cuda_df2(cudaMalloc(&d_hs,   ex_hs.size() * sizeof(float)), "oracle d_hs");

    check_cuda_df2(cudaMemcpyAsync(d_taps, ctx_taps.data(), ctx_taps.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "H2D taps");
    check_cuda_df2(cudaMemcpyAsync(d_bemb, block_emb.data(), block_emb.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "H2D bemb");

    reset_state(stream);
    ingest_context_taps(d_taps, oh.t_ctx, 0u, stream);
    forward_block(d_bemb, oh.block_size, oh.pos_anchor, d_hf, d_hs, stream);

    std::vector<float> got_ctx(ex_ctx.size());
    std::vector<float> got_hf(ex_hf.size());
    std::vector<float> got_hs(ex_hs.size());
    check_cuda_df2(cudaMemcpyAsync(got_ctx.data(), d_ctx_feat_, got_ctx.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "D2H ctx");
    check_cuda_df2(cudaMemcpyAsync(got_hf.data(),  d_hf,        got_hf.size() * sizeof(float),  cudaMemcpyDeviceToHost, stream), "D2H hf");
    check_cuda_df2(cudaMemcpyAsync(got_hs.data(),  d_hs,        got_hs.size() * sizeof(float),  cudaMemcpyDeviceToHost, stream), "D2H hs");
    check_cuda_df2(cudaStreamSynchronize(stream), "oracle sync");

    std::vector<float>   got_sc(ex_sc.size());
    std::vector<int32_t> got_tok(ex_tok.size());
    std::vector<float>   got_prob(ex_tok.size());
    run_host_selector(
        oh.anchor_tok, static_cast<uint32_t>(n_slots),
        got_hs.data(), cand_ids.data(), unary_logits.data(),
        got_tok.data(), got_sc.data(), got_prob.data()
    );

    // Measure warm 5-layer GPU block latency over 10 iterations
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    check_cuda_df2(cudaEventCreate(&ev0), "ev0");
    check_cuda_df2(cudaEventCreate(&ev1), "ev1");
    for (int i = 0; i < 3; ++i) {
        forward_block(d_bemb, oh.block_size, oh.pos_anchor, d_hf, d_hs, stream);
    }
    check_cuda_df2(cudaEventRecord(ev0, stream), "ev0 rec");
    for (int i = 0; i < 10; ++i) {
        forward_block(d_bemb, oh.block_size, oh.pos_anchor, d_hf, d_hs, stream);
    }
    check_cuda_df2(cudaEventRecord(ev1, stream), "ev1 rec");
    check_cuda_df2(cudaEventSynchronize(ev1), "ev1 sync");
    float block_ms_10 = 0.0f;
    check_cuda_df2(cudaEventElapsedTime(&block_ms_10, ev0, ev1), "elapsed");

    // Also measure causal B=6 graphed fast path and verify h_final[0..5] matches B=8
    float block_ms_b6_10 = 0.0f;
    float b6_vs_b8_err   = -1.0f;
    if (oh.block_size >= 6u) {
        const uint32_t b6_elems = 6u * oh.hidden_size;
        std::vector<float> got_hf6(b6_elems);
        for (int i = 0; i < 3; ++i) {
            forward_block(d_bemb, 6u, oh.pos_anchor, d_hf, d_hs, stream);
        }
        check_cuda_df2(cudaMemcpyAsync(got_hf6.data(), d_hf, b6_elems * sizeof(float), cudaMemcpyDeviceToHost, stream), "D2H hf6");
        check_cuda_df2(cudaEventRecord(ev0, stream), "ev0 b6");
        for (int i = 0; i < 10; ++i) {
            forward_block(d_bemb, 6u, oh.pos_anchor, d_hf, d_hs, stream);
        }
        check_cuda_df2(cudaEventRecord(ev1, stream), "ev1 b6");
        check_cuda_df2(cudaEventSynchronize(ev1), "ev1 b6 sync");
        check_cuda_df2(cudaEventElapsedTime(&block_ms_b6_10, ev0, ev1), "elapsed b6");
        b6_vs_b8_err = 0.0f;
        for (uint32_t i = 0; i < b6_elems; ++i) {
            b6_vs_b8_err = std::max(b6_vs_b8_err, std::fabs(got_hf6[i] - got_hf[i]));
        }
    }

    // Per-op sub-stage timing breakdown (5 iterations)
    double t_q8 = 0.0, t_bf16 = 0.0, t_conv = 0.0, t_attn = 0.0;
    {
        const uint32_t h      = hdr_.hidden_size;
        const uint32_t inter  = hdr_.intermediate_size;
        const uint32_t n_q    = hdr_.num_q_heads;
        const uint32_t n_kv   = hdr_.num_kv_heads;
        const uint32_t hd     = hdr_.head_dim;
        const uint32_t kv_d   = n_kv * hd;
        const uint32_t conv_c = 4u * (h / hdr_.conv_group_size);
        const uint32_t B      = oh.block_size;
        auto time_span = [&](auto&& fn, double& acc_ms) {
            check_cuda_df2(cudaEventRecord(ev0, stream), "prof ev0");
            fn();
            check_cuda_df2(cudaEventRecord(ev1, stream), "prof ev1");
            check_cuda_df2(cudaEventSynchronize(ev1), "prof sync");
            float ms = 0.0f;
            check_cuda_df2(cudaEventElapsedTime(&ms, ev0, ev1), "prof el");
            acc_ms += ms;
        };
        for (int it = 0; it < 5; ++it) {
            for (uint32_t l = 0u; l < hdr_.num_layers; ++l) {
                const auto& lp = layers_[l];
                time_span([&]() {
                    dflash2_rmsnorm_batch(d_res_, lp.input_ln, d_x_norm_, h, B, hdr_.rms_norm_eps, stream);
                }, t_conv);
                time_span([&]() {
                    dflash2_matmul_bf16_batch(lp.attn_conv_proj, d_x_norm_, d_conv_coeff_, h, conv_c, B, stream);
                }, t_bf16);
                time_span([&]() {
                    dflash2_grouped_conv_batch(d_x_norm_, lp.attn_conv_base, d_conv_coeff_, nullptr, d_x_prep_, h, hdr_.conv_group_size, B, 0, false, stream);
                }, t_conv);
                time_span([&]() {
                    dflash2_fp32_to_fp16_batch(d_x_prep_, d_x_fp16_, B * h, stream);
                    dflash2_matmul_q8_0_soa_fp16_batch(lp.q_proj, d_x_fp16_, d_q_, h, h, B, stream);
                    dflash2_matmul_q8_0_soa_fp16_batch(lp.k_proj, d_x_fp16_, d_k_, h, kv_d, B, stream);
                    dflash2_matmul_q8_0_soa_fp16_batch(lp.v_proj, d_x_fp16_, d_v_, h, kv_d, B, stream);
                }, t_q8);
                time_span([&]() {
                    dflash2_qk_norm_rope_batch_dpos(d_q_, lp.q_norm, n_q, hd, B, d_pos_ctx_, hdr_.rope_theta, hdr_.rms_norm_eps, stream);
                    dflash2_qk_norm_rope_batch_dpos(d_k_, lp.k_norm, n_kv, hd, B, d_pos_ctx_, hdr_.rope_theta, hdr_.rms_norm_eps, stream);
                }, t_conv);
                time_span([&]() {
                    dflash2_swa_gqa_attend_batch_dpos(d_q_, d_k_, d_v_, d_k_rings_[l], d_v_rings_[l], d_pos_rings_[l], d_attn_out_, n_q, n_kv, hd, B, d_pos_ctx_, hdr_.sliding_window, hdr_.is_causal != 0u, stream);
                }, t_attn);
                time_span([&]() {
                    dflash2_fp32_to_fp16_batch(d_attn_out_, d_x_fp16_, B * h, stream);
                    dflash2_matmul_q8_0_soa_fp16_batch(lp.o_proj, d_x_fp16_, d_proj_out_, h, h, B, stream);
                }, t_q8);
                time_span([&]() {
                    dflash2_grouped_conv_batch(d_proj_out_, lp.attn_conv_base, d_conv_coeff_, d_res_, d_res_, h, hdr_.conv_group_size, B, 1, true, stream);
                    dflash2_rmsnorm_batch(d_res_, lp.post_attn_ln, d_x_norm_, h, B, hdr_.rms_norm_eps, stream);
                }, t_conv);
                time_span([&]() {
                    dflash2_matmul_bf16_batch(lp.mlp_conv_proj, d_x_norm_, d_conv_coeff_, h, conv_c, B, stream);
                }, t_bf16);
                time_span([&]() {
                    dflash2_grouped_conv_batch(d_x_norm_, lp.mlp_conv_base, d_conv_coeff_, nullptr, d_x_prep_, h, hdr_.conv_group_size, B, 0, false, stream);
                }, t_conv);
                time_span([&]() {
                    dflash2_fp32_to_fp16_batch(d_x_prep_, d_x_fp16_, B * h, stream);
                    dflash2_matmul_q8_0_soa_fp16_batch(lp.gate_proj, d_x_fp16_, d_gate_, h, inter, B, stream);
                    dflash2_matmul_q8_0_soa_fp16_batch(lp.up_proj, d_x_fp16_, d_up_, h, inter, B, stream);
                }, t_q8);
                time_span([&]() {
                    dflash2_swiglu_batch(d_gate_, d_up_, d_swiglu_, inter, B, stream);
                }, t_conv);
                time_span([&]() {
                    dflash2_fp32_to_fp16_batch(d_swiglu_, d_x_fp16_, B * inter, stream);
                    dflash2_matmul_q8_0_soa_fp16_batch(lp.down_proj, d_x_fp16_, d_proj_out_, inter, h, B, stream);
                }, t_q8);
                time_span([&]() {
                    dflash2_grouped_conv_batch(d_proj_out_, lp.mlp_conv_base, d_conv_coeff_, d_res_, d_res_, h, hdr_.conv_group_size, B, 1, true, stream);
                }, t_conv);
            }
        }
        t_q8 /= 5.0; t_bf16 /= 5.0; t_conv /= 5.0; t_attn /= 5.0;
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);

    cudaFree(d_taps);
    cudaFree(d_bemb);
    cudaFree(d_hf);
    cudaFree(d_hs);

    auto calc_err = [](const std::vector<float>& a, const std::vector<float>& b, double& max_abs, double& rel_rmse) {
        double sq_err = 0.0, sq_ref = 0.0;
        max_abs = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
            if (d > max_abs) max_abs = d;
            sq_err += d * d;
            sq_ref += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        rel_rmse = std::sqrt(sq_err / std::max(sq_ref, 1e-16));
    };

    double ma_ctx = 0, rr_ctx = 0, ma_hf = 0, rr_hf = 0, ma_hs = 0, rr_hs = 0, ma_sc = 0, rr_sc = 0;
    size_t tok_match_q8 = 0, tok_match_ex = 0;
    for (size_t i = 0; i < n_slots; ++i) {
        if (got_tok[i] == ex_tok[i]) ++tok_match_ex;
        if (oh.has_q8_outputs && got_tok[i] == q8_tok[i]) ++tok_match_q8;
    }

    if (oh.has_q8_outputs) {
        calc_err(got_ctx, q8_ctx, ma_ctx, rr_ctx);
        calc_err(got_hf,  q8_hf,  ma_hf,  rr_hf);
        calc_err(got_hs,  q8_hs,  ma_hs,  rr_hs);
        calc_err(got_sc,  q8_sc,  ma_sc,  rr_sc);
        std::printf("[DFlash2] CUDA vs NumPy Q8_0: ctx=%.4f%% hf=%.4f%% hs=%.4f%% sc=%.4f%% | max_abs=(%.2e, %.2e, %.2e, %.2e) | tok=%zu/%zu\n",
                    rr_ctx * 100.0, rr_hf * 100.0, rr_hs * 100.0, rr_sc * 100.0,
                    ma_ctx, ma_hf, ma_hs, ma_sc, tok_match_q8, n_slots);
    }

    double em_ctx = 0, er_ctx = 0, em_hf = 0, er_hf = 0, em_hs = 0, er_hs = 0, em_sc = 0, er_sc = 0;
    calc_err(got_ctx, ex_ctx, em_ctx, er_ctx);
    calc_err(got_hf,  ex_hf,  em_hf,  er_hf);
    calc_err(got_hs,  ex_hs,  em_hs,  er_hs);
    calc_err(got_sc,  ex_sc,  em_sc,  er_sc);
    std::printf("[DFlash2] CUDA vs Exact BF16: ctx=%.3f%% hf=%.3f%% hs=%.3f%% sc=%.3f%% | tok=%zu/%zu\n",
                er_ctx * 100.0, er_hf * 100.0, er_hs * 100.0, er_sc * 100.0, tok_match_ex, n_slots);

    const bool ok = oh.has_q8_outputs
        ? (rr_ctx < 2.5e-3 && rr_hf < 2.5e-3 && rr_hs < 2.5e-3 && rr_sc < 2.5e-3 && tok_match_q8 == n_slots && (b6_vs_b8_err < 0.0f || b6_vs_b8_err < 1e-6f))
        : (er_hf < 0.08 && tok_match_ex == n_slots && (b6_vs_b8_err < 0.0f || b6_vs_b8_err < 1e-6f));
    std::printf("[SelfTest] DFlash2 Oracle: %s | warm 5-layer GPU block latency: B=8 %.3f ms | B=6 %.3f ms (B6_vs_B8 max_err=%.2e)\n",
                ok ? "PASS" : "FAIL", block_ms_10 / 10.0f, block_ms_b6_10 / 10.0f, b6_vs_b8_err);
    std::printf("[DFlash2 Profile] blk_total=%.2fms (q8=%.2f bf16=%.2f conv_act=%.2f attn=%.2f)\n",
                t_q8 + t_bf16 + t_conv + t_attn, t_q8, t_bf16, t_conv, t_attn);
    return ok;
}

} // namespace qwen4
