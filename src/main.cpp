#include <windows.h>
#include <mmsystem.h>

#include "cpu_pool.hpp"
#include "dflash2_drafter.hpp"
#include "http_server.hpp"
#include "gpu_ops.hpp"
#include "moe_dispatcher.hpp"
#include "qwen4_model.hpp"
#include "tier_loader.hpp"
#include "tokenizer.hpp"

#include <cuda_runtime.h>
#include <ggml-cpu.h>
#include <ggml.h>
#include <gguf.h>
#include <immintrin.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <charconv>
#include <stdexcept>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct BenchRun {
    qwen4::Qwen4Model::AdaptiveStats cache{};
    qwen4::ReflexBandit bandit{};
    double prefill_wall_ms = 0, decode_wall_ms = 0, engine_tok_s = 0;
    std::vector<int32_t> tokens;
    double               tok_s          = 0.0;
    double               accept_rate    = 0.0;
    double               avg_emitted    = 1.0;
    double               avg_uniq_exps  = 0.0;
    double               hot_hit_pct    = 0.0;
    double               hot_l0_23_pct  = 0.0;
    double               hot_l24_39_pct = 0.0;
    double               avg_draft_ms   = 0.0;
    double               avg_verify_ms  = 0.0;
    double               avg_stage_ms   = 0.0;
    double               avg_cpu_moe_ms  = 0.0;
    double               avg_cpu_l0_23   = 0.0;
    double               avg_cpu_l24_39  = 0.0;
    double               avg_cpu_p1_ms   = 0.0;
    double               avg_cpu_p2_ms   = 0.0;
    double               avg_lm_sync_ms  = 0.0;
    double               avg_mtp_ref_ms = 0.0;
    double               avg_rollback_ms = 0.0;
    double               avg_ingest_ms   = 0.0;
    double               avg_sample_ms   = 0.0;
    double               avg_ple_ms      = 0.0;
    double               avg_gpu_l0_23   = 0.0;
    double               avg_gpu_l24_39  = 0.0;
    double               avg_draft_blk   = 0.0;
    double               avg_draft_lm    = 0.0;
    double               avg_draft_sel   = 0.0;
    double               avg_misc_flt    = 0.0;
    double               avg_misc_gl     = 0.0;
    double               avg_ple_q       = 0.0;
    double               avg_ple_sync    = 0.0;
    double               avg_ple_pend    = 0.0;
    double               avg_ple_fb      = 0.0;
    double               avg_ple_sub_ms  = 0.0;
    double               avg_ple_wait_ms = 0.0;
    double               avg_draft_k     = 0.0;
    double               suffix_pct      = 0.0;
    uint64_t             tree_b2_hits    = 0u;
    uint64_t             k_emitted[6]{};
    double               k_ms[6]{};
    uint64_t             k_rounds[6]{};
};

qwen4::MoESchedMode probe_hardware_roofline(
    const qwen4::TierLoader& loader, qwen4::PhysicalCorePool& pool, qwen4::MoESchedMode requested_mode, bool compare_moe
) {
    // 1. Measure raw RTX 4050 VRAM read bandwidth directly on Tier-1 output.weight (~417 MB, >> 24 MB L2)
    double vram_gbs = 0.0;
    double q6_n1_ms = 0.0, q6_n1_gbs = 0.0, q6_n4_ms = 0.0, q6_n4_gbs = 0.0, q6_n6_ms = 0.0, q6_n6_gbs = 0.0;
    double q8_n1_ms = 0.0, q8_n1_gbs = 0.0, q8_n4_ms = 0.0, q8_n4_gbs = 0.0, q8_n6_ms = 0.0, q8_n6_gbs = 0.0;
    if (const auto* out_w = loader.find_tensor("output.weight"); out_w && out_w->data) {
        cudaStream_t st = nullptr;
        cudaStreamCreate(&st);
        vram_gbs = qwen4::gpu_probe_read_bandwidth_gbs(out_w->data, out_w->nbytes, st);

        auto probe_mv = [&](const qwen4::TensorDescriptor* td, uint32_t bn, double& out_ms, double& out_gbs) {
            if (!td || !td->data || td->ne[0] <= 0 || td->ne[1] <= 0) return;
            const uint32_t in_d  = static_cast<uint32_t>(td->ne[0]);
            const uint32_t out_d = static_cast<uint32_t>(td->ne[1]);
            float* d_x = nullptr;
            float* d_y = nullptr;
            if (cudaMalloc(&d_x, static_cast<size_t>(bn) * in_d * sizeof(float)) != cudaSuccess) return;
            if (cudaMalloc(&d_y, static_cast<size_t>(bn) * out_d * sizeof(float)) != cudaSuccess) { cudaFree(d_x); return; }
            cudaMemsetAsync(d_x, 0, static_cast<size_t>(bn) * in_d * sizeof(float), st);
            qwen4::gpu_matvec_batch(td->data, td->dtype, d_x, d_y, in_d, out_d, bn, 1.0f, false, st);
            cudaStreamSynchronize(st);
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            constexpr int kReps = 12;
            cudaEventRecord(e0, st);
            for (int r = 0; r < kReps; ++r) {
                qwen4::gpu_matvec_batch(td->data, td->dtype, d_x, d_y, in_d, out_d, bn, 1.0f, false, st);
            }
            cudaEventRecord(e1, st);
            cudaEventSynchronize(e1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            out_ms  = static_cast<double>(ms) / kReps;
            out_gbs = (out_ms > 0.0) ? (static_cast<double>(td->nbytes) / (out_ms * 1e6)) : 0.0;
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
            cudaFree(d_x);
            cudaFree(d_y);
        };

        probe_mv(out_w, 1u, q6_n1_ms, q6_n1_gbs);
        probe_mv(out_w, 4u, q6_n4_ms, q6_n4_gbs);
        probe_mv(out_w, 6u, q6_n6_ms, q6_n6_gbs);
        const auto* q8_w = loader.find_tensor("blk.0.attn_qkv_gate.weight");
        if (!q8_w) q8_w = loader.find_tensor("blk.0.attn_qkv.weight");
        if (q8_w && q8_w->data) {
            probe_mv(q8_w, 1u, q8_n1_ms, q8_n1_gbs);
            probe_mv(q8_w, 4u, q8_n4_ms, q8_n4_gbs);
            probe_mv(q8_w, 6u, q8_n6_ms, q8_n6_gbs);
        }
        cudaStreamDestroy(st);
    }

    // 2. Measure raw 8-core DDR5 read bandwidth on 4 Tier-2 mmap tensors (~440 MB, >> 16 MB L3)
    const char* t2_names[4] = {
        "blk.0.ffn_gate_exps.weight",
        "blk.1.ffn_gate_exps.weight",
        "blk.2.ffn_gate_exps.weight",
        "blk.3.ffn_gate_exps.weight"
    };
    std::vector<const qwen4::TensorDescriptor*> bufs;
    size_t total_t2_bytes = 0;
    for (const char* name : t2_names) {
        if (const auto* td = loader.find_tensor(name); td && td->data && td->nbytes >= 64) {
            bufs.push_back(td);
            total_t2_bytes += (td->nbytes & ~size_t(63));
        }
    }

    auto sweep_ddr5 = [&]() -> uint64_t {
        std::atomic<uint64_t> sink{0};
        for (const auto* td : bufs) {
            const uint8_t* base = static_cast<const uint8_t*>(td->data);
            const size_t   n64  = td->nbytes / 64;
            pool.parallel_run([&](size_t tid, size_t nthreads) {
                const size_t chunk = (n64 + nthreads - 1) / nthreads;
                const size_t beg   = std::min(n64, tid * chunk);
                const size_t end   = std::min(n64, beg + chunk);
                __m256i a0 = _mm256_setzero_si256();
                __m256i a1 = _mm256_setzero_si256();
                for (size_t i = beg; i < end; ++i) {
                    const uint8_t* p = base + i * 64;
                    a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
                    a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32)));
                }
                const __m256i x = _mm256_xor_si256(a0, a1);
                alignas(32) uint64_t lanes[4];
                _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), x);
                sink.fetch_xor(lanes[0] ^ lanes[1] ^ lanes[2] ^ lanes[3], std::memory_order_relaxed);
            });
        }
        return sink.load(std::memory_order_relaxed);
    };

    double ddr5_gbs = 0.0;
    if (total_t2_bytes > 0) {
        volatile uint64_t guard = sweep_ddr5(); // Warmup: fault mmap pages into Standby RAM
        constexpr int kPasses = 5;
        double best_s = 1e9;
        for (int p = 0; p < kPasses; ++p) {
            const auto t0 = std::chrono::steady_clock::now();
            guard ^= sweep_ddr5();
            const auto t1 = std::chrono::steady_clock::now();
            best_s = std::min(best_s, std::chrono::duration<double>(t1 - t0).count());
        }
        (void)guard;
        ddr5_gbs = (static_cast<double>(total_t2_bytes) / 1e9) / best_s;
    }

    // 3. Isolated single-layer MoE timing gate (N=1, N=3, N=5) + pass breakdown + 40-layer cold sweep + self-test
    double moe_l0_n1_us = 0.0, moe_l0_n3_us = 0.0, moe_l0_n5_us = 0.0, moe_l0_p1_us = 0.0, moe_l0_p2_us = 0.0, moe_l0_err = 0.0;
    double moe_l24_n1_us = 0.0, moe_l24_n3_us = 0.0, moe_l24_p1_us = 0.0, moe_l24_p2_us = 0.0, moe_l24_err = 0.0;
    double cold_40l_ms = 0.0, cold_40l_p1_ms = 0.0, cold_40l_p2_ms = 0.0;
    double cold_40l_l023_ms = 0.0, cold_40l_l2439_ms = 0.0;
    double sweep_row_ms = 0.0, sweep_l1_ms = 0.0, sweep_diff = 0.0;
    qwen4::MoESchedMode selected_sched = qwen4::MoESchedMode::RowTiled;
    {
        qwen4::MoEDispatcher disp(pool, 2048, 512, 8);
        std::vector<float> x(5 * 2048, 0.01f);
        std::vector<float> y(5 * 2048, 0.0f);
        std::vector<float> y_ref(5 * 2048, 0.0f);
        int32_t idx3[40] = {
             3, 17, 42, 73, 105, 144, 199, 251,
             3, 17, 55, 73, 111, 144, 200, 251,
             3, 29, 42, 73, 120, 144, 210, 251,
             3, 17, 42, 73, 130, 144, 220, 251,
             3, 29, 55, 73, 140, 144, 230, 251
        };
        float wt3[40];
        for (int i = 0; i < 40; ++i) wt3[i] = 0.125f;

        auto bench_layer = [&](uint32_t l, double& out_n1, double& out_n3,
                               double& out_p1, double& out_p2, double& out_err) {
            const std::string p = "blk." + std::to_string(l) + ".";
            qwen4::LayerMoEWeights w{
                loader.find_tensor(p + "ffn_gate_exps.weight"),
                loader.find_tensor(p + "ffn_up_exps.weight"),
                loader.find_tensor(p + "ffn_down_exps.weight")
            };
            if (!w.gate_exps || !w.up_exps || !w.down_exps) return;
            disp.run_cpu_experts_batch(w, x.data(), idx3, wt3, 3, y.data()); // warmup
            constexpr int kReps = 10;
            const auto a0 = std::chrono::steady_clock::now();
            for (int r = 0; r < kReps; ++r) disp.run_cpu_experts_batch(w, x.data(), idx3, wt3, 1, y.data());
            const auto a1 = std::chrono::steady_clock::now();
            double p1_sum = 0.0, p2_sum = 0.0;
            for (int r = 0; r < kReps; ++r) {
                qwen4::PassTimings pt{};
                disp.run_cpu_experts_batch(w, x.data(), idx3, wt3, 3, y.data(), &pt);
                p1_sum += pt.pass1_us;
                p2_sum += pt.pass2_us;
            }
            const auto a2 = std::chrono::steady_clock::now();
            out_n1 = std::chrono::duration<double, std::micro>(a1 - a0).count() / kReps;
            out_n3 = std::chrono::duration<double, std::micro>(a2 - a1).count() / kReps;
            out_p1 = p1_sum / kReps;
            out_p2 = p2_sum / kReps;

            // Correctness self-test vs token-by-token reference (N=3)
            for (uint32_t t = 0; t < 3; ++t) {
                disp.run_cpu_experts_direct(w, x.data() + t * 2048, idx3 + t * 8, wt3 + t * 8, 8, y_ref.data() + t * 2048);
            }
            double max_e = 0.0;
            for (size_t i = 0; i < 3u * 2048u; ++i) {
                max_e = std::max(max_e, std::fabs(static_cast<double>(y[i]) - static_cast<double>(y_ref[i])));
            }
            out_err = max_e;
        };
        bench_layer(0,  moe_l0_n1_us,  moe_l0_n3_us,  moe_l0_p1_us,  moe_l0_p2_us,  moe_l0_err);
        bench_layer(24, moe_l24_n1_us, moe_l24_n3_us, moe_l24_p1_us, moe_l24_p2_us, moe_l24_err);
        {
            qwen4::LayerMoEWeights w0{
                loader.find_tensor("blk.0.ffn_gate_exps.weight"),
                loader.find_tensor("blk.0.ffn_up_exps.weight"),
                loader.find_tensor("blk.0.ffn_down_exps.weight")
            };
            if (w0.gate_exps && w0.up_exps && w0.down_exps) {
                disp.run_cpu_experts_batch(w0, x.data(), idx3, wt3, 5, y.data());
                constexpr int kReps5 = 10;
                const auto b0 = std::chrono::steady_clock::now();
                for (int r = 0; r < kReps5; ++r) disp.run_cpu_experts_batch(w0, x.data(), idx3, wt3, 5, y.data());
                const auto b1 = std::chrono::steady_clock::now();
                moe_l0_n5_us = std::chrono::duration<double, std::micro>(b1 - b0).count() / kReps5;

                // Experts 0..5 are shared by exactly 1..6 tokens. Use different
                // signed inputs so an incorrect token lane cannot pass by symmetry.
                if (w0.gate_exps->dtype == GGML_TYPE_IQ3_S && w0.up_exps->dtype == GGML_TYPE_IQ3_S) {
                    std::vector<float> inputs(6 * 2048), expected(inputs.size()), actual(inputs.size());
                    int32_t ids[6 * 8];
                    float weights[6 * 8];
                    for (int t = 0; t < 6; ++t) {
                        for (int j = 0; j < 2048; ++j)
                            inputs[t * 2048 + j] = 0.08f * std::sin(float(j * (t + 1) + t) * 0.071f);
                        for (int k = 0; k < 8; ++k) {
                            ids[t * 8 + k] = (k < 6 && t <= k) ? k : 64 + t * 8 + k;
                            weights[t * 8 + k] = float(8 - k) / 36.f;
                        }
                        disp.run_cpu_experts_direct(w0, inputs.data() + t * 2048, ids + t * 8, weights + t * 8,
                                                    8, expected.data() + t * 2048);
                    }
                    disp.run_cpu_experts_batch_rowtiled(w0, inputs.data(), ids, weights, 6, actual.data());
                    double err = 0, norm = 0;
                    for (size_t j = 0; j < actual.size(); ++j) {
                        const double d = double(actual[j]) - expected[j];
                        err += d * d;
                        norm += double(expected[j]) * expected[j];
                    }
                    const double rel = norm > 0 ? std::sqrt(err / norm) : 1.0;
                    if (!(rel < 1e-4)) throw std::runtime_error("IQ3_S shared expert parity failed: " + std::to_string(rel));
                    std::printf("[SelfTest] IQ3_S shared experts m=1..6: PASS (rel=%.3g)\n", rel);
                }
            }
        }

        // 40-Layer Cold MoE Sweep (N=3, 3x avg, GPU 100% idle)
        std::vector<qwen4::LayerMoEWeights> all_w;
        all_w.reserve(40);
        for (uint32_t l = 0; l < 40; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            qwen4::LayerMoEWeights w{
                loader.find_tensor(p + "ffn_gate_exps.weight"),
                loader.find_tensor(p + "ffn_up_exps.weight"),
                loader.find_tensor(p + "ffn_down_exps.weight")
            };
            if (w.gate_exps && w.up_exps && w.down_exps) {
                all_w.push_back(w);
            }
        }
        if (!all_w.empty()) {
            // 1 silent warmup sweep across all 40 layers so cold NVMe page-ins don't poison timing
            for (const auto& w : all_w) {
                disp.run_cpu_experts_batch(w, x.data(), idx3, wt3, 3, y.data());
            }

            // Nonuniform weights exercise router rounding. Compare every output
            // bit and alternate order on identical mapped expert rows.
            if (compare_moe) {
                constexpr int sweeps = 8;
                constexpr int width = 2048;
                std::vector<float> inputs(6 * width), baseline(inputs.size()), candidate(inputs.size());
                int32_t ids[48];
                float router[48];
                for (int t = 0; t < 6; ++t) {
                    for (int j = 0; j < width; ++j)
                        inputs[t * width + j] = 0.08f * std::sin(float(j * (t + 1) + t) * 0.071f);
                    for (int k = 0; k < 8; ++k) {
                        // Vary expert sharing from one to six, including GPU-filtered routes.
                        ids[8*t+k] = (k < 6 && t <= k) ? k : (k == 7 ? -1 : 64 + t * 8 + k);
                        router[8*t+k] = (8 - k) / 36.f;
                    }
                }
                for (const auto& w : all_w) {
                    for (uint32_t n = 1; n <= 6; ++n) {
                        disp.set_sched_mode(qwen4::MoESchedMode::Phase5Row);
                        disp.run_cpu_experts_batch(w, inputs.data(), ids, router, n, baseline.data());
                        disp.set_sched_mode(qwen4::MoESchedMode::RowTiled);
                        disp.run_cpu_experts_batch(w, inputs.data(), ids, router, n, candidate.data());
                        if (std::memcmp(candidate.data(), baseline.data(), n * width * sizeof(float)))
                            throw std::runtime_error("Phase 6 MoE bitwise mismatch at width " + std::to_string(n));
                    }
                }
                double ms[2]{};
                uint64_t bytes = 0;
                for (int trial = 0; trial < sweeps; ++trial) {
                    for (int pass = 0; pass < 2; ++pass) {
                        const int mode = (trial + pass) % 2;
                        disp.set_sched_mode(mode ? qwen4::MoESchedMode::RowTiled : qwen4::MoESchedMode::Phase5Row);
                        const auto start = std::chrono::steady_clock::now();
                        for (const auto& w : all_w) {
                            const auto st = disp.run_cpu_experts_batch(w, inputs.data(), idx3, router, 3, y.data());
                            if (!trial && !pass) bytes += st.unique_experts_eval *
                                (w.gate_exps->nb[2] + w.up_exps->nb[2] + w.down_exps->nb[2]);
                        }
                        ms[mode] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                    }
                }
                std::printf("[MoE] layers=%zu widths=1..6 bitwise=PASS N=3 phase5=%.3fms %.2fGB/s phase6=%.3fms %.2fGB/s (logical weights)\n",
                            all_w.size(), ms[0]/sweeps, bytes*sweeps*1e-6/ms[0], ms[1]/sweeps, bytes*sweeps*1e-6/ms[1]);
                disp.set_sched_mode(qwen4::MoESchedMode::Auto);
            }
            constexpr int kSweeps = 3;
            double total_p1_us = 0.0, total_p2_us = 0.0;
            double l023_us = 0.0, l2439_us = 0.0;
            const auto c0 = std::chrono::steady_clock::now();
            for (int sw = 0; sw < kSweeps; ++sw) {
                for (size_t li = 0; li < all_w.size(); ++li) {
                    qwen4::PassTimings pt{};
                    disp.run_cpu_experts_batch_rowtiled(all_w[li], x.data(), idx3, wt3, 3, y.data(), &pt);
                    total_p1_us += pt.pass1_us;
                    total_p2_us += pt.pass2_us;
                    if (li < 24u) l023_us  += (pt.pass1_us + pt.pass2_us);
                    else          l2439_us += (pt.pass1_us + pt.pass2_us);
                }
            }
            const auto c1 = std::chrono::steady_clock::now();
            cold_40l_ms       = std::chrono::duration<double, std::milli>(c1 - c0).count() / kSweeps;
            cold_40l_p1_ms    = (total_p1_us * 1e-3) / kSweeps;
            cold_40l_p2_ms    = (total_p2_us * 1e-3) / kSweeps;
            cold_40l_l023_ms  = (l023_us * 1e-3) / kSweeps;
            cold_40l_l2439_ms = (l2439_us * 1e-3) / kSweeps;
            sweep_row_ms      = cold_40l_ms;

            // E5.2 A/B: Compare L1Fused vs RowTiled on exact same 40-layer warm-RAM sweep
            std::vector<float> y_row(3u * 2048u, 0.0f);
            std::vector<float> y_l1(3u * 2048u, 0.0f);
            double max_d = 0.0;
            for (size_t li = 0; li < all_w.size(); ++li) {
                disp.run_cpu_experts_batch_rowtiled(all_w[li], x.data(), idx3, wt3, 3, y_row.data());
                disp.run_cpu_experts_batch_l1_fused(all_w[li], x.data(), idx3, wt3, 3, y_l1.data());
                for (size_t i = 0; i < y_row.size(); ++i) {
                    max_d = std::max(max_d, std::fabs(static_cast<double>(y_row[i]) - static_cast<double>(y_l1[i])));
                }
            }
            sweep_diff = max_d;

            const auto l0 = std::chrono::steady_clock::now();
            for (int sw = 0; sw < kSweeps; ++sw) {
                for (size_t li = 0; li < all_w.size(); ++li) {
                    disp.run_cpu_experts_batch_l1_fused(all_w[li], x.data(), idx3, wt3, 3, y.data());
                }
            }
            const auto l1 = std::chrono::steady_clock::now();
            sweep_l1_ms = std::chrono::duration<double, std::milli>(l1 - l0).count() / kSweeps;

            if (requested_mode == qwen4::MoESchedMode::Auto) {
                selected_sched = (sweep_diff < 1e-9 && sweep_l1_ms < sweep_row_ms * 0.95)
                                     ? qwen4::MoESchedMode::L1Fused
                                     : qwen4::MoESchedMode::RowTiled;
            } else {
                selected_sched = requested_mode;
            }
        }
    }

    const double min_cpu_k2_ms = ddr5_gbs > 0.0 ? (1.046 / ddr5_gbs * 1000.0) : 0.0;
    const double min_gpu_k2_ms = vram_gbs > 0.0 ? (2.390 / vram_gbs * 1000.0) : 0.0;
    const double phys_tok_s    = (min_cpu_k2_ms + min_gpu_k2_ms) > 0.0
                                     ? (2.69 * 1000.0 / (min_cpu_k2_ms + min_gpu_k2_ms))
                                     : 0.0;
    const double proj_40l_ms   = (24.0 * moe_l0_n3_us + 16.0 * moe_l24_n3_us) * 1e-3;

    std::printf("\n=== System 0 Hardware Roofline Probe ===\n");
    std::printf("  RTX 4050 VRAM Read BW (output.weight)  : %.1f GB/s  -> 2.39 GB backbone floor = %.1f ms\n",
                vram_gbs, min_gpu_k2_ms);
    if (q6_n1_ms > 0.0 || q8_n1_ms > 0.0) {
        std::printf("    Q6_K output.weight GEMV              : N=1 %.2f ms (%.1f GB/s) | N=4 %.2f ms (%.1f GB/s) | N=6 %.2f ms (%.1f GB/s)\n",
                    q6_n1_ms, q6_n1_gbs, q6_n4_ms, q6_n4_gbs, q6_n6_ms, q6_n6_gbs);
        if (q8_n1_ms > 0.0) {
            std::printf("    Q8_0 blk.0.attn_qkv_gate GEMV        : N=1 %.2f ms (%.1f GB/s) | N=4 %.2f ms (%.1f GB/s) | N=6 %.2f ms (%.1f GB/s)\n",
                        q8_n1_ms, q8_n1_gbs, q8_n4_ms, q8_n4_gbs, q8_n6_ms, q8_n6_gbs);
        }
    }
    std::printf("  Ryzen 7 DDR5 Read BW  (440 MB mmap)    : %.1f GB/s  -> 1.05 GB K=2 MoE floor  = %.1f ms\n",
                ddr5_gbs, min_cpu_k2_ms);
    std::printf("  K=2 Theoretical Bandwidth Ceiling      : %.1f tok/s (at 2.69 tok/rnd, 0 overhead)\n",
                phys_tok_s);
    std::printf("  Isolated MoE Gate (AVX2) blk.0  iq3_s  : N=1 %.0f us | N=3 %.0f us | N=5 %.0f us (P1=%.0f us P2=%.0f us)\n",
                moe_l0_n1_us, moe_l0_n3_us, moe_l0_n5_us, moe_l0_p1_us, moe_l0_p2_us);
    std::printf("  Isolated MoE Gate (AVX2) blk.24 iq4_xs : N=1 %.0f us | N=3 %.0f us (P1=%.0f us P2=%.0f us)\n",
                moe_l24_n1_us, moe_l24_n3_us, moe_l24_p1_us, moe_l24_p2_us);
    std::printf("  Projected 40-Layer MoE (24xL0+16xL24)  : %.1f ms\n", proj_40l_ms);
    std::printf("  40-Layer Warm-RAM MoE Sweep (N=3, 3x avg): %.1f ms (P1=%.1f P2=%.1f | L0-23=%.1f L24-39=%.1f)\n",
                cold_40l_ms, cold_40l_p1_ms, cold_40l_p2_ms, cold_40l_l023_ms, cold_40l_l2439_ms);
    if (sweep_row_ms > 0.0) {
        std::printf("  40-Layer Warm-RAM MoE Sweep (N=3): rowtiled=%.1f ms | l1_fused=%.1f ms (diff=%.2e) -> selected=%s\n",
                    sweep_row_ms, sweep_l1_ms, sweep_diff,
                    (selected_sched == qwen4::MoESchedMode::L1Fused) ? "l1_fused" : "rowtiled");
    }
    std::printf("  [SelfTest] CPU AVX2 Batch MoE N=3      : blk.0 max_err=%.2e | blk.24 max_err=%.2e\n",
                moe_l0_err, moe_l24_err);
    return selected_sched;
}

enum class EffortLevel { Off, Low, High };

static const char* effort_name(EffortLevel e) noexcept {
    switch (e) {
        case EffortLevel::Off:  return "off";
        case EffortLevel::Low:  return "low";
        case EffortLevel::High: return "high";
    }
    return "high";
}

bool compare_tokens(const char* label, const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    const auto [i, j] = std::mismatch(a.begin(), a.end(), b.begin(), b.end());
    const bool equal = i == a.end() && j == b.end();
    std::printf("  [%s] exact=%s lengths=%zu/%zu", label, equal ? "PASS" : "DIFF", a.size(), b.size());
    if (!equal) std::printf(" first_index=%zu ids=%d/%d (-1=end)", size_t(i - a.begin()),
                            i == a.end() ? -1 : *i, j == b.end() ? -1 : *j);
    std::puts("");
    std::fflush(stdout);
    return equal;
}

BenchRun run_generation(
    qwen4::Qwen4Model&          model,
    const qwen4::GgufTokenizer& tokenizer,
    const std::string&          prompt,
    const qwen4::SamplerParams& sampler,
    uint32_t                    draft_k,
    uint32_t                    max_gen,
    bool                        print_stream,
    EffortLevel                 effort         = EffortLevel::High,
    int32_t                     think_open_id  = -1,
    int32_t                     think_close_id = -1,
    bool                        verifier_control = false
) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    BenchRun out{};
    std::string effective_prompt = prompt;
    if (effort == EffortLevel::Low) {
        effective_prompt = "Be concise. Keep your internal reasoning brief (under 100 words) before answering.\n\n" + prompt;
    }
    auto prompt_ids = tokenizer.encode_chat_prompt(effective_prompt);
    if (effort == EffortLevel::Off && think_open_id >= 0 && think_close_id >= 0) {
        const auto nl2 = tokenizer.encode("\n\n");
        prompt_ids.push_back(think_open_id);
        prompt_ids.insert(prompt_ids.end(), nl2.begin(), nl2.end());
        prompt_ids.push_back(think_close_id);
        prompt_ids.insert(prompt_ids.end(), nl2.begin(), nl2.end());
    }

    uint32_t pos        = 0;
    double   prefill_ms = 0.0;
    int32_t  cur_tok    = 0;

    if ((verifier_control || draft_k > 0) && model.drafter_available()) {
        cur_tok = model.prefill_with_mtp(prompt_ids, sampler, pos, &prefill_ms);
    } else {
        model.reset_state();
        for (int32_t tid : prompt_ids) {
            const auto st = model.forward_token(tid, pos++, sampler);
            cur_tok = st.next_token_id;
            prefill_ms += st.elapsed_ms;
        }
    }

    if (print_stream) {
        if (draft_k > 0 && model.drafter_available()) {
            const auto& sc = model.spec_config();
            if (sc.adaptive_k && sc.use_suffix_draft) {
                std::printf("\n[Prefill: %zu tok | %.1f tok/s | Adapt+Suf K<=%u]\nAssistant> ",
                            prompt_ids.size(), (prompt_ids.size() * 1000.0) / std::max(prefill_ms, 1e-3), draft_k);
            } else {
                std::printf("\n[Prefill: %zu tok | %.1f tok/s | MTP K=%u]\nAssistant> ",
                            prompt_ids.size(), (prompt_ids.size() * 1000.0) / std::max(prefill_ms, 1e-3), draft_k);
            }
        } else {
            std::printf("\n[Prefill: %zu tok | %.1f tok/s | MTP K=0]\nAssistant> ",
                        prompt_ids.size(), (prompt_ids.size() * 1000.0) / std::max(prefill_ms, 1e-3));
        }
        std::fflush(stdout);
    }

    auto is_stop = [&](int32_t tid) {
        if (tid == tokenizer.eos_token_id()) return true;
        const std::string piece = tokenizer.decode_token(tid);
        return (piece == "<|im_end|>" || piece == "<|endoftext|>");
    };

    double   gen_ms         = 0.0;
    uint32_t rounds         = 0;
    uint64_t total_accepted = 0;
    uint64_t total_drafted  = 0;
    uint64_t uniq_exps_acc  = 0;
    uint64_t hot_exps_acc   = 0;
    uint64_t hot_l023_acc   = 0;
    uint64_t hot_l2439_acc  = 0;
    uint64_t tot_exps_acc   = 0;
    double   draft_ms_acc   = 0.0;
    double   verify_ms_acc  = 0.0;
    double   stage_ms_acc   = 0.0;
    double   cpu_moe_ms_acc  = 0.0;
    double   cpu_l0_23_acc   = 0.0;
    double   cpu_l24_39_acc  = 0.0;
    double   cpu_p1_ms_acc   = 0.0;
    double   cpu_p2_ms_acc   = 0.0;
    double   lm_sync_ms_acc  = 0.0;
    double   mtp_ref_ms_acc  = 0.0;
    double   rollback_ms_acc = 0.0;
    double   ingest_ms_acc   = 0.0;
    double   sample_ms_acc   = 0.0;
    double   ple_ms_acc      = 0.0;
    double   gpu_l0_23_acc   = 0.0;
    double   gpu_l24_39_acc  = 0.0;
    double   draft_blk_acc   = 0.0;
    double   draft_lm_acc    = 0.0;
    double   draft_sel_acc   = 0.0;
    double   misc_flt_acc    = 0.0;
    double   misc_gl_acc     = 0.0;
    double   ple_q_acc       = 0.0;
    double   ple_sync_acc    = 0.0;
    double   ple_pend_acc    = 0.0;
    double   ple_fb_acc      = 0.0;
    double   ple_sub_ms_acc  = 0.0;
    double   ple_wait_ms_acc = 0.0;
    uint64_t suffix_rounds   = 0;

    auto emit = [&](int32_t tid) -> bool {
        if (is_stop(tid)) return false;
        out.tokens.push_back(tid);
        if (print_stream) {
            const std::string piece = tokenizer.decode_token(tid);
            std::printf("%s", piece.c_str());
            std::fflush(stdout);
        }
        return out.tokens.size() < max_gen;
    };

    const auto decode_start = Clock::now();
    out.prefill_wall_ms = std::chrono::duration<double, std::milli>(decode_start - start).count();
    if (!emit(cur_tok)) return out;

    while (out.tokens.size() < max_gen) {
        if (draft_k > 0 && model.drafter_available()) {
            const auto sr = model.speculative_decode_step(cur_tok, pos, draft_k, sampler);
            gen_ms         += sr.total_ms;
            draft_ms_acc   += sr.draft_ms;
            verify_ms_acc  += sr.verify_ms;
            stage_ms_acc   += sr.stage_wait_ms;
            cpu_moe_ms_acc += sr.cpu_moe_ms;
            cpu_l0_23_acc  += sr.cpu_l0_23_ms;
            cpu_l24_39_acc += sr.cpu_l24_39_ms;
            cpu_p1_ms_acc  += sr.cpu_p1_ms;
            cpu_p2_ms_acc  += sr.cpu_p2_ms;
            lm_sync_ms_acc  += sr.lm_sync_ms;
            mtp_ref_ms_acc  += sr.mtp_refresh_ms;
            rollback_ms_acc += sr.rollback_ms;
            ingest_ms_acc   += sr.ingest_ms;
            sample_ms_acc   += sr.sample_ms;
            ple_ms_acc      += sr.ple_ms;
            gpu_l0_23_acc   += sr.gpu_l0_23_ms;
            gpu_l24_39_acc  += sr.gpu_l24_39_ms;
            draft_blk_acc   += sr.draft_blk_ms;
            draft_lm_acc    += sr.draft_lm_ms;
            draft_sel_acc   += sr.draft_sel_ms;
            misc_flt_acc    += sr.misc_flt_ms;
            misc_gl_acc     += sr.misc_gl_ms;
            ple_q_acc       += sr.ple_async_q;
            ple_sync_acc    += sr.ple_async_sync;
            ple_pend_acc    += sr.ple_async_pend;
            ple_fb_acc      += sr.ple_fallback_misses;
            ple_sub_ms_acc  += sr.ple_submit_ms;
            ple_wait_ms_acc += sr.ple_wait_ms;
            total_accepted += sr.accepted_drafts;
            total_drafted  += sr.drafted_count;
            uniq_exps_acc  += sr.unique_experts_sum;
            hot_exps_acc   += sr.hot_experts_sum;
            hot_l023_acc   += sr.hot_l0_23_sum;
            hot_l2439_acc  += sr.hot_l24_39_sum;
            tot_exps_acc   += sr.total_experts_sum;
            if (sr.used_suffix) ++suffix_rounds;
            if (sr.tree_b2_hit) ++out.tree_b2_hits;
            {
                const uint32_t kb = std::min<uint32_t>(sr.drafted_count, 5u);
                // Count only tokens actually returned, excluding EOS and overshoot.
                out.k_ms[kb]      += sr.total_ms;
                out.k_rounds[kb]  += 1u;
            }
            ++rounds;

            bool keep_going = true;
            for (int32_t tid : sr.emitted_tokens) {
                cur_tok = tid;
                const size_t before = out.tokens.size();
                keep_going = emit(tid);
                out.k_emitted[std::min<uint32_t>(sr.drafted_count, 5u)] += out.tokens.size() - before;
                if (!keep_going) break;
            }
            if (!keep_going) break;
        } else if (verifier_control) {
            const auto t = Clock::now();
            cur_tok = model.greedy_verifier_step(cur_tok, pos++);
            gen_ms += std::chrono::duration<double, std::milli>(Clock::now() - t).count();
            ++rounds;
            if (!emit(cur_tok)) break;
        } else {
            const auto st = model.forward_token(cur_tok, pos++, sampler);
            gen_ms += st.elapsed_ms;
            ++rounds;
            cur_tok = st.next_token_id;
            if (!emit(cur_tok)) break;
        }
    }

    // Drain the last asynchronous rollback/ingest before taking the wall time.
    if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("benchmark CUDA sync failed");
    out.decode_wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - decode_start).count();
    out.bandit = model.reflex_bandit();
    out.cache = model.adaptive_stats();
    const size_t gen_count = (out.tokens.size() > 1) ? (out.tokens.size() - 1) : 0;
    if (gen_count > 0 && out.decode_wall_ms > 0.0) {
        out.engine_tok_s   = gen_ms > 0 ? (gen_count * 1000.0) / gen_ms : 0;
        out.tok_s          = (gen_count * 1000.0) / out.decode_wall_ms;
        out.accept_rate    = total_drafted > 0 ? (100.0 * total_accepted / total_drafted) : 0.0;
        out.avg_emitted    = rounds > 0 ? (static_cast<double>(gen_count) / rounds) : 1.0;
        out.avg_uniq_exps  = rounds > 0 ? (static_cast<double>(uniq_exps_acc) / (rounds * 40.0)) : 8.0;
        out.hot_hit_pct    = tot_exps_acc > 0 ? (100.0 * hot_exps_acc / tot_exps_acc) : 0.0;
        out.hot_l0_23_pct  = tot_exps_acc > 0 ? (100.0 * hot_l023_acc / (tot_exps_acc * 24.0 / 40.0)) : 0.0;
        out.hot_l24_39_pct = tot_exps_acc > 0 ? (100.0 * hot_l2439_acc / (tot_exps_acc * 16.0 / 40.0)) : 0.0;
        out.avg_draft_ms   = rounds > 0 ? (draft_ms_acc / rounds) : 0.0;
        out.avg_verify_ms  = rounds > 0 ? (verify_ms_acc / rounds) : 0.0;
        out.avg_stage_ms   = rounds > 0 ? (stage_ms_acc / rounds) : 0.0;
        out.avg_cpu_moe_ms = rounds > 0 ? (cpu_moe_ms_acc / rounds) : 0.0;
        out.avg_cpu_l0_23  = rounds > 0 ? (cpu_l0_23_acc / rounds) : 0.0;
        out.avg_cpu_l24_39 = rounds > 0 ? (cpu_l24_39_acc / rounds) : 0.0;
        out.avg_cpu_p1_ms  = rounds > 0 ? (cpu_p1_ms_acc / rounds) : 0.0;
        out.avg_cpu_p2_ms  = rounds > 0 ? (cpu_p2_ms_acc / rounds) : 0.0;
        out.avg_lm_sync_ms  = rounds > 0 ? (lm_sync_ms_acc / rounds) : 0.0;
        out.avg_mtp_ref_ms  = rounds > 0 ? (mtp_ref_ms_acc / rounds) : 0.0;
        out.avg_rollback_ms = rounds > 0 ? (rollback_ms_acc / rounds) : 0.0;
        out.avg_ingest_ms   = rounds > 0 ? (ingest_ms_acc / rounds) : 0.0;
        out.avg_sample_ms   = rounds > 0 ? (sample_ms_acc / rounds) : 0.0;
        out.avg_ple_ms      = rounds > 0 ? (ple_ms_acc / rounds) : 0.0;
        out.avg_gpu_l0_23   = rounds > 0 ? (gpu_l0_23_acc / rounds) : 0.0;
        out.avg_gpu_l24_39  = rounds > 0 ? (gpu_l24_39_acc / rounds) : 0.0;
        out.avg_draft_blk   = rounds > 0 ? (draft_blk_acc / rounds) : 0.0;
        out.avg_draft_lm    = rounds > 0 ? (draft_lm_acc / rounds) : 0.0;
        out.avg_draft_sel   = rounds > 0 ? (draft_sel_acc / rounds) : 0.0;
        out.avg_misc_flt    = rounds > 0 ? (misc_flt_acc / rounds) : 0.0;
        out.avg_misc_gl     = rounds > 0 ? (misc_gl_acc / rounds) : 0.0;
        out.avg_ple_q       = rounds > 0 ? (ple_q_acc / rounds) : 0.0;
        out.avg_ple_sync    = rounds > 0 ? (ple_sync_acc / rounds) : 0.0;
        out.avg_ple_pend    = rounds > 0 ? (ple_pend_acc / rounds) : 0.0;
        out.avg_ple_fb      = rounds > 0 ? (ple_fb_acc / rounds) : 0.0;
        out.avg_ple_sub_ms  = rounds > 0 ? (ple_sub_ms_acc / rounds) : 0.0;
        out.avg_ple_wait_ms = rounds > 0 ? (ple_wait_ms_acc / rounds) : 0.0;
        out.avg_draft_k    = rounds > 0 ? (static_cast<double>(total_drafted) / rounds) : 0.0;
        out.suffix_pct     = rounds > 0 ? (100.0 * suffix_rounds / rounds) : 0.0;
    }

    if (print_stream && gen_count > 0) {
        if (draft_k > 0 && model.drafter_available()) {
            std::printf("\n[Decode: %zu tok in %.1f ms | %.2f tok/s | accept=%.1f%% | %.2f tok/round | avgK=%.2f | hot=%.1f%%/%.1f%% | uniq_exp=%.1f/layer | effort=%s%s]\n",
                        gen_count, gen_ms, out.tok_s, out.accept_rate, out.avg_emitted, out.avg_draft_k, out.hot_l0_23_pct, out.hot_l24_39_pct, out.avg_uniq_exps,
                        effort_name(effort), model.turbo_tail_skip() ? " | TURBO" : "");
        } else {
            std::printf("\n[Decode: %zu tok in %.1f ms | %.2f tok/s]\n", gen_count, gen_ms, out.tok_s);
        }
    }
    return out;
}

std::vector<int32_t> build_ascii_draft_vocab(
    const qwen4::GgufTokenizer& tok, uint32_t vocab_size, uint32_t base_limit
) {
    constexpr uint32_t kSpecialStart = 248000u;
    std::vector<int32_t> ids;
    ids.reserve(base_limit + (vocab_size > kSpecialStart ? (vocab_size - kSpecialStart) : 0u));
    std::vector<uint8_t> used(vocab_size, 0u);

    auto add_id = [&](uint32_t id) {
        if (id < vocab_size && !used[id]) {
            used[id] = 1u;
            ids.push_back(static_cast<int32_t>(id));
        }
    };

    // 1. Always keep first 2048 byte/common BPE tokens
    const uint32_t low_end = std::min<uint32_t>(2048u, vocab_size);
    for (uint32_t id = 0u; id < low_end && ids.size() < base_limit; ++id) {
        add_id(id);
    }

    // 2. Prioritize pure printable ASCII / whitespace tokens across the entire 248K vocab
    uint32_t ascii_added = 0u;
    const uint32_t scan_end = std::min<uint32_t>(kSpecialStart, vocab_size);
    for (uint32_t id = low_end; id < scan_end && ids.size() < base_limit; ++id) {
        const std::string s = tok.decode_token(static_cast<int32_t>(id));
        if (s.empty()) continue;
        bool is_ascii = true;
        for (unsigned char c : s) {
            if (!((c >= 0x20 && c <= 0x7E) || c == '\n' || c == '\r' || c == '\t')) {
                is_ascii = false;
                break;
            }
        }
        if (is_ascii) {
            add_id(id);
            ++ascii_added;
        }
    }

    // 3. Fill any remaining base_limit slots with lowest-ID BPE tokens
    for (uint32_t id = low_end; id < scan_end && ids.size() < base_limit; ++id) {
        add_id(id);
    }

    // 3b. Dedicated pass for common English UTF-8 typography punctuation tokens (capped at +512)
    static const std::string_view kTypoGlyphs[] = {
        "\xE2\x80\x94", "\xE2\x80\x93", "\xE2\x80\x99", "\xE2\x80\x98", // — – ’ ‘
        "\xE2\x80\x9C", "\xE2\x80\x9D", "\xE2\x80\xA6", "\xE2\x80\xA2", // “ ” … •
        "\xE2\x86\x92", "\xC3\x97",     "\xC2\xB0",     "\xC2\xB1",     // → × ° ±
        "\xE2\x82\xAC", "\xC2\xA3",     "\xE2\x84\xA2", "\xC2\xA9"      // € £ ™ ©
    };
    const uint32_t typo_end = std::min<uint32_t>(151936u, scan_end);
    constexpr uint32_t kMaxTypoTokens = 512u;
    uint32_t typo_added = 0u;
    for (uint32_t id = 0u; id < typo_end && typo_added < kMaxTypoTokens; ++id) {
        if (used[id]) continue;
        const std::string s = tok.decode_token(static_cast<int32_t>(id));
        if (s.empty()) continue;
        bool ok = true;
        bool has_typo = false;
        for (size_t p = 0u; p < s.size(); ) {
            const unsigned char c = static_cast<unsigned char>(s[p]);
            if ((c >= 0x20 && c <= 0x7E) || c == '\n' || c == '\r' || c == '\t') {
                ++p;
                continue;
            }
            bool matched = false;
            for (std::string_view g : kTypoGlyphs) {
                if (p + g.size() <= s.size() && std::memcmp(s.data() + p, g.data(), g.size()) == 0) {
                    p += g.size();
                    matched = true;
                    has_typo = true;
                    break;
                }
            }
            if (!matched) { ok = false; break; }
        }
        if (ok && has_typo) {
            add_id(id);
            ++typo_added;
        }
    }

    // 4. Always include special control tokens [248000 .. vocab_size - 1]
    for (uint32_t id = kSpecialStart; id < vocab_size; ++id) {
        add_id(id);
    }

    // Strictly ascending order for GDDR6 row-buffer / L2 locality
    std::sort(ids.begin(), ids.end());
    uint32_t max_ascii_id = 0u;
    for (int32_t id : ids) {
        if (id >= 0 && static_cast<uint32_t>(id) < kSpecialStart) {
            max_ascii_id = std::max(max_ascii_id, static_cast<uint32_t>(id));
        }
    }
    std::printf("[DraftVocab] Indexed base=%zu (%u ASCII BPE + %u typo + specials, max_id=%u) + 512 dynamic ctx slots\n",
                ids.size(), ascii_added, typo_added, max_ascii_id);
    return ids;
}

std::vector<int32_t> build_ranked_ascii_draft_vocab(
    const qwen4::GgufTokenizer& tok, uint32_t vocab_size, uint32_t target_ascii_cap
) {
    constexpr uint32_t kSpecialStart = 248000u;
    std::vector<int32_t> ids;
    ids.reserve((target_ascii_cap > 0u ? target_ascii_cap : 100000u) +
                (vocab_size > kSpecialStart ? (vocab_size - kSpecialStart) : 0u));
    std::vector<uint8_t> used(vocab_size, 0u);

    auto add_id = [&](uint32_t id) {
        if (id < vocab_size && !used[id]) {
            used[id] = 1u;
            ids.push_back(static_cast<int32_t>(id));
        }
    };

    // Scan regular BPE token IDs in ascending merge-rank (descending corpus frequency) order
    uint32_t ascii_added = 0u;
    const uint32_t scan_end = std::min<uint32_t>(kSpecialStart, vocab_size);
    for (uint32_t id = 0u; id < scan_end; ++id) {
        if (target_ascii_cap > 0u && ascii_added >= target_ascii_cap) break;
        const std::string s = tok.decode_token(static_cast<int32_t>(id));
        if (s.empty()) continue;
        bool is_ascii = true;
        for (unsigned char c : s) {
            if (!((c >= 0x20 && c <= 0x7E) || c == '\n' || c == '\r' || c == '\t')) {
                is_ascii = false;
                break;
            }
        }
        if (is_ascii) {
            add_id(id);
            ++ascii_added;
        }
    }

    // Also add common UTF-8 English typography punctuation tokens within the first 128K BPE IDs
    static const std::string_view kTypoGlyphs[] = {
        "\xE2\x80\x94", "\xE2\x80\x93", "\xE2\x80\x99", "\xE2\x80\x98", // — – ’ ‘
        "\xE2\x80\x9C", "\xE2\x80\x9D", "\xE2\x80\xA6", "\xE2\x80\xA2", // “ ” … •
        "\xE2\x86\x92", "\xC3\x97",     "\xC2\xB0",     "\xC2\xB1",     // → × ° ±
        "\xE2\x82\xAC", "\xC2\xA3",     "\xE2\x84\xA2", "\xC2\xA9"      // € £ ™ ©
    };
    const uint32_t typo_end = std::min<uint32_t>(131072u, scan_end);
    uint32_t typo_added = 0u;
    for (uint32_t id = 0u; id < typo_end; ++id) {
        if (used[id]) continue;
        const std::string s = tok.decode_token(static_cast<int32_t>(id));
        if (s.empty()) continue;
        bool ok = true;
        bool has_typo = false;
        for (size_t p = 0u; p < s.size(); ) {
            const unsigned char c = static_cast<unsigned char>(s[p]);
            if ((c >= 0x20 && c <= 0x7E) || c == '\n' || c == '\r' || c == '\t') {
                ++p;
                continue;
            }
            bool matched = false;
            for (std::string_view g : kTypoGlyphs) {
                if (p + g.size() <= s.size() && std::memcmp(s.data() + p, g.data(), g.size()) == 0) {
                    p += g.size();
                    matched = true;
                    has_typo = true;
                    break;
                }
            }
            if (!matched) { ok = false; break; }
        }
        if (ok && has_typo) {
            add_id(id);
            ++typo_added;
        }
    }

    // Always include special control tokens [248000 .. vocab_size - 1]
    for (uint32_t id = kSpecialStart; id < vocab_size; ++id) {
        add_id(id);
    }

    std::sort(ids.begin(), ids.end());
    uint32_t max_ascii_id = 0u;
    for (int32_t id : ids) {
        if (id >= 0 && static_cast<uint32_t>(id) < kSpecialStart) {
            max_ascii_id = std::max(max_ascii_id, static_cast<uint32_t>(id));
        }
    }
    std::printf("[DraftVocab] Ranked base=%zu (%u ASCII + %u typo + specials, max_id=%u) + 512 dynamic ctx slots\n",
                ids.size(), ascii_added, typo_added, max_ascii_id);
    return ids;
}

} // namespace

static std::string trim_ws(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    size_t e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    return s.substr(b, e - b);
}

static bool detect_think_loop(const std::vector<int32_t>& hist) noexcept {
    const size_t n = hist.size();
    if (n < 48u) return false;
    const size_t max_l = std::min<size_t>(48u, n / 3u);
    for (size_t L = 6u; L <= max_l; ++L) {
        bool match = true;
        for (size_t i = 0; i < L; ++i) {
            const int32_t a = hist[n - 1u - i];
            if (a != hist[n - 1u - L - i] || a != hist[n - 1u - 2u * L - i]) {
                match = false;
                break;
            }
        }
        if (match) return true;
    }
    return false;
}

static int32_t lookup_single_token(const qwen4::GgufTokenizer& tok, const char* text, int32_t fallback = -1) {
    const auto ids = tok.encode(text);
    return (ids.size() == 1u) ? ids[0] : fallback;
}

static void run_chat_turn(
    qwen4::Qwen4Model&          model,
    const qwen4::GgufTokenizer& tokenizer,
    const std::string&          user_text,
    const qwen4::SamplerParams& sampler,
    uint32_t                    draft_k,
    uint32_t                    max_gen,
    EffortLevel                 effort,
    int32_t                     im_end_id,
    int32_t                     think_open_id,
    int32_t                     think_close_id,
    const std::vector<int32_t>& nl2_ids,
    const std::vector<int32_t>& stop_tokens,
    uint32_t&                   chat_pos,
    int32_t&                    pending_turn_end_tok,
    bool&                       pending_unclosed_think
) {
    auto append_off_think = [&](std::vector<int32_t>& ids) {
        if (effort == EffortLevel::Off && think_open_id >= 0 && think_close_id >= 0) {
            ids.push_back(think_open_id);
            ids.insert(ids.end(), nl2_ids.begin(), nl2_ids.end());
            ids.push_back(think_close_id);
            ids.insert(ids.end(), nl2_ids.begin(), nl2_ids.end());
        }
    };

    double  prefill_ms = 0.0;
    int32_t cur_tok    = 0;

    auto do_fresh_turn = [&]() {
        pending_unclosed_think = false;
        auto prompt_ids = tokenizer.encode_chat_prompt(user_text);
        append_off_think(prompt_ids);
        if (prompt_ids.size() + 16u > model.config().max_seq_len) {
            std::printf("\n[Chat] Context full (%zu / %u tokens). Run /clear or /ctx 16384+ to expand.\n",
                        prompt_ids.size(), model.config().max_seq_len);
            return false;
        }
        cur_tok = model.prefill_with_mtp(prompt_ids, sampler, chat_pos, &prefill_ms);
        std::printf("\n[Prefill: %zu tok (ctx=%u/%u) | %.1f ms | %s K<=%u]\nAssistant> ",
                    prompt_ids.size(), chat_pos, model.config().max_seq_len, prefill_ms,
                    model.spec_config().use_reflex_bandit ? "ReflexBandit" : "Adapt+Suf", draft_k);
        std::fflush(stdout);
        return true;
    };

    if (chat_pos == 0u) {
        if (!do_fresh_turn()) return;
    } else {
        std::vector<int32_t> delta;
        if (pending_turn_end_tok >= 0) {
            delta.push_back(pending_turn_end_tok);
            if (pending_unclosed_think && think_close_id >= 0) {
                delta.push_back(think_close_id);
            }
            if (im_end_id >= 0 && pending_turn_end_tok != im_end_id && pending_turn_end_tok != tokenizer.eos_token_id()) {
                delta.push_back(im_end_id);
            }
        }
        pending_unclosed_think = false;
        const std::string turn_str = "\n<|im_start|>user\n" + user_text + "<|im_end|>\n<|im_start|>assistant\n";
        const auto turn_ids = tokenizer.encode(turn_str);
        delta.insert(delta.end(), turn_ids.begin(), turn_ids.end());
        append_off_think(delta);

        if (chat_pos + delta.size() + 16u > model.config().max_seq_len) {
            std::printf("\n[Chat] Context full (%zu / %u tokens). Run /clear or /ctx 16384+ to expand.\n",
                        static_cast<size_t>(chat_pos) + delta.size(), model.config().max_seq_len);
            return;
        }
        cur_tok = model.continue_prefill_with_mtp(delta, chat_pos, sampler, &prefill_ms);
        std::printf("\n[Prefill: +%zu delta tok (ctx=%u/%u) | %.1f ms | %s K<=%u]\nAssistant> ",
                    delta.size(), chat_pos, model.config().max_seq_len, prefill_ms,
                    model.spec_config().use_reflex_bandit ? "ReflexBandit" : "Adapt+Suf", draft_k);
        std::fflush(stdout);
    }

    auto is_stop = [&](int32_t tid) {
        for (int32_t st : stop_tokens) {
            if (tid == st) return true;
        }
        return false;
    };

    bool     in_think     = (effort != EffortLevel::Off && think_open_id >= 0 && think_close_id >= 0 && cur_tok == think_open_id);
    uint32_t think_tokens = in_think ? 1u : 0u;
    std::vector<int32_t> think_hist;
    think_hist.reserve(256u);
    if (in_think) think_hist.push_back(cur_tok);

    size_t   gen_count      = 0u;
    double   gen_ms         = 0.0;
    uint32_t rounds         = 0u;
    uint64_t total_accepted = 0u;
    uint64_t total_drafted  = 0u;
    uint64_t uniq_exps_acc  = 0u;
    uint64_t hot_exps_acc   = 0u;
    uint64_t hot_l023_acc   = 0u;
    uint64_t hot_l2439_acc  = 0u;
    uint64_t tot_exps_acc   = 0u;
    uint64_t tree_b2_acc    = 0u;

    const uint32_t ctx_room    = (model.config().max_seq_len > chat_pos + 4u)
                                     ? (model.config().max_seq_len - chat_pos - 4u)
                                     : 0u;
    const uint32_t eff_max_gen = std::min(max_gen, ctx_room);

    auto emit_tok = [&](int32_t tid) -> bool {
        if (is_stop(tid)) {
            pending_turn_end_tok = tid;
            return false;
        }
        ++gen_count;
        const std::string piece = tokenizer.decode_token(tid);
        std::printf("%s", piece.c_str());
        std::fflush(stdout);

        if (think_open_id >= 0 && tid == think_open_id) {
            in_think = true;
            think_hist.clear();
        } else if (think_close_id >= 0 && tid == think_close_id) {
            in_think = false;
            think_hist.clear();
        } else if (in_think) {
            ++think_tokens;
            think_hist.push_back(tid);
        }
        return gen_count < eff_max_gen;
    };

    if (eff_max_gen > 0u && emit_tok(cur_tok)) {
        while (gen_count < eff_max_gen) {
            if (in_think && think_close_id >= 0) {
                const bool loop_hit   = detect_think_loop(think_hist);
                const bool budget_hit = (effort == EffortLevel::Low && think_tokens >= 192u);
                if (loop_hit || budget_hit) {
                    std::printf("\n[%s -> closing think]</think>\n\n", loop_hit ? "LoopGuard" : "Effort:Low");
                    std::fflush(stdout);
                    std::vector<int32_t> closure;
                    closure.push_back(cur_tok);
                    closure.push_back(think_close_id);
                    closure.insert(closure.end(), nl2_ids.begin(), nl2_ids.end());
                    cur_tok = model.continue_prefill_with_mtp(closure, chat_pos, sampler);
                    in_think = false;
                    think_hist.clear();
                    if (!emit_tok(cur_tok)) break;
                    continue;
                }
            }

            if (chat_pos + draft_k + 2u >= model.config().max_seq_len) {
                std::printf("\n[Context] Reached max_seq_len (%u).", model.config().max_seq_len);
                pending_turn_end_tok = cur_tok;
                break;
            }

            const auto sr = model.speculative_decode_step(cur_tok, chat_pos, draft_k, sampler, &stop_tokens);
            gen_ms         += sr.total_ms;
            total_accepted += sr.accepted_drafts;
            total_drafted  += sr.drafted_count;
            uniq_exps_acc  += sr.unique_experts_sum;
            hot_exps_acc   += sr.hot_experts_sum;
            hot_l023_acc   += sr.hot_l0_23_sum;
            hot_l2439_acc  += sr.hot_l24_39_sum;
            tot_exps_acc   += sr.total_experts_sum;
            if (sr.tree_b2_hit) ++tree_b2_acc;
            ++rounds;

            bool keep_going = true;
            for (int32_t tid : sr.emitted_tokens) {
                cur_tok = tid;
                if (!emit_tok(tid)) {
                    keep_going = false;
                    break;
                }
            }
            if (!keep_going) break;
            pending_turn_end_tok = cur_tok;
        }
    }

    // If generation stopped while still inside <think>, close it cleanly on the next turn's delta
    if (in_think && think_close_id >= 0) {
        pending_unclosed_think = true;
    }

    if (gen_count > 0u && gen_ms > 0.0) {
        const double tok_s    = (gen_count * 1000.0) / gen_ms;
        const double accept   = total_drafted > 0u ? (100.0 * total_accepted / total_drafted) : 0.0;
        const double avg_emit = rounds > 0u ? (static_cast<double>(gen_count) / rounds) : 1.0;
        const double avg_k    = rounds > 0u ? (static_cast<double>(total_drafted) / rounds) : 0.0;
        const double uniq_exp = rounds > 0u ? (static_cast<double>(uniq_exps_acc) / (rounds * 40.0)) : 8.0;
        const double hot_l023  = tot_exps_acc > 0u ? (100.0 * hot_l023_acc / (tot_exps_acc * 24.0 / 40.0)) : 0.0;
        const double hot_l2439 = tot_exps_acc > 0u ? (100.0 * hot_l2439_acc / (tot_exps_acc * 16.0 / 40.0)) : 0.0;
        std::printf("\n[Decode: %zu tok in %.1f ms | %.2f tok/s | accept=%.1f%% | %.2f tok/round | avgK=%.2f | b2=%llu | hot=%.1f%%/%.1f%% | uniq_exp=%.1f/layer | ctx=%u/%u | effort=%s%s]\n",
                    gen_count, gen_ms, tok_s, accept, avg_emit, avg_k, static_cast<unsigned long long>(tree_b2_acc), hot_l023, hot_l2439, uniq_exp,
                    chat_pos, model.config().max_seq_len, effort_name(effort),
                    model.turbo_tail_skip() ? " | TURBO" : "");
    }
}

int main(int argc, char** argv) {
    const auto startup = std::chrono::steady_clock::now();
    SetConsoleOutputCP(CP_UTF8);
#ifdef _WIN32
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
    struct TimePeriodGuard {
        TimePeriodGuard()  { timeBeginPeriod(1); }
        ~TimePeriodGuard() { timeEndPeriod(1); }
    } time_period_guard;
#endif
    try {
        bool        run_bench        = false;
        bool        parity_only      = false;
        std::string cache_prompts;
        bool compare_phases = false, compare_moe = false, compare_pipeline = false;
        bool        bench_core       = false;
        bool        adaptive_cache   = false;
        uint32_t    hot_cap_mib = 1050;
        uint32_t    bench_runs = 5, bench_tokens = 160, bench_seed = 42;
        bool        run_serve        = false;
        bool        no_selftest      = false;
        bool        no_dp4a          = false;
        bool        spin_explicit    = false;
        uint32_t    spin_us          = 600u;
        bool        use_large_pages  = false;
        double      large_pages_gib  = 9.5;
        qwen4::MoESchedMode moe_sched = qwen4::MoESchedMode::RowTiled;
        bool        test_dflash2     = false;
        bool        use_dflash2      = false;
        bool        drafter_explicit = false;
        std::string serve_host       = "127.0.0.1";
        int         serve_port       = 8080;
        std::string cors_origin;
        qwen4::KvCacheMode kv_mode   = qwen4::KvCacheMode::FP16;
        uint32_t    max_seq_len      = 8192u;
        std::string dflash2_path     = R"(D:\QWEN 4\dflash2\dflash2_q8_0.bin)";
        std::filesystem::path shard1 =
            R"(D:\QWEN 4\UD-Q3_K_XL\Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf)";

        for (int i = 1; i < argc; ++i) {
            const std::string_view arg(argv[i]);
            if (arg == "--help" || arg == "-h") {
                std::printf("Usage: qwen4_test.exe [shard1.gguf] [--bench | --bench-core | --bench-parity | --bench-cache FILE | --bench-phase5 FILE | --bench-phase6 FILE | --bench-phase7 FILE] [--bench-runs odd-1..31] [--bench-tokens 2..160 (cache: 2..1024)] [--bench-seed N] [--serve] [--host ADDR] [--port N] [--cors-origin ORIGIN] [--no-selftest] [--no-dp4a] [--hot-cap-mib N] [--adaptive-cache] [--spin-us N] [--moe-sched auto|l1|row] [--large-pages] [--large-pages-gib F] [--ctx N] [--drafter mtp|dflash2] [--kv fp16|k8v4] [--dflash2-path PATH] [--test-dflash2] [--help]\n");
                return 0;
            } else if (arg == "--bench-runs" || arg == "--bench-tokens" || arg == "--bench-seed" || arg == "--hot-cap-mib") {
                if (++i >= argc) throw std::invalid_argument("missing benchmark argument");
                const std::string_view value(argv[i]);
                uint32_t n = 0;
                auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), n);
                if (ec != std::errc{} || end != value.data() + value.size() ||
                    (arg == "--bench-runs" && (n < 1 || n > 31 || n % 2 == 0)) ||
                    (arg == "--bench-tokens" && (n < 2 || n > 1024)))
                    throw std::invalid_argument("invalid value for " + std::string(arg));
                if (arg == "--bench-runs") bench_runs = n;
                else if (arg == "--bench-tokens") bench_tokens = n;
                else if (arg == "--hot-cap-mib") hot_cap_mib = n;
                else bench_seed = n;
            } else if (arg == "--adaptive-cache") {
                adaptive_cache = true;
            } else if (arg == "--bench-cache" || arg == "--bench-phase5" || arg == "--bench-phase6" || arg == "--bench-phase7") {
                if (!cache_prompts.empty()) throw std::invalid_argument("choose one cache comparison");
                compare_phases = arg == "--bench-phase5";
                compare_moe = arg == "--bench-phase6";
                compare_pipeline = arg == "--bench-phase7";
                if (++i >= argc || !*argv[i]) throw std::invalid_argument("missing cache prompt file");
                cache_prompts = argv[i];
            } else if (arg == "--bench-core") {
                bench_core = run_bench = true;
            } else if (arg == "--bench-parity") {
                parity_only = run_bench = true;
            } else if (arg == "--bench") {
                run_bench = true;
            } else if (arg == "--serve") {
                run_serve = true;
            } else if (arg == "--no-selftest") {
                no_selftest = true;
            } else if (arg == "--no-dp4a") {
                no_dp4a = true;
            } else if (arg == "--spin-us" && i + 1 < argc) {
                spin_us       = static_cast<uint32_t>(std::clamp<long>(std::strtol(argv[++i], nullptr, 10), 0L, 5000L));
                spin_explicit = true;
            } else if (arg == "--large-pages") {
                use_large_pages = true;
            } else if (arg == "--large-pages-gib" && i + 1 < argc) {
                large_pages_gib = std::clamp(std::strtod(argv[++i], nullptr), 0.5, 20.0);
            } else if (arg == "--moe-sched" && i + 1 < argc) {
                const std::string_view ms(argv[++i]);
                if (ms == "l1" || ms == "l1_fused") moe_sched = qwen4::MoESchedMode::L1Fused;
                else if (ms == "row" || ms == "rowtiled") moe_sched = qwen4::MoESchedMode::RowTiled;
                else moe_sched = qwen4::MoESchedMode::Auto;
            } else if (arg == "--host" && i + 1 < argc) {
                serve_host = argv[++i];
            } else if (arg == "--port" && i + 1 < argc) {
                serve_port = std::clamp(std::atoi(argv[++i]), 1, 65535);
            } else if (arg == "--cors-origin" && i + 1 < argc) {
                cors_origin = argv[++i];
            } else if (arg == "--test-dflash2") {
                test_dflash2 = true;
            } else if (arg == "--drafter" && i + 1 < argc) {
                const std::string_view dv(argv[++i]);
                use_dflash2      = (dv == "dflash2" || dv == "DFlash2");
                drafter_explicit = true;
            } else if (arg == "--kv" && i + 1 < argc) {
                const std::string_view kv(argv[++i]);
                kv_mode = (kv == "fp16" || kv == "FP16") ? qwen4::KvCacheMode::FP16 : qwen4::KvCacheMode::K8V4;
            } else if (arg == "--dflash2-path" && i + 1 < argc) {
                dflash2_path = argv[++i];
            } else if (arg == "--ctx" && i + 1 < argc) {
                const long val = std::strtol(argv[++i], nullptr, 10);
                max_seq_len = static_cast<uint32_t>(std::clamp<long>(val, 2048L, 131072L));
                max_seq_len = (max_seq_len / 256u) * 256u;
            } else if (arg.rfind("--", 0) != 0) {
                shard1 = std::filesystem::path(arg);
            }
        }

        if (!cache_prompts.empty()) {
            if ((compare_moe || compare_pipeline) && moe_sched != qwen4::MoESchedMode::RowTiled)
                throw std::invalid_argument("paired phase benchmark requires --moe-sched row");
            if (run_bench || run_serve || adaptive_cache)
                throw std::invalid_argument("cache comparison selects both modes and must run alone");
            run_bench = true;
            hot_cap_mib = std::min(hot_cap_mib, 512u);
        } else if (bench_tokens > 160) {
            throw std::invalid_argument("only prompt file benchmarks support more than 160 tokens");
        }
        if ((bench_core && parity_only) || ((parity_only || bench_core) && run_serve))
            throw std::invalid_argument("choose one of --bench-core, --bench-parity or --serve");
        if (max_seq_len > 32768u && kv_mode == qwen4::KvCacheMode::FP16) {
            kv_mode = qwen4::KvCacheMode::K8V4;
            std::printf("[Engine] --ctx %u exceeds 32K FP16 limit on 6 GB VRAM -> auto-enabled --kv k8v4\n", max_seq_len);
        }

        if (!drafter_explicit && !test_dflash2 && std::filesystem::exists(dflash2_path)) {
            use_dflash2 = true;
            std::printf("[Engine] Auto-selected DFlash2 drafter (found '%s'; pass --drafter mtp to override)\n",
                        dflash2_path.c_str());
        }

        if (test_dflash2) {
            const std::string df2_bin = R"(D:\QWEN 4\dflash2\dflash2_q8_0.bin)";
            const std::string df2_orc = R"(D:\QWEN 4\dflash2\dflash2_oracle.bin)";
            cudaStream_t df2_stream = nullptr;
            cudaStreamCreate(&df2_stream);
            qwen4::DFlash2Drafter drafter;
            bool ok = drafter.load(df2_bin, df2_stream) &&
                      drafter.run_oracle_selftest(df2_orc, df2_stream);
            drafter.unload();
            cudaStreamDestroy(df2_stream);
            return ok ? 0 : 1;
        }

        qwen4::LoaderConfig lcfg{};
        lcfg.shard_paths           = { shard1 };
        lcfg.skip_blk40_vram       = use_dflash2;
        lcfg.use_large_pages       = use_large_pages;
        lcfg.large_pages_max_bytes = static_cast<size_t>(large_pages_gib * 1024.0 * 1024.0 * 1024.0);

        std::printf("[Engine] Loading Qwen4-35B-A3B shards...\n");
        qwen4::TierLoader loader;
        loader.load(lcfg);

        const auto& st = loader.stats();
        constexpr double GiB = 1024.0 * 1024.0 * 1024.0;
        std::printf("[Engine] Tier 1 (VRAM): %zu tensors | %.2f GiB\n", st.vram_tensors, st.vram_bytes / GiB);
        std::printf("[Engine] Tier 2 (RAM) : %zu tensors | %.2f GiB (%s)\n",
                    st.ram_tensors, st.ram_bytes / GiB,
                    st.ram_mmap ? "read-only mmap" : (st.ram_locked ? "VirtualLock" : "unlocked"));
        std::printf("[Engine] Tier 3 (NVMe): %zu tensors | %.2f GiB (%s)\n",
                    st.nvme_tensors, st.nvme_bytes / GiB,
                    st.nvme_direct ? "direct Win32 + 256 MiB 8-way LRU" : "mmap fallback");

        qwen4::GgufTokenizer tokenizer;
        tokenizer.load(loader.primary_gguf_ctx());

        const int32_t think_open_id  = lookup_single_token(tokenizer, "<think>", -1);
        const int32_t think_close_id = lookup_single_token(tokenizer, "</think>", -1);
        const int32_t im_end_id      = lookup_single_token(tokenizer, "<|im_end|>", tokenizer.eos_token_id());
        const auto    nl2_ids        = tokenizer.encode("\n\n");
        std::printf("[Tokenizer] Reasoning tags: <think>=%d | </think>=%d | <|im_end|>=%d\n",
                    think_open_id, think_close_id, im_end_id);

        std::vector<int32_t> stop_tokens;
        if (im_end_id >= 0) stop_tokens.push_back(im_end_id);
        if (tokenizer.eos_token_id() >= 0 && tokenizer.eos_token_id() != im_end_id) {
            stop_tokens.push_back(tokenizer.eos_token_id());
        }

        qwen4::PhysicalCorePool pool(8);
        qwen4::ModelConfig mcfg{};
        mcfg.max_seq_len              = max_seq_len;
        mcfg.hot_cache_vram_bytes     = 0;
        mcfg.hot_promote_thresh       = 0;
        mcfg.max_promotions_per_token = 0;
        mcfg.drafter_mode             = use_dflash2 ? qwen4::DrafterMode::DFlash2 : qwen4::DrafterMode::MTP;
        mcfg.kv_mode                  = kv_mode;
        mcfg.dflash2_path             = dflash2_path;
        qwen4::Qwen4Model model(loader, pool, mcfg);
        if (model.drafter_available()) {
            model.init_draft_vocab(build_ascii_draft_vocab(tokenizer, model.config().vocab_size, 32768u));
        }

        // Keep adaptive placement inside the Phase 3 laptop budget, including rebuilds.
        if (adaptive_cache) hot_cap_mib = std::min(hot_cap_mib, 512u);
        const uint32_t hot_budget_mib = std::min(hot_cap_mib, use_dflash2 ? 1050u : 480u);
        const uint32_t hot_min_free   = use_dflash2
                                            ? ((kv_mode == qwen4::KvCacheMode::FP16) ? 1145u : 1160u)
                                            : ((kv_mode == qwen4::KvCacheMode::FP16) ? 990u  : 940u);
        const std::string hot_freq_path = "hot_freq_qwen4.bin";
        if (model.load_hot_freq_file(hot_freq_path)) {
            if (model.loaded_hot_freq_legacy_24()) {
                // Seed blk.24..39 via forward_verify_batch (draft_k >= 1; draft_k=0 skips expert_freq_!)
                qwen4::SamplerParams g0{};
                g0.temperature = 0.0f;
                const uint32_t seed_k = model.drafter_available() ? 1u : 0u;
                run_generation(model, tokenizer, "implement binary search in c++", g0, seed_k, 32u, false);
            }
            const uint32_t loaded_hot = model.build_static_iq3s_hot_cache(hot_budget_mib, hot_min_free);
            if (loaded_hot > 0u) {
                const float hot_err = model.self_test_static_hot_expert();
                std::printf("[SelfTest] GPU Static IQ3_S Expert: max_err=%.2e\n", hot_err);
                if (model.static_hot_iq4xs_count() > 0u) {
                    const float hot4_err = model.self_test_static_hot_iq4xs_expert();
                    std::printf("[SelfTest] GPU Static IQ4_XS Expert: max_err=%.2e\n", hot4_err);
                }
            }
        }

        size_t vram_free = 0, vram_total = 0;
        cudaMemGetInfo(&vram_free, &vram_total);
        std::printf("[Engine] Drafter=%s: %s | VRAM free: %.2f / %.2f GiB\n",
                    use_dflash2 ? "DFlash2" : "MTP",
                    model.drafter_available() ? "READY (Tier-1 VRAM)" : "unavailable",
                    vram_free / GiB, vram_total / GiB);

        if (run_bench && !no_selftest && !parity_only) {
            const auto won_sched = probe_hardware_roofline(loader, pool, moe_sched, compare_moe);
            qwen4::MoEDispatcher::set_default_sched_mode(won_sched);
        } else if (moe_sched != qwen4::MoESchedMode::Auto) {
            qwen4::MoEDispatcher::set_default_sched_mode(moe_sched);
        }
        if (!no_selftest) {
        model.self_test_strike2_kernels();
        model.check_router_stage(compare_pipeline);
        {
            const auto dp = model.self_test_q8_dp4a_vs_fp32();
            const bool dp_ok = (dp.max_rel_err >= 0.0f && dp.max_rel_err < 1e-2f);
            const bool use_dp = (!no_dp4a && dp.auto_enabled);
            model.set_q8_dp4a_enabled(use_dp);
            std::printf("[SelfTest] Q8_0 SoA dp4a vs FP32      : %s (rel=%.2e | active=%s)\n",
                        dp_ok ? "PASS" : "FAIL", dp.max_rel_err, use_dp ? "tuned" : "fp32");
        }
        {
            const float hc_err = model.self_test_fused_hc_kernel();
            std::printf("[SelfTest] Fused HC Kernel              : %s (max_err=%.2e)\n",
                        (hc_err >= 0.0f && hc_err < 1e-5f) ? "PASS" : "FAIL", hc_err);
        }
        {
            const float kv_err = model.self_test_k8v4_qsa();
            std::printf("[SelfTest] k8v4 QSA Attention           : %s (max_err=%.2e)\n",
                        (kv_err >= 0.0f && kv_err < 3e-2f) ? "PASS" : "FAIL", kv_err);
        }
        std::printf("[SelfTest] SuffixMatcher Longest-Match  : %s\n",
                    qwen4::SuffixMatcher::self_test() ? "PASS" : "FAIL");

        // Phase D3: ReflexBandit absorbing-refusal guard self-test
        {
            qwen4::ReflexBandit b{};
            qwen4::VerifyCostProfile vc{};
            b.accept_ema = 0.70f;
            b.arm_pulls[0] = b.arm_pulls[1] = b.arm_pulls[2] = b.arm_pulls[3] = 1u;
            b.pull_count[0] = 1.0f; b.reward_mass[0] = 100.0f;
            b.pull_count[1] = b.pull_count[2] = b.pull_count[3] = 1.0f;
            b.reward_mass[1] = b.reward_mass[2] = b.reward_mass[3] = 1.0f;

            const uint32_t expected_fires[6] = { 4u, 8u, 16u, 32u, 64u, 64u };
            bool ok_bandit = true;
            for (uint32_t fi = 0u; fi < 6u; ++fi) {
                const uint32_t need = expected_fires[fi];
                for (uint32_t q = 0u; q < need; ++q) {
                    if (b.select_k_cap(3u, vc) != 0u) { ok_bandit = false; break; }
                    b.observe(0u, 0u, 1u, 50.0);
                    if (b.accept_ema != 0.70f) { ok_bandit = false; break; }
                }
                if (!ok_bandit) break;
                if (b.select_k_cap(3u, vc) != 1u || b.accept_ema != 0.70f) { ok_bandit = false; break; }
                b.observe(1u, 0u, 1u, 60.0);
                b.accept_ema = 0.70f;
            }
            std::printf("[SelfTest] ReflexBandit Absorbing-Refusal Guard : %s\n",
                        ok_bandit ? "PASS" : "FAIL");
        }

        // Phase D: Direct Win32 PLE (NO_BUFFERING) byte-for-byte self-test
        {
            const auto nv = loader.get_ngram_table_view();
            bool ple_ok = false;
            if (nv.is_direct_io() && nv.num_rows >= 4u && nv.row_bytes > 0u) {
                qwen4::NgramPrefetcher pf(nv);
                HANDLE h_buf = CreateFileW(
                    (std::filesystem::path(shard1).parent_path() /
                     std::filesystem::path(shard1.filename().string().replace(
                         shard1.filename().string().find("00001"), 5, "00002"))).wstring().c_str(),
                    GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                    FILE_ATTRIBUTE_NORMAL, nullptr
                );
                if (h_buf != INVALID_HANDLE_VALUE) {
                    ple_ok = true;
                    std::vector<uint8_t> ref(nv.row_bytes);
                    const uint64_t sample_rows[4] = {0u, 17u, 1023u, nv.num_rows - 1u};
                    for (uint64_t r : sample_rows) {
                        const uint8_t* p = pf.row_ptr(r);
                        LARGE_INTEGER li{};
                        li.QuadPart = static_cast<LONGLONG>(nv.file_offset + r * nv.row_bytes);
                        DWORD got = 0u;
                        if (!p || !SetFilePointerEx(h_buf, li, nullptr, FILE_BEGIN) ||
                            !ReadFile(h_buf, ref.data(), static_cast<DWORD>(nv.row_bytes), &got, nullptr) ||
                            got != nv.row_bytes ||
                            std::memcmp(p, ref.data(), nv.row_bytes) != 0) {
                            ple_ok = false;
                            break;
                        }
                    }
                    // Also test parallel OVERLAPPED batch prefetch (including duplicates + EOF row)
                    if (ple_ok) {
                        qwen4::NgramPrefetcher pf_async(nv);
                        const uint64_t batch_rows[8] = {
                            0u, 31u, 127u, 1024u, 31u, 4096u, nv.num_rows - 2u, nv.num_rows - 1u
                        };
                        pf_async.prefetch_batch_async(std::span<const uint64_t>(batch_rows, 8u));
                        pf_async.wait_prefetch_async();
                        for (uint64_t r : batch_rows) {
                            const uint8_t* p = pf_async.row_ptr(r);
                            LARGE_INTEGER li{};
                            li.QuadPart = static_cast<LONGLONG>(nv.file_offset + r * nv.row_bytes);
                            DWORD got = 0u;
                            if (!p || !SetFilePointerEx(h_buf, li, nullptr, FILE_BEGIN) ||
                                !ReadFile(h_buf, ref.data(), static_cast<DWORD>(nv.row_bytes), &got, nullptr) ||
                                got != nv.row_bytes ||
                                std::memcmp(p, ref.data(), nv.row_bytes) != 0) {
                                ple_ok = false;
                                break;
                            }
                        }
                        if (pf_async.stats().read_errors != 0u) {
                            ple_ok = false;
                        }
                    }
                    CloseHandle(h_buf);
                }
            }
            std::printf("[SelfTest] Direct Win32 PLE (NO_BUFFERING): %s\n",
                        nv.is_direct_io() ? (ple_ok ? "PASS" : "FAIL") : "SKIP (mmap)");
        }

        // Phase D: Multi-Turn Prefix Survival self-test
        if (model.drafter_available()) {
            qwen4::SamplerParams g0{};
            g0.temperature = 0.0f;
            const auto full_ids = tokenizer.encode_chat_prompt("Hello world, explain quicksort briefly.");
            if (full_ids.size() >= 6u) {
                const size_t split = full_ids.size() / 2u;
                std::vector<int32_t> p1(full_ids.begin(), full_ids.begin() + static_cast<ptrdiff_t>(split));
                std::vector<int32_t> p2(full_ids.begin() + static_cast<ptrdiff_t>(split), full_ids.end());

                uint32_t pos_ref = 0u;
                const int32_t tok_ref = model.prefill_with_mtp(full_ids, g0, pos_ref);

                uint32_t pos_mt = 0u;
                (void)model.prefill_with_mtp(p1, g0, pos_mt);
                const int32_t tok_mt = model.continue_prefill_with_mtp(p2, pos_mt, g0);

                const bool ok_mt = (tok_ref == tok_mt) && (pos_ref == pos_mt);
                std::printf("[SelfTest] Multi-Turn Prefix Survival     : %s (ref=%d mt=%d pos=%u/%u)\n",
                            ok_mt ? "PASS" : "FAIL", tok_ref, tok_mt, pos_ref, pos_mt);
            }
            const float rb_err = model.self_test_deltanet_replay_rollback(compare_pipeline);
            std::printf("[SelfTest] DeltaNet 1-Slot Replay Rollback : %s (max_err=%.2e)\n",
                        (rb_err >= 0.0f && rb_err < 1e-5f) ? "PASS" : "FAIL", rb_err);
            const float tk_err = model.self_test_gpu_topk_sparse_verify();
            std::printf("[SelfTest] GPU Top-K Sparse Verify         : %s (max_err=%.2e)\n",
                        (tk_err >= 0.0f && tk_err < 1e-6f) ? "PASS" : "FAIL", tk_err);
        }
        {
            const auto tr = model.self_test_two_branch_tree();
            const bool tr_ok = (tr.logit_err    >= 0.0f && tr.logit_err    < 1e-4f &&
                                tr.next_err     >= 0.0f && tr.next_err     < 1e-4f &&
                                tr.logit_err_b2 >= 0.0f && tr.logit_err_b2 < 1e-4f &&
                                tr.next_err_b2  >= 0.0f && tr.next_err_b2  < 1e-4f &&
                                tr.dist_err     >= 0.0f && tr.dist_err     < 1e-6f);
            std::printf("[SelfTest] 2-Branch Tree Exactness       : %s (b1=%.2e/%.2e b2=%.2e/%.2e dist=%.2e)\n",
                        tr_ok ? "PASS" : "FAIL",
                        tr.logit_err, tr.next_err, tr.logit_err_b2, tr.next_err_b2, tr.dist_err);
        }
        } // !no_selftest

        if (run_bench && !model.drafter_available()) throw std::runtime_error("benchmark requires a drafter");
        if (model.drafter_available()) {
            model.set_hot_cache_enabled(false);
            model.set_adaptive_cache(adaptive_cache);
            if (adaptive_cache && !model.adaptive_cache_active()) {
                std::printf("[Adaptive] No movable slots. Check the expert profile and VRAM budget.\n");
                if (run_bench) throw std::runtime_error("adaptive benchmark requires a populated HotCache");
            }

            // Apply proven optimal defaults for fast-boot and chat
            qwen4::SpecConfig sc{};
            sc.shortlist_vocab   = 131072;
            sc.adaptive_k        = true;
            sc.use_suffix_draft  = true;
            sc.use_reflex_bandit = true;
            sc.k2_conf_thresh    = 0.65f;
            sc.k3_conf_thresh    = 0.80f;
            sc.cum_conf_thresh   = 0.55f;
            model.set_spec_config(sc);
            model.set_pool_spin_us(spin_us);

            uint32_t best_k = use_dflash2 ? 5u : 3u;

            if (run_bench) {
                qwen4::SamplerParams greedy{};
                greedy.temperature = 0.0f;
                qwen4::SamplerParams stoch_bench{};
                stoch_bench.temperature = 0.6f;
                stoch_bench.top_k       = 20;
                stoch_bench.top_p       = 0.95f;
                const std::string bench_prompt = "implement binary search in c++";
                const uint32_t kBenchToks = bench_tokens;
                const uint32_t bench_k = use_dflash2 ? 5u : 3u;

                std::printf("\n=== Lean Benchmark Suite (%u greedy tokens, --bench) ===\n", kBenchToks);
                std::printf("[Setup] seed=%u hot=%u dp4a=%d ctx=%u spin_us=%u\n", bench_seed, model.static_hot_expert_count(),
                            model.q8_dp4a_enabled(), model.config().max_seq_len, model.pool_spin_us());
                std::printf("[Startup] %.1f ms to benchmark, including enabled startup tests\n",
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - startup).count());
                auto check_headroom = [] {
                    size_t free = 0, total = 0;
                    if (cudaMemGetInfo(&free, &total) != cudaSuccess) throw std::runtime_error("cannot read VRAM headroom");
                    if (free < 880ull * 1024 * 1024)
                        throw std::runtime_error("benchmark below WDDM safety margin (880 MiB), reduce --hot-cap-mib");
                    return free / (1024 * 1024);
                };
                check_headroom();
                if (parity_only) {
                    sc.use_reflex_bandit = false;
                    model.set_spec_config(sc);
                    model.seed_sampling(bench_seed);
                    auto legacy = run_generation(model, tokenizer, bench_prompt, greedy, 0, kBenchToks, false);
                    if (model.adaptive_cache_active()) {
                        const auto chunk = tokenizer.encode_chat_prompt(bench_prompt);
                        std::vector<int32_t> ids;
                        constexpr size_t prefill_test_length = 258; // Cross the steady-state boundary at 256.
                        while (ids.size() < prefill_test_length) ids.insert(ids.end(), chunk.begin(), chunk.end());
                        ids.resize(prefill_test_length);
                        uint32_t pos = 0;
                        const auto full = model.prefill_with_mtp(ids, greedy, pos);
                        const auto full_stats = model.adaptive_stats();
                        model.prefill_with_mtp({ids.begin(), ids.begin() + 31}, greedy, pos);
                        const auto split = model.continue_prefill_with_mtp({ids.begin() + 31, ids.end()}, pos, greedy);
                        const auto split_stats = model.adaptive_stats();
                        if (std::min(full_stats.min_free_mib, split_stats.min_free_mib) < 880)
                            throw std::runtime_error("split prefill below WDDM margin");
                        if (full != split || pos != ids.size() || !full_stats.swaps ||
                            full_stats.swaps != split_stats.swaps || full_stats.hits != split_stats.hits ||
                            split_stats.routes != ids.size() * 40 * 8)
                            throw std::runtime_error("adaptive split prefill parity failed");
                        std::printf("[Adaptive] full vs split prefill PASS (31+%zu tokens, %u swaps)\n",
                                    ids.size() - 31, split_stats.swaps);
                    }
                    std::vector<int32_t> tuned_ids;
                    auto check = [&](const char* label, bool fixed) {
                        check_headroom();
                        const bool widths_ok = !fixed || model.benchmark_verify_widths(tokenizer.encode_chat_prompt(bench_prompt), bench_runs);
                        model.seed_sampling(bench_seed);
                        auto control = run_generation(model, tokenizer, bench_prompt, greedy, 0, kBenchToks, false, EffortLevel::High, -1, -1, true);
                        model.seed_sampling(bench_seed);
                        auto spec = run_generation(model, tokenizer, bench_prompt, greedy, bench_k, kBenchToks, false);
                        std::printf("[Parity] %s hot=%u dp4a=%d\n", label, model.static_hot_expert_count(), model.q8_dp4a_enabled());
                        if (adaptive_cache)
                            std::printf("[Adaptive] control/spec swaps=%u/%u upload=%.1f MiB updates=%.2f ms\n",
                                        control.cache.swaps, spec.cache.swaps, spec.cache.bytes / (1024. * 1024.), spec.cache.update_ms);
                        compare_tokens("legacy vs spec", legacy.tokens, spec.tokens);
                        if (model.q8_dp4a_enabled()) tuned_ids = spec.tokens;
                        else if (fixed && !tuned_ids.empty()) compare_tokens("tuned vs fp32", tuned_ids, spec.tokens);
                        const auto [a, b] = std::mismatch(legacy.tokens.begin(), legacy.tokens.end(), control.tokens.begin(), control.tokens.end());
                        if (a != legacy.tokens.begin() && a != legacy.tokens.end() && b != control.tokens.end())
                            model.diagnose_greedy_prefix(tokenizer.encode_chat_prompt(bench_prompt),
                                                         {legacy.tokens.begin(), a}, *a, *b);
                        std::printf("[Parity] free=%zu MiB\n", check_headroom());
                        return compare_tokens("verifier vs spec", control.tokens, spec.tokens) && widths_ok;
                    };
                    bool ok = check("configured", true);
                    if (model.q8_dp4a_enabled()) {
                        model.set_q8_dp4a_enabled(false);
                        ok &= check("fp32", true);
                    }
                    if (model.static_hot_expert_count()) {
                        model.clear_static_hot_cache();
                        ok &= check("fp32 CPU experts", false);
                    }
                    return ok ? 0 : 2;
                }

                // Phase D3: Verify-row cost calibration (c_W)
                const auto vc = model.calibrate_verify_cost();
                if (vc.flat_draft_cost) {
                    std::printf("  [Verify-Row Cost Calibration (c_W)] base_ms=%.2fms | draft_ms=%.2fms (blk=%.2f lm=%.2f topk=%.2f sel=%.2f | flat delta=%.3f)\n",
                                vc.base_ms, vc.draft_ms, vc.draft_blk_ms, vc.draft_lm_ms, vc.draft_topk_ms, vc.draft_sel_ms, vc.draft_delta);
                } else {
                    std::printf("  [Verify-Row Cost Calibration (c_W)] base_ms=%.2fms | draft_ms=%.2fms (delta=%.3f)\n",
                                vc.base_ms, vc.draft_ms, vc.draft_delta);
                }
                for (uint32_t k = 1u; k <= bench_k; ++k) {
                    const float be = vc.flat_draft_cost
                        ? ((vc.c_w[k + 1] - 1.0f) + vc.draft_delta)
                        : ((vc.c_w[k + 1] - 1.0f) + static_cast<float>(k) * vc.draft_delta);
                    std::printf("      W=%u (K=%u): c_W=%.3f | break-even E[a] > %.3f\n",
                                k + 1u, k, vc.c_w[k + 1], be);
                }

                // Run baseline + static Adapt+Suf first (bandit disabled for clean A/B)
                sc.use_reflex_bandit = false;
                model.set_spec_config(sc);

                auto measure = [&](const char* name, const std::string& prompt, const qwen4::SamplerParams& params,
                                   uint32_t k, uint32_t limit, bool control = false) {
                    std::vector<BenchRun> samples;
                    std::vector<double> latencies;
                    auto min_free = check_headroom();
                    const auto cap = std::min(limit, bench_tokens);
                    std::printf("  [%s] cap=%u K<=%u spin=%u ", name, cap, k, model.pool_spin_us());
                    for (uint32_t i = 0; i <= bench_runs; ++i) {
                        model.seed_sampling(bench_seed);
                        auto trial = run_generation(model, tokenizer, prompt, params, k, cap, false,
                                                    EffortLevel::High, -1, -1, control);
                        min_free = std::min({min_free, check_headroom(), trial.cache.min_free_mib});
                        if (min_free < 880) throw std::runtime_error("adaptive update below WDDM margin");
                        if (trial.tokens.size() < 2) throw std::runtime_error("benchmark ended before decode");
                        if (i == 0) {
                            std::printf("warmup=%.2f | wall tok/s:", trial.tok_s);
                            continue;
                        }
                        std::printf(" %.2f", trial.tok_s);
                        latencies.push_back(trial.decode_wall_ms / (trial.tokens.size() - 1));
                        samples.push_back(std::move(trial));
                    }
                    std::sort(samples.begin(), samples.end(), [](const auto& a, const auto& b) { return a.tok_s < b.tok_s; });
                    std::sort(latencies.begin(), latencies.end());
                    auto& mid = samples[samples.size() / 2];
                    const auto p95 = latencies[(95 * latencies.size() - 1) / 100];
                    std::printf(" | median=%.2f p95=%.2f ms/tok | TTFT=%.1fms decode=%.1fms tokens=%zu engine=%.2f tok/s min_free=%zuMiB\n",
                                mid.tok_s, p95, mid.prefill_wall_ms, mid.decode_wall_ms, mid.tokens.size() - 1, mid.engine_tok_s, min_free);
                    if (mid.cache.routes)
                        std::printf("  [Adaptive] swaps=%u upload=%.1f MiB updates=%.2f ms committed hit=%.2f%% static-on-same-routes=%.2f%%\n",
                                    mid.cache.swaps, mid.cache.bytes / (1024. * 1024.), mid.cache.update_ms,
                                    100. * mid.cache.hits / mid.cache.routes, 100. * mid.cache.original_hits / mid.cache.routes);
                    for (const auto& trial : samples) {
                        if (trial.tokens != mid.tokens) {
                            compare_tokens("repeat variability", mid.tokens, trial.tokens);
                            if (params.temperature <= 0) throw std::runtime_error("greedy repeat mismatch");
                            break;
                        }
                    }
                    std::fflush(stdout);
                    return std::move(mid);
                };
                if (!cache_prompts.empty()) {
                    std::ifstream input(cache_prompts);
                    std::string prompt;
                    unsigned index = 0;
                    bool ok = true;
                    while (std::getline(input, prompt)) {
                        if (prompt.empty()) continue;
                        const auto length = tokenizer.encode_chat_prompt(prompt).size();
                        if (length + kBenchToks + bench_k + 2 > model.config().max_seq_len)
                            throw std::runtime_error("cache benchmark prompt exceeds context budget");
                        // Reverse the order on alternate prompts to balance thermal drift.
                        std::array<BenchRun, 2> results;
                        for (unsigned pass = 0; pass < 2; ++pass) {
                            const bool enabled = (index + pass) % 2 != 0;
                            if (compare_moe)
                                qwen4::MoEDispatcher::set_default_sched_mode(enabled ?
                                    qwen4::MoESchedMode::RowTiled : qwen4::MoESchedMode::Phase5Row);
                            if (compare_pipeline) model.set_phase6_pipeline_control(!enabled);
                            const bool adaptive = enabled || compare_phases || compare_moe || compare_pipeline;
                            model.set_adaptive_cache(adaptive, compare_phases && !enabled);
                            if (adaptive && !model.adaptive_cache_active())
                                throw std::runtime_error("cache comparison requires a populated HotCache");
                            std::printf("[Cache] prompt=%u input=%zu mode=%s\n", index + 1, length,
                                        compare_pipeline ? (enabled ? "phase7" : "phase6") :
                                        compare_moe ? (enabled ? "phase6" : "phase5") :
                                        compare_phases ? (enabled ? "phase5" : "phase4") : (enabled ? "adaptive" : "static"));
                            auto& result = results[enabled];
                            result = measure("greedy", prompt, greedy, bench_k, kBenchToks);
                            model.seed_sampling(bench_seed);
                            auto serial = run_generation(model, tokenizer, prompt, greedy, 0, kBenchToks,
                                                         false, EffortLevel::High, -1, -1, true);
                            const auto free = std::min(check_headroom(), serial.cache.min_free_mib);
                            if (free < 880) throw std::runtime_error("serial check below WDDM margin");
                            std::printf("  [Control] min_free=%zuMiB accept=%.1f%% cpu=%.2fms/round K=%.2f emitted=%.2f suffix=%.1f%%\n",
                                        free, result.accept_rate, result.avg_cpu_moe_ms, result.avg_draft_k, result.avg_emitted, result.suffix_pct);
                            if (compare_moe)
                                std::printf("  [CPU] pass1=%.2f pass2=%.2f ms/round worker0 stage_wait=%.2fms/round\n",
                                            result.avg_cpu_p1_ms, result.avg_cpu_p2_ms, result.avg_stage_ms);
                            if (compare_pipeline)
                                std::printf("  [GPU] ms/round stage_wait=%.3f graph_launch=%.3f lm_sync=%.3f verify=%.3f\n",
                                            result.avg_stage_ms, result.avg_misc_gl, result.avg_lm_sync_ms, result.avg_verify_ms);
                            ok &= compare_tokens("verifier vs spec", serial.tokens, result.tokens);
                            std::fflush(stdout);
                        }
                        if (compare_pipeline)
                            ok &= compare_tokens("phase6 vs phase7", results[0].tokens, results[1].tokens);
                        else if (compare_moe)
                            ok &= compare_tokens("phase5 vs phase6", results[0].tokens, results[1].tokens);
                        else compare_tokens(compare_phases ? "phase4 vs phase5" : "static vs adaptive", results[0].tokens, results[1].tokens);
                        ++index;
                    }
                    if (!index || input.bad()) throw std::runtime_error("empty or unreadable cache prompt file");
                    return ok ? 0 : 2;
                }
                const auto r0 = measure("legacy K=0", bench_prompt, greedy, 0, kBenchToks);
                const auto reference = measure("verifier K=0", bench_prompt, greedy, 0, kBenchToks, true);
                const auto adaptive = measure("Adapt+Suf greedy", bench_prompt, greedy, bench_k, kBenchToks);
                std::printf("  [Speedup] %.2fx vs verifier K=0, %.2fx vs legacy K=0\n",
                            adaptive.tok_s / reference.tok_s, adaptive.tok_s / r0.tok_s);
                compare_tokens("legacy vs spec", r0.tokens, adaptive.tokens);
                if (!compare_tokens("verifier vs spec", reference.tokens, adaptive.tokens)) return 2;
                const double adaptive_other = adaptive.avg_verify_ms - (adaptive.avg_stage_ms + adaptive.avg_cpu_moe_ms + adaptive.avg_lm_sync_ms + adaptive.avg_mtp_ref_ms);
                const double adaptive_ovh = adaptive.avg_cpu_moe_ms - adaptive.avg_cpu_p1_ms - adaptive.avg_cpu_p2_ms;
                std::printf("  [Adapt+Suf greedy] %.2f tok/s (%.2fx vs verifier | ms/rnd=%.1f) | accept=%.1f%% | %.2f tok/rnd (avgK=%.2f suf=%.1f%%) | uniq=%.1f hot_L0_23=%.1f%% hot_L24_39=%.1f%% | draft=%.1fms verify=%.1fms (stage_wait=%.1f cpu=%.1f lm=%.1f ref=%.1f oth=%.1f)\n",
                            adaptive.tok_s, adaptive.tok_s / reference.tok_s, adaptive.avg_draft_ms + adaptive.avg_verify_ms,
                            adaptive.accept_rate, adaptive.avg_emitted, adaptive.avg_draft_k, adaptive.suffix_pct, adaptive.avg_uniq_exps, adaptive.hot_l0_23_pct, adaptive.hot_l24_39_pct,
                            adaptive.avg_draft_ms, adaptive.avg_verify_ms,
                            adaptive.avg_stage_ms, adaptive.avg_cpu_moe_ms, adaptive.avg_lm_sync_ms, adaptive.avg_mtp_ref_ms, adaptive_other);
                std::printf("      -> cpu breakdown: L0-23=%.1fms L24-39=%.1fms | P1=%.1fms P2=%.1fms overhead=%.1fms\n",
                            adaptive.avg_cpu_l0_23, adaptive.avg_cpu_l24_39, adaptive.avg_cpu_p1_ms, adaptive.avg_cpu_p2_ms, adaptive_ovh);
                std::printf("      -> overlapping counters: lm_sync=%.1fms rollback=%.1fms ingest=%.1fms ple=%.1fms misc=%.1fms\n",
                            adaptive.avg_sample_ms, adaptive.avg_rollback_ms, adaptive.avg_ingest_ms, adaptive.avg_ple_ms,
                            std::max(0.0, adaptive_other - adaptive.avg_ple_ms));
                std::printf("      -> gpu/draft xray: gpu(L0-23=%.1fms L24-39=%.1fms) | draft(blk=%.1f lm=%.1f sel=%.1f) | misc(flt=%.1f gl=%.1f) | ple(q=%.1f sync=%.1f pend=%.1f fb=%.1f sub=%.1fms wt=%.1fms)\n",
                            adaptive.avg_gpu_l0_23, adaptive.avg_gpu_l24_39,
                            adaptive.avg_draft_blk, adaptive.avg_draft_lm, adaptive.avg_draft_sel,
                            adaptive.avg_misc_flt, adaptive.avg_misc_gl,
                            adaptive.avg_ple_q, adaptive.avg_ple_sync, adaptive.avg_ple_pend, adaptive.avg_ple_fb,
                            adaptive.avg_ple_sub_ms, adaptive.avg_ple_wait_ms);
                {
                    std::printf("      -> per-K tok/s:");
                    for (uint32_t k = 1u; k <= bench_k; ++k) {
                        const double tps_k = (adaptive.k_ms[k] > 0.0) ? ((adaptive.k_emitted[k] * 1000.0) / adaptive.k_ms[k]) : 0.0;
                        std::printf(" K%u=%.1f(%llur)", k, tps_k, static_cast<unsigned long long>(adaptive.k_rounds[k]));
                    }
                    std::printf("\n");
                }
                if (bench_core) return 0;

                const auto ras = measure("adaptive stochastic", bench_prompt, stoch_bench, bench_k, kBenchToks);
                const double as_other = ras.avg_verify_ms - (ras.avg_stage_ms + ras.avg_cpu_moe_ms + ras.avg_lm_sync_ms + ras.avg_mtp_ref_ms);
                std::printf("  [Stoch Adapt+Suf] %.2f tok/s (ms/rnd=%.1f) | accept=%.1f%% | %.2f tok/rnd (avgK=%.2f suf=%.1f%% b2=%llu) | uniq=%.1f hot_L0_23=%.1f%% hot_L24_39=%.1f%% | draft=%.1fms verify=%.1fms (stage_wait=%.1f cpu=%.1f lm=%.1f ref=%.1f oth=%.1f)\n",
                            ras.tok_s, ras.avg_draft_ms + ras.avg_verify_ms,
                            ras.accept_rate, ras.avg_emitted, ras.avg_draft_k, ras.suffix_pct, static_cast<unsigned long long>(ras.tree_b2_hits), ras.avg_uniq_exps, ras.hot_l0_23_pct, ras.hot_l24_39_pct,
                            ras.avg_draft_ms, ras.avg_verify_ms,
                            ras.avg_stage_ms, ras.avg_cpu_moe_ms, ras.avg_lm_sync_ms, ras.avg_mtp_ref_ms, as_other);
                std::printf("      -> overlapping counters: lm_sync=%.1fms rollback=%.1fms ingest=%.1fms ple=%.1fms misc=%.1fms\n",
                            ras.avg_sample_ms, ras.avg_rollback_ms, ras.avg_ingest_ms, ras.avg_ple_ms,
                            std::max(0.0, as_other - ras.avg_ple_ms));
                std::printf("      -> gpu/draft xray: gpu(L0-23=%.1fms L24-39=%.1fms) | draft(blk=%.1f lm=%.1f sel=%.1f) | misc(flt=%.1f gl=%.1f) | ple(q=%.1f sync=%.1f pend=%.1f fb=%.1f sub=%.1fms wt=%.1fms)\n",
                            ras.avg_gpu_l0_23, ras.avg_gpu_l24_39,
                            ras.avg_draft_blk, ras.avg_draft_lm, ras.avg_draft_sel,
                            ras.avg_misc_flt, ras.avg_misc_gl,
                            ras.avg_ple_q, ras.avg_ple_sync, ras.avg_ple_pend, ras.avg_ple_fb,
                            ras.avg_ple_sub_ms, ras.avg_ple_wait_ms);

                // Phase D3: ReflexBandit A/B
                sc.use_reflex_bandit = true;
                model.set_spec_config(sc);

                const auto rbg = measure("bandit greedy", bench_prompt, greedy, bench_k, kBenchToks);
                if (!compare_tokens("verifier vs bandit", reference.tokens, rbg.tokens)) return 2;
                const auto bg = rbg.bandit;
                std::printf("  [ReflexBandit Greedy] %.2f tok/s (%.2fx vs verifier | ms/rnd=%.1f) | accept=%.1f%% | %.2f tok/rnd (avgK=%.2f) | arms=",
                            rbg.tok_s, rbg.tok_s / reference.tok_s, rbg.avg_draft_ms + rbg.avg_verify_ms,
                            rbg.accept_rate, rbg.avg_emitted, rbg.avg_draft_k);
                if (use_dflash2) {
                    std::printf("%llu/%llu/%llu/%llu/%llu/%llu\n",
                                static_cast<unsigned long long>(bg.arm_pulls[0]),
                                static_cast<unsigned long long>(bg.arm_pulls[1]),
                                static_cast<unsigned long long>(bg.arm_pulls[2]),
                                static_cast<unsigned long long>(bg.arm_pulls[3]),
                                static_cast<unsigned long long>(bg.arm_pulls[4]),
                                static_cast<unsigned long long>(bg.arm_pulls[5]));
                } else {
                    std::printf("%llu/%llu/%llu/%llu\n",
                                static_cast<unsigned long long>(bg.arm_pulls[0]),
                                static_cast<unsigned long long>(bg.arm_pulls[1]),
                                static_cast<unsigned long long>(bg.arm_pulls[2]),
                                static_cast<unsigned long long>(bg.arm_pulls[3]));
                }

                const auto rbs = measure("bandit stochastic", bench_prompt, stoch_bench, bench_k, kBenchToks);
                const auto bs = rbs.bandit;
                std::printf("  [ReflexBandit Stoch ] %.2f tok/s (ms/rnd=%.1f) | accept=%.1f%% | %.2f tok/rnd (avgK=%.2f) | arms=",
                            rbs.tok_s, rbs.avg_draft_ms + rbs.avg_verify_ms,
                            rbs.accept_rate, rbs.avg_emitted, rbs.avg_draft_k);
                if (use_dflash2) {
                    std::printf("%llu/%llu/%llu/%llu/%llu/%llu\n",
                                static_cast<unsigned long long>(bs.arm_pulls[0]),
                                static_cast<unsigned long long>(bs.arm_pulls[1]),
                                static_cast<unsigned long long>(bs.arm_pulls[2]),
                                static_cast<unsigned long long>(bs.arm_pulls[3]),
                                static_cast<unsigned long long>(bs.arm_pulls[4]),
                                static_cast<unsigned long long>(bs.arm_pulls[5]));
                } else {
                    std::printf("%llu/%llu/%llu/%llu\n",
                                static_cast<unsigned long long>(bs.arm_pulls[0]),
                                static_cast<unsigned long long>(bs.arm_pulls[1]),
                                static_cast<unsigned long long>(bs.arm_pulls[2]),
                                static_cast<unsigned long long>(bs.arm_pulls[3]));
                }

                const bool bandit_won =
                    ((rbg.tok_s >= adaptive.tok_s * 0.98) && (rbs.tok_s >= ras.tok_s)) ||
                    ((rbg.tok_s + rbs.tok_s) >= (adaptive.tok_s + ras.tok_s));
                sc.use_reflex_bandit = bandit_won;
                model.set_spec_config(sc);
                std::printf("  [Bandit Select] %s (Greedy: %.2f vs %.2f | Stoch: %.2f vs %.2f tok/s)\n",
                            bandit_won ? "ReflexBandit ON" : "Static AdaptK",
                            rbg.tok_s, adaptive.tok_s, rbs.tok_s, ras.tok_s);

                model.set_turbo_tail_skip(true);
                const auto rt = measure("turbo greedy", bench_prompt, greedy, bench_k, kBenchToks);
                model.set_turbo_tail_skip(false);
                const double t_other = rt.avg_verify_ms - (rt.avg_stage_ms + rt.avg_cpu_moe_ms + rt.avg_lm_sync_ms + rt.avg_mtp_ref_ms);
                std::printf("  [Turbo TailSkip-M1] %.2f tok/s (ms/rnd=%.1f) | accept=%.1f%% | %.2f tok/rnd (avgK=%.2f suf=%.1f%%) | uniq=%.1f | draft=%.1fms verify=%.1fms (stage_wait=%.1f cpu=%.1f lm=%.1f ref=%.1f oth=%.1f)\n",
                            rt.tok_s, rt.avg_draft_ms + rt.avg_verify_ms,
                            rt.accept_rate, rt.avg_emitted, rt.avg_draft_k, rt.suffix_pct, rt.avg_uniq_exps,
                            rt.avg_draft_ms, rt.avg_verify_ms,
                            rt.avg_stage_ms, rt.avg_cpu_moe_ms, rt.avg_lm_sync_ms, rt.avg_mtp_ref_ms, t_other);

                const std::string edit_prompt =
                    "Refactor this C++ struct cleanly by adding a `void clear()` method, keeping all existing methods and names unchanged:\n"
                    "```cpp\n"
                    "struct RingBuffer {\n"
                    "    std::vector<float> data;\n"
                    "    size_t head = 0;\n"
                    "    size_t tail = 0;\n"
                    "    size_t count = 0;\n"
                    "    explicit RingBuffer(size_t cap) : data(cap, 0.0f) {}\n"
                    "    bool empty() const { return count == 0; }\n"
                    "    bool full() const { return count == data.size(); }\n"
                    "    void push(float v) {\n"
                    "        if (full()) return;\n"
                    "        data[tail] = v;\n"
                    "        tail = (tail + 1) % data.size();\n"
                    "        ++count;\n"
                    "    }\n"
                    "    float pop() {\n"
                    "        if (empty()) return 0.0f;\n"
                    "        float v = data[head];\n"
                    "        head = (head + 1) % data.size();\n"
                    "        --count;\n"
                    "        return v;\n"
                    "    }\n"
                    "};\n"
                    "```";
                const auto rce = measure("code edit", edit_prompt, greedy, bench_k, 120u);
                std::printf("  [CodeEdit Adapt+Suf] %.2f tok/s | accept=%.1f%% | %.2f tok/rnd (avgK=%.2f suf=%.1f%%) | draft=%.1fms verify=%.1fms\n",
                            rce.tok_s, rce.accept_rate, rce.avg_emitted, rce.avg_draft_k, rce.suffix_pct,
                            rce.avg_draft_ms, rce.avg_verify_ms);

                // Phase E2.4.3: Complete Greedy + Stoch + Chat A/B (Static Adapt+Suf vs ReflexBandit)
                {
                    const auto prev_sc = model.spec_config();
                    auto cs_sc = prev_sc;

                    cs_sc.use_reflex_bandit = false;
                    model.set_spec_config(cs_sc);
                    const auto rcs_ad = measure("chat adaptive", "Hello! Introduce yourself rudely", stoch_bench, bench_k, 120u);
                    std::printf("  [ChatStoch Adapt+Suf] %.2f tok/s | accept=%.1f%% | %.2f tok/rnd (avgK=%.2f suf=%.1f%% b2=%llu) | draft=%.1fms verify=%.1fms\n",
                                rcs_ad.tok_s, rcs_ad.accept_rate, rcs_ad.avg_emitted, rcs_ad.avg_draft_k, rcs_ad.suffix_pct, static_cast<unsigned long long>(rcs_ad.tree_b2_hits),
                                rcs_ad.avg_draft_ms, rcs_ad.avg_verify_ms);

                    cs_sc.use_reflex_bandit = true;
                    model.set_spec_config(cs_sc);
                    const auto rcs = measure("chat bandit", "Hello! Introduce yourself rudely", stoch_bench, bench_k, 120u);
                    const auto csb = rcs.bandit;
                    std::printf("  [ChatStoch Bandit   ] %.2f tok/s | accept=%.1f%% | %.2f tok/rnd (avgK=%.2f b2=%llu) | arms=",
                                rcs.tok_s, rcs.accept_rate, rcs.avg_emitted, rcs.avg_draft_k, static_cast<unsigned long long>(rcs.tree_b2_hits));
                    if (use_dflash2) {
                        std::printf("%llu/%llu/%llu/%llu/%llu/%llu\n",
                                    static_cast<unsigned long long>(csb.arm_pulls[0]),
                                    static_cast<unsigned long long>(csb.arm_pulls[1]),
                                    static_cast<unsigned long long>(csb.arm_pulls[2]),
                                    static_cast<unsigned long long>(csb.arm_pulls[3]),
                                    static_cast<unsigned long long>(csb.arm_pulls[4]),
                                    static_cast<unsigned long long>(csb.arm_pulls[5]));
                    } else {
                        std::printf("%llu/%llu/%llu/%llu\n",
                                    static_cast<unsigned long long>(csb.arm_pulls[0]),
                                    static_cast<unsigned long long>(csb.arm_pulls[1]),
                                    static_cast<unsigned long long>(csb.arm_pulls[2]),
                                    static_cast<unsigned long long>(csb.arm_pulls[3]));
                    }

                    const double bandit_avg = (rbg.tok_s + rbs.tok_s + rcs.tok_s) / 3.0;
                    const double adapt_avg  = (adaptive.tok_s + ras.tok_s + rcs_ad.tok_s) / 3.0;
                    const bool   final_bandit = (bandit_avg >= adapt_avg);
                    auto final_sc = prev_sc;
                    final_sc.use_reflex_bandit = final_bandit;
                    model.set_spec_config(final_sc);
                    std::printf("  [Bandit Select] %s (3-way avg: Bandit=%.2f vs Adapt+Suf=%.2f tok/s | Chat: %.2f vs %.2f)\n",
                                final_bandit ? "ReflexBandit ON" : "Static Adapt+Suf",
                                bandit_avg, adapt_avg, rcs.tok_s, rcs_ad.tok_s);

                    // Strike E5.1: Cost-gated 2-Branch Tree A/B
                    model.set_tree_spec_enabled(false);
                    const auto r_toff = measure("tree off", "Hello! Introduce yourself rudely", stoch_bench, bench_k, 120u);
                    model.set_tree_spec_enabled(true);
                    const auto r_ton = measure("tree on", "Hello! Introduce yourself rudely", stoch_bench, bench_k, 120u);
                    std::printf("  [ChatStoch Tree OFF] %.2f tok/s | accept=%.1f%% | %.2f tok/rnd (avgK=%.2f)\n",
                                r_toff.tok_s, r_toff.accept_rate, r_toff.avg_emitted, r_toff.avg_draft_k);
                    std::printf("  [ChatStoch Tree ON ] %.2f tok/s | accept=%.1f%% | %.2f tok/rnd (avgK=%.2f b2=%llu)\n",
                                r_ton.tok_s, r_ton.accept_rate, r_ton.avg_emitted, r_ton.avg_draft_k,
                                static_cast<unsigned long long>(r_ton.tree_b2_hits));

                    model.set_tree_spec_enabled(r_ton.tok_s >= r_toff.tok_s);

                    // Strike E5.1: Worker spin-wait A/B (0 / 600 / 2000 us)
                    auto sp_sc = final_sc;
                    sp_sc.use_reflex_bandit = false;
                    model.set_spec_config(sp_sc);
                    const uint32_t spin_cands[3] = { 0u, 600u, 2000u };
                    uint32_t best_spin = spin_us;
                    double   best_spin_tps = 0.0;
                    std::printf("  [Spin A/B (greedy)]\n");
                    for (uint32_t su : spin_cands) {
                        model.set_pool_spin_us(su);
                        const auto rs = measure("spin", bench_prompt, greedy, bench_k, 80u);

                        if (rs.tok_s > best_spin_tps) {
                            best_spin_tps = rs.tok_s;
                            best_spin     = su;
                        }
                    }
                    model.set_pool_spin_us(spin_explicit ? spin_us : best_spin);
                    model.set_spec_config(final_sc);
                    std::printf("  [Spin] active=%uus%s\n", model.pool_spin_us(), spin_explicit ? " (CLI)" : "");
                }
            }

            if (run_bench) model.seed_sampling(bench_seed);
            std::printf("\n[Engine] Interactive chat ready | drafter=%s | %s K<=%u | ctx=%u | spin=%uus | hot=%u%s | type /help for commands\n",
                        use_dflash2 ? "DFlash2" : "MTP",
                        model.spec_config().use_reflex_bandit ? "ReflexBandit" : "Adapt+Suf",
                        best_k, model.config().max_seq_len, model.pool_spin_us(),
                        model.static_hot_expert_count(),
                        run_bench ? "" : " (fast-boot; pass --bench for full suite)");

            if (run_serve) {
                if (model.drafter_available()) {
                    (void)model.calibrate_verify_cost();
                }
                qwen4::HttpServerConfig scfg{};
                scfg.host           = serve_host;
                scfg.port           = serve_port;
                scfg.cors_origin    = cors_origin;
                scfg.default_max_k  = best_k;
                scfg.hot_budget_mib = hot_budget_mib;
                scfg.hot_min_free   = use_dflash2 ? 1120u : 940u;
                scfg.hot_freq_path  = hot_freq_path;
                scfg.think_open_id  = think_open_id;
                scfg.think_close_id = think_close_id;
                scfg.im_end_id      = im_end_id;
                scfg.nl2_ids        = nl2_ids;
                scfg.stop_tokens    = stop_tokens;
                scfg.use_dflash2    = use_dflash2;

                qwen4::HttpServer server(model, tokenizer, std::move(scfg));
                return server.run() ? 0 : 1;
            }

            EffortLevel cur_effort             = EffortLevel::High;
            uint32_t    chat_pos               = 0u;
            uint32_t    chat_max_tok           = 2048u;
            int32_t     pending_turn_end_tok   = -1;
            bool        pending_unclosed_think = false;
            qwen4::SamplerParams chat_sampler{};
            chat_sampler.temperature = 0.6f;
            chat_sampler.top_k       = 20;
            chat_sampler.top_p       = 0.95f;

            std::string raw_line;
            for (;;) {
                std::printf("\nUser> ");
                std::fflush(stdout);
                if (!std::getline(std::cin, raw_line)) break;
                const std::string line = trim_ws(raw_line);
                if (line.empty()) continue;
                if (line == "exit" || line == "quit") break;

                if (line.front() == '/') {
                    if (line == "/help") {
                        std::printf("[Commands] /effort [off|low|high] | /kv [fp16|k8v4] | /ctx <8192|16384|32768|65536|131072> | /maxtok <N> | /bandit | /tree | /turbo | /clear (/reset) | /stats | /savehot | exit | quit\n");
                    } else if (line == "/ctx") {
                        std::printf("[Context] Current: %u / %u (%s, %.1f MiB | use /ctx 8192|16384|32768|65536|131072)\n",
                                    chat_pos, model.max_seq_len(),
                                    model.is_k8v4_kv() ? "k8v4" : "fp16",
                                    model.qsa_kv_vram_mib());
                    } else if (line.rfind("/ctx ", 0) == 0) {
                        const long val = std::strtol(line.c_str() + 5, nullptr, 10);
                        uint32_t new_ctx = static_cast<uint32_t>(std::clamp<long>(val, 2048L, 131072L));
                        new_ctx = (new_ctx / 256u) * 256u;
                        bool want_k8 = model.is_k8v4_kv();
                        if (new_ctx > 32768u && !want_k8) {
                            want_k8 = true;
                            std::printf("[Context] %u exceeds 32K FP16 limit -> auto-switching to k8v4\n", new_ctx);
                        }
                        const uint32_t sw_min_free = use_dflash2 ? 1120u : 940u;
                        std::string err_msg;
                        if (model.reconfigure_kv(new_ctx, want_k8, hot_budget_mib, sw_min_free, &err_msg)) {
                            chat_pos               = 0u;
                            pending_turn_end_tok   = -1;
                            pending_unclosed_think = false;
                        } else {
                            std::printf("[Context] Failed: %s\n", err_msg.c_str());
                        }
                    } else if (line == "/kv") {
                        std::printf("[QSA KV] Current format: %s (%.1f MiB | use /kv fp16 or /kv k8v4)\n",
                                    model.is_k8v4_kv() ? "k8v4" : "fp16", model.qsa_kv_vram_mib());
                    } else if (line == "/kv fp16" || line == "/kv k8v4") {
                        const bool want_k8v4 = (line == "/kv k8v4");
                        const uint32_t sw_min_free = use_dflash2 ? 1120u : 940u;
                        model.set_kv_format(want_k8v4, hot_budget_mib, sw_min_free);
                        chat_pos               = 0u;
                        pending_turn_end_tok   = -1;
                        pending_unclosed_think = false;
                    } else if (line == "/bandit") {
                        auto cur_sc = model.spec_config();
                        cur_sc.use_reflex_bandit = !cur_sc.use_reflex_bandit;
                        model.set_spec_config(cur_sc);
                        model.reset_reflex_bandit();
                        std::printf("[Bandit] ReflexBandit online tok/s controller: %s (state reset)\n",
                                    cur_sc.use_reflex_bandit ? "ON" : "OFF");
                    } else if (line == "/maxtok") {
                        std::printf("[MaxTok] Current: %u (use /maxtok <64..8192>)\n", chat_max_tok);
                    } else if (line.rfind("/maxtok ", 0) == 0) {
                        const long val = std::strtol(line.c_str() + 8, nullptr, 10);
                        chat_max_tok = static_cast<uint32_t>(std::clamp<long>(val, 64L, 8192L));
                        std::printf("[MaxTok] Set to %u\n", chat_max_tok);
                    } else if (line == "/effort") {
                        std::printf("[Effort] Current: %s (use /effort off|low|high)\n", effort_name(cur_effort));
                    } else if (line == "/effort off") {
                        cur_effort = EffortLevel::Off;
                        std::printf("[Effort] Set to OFF (pre-closes <think>\\n\\n</think>\\n\\n)\n");
                    } else if (line == "/effort low") {
                        cur_effort = EffortLevel::Low;
                        std::printf("[Effort] Set to LOW (192-token thinking budget + auto-close)\n");
                    } else if (line == "/effort high" || line == "/effort on") {
                        cur_effort = EffortLevel::High;
                        std::printf("[Effort] Set to HIGH (full reasoning)\n");
                    } else if (line == "/tree") {
                        model.set_tree_spec_enabled(!model.tree_spec_enabled());
                        std::printf("[Tree] Lossless 2-branch T>0 speculative tree: %s\n", model.tree_spec_enabled() ? "ON" : "OFF");
                    } else if (line == "/turbo") {
                        model.set_turbo_tail_skip(!model.turbo_tail_skip());
                        std::printf("[Turbo] Cold rank-7 m=1 tail-skip: %s\n", model.turbo_tail_skip() ? "ON" : "OFF");
                    } else if (line == "/clear" || line == "/reset") {
                        model.reset_state();
                        chat_pos               = 0u;
                        pending_turn_end_tok   = -1;
                        pending_unclosed_think = false;
                        std::printf("[Chat] Conversation cleared (ctx=0)\n");
                    } else if (line == "/stats") {
                        size_t vf = 0, vt = 0;
                        cudaMemGetInfo(&vf, &vt);
                        const auto ps = model.ple_cache_stats();
                        const uint64_t ple_tot = ps.hits + ps.misses;
                        const double ple_pct = ple_tot > 0u ? (100.0 * ps.hits / ple_tot) : 0.0;
                        std::printf("[Stats] drafter=%s | kv=%s(%.1fMiB) | VRAM free=%.2f/%.2f GiB | HotCache=%u exps | ctx=%u/%u | maxtok=%u | PLE(%s)=%.1f%% (%llu/%llu, cap=%zu) | effort=%s | bandit=%s | tree=%s | turbo=%s | spin=%uus",
                                    use_dflash2 ? "DFlash2" : "MTP",
                                    model.is_k8v4_kv() ? "k8v4" : "fp16", model.qsa_kv_vram_mib(),
                                    vf / GiB, vt / GiB, model.static_hot_expert_count(),
                                    chat_pos, model.config().max_seq_len, chat_max_tok,
                                    ps.direct_io ? "direct" : "mmap", ple_pct,
                                    static_cast<unsigned long long>(ps.hits),
                                    static_cast<unsigned long long>(ple_tot),
                                    ps.capacity_rows,
                                    effort_name(cur_effort),
                                    model.spec_config().use_reflex_bandit ? "ON" : "OFF",
                                    model.tree_spec_enabled() ? "ON" : "OFF",
                                    model.turbo_tail_skip() ? "ON" : "OFF",
                                    model.pool_spin_us());
                        if (model.spec_config().use_reflex_bandit) {
                            const auto& rb = model.reflex_bandit();
                            if (use_dflash2) {
                                std::printf(" | arms=%llu/%llu/%llu/%llu/%llu/%llu ema=%.0f%%",
                                            static_cast<unsigned long long>(rb.arm_pulls[0]),
                                            static_cast<unsigned long long>(rb.arm_pulls[1]),
                                            static_cast<unsigned long long>(rb.arm_pulls[2]),
                                            static_cast<unsigned long long>(rb.arm_pulls[3]),
                                            static_cast<unsigned long long>(rb.arm_pulls[4]),
                                            static_cast<unsigned long long>(rb.arm_pulls[5]),
                                            rb.accept_ema * 100.0f);
                            } else {
                                std::printf(" | arms=%llu/%llu/%llu/%llu ema=%.0f%%",
                                            static_cast<unsigned long long>(rb.arm_pulls[0]),
                                            static_cast<unsigned long long>(rb.arm_pulls[1]),
                                            static_cast<unsigned long long>(rb.arm_pulls[2]),
                                            static_cast<unsigned long long>(rb.arm_pulls[3]),
                                            rb.accept_ema * 100.0f);
                            }
                        }
                        std::printf("\n");
                    } else if (line == "/savehot") {
                        const bool ok = model.save_hot_freq_file(hot_freq_path);
                        std::printf("[HotCache] %s '%s'\n", ok ? "Saved" : "Failed to save", hot_freq_path.c_str());
                        if (ok) {
                            const uint32_t save_min_free = use_dflash2 ? 1120u : 940u;
                            model.build_static_iq3s_hot_cache(hot_budget_mib, save_min_free);
                        }
                    } else {
                        std::printf("[Unknown command] Type /help for commands.\n");
                    }
                    continue;
                }

                run_chat_turn(
                    model, tokenizer, line, chat_sampler, best_k, chat_max_tok,
                    cur_effort, im_end_id, think_open_id, think_close_id,
                    nl2_ids, stop_tokens, chat_pos, pending_turn_end_tok,
                    pending_unclosed_think
                );
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[Fatal] %s\n", e.what());
        return 1;
    }
}
