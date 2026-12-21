# Qwen4-35B-A3B Custom C++20 / CUDA Inference Engine

A custom hybrid **CPU + GPU + NVMe** inference engine built from scratch in **C++20, CUDA (`sm_89`), and x86 AVX2** to push raw token-generation throughput for **Qwen4-35B-A3B (`qwen4exp`, 256-expert MoE)** on a constrained **6 GB VRAM Windows laptop** (RTX 4050 Laptop + Ryzen 7 7435HS).

Reaches **30.28 tok/s** greedy (**27.49 tok/s** stochastic `T=0.6`) on a 28.75 GiB `UD-Q3_K_XL` 35B MoE model while keeping **1.62 / 6.00 GiB VRAM free**.

---

## Architecture Support (`qwen4exp`)

Implements the full 41-layer `qwen4exp` forward pass with custom CUDA and AVX2 kernels:

- **Hybrid Attention Backbone (40 Layers):** 30 **Gated DeltaNet** recurrent layers (`16` Q/K heads tiled onto `32` V heads, causal `conv1d`, `sigmoid(z)` output gating) interleaved with 10 **Qwen Sparse Attention (QSA)** layers (`16` Q heads, `2` KV heads, interleaved partial RoPE on dim 64, FP16 KV cache).
- **4-Stream Hyper-Connections:** Per-stream grouped RMSNorm (`4 × 2048`), low-rank (`256`) SiLU bottleneck, gated pre-mix, and learned post-scatter injection (`down=0.25, mix=0.25, inject=0.25`).
- **256-Expert MoE (Top-8 Active + Shared Expert):** Split-compute execution where GPU runs the dense shared expert concurrently with 8 physical Ryzen cores running cold routed experts (`IQ3_S`, `IQ4_XS`, `Q4_K` × dynamic `Q8_K` activations).
- **Layer-1 NVMe Per-Layer Embeddings (PLE):** 10.73 GiB 3-gram `IQ4_NL` embedding table streamed directly from NVMe via Windows `mmap` + async `PrefetchVirtualMemory` ahead of Layer 1, with sqrt-signed Engram gating and dilated causal `conv1d`.
- **Native Layer-40 Multi-Token Prediction (MTP):** Full GPU-resident `blk.40` (`Q4_K`) draft head with lossless speculative verification and exact DeltaNet + PLE rollback snapshots.

---

## 3-Tier Memory Hierarchy

Designed specifically to fit a 28.75 GiB model onto a 6 GB GPU without hitting Windows WDDM VRAM eviction or locking out system RAM:

```text
+-------------------------------------------------------------------------+
| Tier 1 — RTX 4050 VRAM (2.99 GiB used | 1.62 / 6.00 GiB free)           |
|   791 tensors: Embeddings (IQ4_NL), 30 DeltaNet + 10 QSA projections    |
|   (Q8_0), Hyper-Connections, Shared Experts, Q6_K LM Head (417 MB),     |
|   and full Layer-40 MTP Head + Q4_K Experts (432 MB)                    |
+-------------------------------------------------------------------------+
| Tier 2 — System DDR5 RAM (15.03 GiB | Read-only Windows mmap)           |
|   120 tensors: Backbone Routed MoE Experts                              |
|   blk.0..23: IQ3_S (gate/up) + Q4_K (down) | blk.24..39: IQ4_XS + Q4_K  |
+-------------------------------------------------------------------------+
| Tier 3 — NVMe SSD (10.73 GiB | mmap + async PrefetchVirtualMemory)      |
|   1 tensor: per_layer_token_embd.weight (IQ4_NL, 160M rows)             |
+-------------------------------------------------------------------------+
```

---

## Hardware Roofline & Benchmarks

**Test System:** Windows 11 x64 | AMD Ryzen 7 7435HS (8 physical cores, AVX2/FMA/F16C) | NVIDIA RTX 4050 Laptop GPU (6 GB GDDR6, `sm_89`, WDDM) | Model: `Qwen4-35B-A3B-UD-Q3_K_XL` (2-shard GGUF).

### Measured Hardware Roofline (System 0 Probe)
| Subsystem | Measured Bandwidth | Per-Round Data (`K=2`) | Physics Floor |
| :--- | :---: | :---: | :---: |
| **RTX 4050 VRAM (`int4` read)** | **186.5 GB/s** (97% of 192 GB/s spec) | `2.39 GB` Tier-1 backbone | `12.8 ms` |
| **Ryzen 7 DDR5 (`mmap` 8-core)** | **43.5 GB/s** | `1.05 GB` (`16.6` uniq exp/layer) | `24.1 ms` |
| **Theoretical Bandwidth Ceiling** | — | `2.69 tok/round` | **72.9 tok/s** |

### Speculative Decode Performance (160 Tokens, C++ Binary Search Prompt)
| Configuration | Throughput | Speedup | Accept Rate | Tok / Round | `draft` | `gpu_wait` | `cpu` (MoE) | `lm` + `mtp_ref` | `other` (WDDM) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (`K=0`, warm) | `18.61 tok/s` | `1.00×` | — | `1.00` | — | — | — | — | — |
| MTP `K=1` (Greedy) | `25.40 tok/s` | `1.36×` | `81.8%` | `1.81` | `3.8 ms` | `10.9 ms` | `41.5 ms` | `4.9 ms` | `15.1 ms` |
| **MTP `K=2` (Greedy)** | **`30.28 tok/s`** | **`2.04×`** *(cold base)* | **`75.8%`** | **`2.48`** | **`6.7 ms`** | **`9.0 ms`** | **`44.5 ms`** | **`5.2 ms`** | **`16.6 ms`** |
| MTP `K=3` (Greedy) | `27.52 tok/s` | `1.85×` | `58.6%` | `2.74` | `9.9 ms` | `8.6 ms` | `54.5 ms` | `6.1 ms` | `20.6 ms` |
| Stoch `T=0.6` (`K=2`, unthrottled) | `27.49 tok/s` | `1.48×` | `84.7%` | `2.69` | `7.3 ms` | `19.4 ms`* | `49.7 ms`* | `6.7 ms`* | `15.0 ms`* |

*\*Pre-System 1A/1B stochastic run prior to laptop PL2→PL1 sustained thermal throttle.*

### Correctness Verification
- **Perplexity (`qwen4exp` verification):** `4.1476` (Interleaved RoPE vs. `4.4050` NeoX).
- **MTP Oracle (151 steps on C++ code):** `84.8%` Top-1 / `98.0%` Top-5 agreement vs. 40-layer backbone.
- **Kernel Self-Tests:** GPU Top-64 logits (`0` mismatches over `248,320` vocab), CUDA `IQ3_S`/`IQ4_XS` (`max_err < 3e-8`), CPU AVX2 multi-token MoE (`max_err < 5e-10`).

---

## Key Optimizations & Engineering Lessons

### What Worked
1. **Register-Resident Multi-Token DeltaNet (`deltanet_recurrence_batch_kernel`):** Keeps the `32 × 128 × 128` recurrent state `S` pinned in registers (`64` floats/thread across 256 threads/block), stepping through all `N` speculative tokens and writing rollback snapshots directly from registers. Cuts DeltaNet VRAM traffic by **~4.4×** (`1.32 GB → 300 MB/round`).
2. **Vectorized GPU Matvec (`Q8_0`, `Q4_K`, `Q6_K`) + Fused 8-Expert MTP:** Upgraded `Q8_0` to 4 sub-warps/warp with `float4` activation loads and collapsed 32 sequential `blk.40` MTP MoE launches into 2 grid-parallel launches—cutting `gpu_wait` from `19.2 ms → 8.6–9.0 ms`.
3. **Zero-Copy Mapped Staging & Fused Batch Elementwise Kernels:** Replaced `160` per-round `cudaMemcpyAsync` calls and ~1,000 per-token elementwise launches with mapped host-device staging (`cudaHostAllocMapped`) and 2D-grid batched Hyper-Connection kernels.
4. **Hybrid Register-Pinned Multi-Token AVX2 MoE:** Uses `ggml`'s tuned `vec_dot` for unshared experts (`m=1`) and custom `if constexpr` register-pinned AVX2 kernels (`m=2..4`) that unpack `IQ3_S`/`IQ4_XS`/`Q4_K` weight blocks once per shared expert, paired with sequential Gate→Up L1 tiling to cut TLB thrashing (`blk.0 iq3_s`: `963 µs → 691 µs`).
5. **GPU Top-K Sampler & Chunked Prefill:** Computes Top-64 logits on GPU (transferring `512 B` instead of `~1 MB` logits per step).

### Hardware Cliffs & Post-Mortem Lessons
- **Windows WDDM 6 GB Spillover Cliff:** Allocating a `900 MiB` VRAM hot-expert cache dropped free VRAM from `1.62 GiB → 0.57 GiB`, crossing WDDM's ~90% eviction threshold and adding a silent **+23 ms/round** PCIe paging penalty across *all* kernels. Disabling the dynamic VRAM cache immediately reclaimed speed and headroom.
- **Zen 3+ Store-to-Load Forwarding Stall:** Packing `IQ3_S` grid lookups via a stack array `uint32_t g[8]` + `_mm256_load_si256` caused ~15-cycle forwarding stalls 64 times per row. Switching to register-only 64-bit packing (`_mm_cvtsi64_si128` / `_mm_insert_epi64`) eliminated the stall.
- **Spin-Wait TDP Starvation on Laptops:** Spinning 7 physical cores for `250k` iterations across GPU attention stole shared CPU+GPU TDP budget and starved the WDDM driver thread. Keeping a short spin (`4k` iterations) with lock-free intra-layer spin barriers fixed it.
- **FP32 Non-Associativity in MoE Verification:** Summing a token's Top-8 experts in unique-discovery order instead of router `k=0..7` order caused a 1-ULP drift that flipped near-tied greedy argmax tokens around step ~52–68. Deterministic router-order reduction fixed bit-exact verification.

---

## Attribution: Custom Code vs. `ggml`

- **Custom (from scratch):** 3-tier split-shard loader (`tier_loader`), Windows NVMe `PrefetchVirtualMemory` prefetcher (`ngram_prefetch`), physical-core-pinned thread pool (`cpu_pool`), all CUDA kernels (`gpu_kernels.cu`, `moe_kernels.cu` — `Q8_0`/`Q4_K`/`Q6_K`/`IQ3_S`/`IQ4_XS`/`IQ4_NL` matvecs, DeltaNet, QSA, Hyper-Connections, PLE, GPU Top-K, fused MTP MoE), multi-token AVX2 MoE kernels, BPE tokenizer, and speculative decode/rollback engine (`qwen4_model`).
- **Using `ggml` (static link):** GGUF file/metadata parsing (`gguf_*`), quantization trait tables (`ggml_get_type_traits*`), and single-token (`m=1`) CPU `vec_dot` baseline.

---

## Project Structure

```text
qwen4-engine/
├── CMakeLists.txt
├── include/
│   ├── cpu_pool.hpp            # Physical-core pinned thread pool + spin barriers
│   ├── gpu_ops.hpp             # CUDA kernel declarations
│   ├── moe_dispatcher.hpp      # Zero-copy mapped staging + hybrid AVX2 MoE dispatcher
│   ├── ngram_prefetch.hpp      # Async Win32 PrefetchVirtualMemory for Tier-3 PLE
│   ├── qwen4_model.hpp         # 40-layer backbone + Layer-40 MTP + snapshot rollback
│   ├── tier_loader.hpp         # Split-shard GGUF 3-tier loader (VRAM / RAM mmap / NVMe)
│   ├── tokenizer.hpp           # GGUF BPE tokenizer & Qwen4 chat template
│   └── vram_expert_cache.hpp   # Optional LFU VRAM hot-expert arena
└── src/
    ├── cpu_pool.cpp
    ├── gpu_kernels.cu          # Core CUDA matvecs, DeltaNet, QSA, PLE, HC, Top-K
    ├── main.cpp                # Roofline probe, self-tests, benchmarks, interactive CLI
    ├── moe_dispatcher.cpp      # Hybrid ggml + register-pinned multi-token AVX2 MoE
    ├── moe_kernels.cu          # Fused batch HC/stage/scatter, MTP MoE, batch DeltaNet
    ├── qwen4_model.cpp         # Forward pass, chunked prefill, speculative decode
    ├── tier_loader.cpp
    ├── tokenizer.cpp
    └── vram_expert_cache.cpp
```

---

## Build & Run (Windows 11)

### Prerequisites
- Windows 11 (x64)
- Visual Studio 2022/2026 (MSVC C++20)
- CUDA Toolkit 12.x+ (configured for `sm_89` in `CMakeLists.txt`; adjust `CMAKE_CUDA_ARCHITECTURES` for other GPUs)
- CMake 3.24+ and Git (for fetching `ggml` via `FetchContent`)
- `Qwen4-35B-A3B-UD-Q3_K_XL` split GGUF shards

### Compile
```cmd
cmake -S . -B build -A x64 -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build --config Release --parallel 8
```

### Run
Pass the path to shard 1 of the GGUF model (shard 2 is auto-discovered in the same directory):
```cmd
.\build\Release\qwen4_test.exe "D:\path\to\Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"
```

---

## Roadmap

- [ ] **System 1C — Per-Layer CUDA Graphs:** Collapse ~1,250 WDDM kernel launches/round → ~195 graph launches (`other: 16.6 ms → ~3–4 ms`, targeting **36–40+ tok/s**).
- [ ] **System 3 — Confidence-Gated Adaptive Speculation (`K=1..5`) + Suffix Lookup:** Dynamic draft stopping based on MTP probability + zero-cost 4-gram suffix drafts for code.
- [ ] **Hardware Profiling & Baseline Comparison:** Nsight Compute (`ncu`) / Nsight Systems (`nsys`) roofline captures and apples-to-apples benchmark vs. `llama.cpp`.
- [ ] **Cross-Platform Linux Port:** POSIX `mmap` + `MADV_HUGEPAGE` (2 MB THP) + `pthread_setaffinity_np` to eliminate WDDM overhead and unlock full 6 GB VRAM utilization.