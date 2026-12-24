# Qwen4-Engine (`Qwen4-35B-A3B` on 6 GB VRAM)

A custom, from-scratch **C++20 / CUDA / AVX2 / Direct-Win32-NVMe** speculative inference engine engineered to run **Qwen4-35B-A3B (`UD-Q3_K_XL`, \~28.3 GiB total weights)** at **`41–55+ tok/s`** on a **6 GB VRAM Windows 11 laptop** — **`2.3×–4.2×` faster than `llama.cpp`** on the exact same hardware and GGUF files, verified by **15/15 startup self-tests**, and shipped with a zero-Python **OpenAI-compatible HTTP/SSE server + embedded dark-mode Web Chat UI**.

## Highlights

* **3-Tier Heterogeneous Memory Engine:** Streams a 35B MoE model across **Tier-1 VRAM** (`2.54 GiB` backbone + `294 MiB` DFlash2 + `728–829 MiB` static HotCache), **Tier-2 DDR5 RAM** (`15.03 GiB` read-only `mmap` MoE experts, with opt-in `--large-pages` 2 MiB `MEM_LARGE_PAGES`), and **Tier-3 Direct NVMe** (`10.73 GiB` PLE table via `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` async I/O + `256 MiB` 8-way LRU cache) while holding **`0.84–0.96 GiB` free VRAM** safely above the Windows WDDM cliff.

* **Exact Speculative Verification (`15/15 PASS`):** Uses **RadixArk DFlash2 (`Q8_0`, causal `B=6`, `~2.4 ms`)**, **2-stage GPU Top-K sparse verification** (`max_err = 0.00e+00`), **1-slot DeltaNet replay rollback** (`71.0 MiB`, `max_err = 0.00e+00`), **online `ReflexBandit` + `c_W`-calibrated drafting**, and an **exact 2-branch `T > 0` speculative tree** (`b1 = 0.00e+00`, `b2 = 0.00e+00`, `dist = 0.00e+00`).

* **Ada `sm_89` Kernel & Scheduling Tuning:** 16B-aligned `Q8_0` SoA with inline `Q8_1` `__dp4a` (**`203–219 GB/s`** at `N=4`, `-44%` latency at `N=6`), Basalt-Ada style `hc_fused` (`0.00e+00` error), vectorized `Q6_K` LM head (`179–184 GB/s`), deterministic `rowtiled` AVX2 MoE, and phase-aware worker spin (`2000 µs` in-loop + idle parking between rounds).

* **Single-Binary OpenAI API + Embedded Web Chat UI (`--serve`):** Native C++20 HTTP/SSE server (`cpp-httplib` + `nlohmann/json`) with automatic **multi-turn KV/DeltaNet prefix survival**, live **`FP16 ↔ k8v4`** KV switching, live **`8K–128K` Context Window slider** with automatic 6 GB VRAM protection, strict prompt-length validation, loopback-only CORS by default, collapsible `<think>` drawers, and a real-time `tok/s` HUD.

## Head-to-Head vs. `llama.cpp` (Same Laptop, Same `UD-Q3_K_XL` GGUF)

Measured on **Windows 11 x64 · RTX 4050 Laptop (6 GB VRAM) · Ryzen 7 7435HS · 24 GB DDR5** with default `--kv fp16`:

| Workload (`T = 0.6`, `FP16 KV`) | **`llama.cpp`** | **`qwen4-engine` (`v1.7`)** | Speedup | 
| ----- | ----- | ----- | ----- | 
| **Chat Greeting (`"Hello!"`)** | `~13 tok/s` | **`48.25 – 55.07 tok/s`** | **`3.7× – 4.2×` faster** | 
| **C++ Coding (`"Binary search in cpp only code"`)** | `~18 tok/s` | **`41.36 – 43.15 tok/s`** *(sustained 455–1,516 tok)* | **`2.3× – 2.4×` faster** | 
| **Non-Speculative Baseline (`K=0`)** | `~13–18 tok/s` | **`19.3 – 20.3 tok/s`** | **`1.1× – 1.5×`** *(without drafting)* | 

## Hardware Testbed & Roofline

| Component | Specification | Measured Bandwidth / Floor | 
| ----- | ----- | ----- | 
| **OS** | Windows 11 x64 (WDDM) | `~0.85 GiB` safe free-VRAM floor | 
| **GPU** | NVIDIA RTX 4050 Laptop (6 GB GDDR6, Ada `sm_89`) | **`175–186.7 GB/s`** VRAM · `Q8_0` SoA `__dp4a` **`203–219 GB/s`** (`N=4`) · `Q6_K` **`179–184 GB/s`** (`N=1`) | 
| **CPU / RAM** | AMD Ryzen 7 7435HS (8C/16T) · 24 GB DDR5 | **`43.0–45.1 GB/s`** DDR5 `mmap` · `23.2–24.3 ms` MoE floor | 
| **Storage** | Gen4 NVMe SSD | Direct Win32 async `OVERLAPPED` PLE (`0` sync fallbacks) | 
| **Model** | `Qwen4-35B-A3B-UD-Q3_K_XL` (40L: 30 DeltaNet + 10 QSA, 256E top-8) | `2.54 GiB` VRAM + `15.03 GiB` RAM + `10.73 GiB` NVMe | 
| **Drafter** | RadixArk `DFlash2` (`Q8_0`, 5-layer SWA-2048, 33K indexed `Q6_K` head) | `294.02 MiB` VRAM · `~2.35–2.57 ms` block / `~3.45–4.2 ms` total draft | 

## Full Benchmark Suite (`--ctx 8192`, Windows 11, 6 GB RTX 4050)

All numbers below are measured with `qwen4_test.exe --bench` and live interactive chat (`T = 0.6`, `top_p = 0.95`, `top_k = 20`). Default mode uses **`--kv fp16`**; **`--kv k8v4`** and **`/turbo`** are explicitly opt-in.

| Benchmark / Workload | **Default (`--kv fp16`)** | **Opt-In (`--kv k8v4`, `max_err=1.36e-02`)** | Notes | 
| ----- | ----- | ----- | ----- | 
| **QSA KV Cache VRAM (`10` layers, `8K`)** | `160.0 MiB` | **`65.0 MiB`** (`-59.4%`) | `-95.0 MiB` saved at `8K` (`-190 MiB` at `16K`) | 
| **Static HotCache (`blk.0..39`)** | `497–501` experts (`727.8 MiB`) | **`567–568`** experts (`829.4 MiB`) | Global cost-optimized `IQ3_S` + `IQ4_XS` | 
| **Free VRAM Headroom** | `0.84–0.93 / 6.00 GiB` | **`0.89–0.96 / 6.00 GiB`** | Zero WDDM paging | 
| **Non-Speculative Baseline (`K=0`)** | **`19.3 – 20.12 tok/s`** | **`20.30 tok/s`** | Pure single-token verify | 
| **Greedy Decode (`[Adapt+Suf]`)** | **`49.33 tok/s`** (`K5 = 57.3 tok/s`) | **`56.14 tok/s`** (`59.2 ms/rnd`) | `2.56× – 3.56×` over baseline | 
| **Stochastic Decode (`[ReflexBandit]`)** | **`42.90 – 44.73 tok/s`** (`72.7 ms/rnd`) | **`50.70 tok/s`** (`65.3 ms/rnd`) | Online `ReflexBandit` + Leviathan verify | 
| **Code Editing (`[CodeEdit Adapt+Suf]`)** | **`39.03 tok/s`** (`3.22 tok/rnd`) | **`40.61 tok/s`** (`suf = 52.8%`) | Longest-match `SuffixMatcher` | 
| **Chat Benchmark (`[ChatStoch Bandit]`)** | **`33.36 – 37.61 tok/s`** (`Tree OFF: 40.5 tok/s`) | **`38.54 tok/s`** (`48.9%` acc) | 3-way Bandit avg `+4.0 to +5.8 tok/s` vs static | 
| **Live Interactive Chat (Turn 1, `T=0.6`)** | **`48.25 – 55.07 tok/s`** (`4.36–4.56 tok/rnd`) | **`42.59 tok/s`** (`70.0%` acc) | Full `<think>` reasoning | 
| **Live Multi-Turn Chat (Turn 2+, `T=0.6`)** | **`36.56 – 40.17 tok/s`** (`161–266 ms` prefill) | `35.88 / 35.01 tok/s` | Automatic KV/DeltaNet prefix survival | 
| **Live Sustained C++ Code (`455` / `1,516 tok`)** | **`43.15 tok/s`** (`455t`) · **`41.36 tok/s`** (`1,516t`) | — | Sustained `36.65 s` (`ctx = 1530/8192`), zero throttle | 
| **Opt-In Turbo (`TailSkip-M1`, approx)** | **`47.99 – 51.79 tok/s`** | `51.01 tok/s` (`59.4 ms/rnd`) | Skips rank-7 `m=1` cold experts | 

## Live Context Window Scaling (`8K – 128K` on 6 GB VRAM)

Because **30 of Qwen4's 40 layers are Gated DeltaNet** (`O(1)` fixed state) and DFlash2 uses a fixed `SWA-2048` window (`10 MiB`), only the **10 QSA layers** grow with context length. The Web UI slider and CLI `/ctx` command dynamically re-budget HotCache and auto-switch to `k8v4` above `32K` so 6 GB VRAM never OOMs:

| Context Window | `FP16` QSA KV | `k8v4` QSA KV | 6 GB VRAM Allocation | 
| ----- | ----- | ----- | ----- | 
| **`8K` (`8,192`)** | `160 MiB` | `65 MiB` | `FP16`: \~`497` HotCache experts · `k8v4`: \~`567` experts | 
| **`16K` (`16,384`)** | `320 MiB` | `130 MiB` | `FP16`: \~`385` experts · `k8v4`: \~`520` experts | 
| **`32K` (`32,768`)** | `640 MiB` | `260 MiB` | Max `FP16` (\~`165` experts) · `k8v4`: \~`430` experts | 
| **`64K` (`65,536`)** | *Auto-switches to `k8v4`* | **`520 MiB`** | `k8v4` only (\~`250` HotCache experts) | 
| **`128K` (`131,072`)** | *Auto-switches to `k8v4`* | **`1,040 MiB`** | `k8v4` only (`0` HotCache experts, fits cleanly in 6 GB) | 

## Precision & Losslessness Disclosure

| Subsystem | Strictly Lossless vs. GGUF FP16-KV? | Measured Error | 
| ----- | ----- | ----- | 
| 3-Tier Loader, `hc_fused`, 1-Slot Replay Rollback, GPU Top-K Verify, 2-Branch Tree | **Yes** | `0.00e+00` | 
| `Q8_0` SoA FP32 (`--no-dp4a`), Vectorized `Q6_K`, Deterministic `rowtiled` AVX2 MoE | **Yes** | `1.5e-11` – `2.6e-08` | 
| Static GPU `IQ3_S` / `IQ4_XS` HotCache | **Yes** *(FP32 vs `Q8_K` act rounding)* | `2.9e-05` – `3.1e-05` | 
| `Q8_0` SoA `__dp4a` (inline `Q8_1` activations, default ON; disable via `--no-dp4a`) | **Near-Lossless** (`int8` activations) | `rel = 3.24e-03` | 
| `--kv k8v4` (INT8 K / INT4 V on 10 QSA layers; 30 DeltaNet layers stay FP32) | **No (Opt-In)** | `1.36e-02` on QSA attention | 
| `/turbo` (`TailSkip-M1` cold-expert pruning) | **No (Opt-In)** | Approximate | 

*(Pass `--kv fp16 --no-dp4a` for 100% pure FP32-activation + FP16-KV execution.)*

## Verification Suite (`15 / 15 PASS`)

Every launch (unless `--no-selftest` is passed) verifies kernel, rollback, I/O, and speculative math exactness:

```
[SelfTest] GPU Static IQ3_S Expert              : PASS (max_err=3.09e-05)
[SelfTest] GPU Static IQ4_XS Expert             : PASS (max_err=2.91e-05)
[SelfTest] CPU AVX2 Batch MoE N=3               : PASS (blk.0=2.91e-11 | blk.24=1.46e-11)
[SelfTest] Strike #2 GPU Kernels (B=3)          : PASS (q8_soa=2.24e-08 hc_mix=0.00e+00 shexp=0.00e+00 q6k=2.61e-08)
[SelfTest] Strike #2 GPU Kernels (B=6)          : PASS (hc_mix=0.00e+00 shexp=0.00e+00)
[SelfTest] Q8_0 SoA dp4a vs FP32                : PASS (rel=3.24e-03 | N=4 203-219 GB/s)
[SelfTest] Fused HC Kernel                      : PASS (max_err=0.00e+00)
[SelfTest] k8v4 QSA Attention                   : PASS (max_err=1.36e-02)
[SelfTest] SuffixMatcher Longest-Match          : PASS
[SelfTest] ReflexBandit Absorbing-Refusal Guard : PASS
[SelfTest] Direct Win32 PLE (NO_BUFFERING)      : PASS
[SelfTest] Multi-Turn Prefix Survival           : PASS (ref=248068 mt=248068 pos=16/16)
[SelfTest] DeltaNet 1-Slot Replay Rollback      : PASS (max_err=0.00e+00)
[SelfTest] GPU Top-K Sparse Verify              : PASS (max_err=0.00e+00)
[SelfTest] 2-Branch Tree Exactness              : PASS (b1=0.00e+00/0.00e+00 b2=0.00e+00/0.00e+00 dist=0.00e+00)

```

## Building (Windows 11 / MSVC + CUDA)

### Prerequisites

* **Visual Studio 2022 / 2026** (C++20 / MSVC) + **CMake 3.24+**

* **CUDA Toolkit 12.x** (tested on Ada `sm_89`)

* **Model files:** `Qwen4-35B-A3B-UD-Q3_K_XL` GGUF shards + `dflash2_q8_0.bin` (auto-detected if present; falls back to `--drafter mtp` otherwise)

### Build Commands (from Developer PowerShell)

```
cmake -S . -B build
cmake --build build --config Release --parallel 8

```

## Usage

### 1. Native OpenAI Server + Embedded Dark-Mode Web Chat UI

```
.\build\Release\qwen4_test.exe --serve --port 8080

```

* **Web Chat UI:** Open `http://127.0.0.1:8080/` (100% offline, live `tok/s` HUD, collapsible `<think>` drawer, live `FP16 ↔ k8v4` switcher, `8K–128K` context slider, `/turbo` & `/tree` toggles, and HotCache saver).

* **OpenAI API:** Point **Open WebUI**, **Continue.dev**, **VS Code**, or the **OpenAI Python SDK** at `http://127.0.0.1:8080/v1` (`model: "qwen4-35b-a3b"`). CORS is restricted to loopback origins by default; pass `--cors-origin <url>` for external hosts.

### 2. Full Roofline + Lean Benchmark Suite

```
# Default (FP16 QSA KV)
.\build\Release\qwen4_test.exe --bench

# Opt-in quantized QSA KV (-95 MiB VRAM, +66 HotCache experts)
.\build\Release\qwen4_test.exe --kv k8v4 --bench

# Opt-in 2 MiB Large Pages for Tier-2 MoE (requires Windows 'Lock pages in memory')
.\build\Release\qwen4_test.exe --large-pages --bench

```

### 3. Interactive CLI Chat & Commands

```
.\build\Release\qwen4_test.exe

```

| Command | Action | 
| ----- | ----- | 
| `/kv fp16` / `/kv k8v4` | Live-switch QSA KV cache format and rebuild HotCache without restarting | 
| `/ctx <8192..131072>` | Live-resize context window (`8K / 16K / 32K / 64K / 128K`) | 
| `/effort off|low|high` | Control `<think>` reasoning budget | 
| `/tree` / `/bandit` / `/turbo` | Toggle 2-branch tree, `ReflexBandit`, or opt-in `TailSkip-M1` | 
| `/savehot` | Persist observed expert frequencies (`hot_freq_qwen4.bin`) and rebuild HotCache | 
| `/stats` / `/reset` | Inspect live VRAM/HotCache/PLE telemetry or clear conversation state | 

### CLI Flags Reference

* `--serve` · `--host <addr>` (default `127.0.0.1`) · `--port <N>` (default `8080`) · `--cors-origin <url>` · `--no-selftest`

* `--kv fp16|k8v4` (default `fp16`) · `--ctx <N>` (default `8192`, up to `131072`) · `--no-dp4a`

* `--drafter dflash2|mtp` · `--spin-us <N>` (default `600`, auto-tunes `2000` in `--bench`) · `--moe-sched row|l1|auto`

* `--large-pages` · `--large-pages-gib <F>` (default `9.5`) · `--bench`

## Acknowledgments & Design Inspirations

All CUDA kernels, AVX2 MoE routines, memory tiering, speculative decoding, and serving code in this repository are **clean-room implementations written from scratch** in C++20/CUDA. No source code was copied from external inference engines.

Several architectural ideas and optimization insights were informed by studying the open-source Qwen4 and local-inference ecosystem:

* **Basalt / Basalt-Ada** — Inspiration for fused Hyper-Connection execution (`hc_fused`), `k8v4` quantized KV storage, in-place indexed draft vocabulary with dynamic context slots, and 8-way set-associative direct PLE row caching.

* **extensa** — Inspiration for direct unbuffered NVMe PLE streaming, static offline warm-expert frequency profiling, and lossless 2-branch `T > 0` speculative tree verification.

* **Strata** — Inspiration for static hot-expert profiling on low-VRAM GPUs and opt-in rank-7 cold-expert skipping (`TailSkip-M1` / `/turbo`).

* **qwen4_fast & VortexQ** — Inspiration for compact offline expert frequency profiles (`hot_freq`), `SFX_MIN`-gated longest-match suffix drafting, and reasoning-loop guardrails.

* **Ignis** — Inspiration for multi-turn KV and recurrent state prefix survival across conversational turns.

* **NeuralSplice** — Inspiration for lightweight online bandit control (`ReflexBandit`) over speculative draft depth.

* **Ember Engine** — Cross-check insights for GPU top-k sparse verification and speculative cache consistency.

### Dependencies & Model Credits

* [**ggml**](https://github.com/ggml-org/ggml) (MIT) — GGUF container parsing and CPU reference baseline (pinned to immutable commit SHA in `CMakeLists.txt`).

* [**cpp-httplib**](https://github.com/yhirose/cpp-httplib) (MIT) & [**nlohmann/json**](https://github.com/nlohmann/json) (MIT) — Native zero-Python OpenAI HTTP/SSE server.

* **Qwen4-35B-A3B** (Alibaba Qwen Team), **UD-Q3_K_XL** (Unsloth), and **DFlash2** (RadixArk) — Target model weights and block-diffusion speculative drafter.

## License

Apache License 2.0 — see [LICENSE](LICENSE).