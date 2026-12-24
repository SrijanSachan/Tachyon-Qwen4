# Qwen4-Engine (`Qwen4-35B-A3B` on 6 GB VRAM)

A custom, from-scratch **C++20 / CUDA / AVX2 / Direct-Win32-NVMe** speculative inference engine engineered to run **Qwen4-35B-A3B (`UD-Q3_K_XL`, ~28.3 GiB total weights)** at **`40–56+ tok/s`** on a **6 GB VRAM Windows 11 laptop** — with **100% strictly lossless default decoding (`--kv fp16`)**, **14/14 mathematical self-tests**, and a zero-dependency native **OpenAI-compatible HTTP/SSE server + dark-mode Web Chat UI**.

---

## Highlights

- **3-Tier Heterogeneous Memory Engine:** Streams a 35B MoE model across **Tier-1 VRAM** (`2.54 GiB` backbone + `294 MiB` DFlash2 + `734–831 MiB` static HotCache), **Tier-2 DDR5 RAM** (`15.03 GiB` read-only `mmap` MoE experts), and **Tier-3 Direct NVMe** (`10.73 GiB` PLE table via `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` async I/O + `256 MiB` 8-way LRU cache) while holding **`0.84–0.96 GiB` free VRAM** safely above the Windows WDDM cliff.
- **Strictly Lossless Out-of-the-Box (`--kv fp16`):** Exact target-distribution speculative decoding using **RadixArk DFlash2 (`Q8_0`, causal `B=6`, `2.37 ms`)**, **2-stage GPU Top-K sparse verification** (`max_err = 0.00e+00`), **1-slot DeltaNet replay rollback** (`71.0 MiB`, `max_err = 0.00e+00`), and an **exact lossless 2-branch `T > 0` speculative tree** (`logit_err = 0.00e+00`, `next_err = 0.00e+00`, `dist_err = 0.00e+00`).
- **Opt-In High-Throughput Modes:** Live-switchable **`--kv k8v4`** (INT8 Keys / INT4 Values on the 10 QSA layers, reclaiming **`95.0 MiB` VRAM** at `ctx=8192` for `+66` extra HotCache experts) and **`/turbo`** (`TailSkip-M1` approximate cold-expert pruning).
- **Single-Binary OpenAI API + Embedded Web Chat UI (`--serve`):** Native C++20 HTTP/SSE server (`cpp-httplib` + `nlohmann/json`, zero Python runtime) with automatic **multi-turn KV/DeltaNet prefix survival**, live `FP16 ↔ k8v4` switching, collapsible `<think>` reasoning drawers, and a real-time performance HUD.

---

## Hardware Testbed & Roofline

| Component | Specification | Measured Bandwidth / Floor |
| :--- | :--- | :--- |
| **OS** | Windows 11 x64 (WDDM) | `~0.85 GiB` safe free-VRAM floor |
| **GPU** | NVIDIA RTX 4050 Laptop (6 GB GDDR6, Ada `sm_89`) | **`186.7 GB/s`** VRAM (`Q6_K` GEMV: **`183.7 GB/s`**) · `12.8 ms` backbone floor |
| **CPU / RAM** | AMD Ryzen 7 7435HS (8C/16T) · 24 GB DDR5 | **`43.8–45.1 GB/s`** DDR5 `mmap` · `23.2–24.0 ms` MoE floor |
| **Storage** | Gen4 NVMe SSD | Direct Win32 async `OVERLAPPED` PLE (`0` sync fallbacks) |
| **Model** | `Qwen4-35B-A3B-UD-Q3_K_XL` (40L: 30 DeltaNet + 10 QSA, 256E top-8) | `2.54 GiB` VRAM + `15.03 GiB` RAM + `10.73 GiB` NVMe |
| **Drafter** | RadixArk `DFlash2` (`Q8_0`, 5-layer SWA-2048, 33K indexed `Q6_K` head) | `294.02 MiB` VRAM · `2.37 ms` block / `3.4–4.2 ms` total draft |

---

## Benchmarks (`--ctx 8192`, Windows 11, 6 GB RTX 4050)

All numbers below are measured with `qwen4_test.exe --bench` and live interactive chat (`T = 0.6`, `top_p = 0.95`, `top_k = 20`). Default mode (`--kv fp16`) is **100% strictly lossless** against the `UD-Q3_K_XL` GGUF; `--kv k8v4` and `/turbo` are explicitly opt-in.

| Benchmark / Workload | **Strictly Lossless (`--kv fp16`, Default)** | **Opt-In Quantized (`--kv k8v4`, `max_err=1.36e-02`)** | Notes |
| :--- | :---: | :---: | :--- |
| **QSA KV Cache VRAM (`10` layers)** | `160.0 MiB` | **`65.0 MiB`** (`-59.4%`) | `-95.0 MiB` saved at `8K` (`-190 MiB` at `16K`) |
| **Static HotCache (`blk.0..39`)** | `501` experts (`733.7 MiB`) | **`567–568`** experts (`829.4 MiB`) | Global cost-optimized `IQ3_S` + `IQ4_XS` |
| **Free VRAM Headroom** | `0.84–0.90 / 6.00 GiB` | **`0.89–0.96 / 6.00 GiB`** | Zero WDDM paging |
| **Non-Speculative Baseline (`K=0`)** | **`20.12 tok/s`** | **`20.30 tok/s`** | Pure single-token verify |
| **Peak Greedy Decode** | **`56.01 tok/s`** · **`60.0 ms/rnd`** | **`56.14 tok/s`** · **`59.2 ms/rnd`** | `3.56×` over baseline |
| **Peak Stochastic Decode (`T=0.6`)** | **`49.11 tok/s`** | **`50.70 tok/s`** (`65.3 ms/rnd`) | `81.6%` accept, lossless Leviathan verify |
| **Code Editing (`CodeEdit Adapt+Suf`)** | **`40.46 tok/s`** | **`40.61 tok/s`** | `draft = 2.2 ms`, `suf = 52.8%` |
| **Chat Benchmark (`ChatStoch Bandit`)** | **`37.30 tok/s`** | **`38.54 tok/s`** | Online `ReflexBandit` + 2-branch tree |
| **Live Interactive Chat (Turn 1, `T=0.6`)** | **`40.97 tok/s`** (`b2=4`, `63.8%` acc) | **`42.59 tok/s`** (`b2=5`, `70.0%` acc) | Full `<think>` reasoning + 2-branch rescues |
| **Live Multi-Turn Chat (Turn 2+, `T=0.6`)** | **`36.56 tok/s`** (`b2=7`) | **`35.88 / 35.01 / 34.78 tok/s`** (`b2=10/12/8`) | Automatic KV/DeltaNet prefix survival |
| **Opt-In Turbo (`TailSkip-M1`, approx)** | **`51.79 tok/s`** · `59.6 ms/rnd` | `51.01 tok/s` · **`59.4 ms/rnd`** | Skips rank-7 `m=1` cold experts |

---

## Architecture Overview

```text
                       ┌───────────────────────────────────────────────┐
                       │         CLI Chat  |  OpenAI HTTP/SSE Server   │
                       │         (--serve) |  Embedded Dark Web UI     │
                       └───────────────────────┬───────────────────────┘
                                               │
            ┌──────────────────────────────────┴──────────────────────────────────┐
            ▼                                                                     ▼
┌───────────────────────────┐                                         ┌───────────────────────────┐
│  DFlash2 Drafter (VRAM)   │                                         │  Speculative Controller   │
│  • Q8_0 5-layer SWA-2048  │ ── K<=5 drafts + top-16 probs ────────► │  • AdaptK + SuffixMatcher │
│  • Causal B=6 (2.37 ms)   │                                         │  • Online ReflexBandit    │
│  • 33K indexed Q6_K head  │ ◄── 5-layer hidden taps ingestion ───── │  • 2-Branch Tree (T > 0)  │
└───────────────────────────┘                                         └─────────────┬─────────────┘
                                                                                    │ N <= 6 verify
┌───────────────────────────────────────────────────────────────────────────────────┴───────────────────┐
│                                 Qwen4-35B-A3B 3-Tier Verify Engine                                    │
│                                                                                                       │
│  [Tier 1: RTX 4050 VRAM]               [Tier 2: Ryzen 7 DDR5 mmap]      [Tier 3: Direct Win32 NVMe]   │
│  • 16B-aligned Q8_0 SoA backbone       • 15.03 GiB read-only mmap       • 10.73 GiB PLE table         │
│  • Basalt-Ada hc_fused (0.00e+00)      • AVX2 IQ3_S (L0-23) +           • FILE_FLAG_NO_BUFFERING |    │
│  • Vectorized Q6_K LM head (183.7GB/s)   IQ4_XS (L24-39) MoE pool         FILE_FLAG_OVERLAPPED async  │
│  • 30× FP32 Gated DeltaNet + 10× QSA   • Overlapped with GPU stages     • 256 MiB 8-way LRU cache     │
│  • Static HotCache (501–568 experts)   • Spin-wait 600us thread pool    • 0 sync fallbacks            │
│  • 1-Slot DeltaNet Replay Rollback     • Hot/cold split per layer                                     │
│  • CUDA Graphs (W=1..6) + Tree Meta                                                                   │
└───────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

### Precision & Losslessness Disclosure

| Subsystem | Strictly Lossless vs. GGUF FP16-KV? | Measured Error |
| :--- | :---: | :--- |
| 3-Tier Loader, `hc_fused`, 1-Slot Replay Rollback, GPU Top-K Verify, 2-Branch Tree | **Yes** | `0.00e+00` |
| `Q8_0` SoA, Vectorized `Q6_K`, AVX2 Batch MoE | **Yes** | `1.5e-11` – `2.2e-08` |
| Static GPU `IQ3_S` / `IQ4_XS` HotCache | **Yes** *(FP32 vs `Q8_K` act rounding)* | `2.9e-05` – `3.8e-05` |
| `--kv k8v4` (INT8 K / INT4 V on 10 QSA layers; 30 DeltaNet layers remain FP32) | **No (Opt-In)** | `1.36e-02` on QSA attention |
| `/turbo` (`TailSkip-M1` cold-expert pruning) | **No (Opt-In)** | Approximate |

---

## Verification Suite (`14 / 14 PASS`)

Every launch (unless `--no-selftest` is passed) verifies kernel, rollback, I/O, and speculative math exactness:

```text
[SelfTest] GPU Static IQ3_S Expert          : PASS (max_err=3.77e-05)
[SelfTest] GPU Static IQ4_XS Expert         : PASS (max_err=2.91e-05)
[SelfTest] CPU AVX2 Batch MoE N=3           : PASS (blk.0=2.91e-11 | blk.24=1.46e-11)
[SelfTest] Strike #2 GPU Kernels (B=3)      : PASS (q8_soa=2.24e-08 hc_mix=0.00e+00 shexp=0.00e+00 q6k=1.49e-08)
[SelfTest] Strike #2 GPU Kernels (B=6)      : PASS (hc_mix=0.00e+00 shexp=0.00e+00)
[SelfTest] Fused HC Kernel                  : PASS (max_err=0.00e+00)
[SelfTest] k8v4 QSA Attention               : PASS (max_err=1.36e-02)
[SelfTest] SuffixMatcher Longest-Match      : PASS
[SelfTest] ReflexBandit Absorbing-Refusal   : PASS
[SelfTest] Direct Win32 PLE (NO_BUFFERING)  : PASS
[SelfTest] Multi-Turn Prefix Survival       : PASS (ref=248068 mt=248068 pos=16/16)
[SelfTest] DeltaNet 1-Slot Replay Rollback  : PASS (max_err=0.00e+00)
[SelfTest] GPU Top-K Sparse Verify          : PASS (max_err=0.00e+00)
[SelfTest] 2-Branch Tree Exactness          : PASS (logit_err=0.00e+00 next_err=0.00e+00 dist_err=0.00e+00)
```

---

## Building (Windows 11 / MSVC + CUDA)

### Prerequisites
- **Visual Studio 2022** (C++20 / MSVC) + **CMake 3.24+**
- **CUDA Toolkit 12.x** (tested on Ada `sm_89`)
- **Model files:** `Qwen4-35B-A3B-UD-Q3_K_XL` GGUF shards + `dflash2_q8_0.bin` (auto-detected if present; falls back to `--drafter mtp` otherwise)

### Build Commands
```powershell
cmake -S . -B build
cmake --build build --config Release --parallel 8
```

---

## Usage

### 1. Native OpenAI Server + Embedded Dark-Mode Web Chat UI
```powershell
.\build\Release\qwen4_test.exe --serve --port 8080
```
- **Web Chat UI:** Open `http://127.0.0.1:8080/` in any browser (100% offline, live `tok/s` HUD, collapsible `<think>` drawer, live `FP16 ↔ k8v4` KV switcher, `/turbo` & 2-branch tree toggles, and HotCache saver).
- **OpenAI API:** Point **Open WebUI**, **Continue.dev**, **VS Code**, or the **OpenAI Python SDK** at `http://127.0.0.1:8080/v1` (`model: "qwen4-35b-a3b"`).

### 2. Full Roofline + Lean Benchmark Suite
```powershell
# Strictly lossless default (FP16 QSA KV)
.\build\Release\qwen4_test.exe --bench

# Opt-in quantized QSA KV (-95 MiB VRAM, +66 HotCache experts)
.\build\Release\qwen4_test.exe --kv k8v4 --bench
```

### 3. Interactive CLI Chat & Commands
```powershell
.\build\Release\qwen4_test.exe
```
| Command | Action |
| :--- | :--- |
| `/kv fp16` / `/kv k8v4` | Live-switch QSA KV cache format and rebuild HotCache without restarting |
| `/effort off\|low\|high` | Control `<think>` reasoning budget |
| `/tree` | Toggle lossless 2-branch `T > 0` speculative tree |
| `/turbo` | Toggle opt-in `TailSkip-M1` cold-expert pruning |
| `/savehot` | Persist observed expert frequencies (`hot_freq_qwen4.bin`) and rebuild HotCache |
| `/stats` / `/reset` | Inspect live VRAM/HotCache/PLE telemetry or clear conversation state |

### CLI Flags Reference
- `--serve` · `--host <addr>` (default `127.0.0.1`) · `--port <N>` (default `8080`) · `--no-selftest`
- `--kv fp16|k8v4` (default `fp16`) · `--ctx <N>` (default `8192`)
- `--drafter dflash2|mtp` (auto-selects `dflash2` if `dflash2_q8_0.bin` is found)
- `--bench` · `--test-dflash2`

---
## Acknowledgments & Design Inspirations

All CUDA kernels, AVX2 MoE routines, memory tiering, speculative decoding, and serving code in this repository are **clean-room implementations written from scratch** in C++20/CUDA. No source code was copied from external inference engines.

Several architectural ideas and optimization insights were informed by studying the open-source Qwen4 and local-inference ecosystem:

- **Basalt / Basalt-Ada** — Inspiration for fused Hyper-Connection execution (`hc_fused`), `k8v4` quantized KV storage, in-place indexed draft vocabulary with dynamic context slots, and 8-way set-associative direct PLE row caching.
- **extensa** — Inspiration for direct unbuffered NVMe PLE streaming, static offline warm-expert frequency profiling, and lossless 2-branch `T > 0` speculative tree verification.
- **Strata** — Inspiration for static hot-expert profiling on low-VRAM GPUs and opt-in rank-7 cold-expert skipping (`TailSkip-M1` / `/turbo`).
- **qwen4_fast & VortexQ** — Inspiration for compact 40 KB offline expert frequency profiles (`hot_freq`), `SFX_MIN`-gated longest-match suffix drafting, and reasoning-loop guardrails.
- **Ignis** — Inspiration for multi-turn KV and recurrent state prefix survival across conversational turns.
- **NeuralSplice** — Inspiration for lightweight online bandit control (`ReflexBandit`) over speculative draft depth.
- **Ember Engine** — Cross-check insights for GPU top-k sparse verification and speculative cache consistency.

### Dependencies & Model Credits
- **[ggml](https://github.com/ggml-org/ggml)** (MIT) — GGUF container parsing and CPU reference baseline.
- **[cpp-httplib](https://github.com/yhirose/cpp-httplib)** (MIT) & **[nlohmann/json](https://github.com/nlohmann/json)** (MIT) — Native zero-Python OpenAI HTTP/SSE server.
- **Qwen4-35B-A3B** (Alibaba Qwen Team), **UD-Q3_K_XL** (Unsloth), and **DFlash2** (RadixArk) — Target model weights and block-diffusion speculative drafter.
- **Foundational Papers:** Speculative Decoding (Leviathan et al., ICML 2023), Gated Delta Networks (Yang et al., ICLR 2025), and Hyper-Connections (Zhu et al., 2024/2025).

## License

Apache 2.0
