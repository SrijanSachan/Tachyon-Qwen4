# Qwen4-Engine (`Qwen4-35B-A3B` on 6 GB VRAM)

Qwen4-Engine runs **Qwen4-35B-A3B** (`UD-Q3_K_XL`, approximately 28.3 GiB of weights) on a Windows 11 laptop with **6 GB of VRAM**. It combines C++20, CUDA, AVX2 and direct NVMe reads in one executable with an OpenAI-compatible HTTP/SSE server and embedded chat UI.

**Static expert caching remains the default.** On the RTX 4050 Laptop, [Phase 5](#phase-5-vs-phase-4) improved combined greedy decode by 7.7% over Phase 4 adaptive caching. Static caching remained competitive on the math prompt.

## Highlights

* **Three-tier memory.** VRAM holds the 2.54 GiB backbone, 294 MiB DFlash2 drafter and a budgeted expert cache. Static placement is the default. Adaptive placement uses up to 512 MiB. The engine memory-maps 15.03 GiB of MoE experts in DDR5 and streams the 10.73 GiB PLE table from NVMe through a 256 MiB LRU cache.

* **Exact Speculative Verification.** Uses **RadixArk DFlash2 (`Q8_0`, causal `B=6`, `~2.4 ms`)**, **2-stage GPU Top-K sparse verification** (`max_err = 0.00e+00`), **1-slot DeltaNet replay rollback** (`71.0 MiB`, `max_err = 0.00e+00`), **online `ReflexBandit` + `c_W`-calibrated drafting**, and an **exact 2-branch `T > 0` speculative tree** (`b1 = 0.00e+00`, `b2 = 0.00e+00`, `dist = 0.00e+00`).

* **Ada `sm_89` Kernel & Scheduling Tuning:** 16B-aligned `Q8_0` SoA with inline `Q8_1` `__dp4a` (**`203–219 GB/s`** at `N=4`, `-44%` latency at `N=6`), Basalt-Ada style `hc_fused` (`0.00e+00` error), vectorized `Q6_K` LM head (`179–184 GB/s`), deterministic `rowtiled` AVX2 MoE, and configurable worker spin (600 microseconds by default) with idle parking between rounds.

* **Single-Binary OpenAI API + Embedded Web Chat UI (`--serve`):** Native C++20 HTTP/SSE server (`cpp-httplib` + `nlohmann/json`) with automatic **multi-turn KV/DeltaNet prefix survival**, live **`FP16 ↔ k8v4`** KV switching, live **`8K–128K` Context Window slider** with automatic 6 GB VRAM protection, strict prompt-length validation, loopback-only CORS by default, collapsible `<think>` drawers, and a real-time `tok/s` HUD.

## Phase 7 GPU pipeline and CPU synchronization

For each of the 40 MoE layers, one CUDA kernel now routes the batch and stages the activations, expert IDs and weights for the CPU. One warp selects the top eight of 256 experts after softmax, breaking ties by lowest ID. The CPU still waits for the staging event before reading the mapped buffers. GPU experts can run during CPU expert execution. Other router shapes keep the separate kernels.

The verifier writes winning token IDs directly to mapped host memory and synchronizes before reading them. DFlash2 skips the final hidden-state copy used by MTP. DeltaNet saves the projection and raw convolution inputs during verification. After a rejected draft, one kernel replays all 30 recurrent layers from the saved state, avoiding a 63.75 MiB device copy and the per-layer launches. Branch B keeps its separate restore path. The expert cache and device workspace sizes are unchanged.

### Phase 7 vs. Phase 6

The [four prompts](tools/cache-prompts.txt) ran in one Release process on the Ryzen 7 7435HS and RTX 4050 Laptop. The Phase 6 control uses the previous pipeline in the same executable. Both paths used the Phase 6 row scheduler, adaptive caching (350 experts, 511.7 MiB), 8K FP16 context, DFlash2, the same tuned DP4A and draft costs, 600 microseconds of spin and seed 42. Each path got one excluded warm-up, three timed 320-token greedy runs and a serial check per prompt. The starting pipeline alternated across prompts. Compare within this run because calibration and background load vary.

| Prompt | Phase 6 tok/s | Phase 7 tok/s | Change | Phase 6 stage wait (ms/round) | Phase 7 stage wait (ms/round) |
|---|---:|---:|---:|---:|---:|
| C++ queue | 53.95 | 53.95 | 0.0% | 18.80 | 18.53 |
| Bicycle logistics | 36.82 | 39.90 | +8.4% | 17.68 | 16.31 |
| Short fiction | 36.30 | 37.05 | +2.1% | 16.65 | 16.05 |
| Incident review | 52.06 | 52.29 | +0.4% | 19.53 | 18.90 |

**Combined decode rose from 43.26 to 44.59 tok/s (+3.1%)** using 1,276 decoded tokens divided by the sum of the four median trials’ decode times. Total time including prefill fell from 41.34 to 40.43 seconds. Average CPU wait for GPU inputs across the four prompts fell from 18.17 to 17.45 ms per speculative round (-3.9%). Trial ranges overlapped for C++ and incident review.

Math accounted for 76% of the 875 ms saved in decode. Its Phase 6 trials were 39.04, 36.82 and 36.80 tok/s. The other three prompts combined improved by 1.0%. A separate math run with Phase 6 going first measured 36.48 vs. 37.44 tok/s (+2.6%) with identical output. Its trial ranges overlapped and a fresh calibration changed draft widths. The direction repeated, but the size of the gain is uncertain.

In isolated measurements, routing and staging six rows took 43.18 µs in Phase 6 and 21.46 µs in Phase 7. Replaying one through five retained tokens took 1.63–1.98 ms and 0.87–0.90 ms respectively. These tests measure repeated kernel launches and rollback graphs separately from full decoding.

Both pipelines matched their serial verifiers and each other for all 1,280 generated tokens. Repeat runs agreed. Acceptance and cache swap counts matched per prompt. Minimum sampled CUDA free memory was 943 MiB for Phase 6 and 999 MiB for Phase 7, both above the 880 MiB WDDM guard. Sampling can miss short dips. The extended parity suite passed 12 fixed-width checks, three 160-token serial comparisons and the 258-token full vs. split prefill test. The [parity diagnostics](#2-reproducible-benchmarks-and-greedy-parity) still show differences against legacy decoding and between tuned DP4A and FP32. Verification parity compares speculative and serial paths with the same arithmetic and expert placement.

## Phase 6 CPU expert execution

The default row-tiled scheduler now lets a worker start the down projection for a ready expert while other workers finish gate and up projections. Each expert publishes its quantized blocks with an atomic counter. A compact single-token gate buffer, a specialized AVX2 Q4_K down projection for 512-wide experts shared by one to four tokens, and vectorized router reduction preserve the original accumulation order. The alternative L1 scheduler is unchanged.

### Phase 6 vs. Phase 5

The [four prompts](tools/cache-prompts.txt) ran in one Release process on the Ryzen 7 7435HS and RTX 4050 Laptop. Both schedulers used Phase 5 adaptive caching (350 experts, 511.7 MiB), an 8K FP16 context, tuned DP4A for both groups, DFlash2, 600 microseconds of spin and seed 42. Each prompt had one warm-up and three timed 320-token greedy runs per scheduler, alternating scheduler order across prompts. The Phase 5 control uses the previous row-tiled implementation with its global barrier. Compare within this run because calibration and system load vary across sessions.

| Prompt | Phase 5 tok/s | Phase 6 tok/s | Change | Phase 5 CPU MoE ms/round | Phase 6 CPU MoE ms/round |
|---|---:|---:|---:|---:|---:|
| C++ queue | 52.31 | 53.07 | +1.5% | 40.68 | 38.75 |
| Bicycle logistics | 36.67 | 37.77 | +3.0% | 37.05 | 34.52 |
| Short fiction | 34.31 | 35.80 | +4.3% | 36.64 | 33.64 |
| Incident review | 47.68 | 48.91 | +2.6% | 52.48 | 49.56 |

**Combined decode rose from 41.45 to 42.69 tok/s (+3.0%)** using 1,276 decoded tokens divided by summed decode time from the median trials. Including prefill, total time fell from 43.52 to 42.08 seconds. The unweighted mean CPU MoE time per round fell 6.2%. Incident review trial ranges overlapped (44.50 to 48.63 versus 42.60 to 50.07 tok/s), so that individual gain is uncertain.

Eight alternating three-token CPU sweeps per scheduler reduced mean 40-layer time from 29.52 to 27.24 ms. Effective weight throughput increased from 29.90 to 32.40 GB/s (+8.4%). All 240 layer and width checks matched bit for bit. Both schedulers matched their serial controls and produced identical token IDs across phases on all four prompts. Minimum sampled CUDA headroom was 1,000 MiB in both arms, above the 880 MiB benchmark guard. Samples cannot rule out shorter dips.

## Adaptive GPU expert cache

Static placement remains the default. Add `--adaptive-cache` to chat or `--serve` with a populated `hot_freq_qwen4.bin` in the working directory. Use `/savehot` after a representative chat session to save a profile.

~~~powershell
.\build\Release\qwen4_test.exe --ctx 8192 --hot-cap-mib 512 --adaptive-cache
~~~

The engine replaces lower-ranked experts in existing GPU slots after 32, 64, 96 and 128 committed tokens, then every 128 tokens. It keeps at least 80% of each format resident and ignores rejected drafts. The benchmark used 350 slots, of which 56 IQ3_S and 13 IQ4_XS slots could change. Updates require no additional GPU buffers.

### Phase 5 vs. Phase 4

Phase 5 spaces cache updates farther apart after the first 128 tokens. With adaptive caching and greedy DFlash2 decoding, adaptive K enabled and ReflexBandit off, the engine requires an eight-token history match before copying a suffix. Otherwise it scores all available draft lengths using estimated prefix acceptance and measured verification cost. Stochastic sampling and ReflexBandit keep their previous draft selectors. The new update schedule applies to all adaptive sessions.

We ran both adaptive policies in a single Release process on the RTX 4050 Laptop with the [same four prompts](tools/cache-prompts.txt), alternating which phase ran first. Each had one excluded warm-up and three measured 320-token trials per prompt. Both used 8K FP16 KV, tuned DP4A, DFlash2, row-tiled MoE, 600 microseconds of spin, seed 42 and the same 350 GPU slots (511.7 MiB). These are fresh medians, so the Phase 4 numbers differ from earlier sessions.

| Prompt | Phase 4 tok/s | Phase 5 tok/s | Change | Phase 4 acceptance | Phase 5 acceptance |
|---|---:|---:|---:|---:|---:|
| C++ queue | 41.66 | 49.61 | +19.1% | 54.2% | 67.8% |
| Bicycle logistics | 32.04 | 34.94 | +9.1% | 37.7% | 45.8% |
| Short fiction | 31.70 | 32.36 | +2.1% | 35.9% | 38.2% |
| Incident review | 41.94 | 43.45 | +3.6% | 65.0% | 71.7% |

Across the four median trials, **combined decode rose from 36.16 to 38.95 tok/s (+7.7%)**, calculated as 1,276 decoded tokens divided by summed decode time. Including prefill, total time fell from 48.30 to 46.01 seconds. Incident review time to first token increased from 6.14 to 6.43 seconds, leaving end-to-end time nearly flat (13.74 to 13.77 seconds).

Cache replacements fell from 1,058 to 506, uploads from 1,547.0 to 739.8 MiB and update time from 289 to 136 ms. The cache hit rate decreased on each prompt, but the engine emitted more tokens per round. Minimum sampled CUDA free memory was 956 MiB for Phase 4 and 959 MiB for Phase 5, above the 880 MiB guard. Samples can miss brief dips.

Each of the eight comparisons matched its own one-row verifier for 320 tokens. The two phases generated different sequences on all four prompts, first differing at zero-based indices 115, 56, 66 and 21 in table order. The timing changes include those differences. These prompts were used during tuning and do not establish performance on unseen prompts or stochastic chat.

A separate math comparison measured 36.32 tok/s static and 35.25 tok/s Phase 5 adaptive (-2.9%). Both passed serial verification. Minimum sampled CUDA headroom in that check was 903 MiB. The extended parity suite passed all 12 fixed-width checks, three 160-token serial comparisons (tuned, FP32 and CPU-only experts), and a 258-token prefill against a 31+227 split.

### Phase 4 longer prompt results

We compared both policies in the same Release build on the RTX 4050 Laptop with 350 GPU experts (511.7 MiB), 8K FP16 KV, DFlash2 and tuned DP4A. Each [prompt](tools/cache-prompts.txt) had one excluded warm-up and three timed greedy runs per policy. All reached 320 generated tokens. The table shows median decode rates and time to first token (TTFT) from those same trials.

| Prompt | Input tokens | Static tok/s | Adaptive tok/s | Change | Static TTFT | Adaptive TTFT |
|---|---:|---:|---:|---:|---:|---:|
| C++ queue | 156 | 40.70 | 42.97 | +5.6% | 2.12 s | 2.06 s |
| Bicycle logistics | 194 | 36.77 | 31.84 | -13.4% | 2.60 s | 2.83 s |
| Short fiction | 152 | 33.45 | 33.00 | -1.3% | 1.92 s | 1.99 s |
| Incident review | 414 | 39.28 | 43.34 | +10.3% | 5.77 s | 5.66 s |

Across the four median trials, 1,276 decoded tokens divided by total decode time gave **37.34 tok/s static and 37.02 tok/s adaptive** (-0.9%). Including prefill, total time rose from 46.58 to 47.00 seconds. Adaptive placement increased cache hits on committed routes and reduced CPU MoE time per round on every prompt. Draft acceptance varied. On logistics it fell from 48.0% to 41.5%, and all three adaptive trials were slower than every static trial.

All eight runs matched their respective serial controls for 320 tokens. The policies generated different sequences on every prompt, first diverging at zero-based indices 30, 56, 59 and 21 in table order. These measurements include changes in generated text and draft acceptance. Minimum sampled CUDA free memory was 938 MiB, above the 880 MiB guard. Sampling cannot exclude shorter dips.

Keep adaptive caching opt-in. This small greedy sample shows no consistent advantage and does not cover stochastic or multi-turn chat. See [benchmark commands](#2-reproducible-benchmarks-and-greedy-parity) to compare policies on your own prompts.

### Phase 3 vs. Phase 4

We reran the Phase 3 Release binary and compared it with Phase 4 on the same binary-search prompt and saved expert profile. Each configuration had one excluded warm-up and five greedy trials capped at 80 tokens. Both used 8K FP16 KV, DFlash2, DP4A for both projection groups, row-tiled AVX2 MoE, 600 microseconds of spin and seed 42. Decode timing excludes the first token.

| Metric | Phase 3 static | Phase 4 adaptive | Change |
|---|---:|---:|---:|
| Median decode throughput | 52.55 tok/s | **56.91 tok/s** | **+8.3%** |
| p95 of run-average time per token | 19.22 ms | 17.92 ms | -6.8% |
| CPU MoE time per round | 45.3 ms | 40.4 ms | -10.8% |
| Total time per round | 75.1 ms | 69.4 ms | -7.6% |
| Draft acceptance | 67.4% | 73.2% | +5.8 percentage points |
| Time to first token | 192.4 ms | 202.5 ms | +5.2% |
| Single-row verifier throughput | 31.77 tok/s | 31.32 tok/s | -1.4% |

The median adaptive trial spent 10.74 ms replacing 40 experts and uploaded 58.5 MiB. On the same committed routes including prefill, the adaptive cache served 24.07% of requests. The original placement would have served 22.74%. Drafts stop at update boundaries, reducing average draft length from 4.75 to 4.10. Both runs emitted 3.95 tokens per round. The speedup includes these scheduling and acceptance changes and covers one short prompt.

**Verification.** Speculative decoding matched the single-row verifier for all 160 tokens in each configuration tested (tuned DP4A, FP32 and FP32 with CPU-only experts). All 12 fixed-width checks passed. A 70-token prefill and a 31+39 split produced the same next token and route hit counts after 40 replacements. CPU and GPU expert arithmetic differs, so changing placement can change generated text.

**VRAM and WDDM.** Minimum sampled CUDA free memory was 925 MiB for Phase 3 and 1,000 MiB for Phase 4 in the matched benchmark. The lowest reading across Phase 4 benchmarking, parity and smoke tests was 914 MiB, above the 880 MiB benchmark guard. Shorter dips between samples are possible. See [benchmark commands](#2-reproducible-benchmarks-and-greedy-parity) to repeat the comparison.

### Earlier optimization results

Phase 1 introduced repeated wall-clock trials and a single-row verifier to diagnose `exact=DIFF`. Subsequent comparisons reran the baseline each time, so results across rows can differ.

| Change | Baseline | Optimized | Median greedy throughput gain |
|---|---:|---:|---:|
| Phase 2, per-batch DP4A autotuning vs. FP32 | 39.77 tok/s | 49.48 tok/s | +24.4% |
| Phase 3, AVX2 IQ3_S gate and up projections vs. Phase 2 | 48.80 tok/s | 53.53 tok/s | +9.7% |

The following historical chat and full-suite measurements predate the repeated wall-clock benchmark and use different workloads and cache sizes.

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
| `Q8_0` SoA `__dp4a` (`Q8_1` activations, autotuned at startup; disable via `--no-dp4a`) | **Near-Lossless** (`int8` activations) | `rel = 3.24e-03` |
| `--kv k8v4` (INT8 K / INT4 V on 10 QSA layers; 30 DeltaNet layers stay FP32) | **No (Opt-In)** | `1.36e-02` on QSA attention | 
| `/turbo` (`TailSkip-M1` cold-expert pruning) | **No (Opt-In)** | Approximate | 

*(Pass `--kv fp16 --no-dp4a` for 100% pure FP32-activation + FP16-KV execution.)*

## Verification Suite

Startup self-tests cover kernels, rollback, I/O and speculative decoding. The following DFlash2 run also checks the new router and mapped token IDs. Use `--no-selftest` to skip startup checks.

```
[SelfTest] GPU Static IQ3_S Expert: max_err=3.45e-05
[SelfTest] GPU Static IQ4_XS Expert: max_err=2.91e-05
[SelfTest] Strike #2 GPU Kernels       : q8_soa_fp32=2.24e-08 hc_mix=0.00e+00 shexp=0.00e+00 q6k_batch=2.61e-08 q6k_idx=2.24e-08
[SelfTest] Strike #2 GPU Kernels (B=6) : hc_mix=0.00e+00 shexp=0.00e+00
[SelfTest] Router + mapped MoE inputs widths=1..6 norm=off/on bitwise=PASS
[SelfTest] Q8_0 SoA dp4a vs FP32      : PASS (rel=3.56e-03 | active=tuned)
[SelfTest] Fused HC Kernel              : PASS (max_err=0.00e+00)
[SelfTest] k8v4 QSA Attention           : PASS (max_err=1.36e-02)
[SelfTest] SuffixMatcher Longest-Match  : PASS
[SelfTest] ReflexBandit Absorbing-Refusal Guard : PASS
[SelfTest] Direct Win32 PLE (NO_BUFFERING): PASS
[SelfTest] Multi-Turn Prefix Survival     : PASS (ref=248068 mt=248068 pos=16/16)
[SelfTest] DeltaNet 1-Slot Replay Rollback : PASS (max_err=0.00e+00)
[SelfTest] GPU Top-K Sparse Verify         : PASS (max_err=0.00e+00)
[SelfTest] 2-Branch Tree Exactness       : PASS (b1=0.00e+00/0.00e+00 b2=0.00e+00/0.00e+00 dist=0.00e+00)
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

### 2. Reproducible benchmarks and greedy parity

Run these from the repository root to reuse the same local expert profile. Keep power mode, background load, context, KV format, scheduler and expert profile fixed. Record the printed HotCache size and DP4A status. Check that both runs report the same expert count.

**Core benchmark**

~~~powershell
.\build\Release\qwen4_test.exe --bench-core --ctx 8192 --drafter dflash2 --kv fp16 --no-dp4a --moe-sched row --spin-us 600 --bench-seed 42 --bench-runs 5 --bench-tokens 160
~~~

Each configuration gets one excluded full-length warm-up, then five timed runs by default. The run count must be odd from 1 through 31. The token cap is 2 through 160 including the first prediction, or up to 1024 with `--bench-cache`, `--bench-phase5`, `--bench-phase6` or `--bench-phase7`. Shorter workloads keep their own smaller limits. The sampling RNG restarts at the same seed for each trial. Different policies can consume different random draws and timing-dependent controllers can select different widths.

The output gives all measured wall-clock decode rates, their median and the nearest-rank p95 of **run-average milliseconds per decoded token**. With five runs p95 is the slowest trial. The detailed counters, engine rate and time to first token (TTFT) come from the median-throughput trial. TTFT includes tokenization, reset and prefill. Decode excludes the first prediction and includes final GPU synchronization. Startup timing includes enabled self-tests. Warm-ups do not flush OS or device caches. Treat these as warm measurements.

**Adaptive GPU expert cache (opt-in)**

Use `--adaptive-cache` with a populated `hot_freq_qwen4.bin` in the working directory. This works with the batched prefill and speculative verifier used by chat and the server. The default is the static Phase 3 cache. For a matched comparison run the same executable with and without the adaptive flag.

~~~powershell
$cacheArgs = @('--ctx', '8192', '--drafter', 'dflash2', '--kv', 'fp16', '--moe-sched', 'row', '--hot-cap-mib', '512', '--spin-us', '600', '--bench-seed', '42', '--bench-runs', '5')
.\build\Release\qwen4_test.exe @cacheArgs --bench-core --bench-tokens 80
.\build\Release\qwen4_test.exe @cacheArgs --bench-core --bench-tokens 80 --adaptive-cache
.\build\Release\qwen4_test.exe @cacheArgs --bench-parity --bench-tokens 160 --adaptive-cache
~~~

Adaptive mode caps expert weights at 512 MiB or the smaller requested or available budget. The top 80% or more of each format's initial slots stay resident. The remaining slots can be overwritten in place, preserving CUDA Graph addresses. The CPU tracks committed routes, including prefill and the accepted branch of a speculative tree. It halves scores at every update. A candidate must beat a resident by at least three hits. Uploads per update are limited to 24 MiB for IQ3_S and 8 MiB for IQ4_XS. A new conversation restores the original placement. Continued turns retain their history. Model reset time includes restoring modified slots.

Drafts stop at cache boundaries so the serial control and speculative verifier use the same expert placement at each position. The parity suite also compares one 258-token prefill with a 31+227 split. The adaptive hit counter includes committed inputs only and scores the original map on those same routes. The older per-layer hit counters include speculative rows. Placement can change the generated text because CPU and GPU experts use different arithmetic.

**Compare the Phase 6 and Phase 7 GPU pipelines**

~~~powershell
.\build\Release\qwen4_test.exe --bench-phase7 tools/cache-prompts.txt --ctx 8192 --drafter dflash2 --kv fp16 --moe-sched row --hot-cap-mib 512 --spin-us 600 --bench-seed 42 --bench-runs 3 --bench-tokens 320
~~~

Use a populated `hot_freq_qwen4.bin` and leave self-tests enabled. The command selects adaptive caching for both paths and rebuilds CUDA graphs during warm-up when switching pipelines. It checks the router and staged inputs bit for bit at widths 1–6 with normalization on and off. It also compares every byte of the restored DeltaNet state after retaining one through five tokens. Greedy repeat, serial or cross-phase mismatches fail the comparison.

The `[GPU]` line reports host timings in milliseconds per speculative round. `stage_wait` is the total CPU wait for the layer staging events. `graph_launch` measures submission time and `lm_sync` includes waiting for token IDs and making acceptance decisions. The timings overlap with work on the GPU. Use wall-clock decode for throughput comparisons.

**Compare Phase 5 and Phase 6 CPU expert execution**

~~~powershell
.\build\Release\qwen4_test.exe --bench-phase6 tools/cache-prompts.txt --ctx 8192 --drafter dflash2 --kv fp16 --moe-sched row --hot-cap-mib 512 --spin-us 600 --bench-seed 42 --bench-runs 3 --bench-tokens 320
~~~

Use a populated `hot_freq_qwen4.bin` and leave startup self-tests enabled. The command selects adaptive caching for both schedulers and alternates their order across prompts. It uses one process and one set of draft-cost and DP4A calibrations. Each scheduler gets an excluded warm-up, repeated greedy trials and a separate serial check. A mismatch against either serial control or between the two output sequences fails the benchmark. The cache comparison commands below use the current CPU scheduler for both policies.

The CPU probe compares output bits at widths 1 through 6 for each layer. It then times eight alternating sweeps per scheduler with three input tokens. Logical GB/s counts one gate, up and down weight tensor slice per unique CPU expert per layer, divided by elapsed time. It does not measure physical DRAM traffic. Pass timings come from worker zero. Workers can be on different passes simultaneously, so use total CPU MoE time for comparisons.

**Compare Phase 4 and Phase 5 on longer prompts**

~~~powershell
.\build\Release\qwen4_test.exe --bench-phase5 tools/cache-prompts.txt --ctx 8192 --drafter dflash2 --kv fp16 --moe-sched row --hot-cap-mib 512 --spin-us 600 --bench-seed 42 --bench-runs 3 --bench-tokens 320
~~~

This runs the original 32-token adaptive schedule and draft selector alongside the current adaptive implementation. Both use the same input file, calibration, cache budget and verification procedure as the static comparison below. Omit `--adaptive-cache` when using either comparison command.

**Compare static and current adaptive placement**

~~~powershell
.\build\Release\qwen4_test.exe --bench-cache tools/cache-prompts.txt --ctx 8192 --drafter dflash2 --kv fp16 --moe-sched row --hot-cap-mib 512 --spin-us 600 --bench-seed 42 --bench-runs 3 --bench-tokens 320
~~~

The [prompt file](tools/cache-prompts.txt) contains one prompt per line. Use a populated expert profile. This command runs both policies in one process with the same DP4A calibration and a shared expert budget capped at 512 MiB. It alternates which policy runs first across prompts. Omit `--adaptive-cache` for this comparison.

Each policy gets a warm-up, repeated greedy trials and one untimed serial parity check per prompt. A greedy repeat mismatch fails the run. A verifier mismatch returns exit code 2. The separate `static vs adaptive` comparison reports where the two policies first generate different tokens. Per-prompt input lengths include the chat template. The decode token count excludes the first prediction.

**AVX2 IQ3_S gate and up projections**

The CPU decoder stores codebook entries i and i+256 together, using the two nibbles of each byte. Eight AVX2 lanes select their nibbles using the block's high bits. The decoder also looks up the two odd scale factors for each packed scale byte. The single-token path finishes one row at a time and shares the same decoder with the multi-token path. These changes leave the memory-mapped weights, GPU cache and floating-point accumulation order unchanged.

With startup tests enabled, the core and full benchmarks exercise actual layer 0 experts shared by one through six tokens in one batch. The test compares the row-tiled results with the direct CPU path on different signed inputs and fails for relative L2 error at or above 0.0001. The CPU P1 counter covers gate, up, SwiGLU and activation quantization across both IQ3_S and IQ4_XS layers. Use the L0-23 counter to check the total CPU cost of the IQ3_S layers.

**DP4A autotuning**

With startup tests enabled, the engine times Gated DeltaNet QKV and QSA Q/K/V projections separately at widths 1?6. Each width tests 2, 4 and 8 warps per block against FP32, including activation quantization. The table uses the median of five trials per candidate and favors 4 warps within 1%. The router retains FP32 activations. Calibration reuses projection scratch buffers and CUDA Graphs capture the selected launches.

Each projection group uses one activation precision across all widths so a draft's length cannot change the target arithmetic. DP4A requires matching outputs across launch variants and the common first row across widths, relative L2 error below 1%, and a summed median time at least 2% below FP32. The launch size can vary by width. Selection is local to this process. Both `--no-dp4a` and `--no-selftest` leave inference on FP32 activations. The former still reports calibration recommendations.

To compare modes with the same expert budget on the 6 GiB laptop, run the following commands separately. Verify that both report the same expert count. The cap can only reduce the allocation allowed by the existing VRAM reserve. Benchmark checks stop below 880 MiB of free CUDA memory at sample boundaries. Use a lower cap if other applications are using the GPU.

~~~powershell
$common = @('--ctx', '8192', '--drafter', 'dflash2', '--kv', 'fp16', '--moe-sched', 'row', '--hot-cap-mib', '512', '--spin-us', '600', '--bench-seed', '42', '--bench-runs', '5')
.\build\Release\qwen4_test.exe @common --bench-core --bench-tokens 80 --no-dp4a
.\build\Release\qwen4_test.exe @common --bench-core --bench-tokens 80
.\build\Release\qwen4_test.exe @common --bench-parity --bench-tokens 160
~~~

The `[Fixed]` rows time target verification on identical chat-prompt prefix IDs with a reset state, including snapshots and the LM head. Each width gets a warm-up and the requested number of trials. The test compares each row's greedy prediction to serial evaluation under the same precision. A mismatch fails parity. The separate tuned-versus-FP32 comparison is informational because int8 activations can change the generated text, routing, and draft acceptance.

**Parity diagnosis**

~~~powershell
.\build\Release\qwen4_test.exe --bench-parity --ctx 8192 --drafter dflash2 --kv fp16 --no-dp4a --moe-sched row
~~~

Both short modes exit after their checks. The parity command runs one greedy comparison per configuration and additionally disables DP4A and then static GPU experts when applicable. It prints the first differing index (zero-based), token IDs and lengths. For a shared nonempty prefix with differing legacy and verifier predictions, it replays both histories and final steps, reports the competing logits and compares the MoE inputs and selected expert sets.

* Legacy K=0 uses the original single-token prefill and decode path. Its comparison stays visible because CPU expert arithmetic and GPU expert placement can change greedy predictions.
* Verifier K=0 uses the same batched prefill as speculation, then evaluates one target row at a time without drafting or rollback. A greedy mismatch against this control exits with code 2. This checks the tested token sequence, without asserting equality of every logit or of stochastic distributions.

On the original binary-search prompt with FP16 KV, DP4A off and 497 cached experts, the first legacy difference occurred at index 63 (79133 versus 4937). Replaying the same legacy history showed an MoE input difference of 1.79e-7 at layer 1 and a different expert set at layer 14. In a temporary 70-token diagnostic, using the row-tiled CPU expert routine for both paths moved the difference to index 68 with the cache enabled and eliminated it for those 70 tokens with the cache disabled. The original CPU path remains available as the independent legacy control. These results are specific to the tested model and routing profile.

For optional hardware telemetry, run this in another PowerShell window during the benchmark.

~~~powershell
.\tools\monitor_bench.ps1 -Samples 300 | Export-Csv .\build\telemetry.csv -NoTypeInformation
~~~

The script samples GPU clocks, temperature, power and free memory roughly once a second. Windows page reads are system-wide reads to resolve hard faults. This column stays blank if the counter is unavailable.

**Full suite**

The full suite repeats each workload, then continues into chat as before. Use a single measured run for a quick smoke test only.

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

* `--drafter dflash2|mtp` · `--spin-us <N>` (default `600`, the full benchmark compares 0, 600 and 2000 unless explicitly overridden for subsequent chat) · `--moe-sched row|l1|auto`

* `--adaptive-cache` (opt-in, 512 MiB maximum) and `--hot-cap-mib <N>` (limit GPU expert weights in either mode)

* `--bench-core`, `--bench-parity`, `--bench-cache FILE`, `--bench-phase5 FILE`, `--bench-phase6 FILE`, `--bench-phase7 FILE`, `--bench-runs <N>`, `--bench-tokens <N>`, `--bench-seed <N>`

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