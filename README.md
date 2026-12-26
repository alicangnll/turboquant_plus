# TurboTuning
### Extreme-Efficiency Inference Engine for Large Language Models

> **TurboTuning** is a system-level inference framework that enables 70B+ parameter language models to run on commodity hardware through two orthogonal techniques: **TurboQuant+** [[1]](https://github.com/TheTom/turboquant_plus) (KV cache compression via Walsh-Hadamard rotation and scalar quantization) and **LLMTuning** (model-weight memory virtualization via OS-level page management). The two modules are independent and composable.

[Architecture & Design](MAP.md) | [Memory Analysis](docs/memory-rss-targets.md) | [Roadmap](PLAN.md)

---

## Abstract

Running large language models (LLMs) locally is constrained by two independent bottlenecks: (1) the KV cache, which grows quadratically with context length and consumes substantial VRAM, and (2) model weights, which at 70B parameters exceed the physical RAM of most workstations. TurboTuning addresses each bottleneck with a dedicated module. TurboQuant+ applies a Walsh-Hadamard Transform (WHT) to attention keys and values before quantizing them to 2–4 bits, reducing KV memory by 2.5–6.4× with negligible perplexity degradation. LLMTuning virtualizes model weights by treating physical RAM as a sliding window over SSD-resident data, keeping only 1–2 transformer layers resident at any moment through predictive `madvise` paging and a double-buffered async prefetch pipeline. Together, they enable sustained inference of 70B-class models on systems with 16–24 GB of unified memory.

---

## The Two Modules

| | TurboQuant+ | LLMTuning |
|---|---|---|
| **Target** | KV cache (attention keys & values) | Model weights (transformer layers) |
| **Mechanism** | WHT rotation + 2/3/4-bit scalar quantization | OS page eviction (`madvise`) + async prefetch |
| **Primary savings** | VRAM / KV memory | Physical RAM (peak RSS) |
| **Activation** | `--cache-type-k turbo* --cache-type-v turbo*` | Auto-triggered by any turbo cache type |
| **Composable?** | Yes — runs without LLMTuning | Yes — runs with any KV type |
| **Runtime overhead** | WHT O(d log d) per K/V write | Background I/O thread; ~0 GPU stall |

---

## Module 1 — TurboQuant+ (KV Cache Compression)

![TurboQuant+ KV Cache Compression Algorithm (PolarQuant + WHT)](docs/diagrams/turboquant_algorithm.png)

TurboQuant+ implements the **PolarQuant** algorithm [[2]](https://arxiv.org/abs/2504.19874). It operates on the attention key and value tensors written to the KV cache during each forward pass.

### Step 1: Walsh-Hadamard Transform

Raw transformer activations are heavy-tailed and spiky — difficult to quantize accurately. Multiplying each K or V vector by a random Hadamard matrix H ∈ ℝ^(d×d) (applied via the Fast Walsh-Hadamard Transform, O(d log d)) rotates the distribution into an approximately Gaussian shape. This is the **incoherence** property used in compressed sensing:

```
K_rotated = H · K_natural
```

After rotation, scalar quantization at 2–4 bits produces substantially lower reconstruction error than quantizing raw activations.

### Step 2: Scalar Quantization (turbo2 / turbo3 / turbo4)

| Type | Bits/element | Memory vs f16 | Storage domain | Best for |
|---|---|---|---|---|
| `turbo2` | 2 | ~15.6% | WHT-rotated | Maximum compression |
| `turbo3` | 3 | ~20.4% | WHT-rotated | Balanced quality/memory |
| `turbo4` | 4 | ~26.6% | **Natural** | Default; best quality |

**Domain asymmetry (turbo4) & QSA indexer protection:** turbo2 and turbo3 store activations in WHT-rotated space. turbo4 stores them in natural space (WHT is skipped during quantization). `llama-graph.cpp` detects `k->type` at runtime and conditionally applies WHT to the query Q before computing Q·K^T, ensuring the inner product is always taken in a consistent domain. For hybrid sparse-attention architectures like **Qwen4-35B-A3B**, `llama-memory-hybrid-idx.cpp` keeps the small QSA indexer KV cache unrotated (`q8_0`) while compressing the main attention KV to `turbo4/turbo3`, preserving **100% exact needle-in-a-haystack recall** on long prompts.

### Step 3: GPU Dequantization (Metal / CUDA)

Dequantization occurs inside Flash Attention kernels. On Apple Silicon, 537 Metal kernel specializations cover all K/V type combinations (`kernel_flash_attn_ext_kturbo4_vturbo4`, `_kturbo4_vturbo2`, etc.). The non-vectorized FA path is always selected when any turbo type is active. CPU fallback is provided by `ggml-turbo-quant.c`.

### Standalone usage

```bash
./build/bin/llama-cli \
    -m model.gguf -ngl 99 -c 4096 \
    --cache-type-k turbo4 \
    --cache-type-v turbo3
```

Asymmetric K/V types are supported. K is less precision-sensitive (used only in the dot product); V is more sensitive (linearly combined into the output). Recommended: `K=turbo4, V=turbo3` for quality; `K=turbo4, V=turbo2` for maximum savings.

---

## Module 2 — LLMTuning (Weight Memory Virtualization)

![LLMTuning 3-Stage Async Weight Paging & Memory Hierarchy](docs/diagrams/llmtuning_pipeline.png)

LLMTuning treats physical RAM as a fixed-capacity cache in front of the SSD, with transformer layers as the cache lines. It is implemented in `llama-llmtuning.cpp` as a three-stage concurrent pipeline.

### Stage 1: Cold Boot Evacuation

After the model file is `mmap`'d into virtual address space, LLMTuning immediately issues `madvise(MADV_DONTNEED)` across all transformer layer weight pages. The kernel releases the corresponding physical frames. Virtual addresses remain valid — the OS will fault pages back in from the mmap'd file on demand. Initial physical RAM footprint for a 70B model: ~1.1 GB (embedding + output layers only).

### Stage 2: Predictive Paging — Double-Buffered Prefetch

A pool of **2 worker threads** services a ring-buffer job queue of depth `PREFETCH_LOOKAHEAD = 2`. For each layer N being computed, the main thread enqueues prefetch requests for layers N+1 and N+2 concurrently:

```
GPU: [Compute N  ]  [Compute N+1]  [Compute N+2]
I/O: [Fetch N+1,N+2]    [Fetch N+2,N+3]    ...
```

Each worker issues `madvise(MADV_WILLNEED)` on the target layer's tensor pages, causing the kernel to schedule async disk reads into the page cache. On **Linux**, `MADV_WILLNEED` is supplemented with `posix_fadvise(POSIX_FADV_WILLNEED)` at the VFS layer.

A **memory pressure guard** checks `llama_get_free_ram_mb()` before each enqueue. If free RAM drops below `pressure_threshold_mb` (adaptive: 1 GB on ≤4 GB systems, 2 GB otherwise), the farther lookahead slot (N+2) is silently dropped, preventing thrashing.

### Stage 3: Active Eviction

Immediately after the GPU finishes layer N, `madvise` is called with the eviction flag on that layer's pages:

- **macOS**: `MADV_DONTNEED` — immediate physical page release (safe with Metal's unified memory buffer model, which holds its own reference)
- **Linux**: `MADV_FREE` — lazy release; kernel reclaims pages only under pressure, avoiding a disk re-read if the same layer is accessed again soon

Steady-state physical RAM occupied by weights ≈ 2–3 layers × layer_size. For a 70B Q4_K_M model: ~2–3 × 300 MB ≈ 600–900 MB.

### Stage 4: Async KV Compression (Background)

A third worker thread (`llama_kv_compress_worker`) processes KV tensors after each layer's GPU compute completes. When the KV cache is allocated as f16 (e.g., for first-token prefill), the compressor performs in-place quantization:

1. Convert f16 → f32 staging buffer
2. Quantize: K → `TURBO4_0`, V → `TURBO3_0` (asymmetric by default)
3. Write compressed bytes back into the original buffer (always fits; turbo types are smaller than f16)
4. Update `t->type` and stride metadata

This converts f16 KV entries to compressed format asynchronously, overlapping with subsequent layer computation. Metal/CUDA buffers are detected via `ggml_backend_buffer_is_host()` and skipped.

### TQR — Page-Aligned Weight Cache

On first run, LLMTuning saves a `.tqr` (TurboQuant Repack) file alongside the model. TQR stores weight tensors at page-aligned offsets, enabling `mmap` with zero-copy and eliminating the repack buffer that standard GGUF loading allocates at boot. Subsequent runs hot-swap weights from TQR, reducing cold-start time from ~5–8 s to ~1.1 s for a 70B model. Stale `.tqr` files from other models are auto-cleaned at session init.

### Memory timeline (steady state)

```
T=0  Boot:    mmap model → MADV_DONTNEED all layers   → RSS ≈ 1.1 GB
T=1  Layer 0: Prefetch 1, 2 (async)                   → RSS ≈ 1.4 GB
              GPU computes 0
              Evict 0                                  → RSS ≈ 1.1 GB
T=2  Layer 1: Already prefetched                       → RSS ≈ 1.4 GB
              GPU computes 1
              Evict 1, prefetch 3                      → RSS ≈ 1.1 GB
...
```

### Auto-activation, MoE/SSM Support & `--no-turbo-async`

LLMTuning activates automatically when any `--cache-type-k turbo*` or `--cache-type-v turbo*` flag is present (`turbo_async = true`), instantiating `llama_tuning_session` at context creation. It covers both dense layers and **MoE/SSM expert tensors** (`ffn_gate_exps`, `ffn_down_exps`, `ffn_up_exps`, `ffn_*_shexp`, `ssm_in`/`ssm_out`) as well as `CPU_REPACK` / partial-offload host buffers.

- **Live-verified on 16 GB Apple M4 (`Qwen4-35B-A3B UD-IQ2_XXS`, ~22 GB on disk, `-ngl 0`, `--turbo-async`, `turbo4/turbo3`):** Cold Boot evacuates 41 transformer layers + builds TQR (`Pulse Sharding 2.5`), holding **~1.93 GB peak RAM**, **0 swap**, **25.6 tok/s prefill**, and **16.2 tok/s decode** on CPU.
- **Disabling paging for RAM-resident GPU models:** When the model already fits in unified memory / VRAM (e.g., 16 GB MoE models with `-ngl 99`), pass `--no-turbo-async` alongside `-ctk turbo4 -ctv turbo3` to keep full TurboQuant+ KV compression without SSD weight paging.

---

## Combined: TurboTuning Pipeline

When both modules are active, memory savings are multiplicative:

| Scenario | Weight RSS | KV Memory | Total (8B, 4K ctx) |
|---|---|---|---|
| Baseline llama.cpp | Full (~4.7 GB) | ~2.1 GB f16 | ~6.8 GB |
| TurboQuant+ only | Full (~4.7 GB) | ~0.56 GB turbo4 | ~5.3 GB |
| LLMTuning only | ~0.7 GB active | ~2.1 GB f16 | ~2.8 GB |
| **TurboTuning (both)** | **~0.7 GB active** | **~0.56 GB turbo4** | **~1.3 GB** |

For a 70B model (Q4_K_M, ~40 GB on disk):

| Config | Required RAM | Feasible on |
|---|---|---|
| Standard llama.cpp | ~42 GB | Mac Studio M2 Ultra only |
| TurboQuant+ only | ~42 GB weights + compressed KV | Mac Studio M2 Ultra |
| **TurboTuning** | **~2–3 GB active + compressed KV** | **MacBook Pro M3 (16 GB)** |

---

## Benchmark
![Apple M4 16 GB Live Benchmarks — TurboQuant+ & LLMTuning](benchmark/benchmark_m4_16gb_turboquant.png)

### Cold NVMe SSD Block Read Latency (Apple M4 Mac mini, `F_NOCACHE`)

Measured directly on an Apple M4 Mac mini (16 GB Unified Memory, base 256 GB NVMe SSD) using `fcntl(F_NOCACHE)` on an untouched 11.62 GB GGUF file (bypassing OS page cache, strictly non-overlapping offsets, QD=1). Sequential cold NVMe read (512 MB): **2,129 – 2,349 MB/s**.

| Block Size | Avg Latency | p50 | p95 | Effective Bandwidth |
|---|---:|---:|---:|---:|
| **4 KB** (single page / Engram fault) | 0.109 ms | 0.116 ms | 0.122 ms | 38 MB/s |
| **64 KB** | 0.134 ms | 0.136 ms | 0.157 ms | 489 MB/s |
| **256 KB** | 0.259 ms | 0.255 ms | 0.319 ms | 1,012 MB/s |
| **1 MB** (`1,024 KB`) | 0.742 ms | 0.741 ms | 0.834 ms | 1,413 MB/s |
| **4 MB** (`4,096 KB`) | 2.046 ms | 2.039 ms | 2.135 ms | 2,050 MB/s |
| **16 MB** (`16,384 KB`) | 7.143 ms | 7.108 ms | 7.528 ms | 2,349 MB/s |

### Cold KV Block Restore (SSD) vs. Re-Prefill (`Qwen4-35B-A3B`, `turbo4/turbo3`)

`Qwen4-35B-A3B` (`qwen4exp`) has 10 full-attention layers (`2 KV heads × 256 dim`) and 31 constant-state DeltaNet/SSM layers: `turbo4/turbo3` KV is **4.84 KB/token** (**~10.16 KB/token** including `q8_0` QSA indexer). Measured M4 prefill throughput: **~264 – 272 tok/s** (~3.7 ms/token).

| Block Granularity | KV Block Size (`turbo4/turbo3` — pure / w/ indexer) | Cold NVMe Read | Re-Prefill (~270 tok/s) | Speedup (Restore vs. Recompute) |
|---|---:|---:|---:|---:|
| **256 tokens** | 1.2 MB / 2.5 MB | ~0.9 – 1.5 ms | ~950 ms | **~600 – 1,000×** |
| **1,024 tokens** | 4.8 MB / 10.2 MB | ~2.4 – 4.8 ms | ~3,790 ms (~3.8 s) | **~800 – 1,500×** |

> **Key architectural distinction:** Cold SSD block restore beats re-prefill by 2–3 orders of magnitude for prefix/session recovery and sparse top-K block fetches. Streaming multi-GB cold KV from a ~2.3 GB/s SSD on *every decode step* would still bottleneck token generation — which is why TurboQuant+ compresses KV to stay resident in Unified Memory (~1.6 GB @ 160K, ~10 GB @ 1M), while SSD I/O handles Engram (`--lazy-mode`) and cold block/prefix restore.

![8B Baseline Benchmark Results](benchmark/benchmark_results_8b.png)

### Dense-Model KV Matrix (Apple M4 16 GB, 16K context, `fa on`)

Full K/V cache-type matrix measured with `llama-bench -p 16384 -n 64 -fa on` on two dense models (build `31f0635`, medians of 2 runs):

| K/V Config | Bilge-9B prefill | Bilge-9B decode | Inkling-26B prefill | Inkling-26B decode | KV memory |
|---|---:|---:|---:|---:|---|
| `f16 / f16` (baseline) | 136.8 t/s | 19.2 t/s | 95.1 t/s | 17.1 t/s | 1.0x |
| **`f16 K / turbo4 V`** | **146.5 t/s (+7%)** | 17.5 t/s (−9%) | 93.0 t/s (−2%) | 15.6 t/s (−9%) | **~0.5x (V)** |
| `turbo4 K / f16 V` | 46.5 t/s (−66%) | 15.4 t/s (−20%) | 94.1 t/s (−1%) | 15.7 t/s (−8%) | ~0.5x (K) |
| `turbo4 K / turbo4 V` | 109.8 t/s (−20%) | 16.4 t/s (−15%) | 92.2 t/s (−3%) | 14.7 t/s (−14%) | ~0.25x |

![Dense-Model KV Matrix on Apple M4](benchmark/benchmark_dense_kv_matrix_m4.png)

**Findings for dense models** (both models measured; decode is weight-bandwidth-bound, so KV compression moves decode only mildly):

- **Recommended dense config: `--cache-type-k f16 --cache-type-v turbo4`.** Prefill stays at (Bilge-9B: above) f16 speed and the V half of the KV cache shrinks ~4x. Use it whenever the model fits but the context is long.
- **Never put turbo on K for dense models** — K-side rotation + quantization slows the KQ product and, on qwen3-family models at long context, collapses prefill (Bilge-9B: 136.8 → 46.5 t/s). Inkling's looped-core attention tolerates it, but there is no upside.
- `turbo4/turbo4` is for **hybrid attention models** (Qwen4-35B-A3B with QSA sparse indexer), where the KV read pattern differs; on dense models it is strictly worse than `f16/turbo4`.
- At short context (2K) every turbo config is a wash or slower — dense decode is bound by weight bandwidth, not KV traffic. The turbo-V win shows up with long context, where KV traffic becomes a real share of the bandwidth budget.

## Benchmark Prompt

Use the four copy-paste prompts below to reproduce and compare real-world decode throughput across different workloads (especially with MoE + MTP speculative decoding). For reliable steady-state `tok/s`, prefer prompts that generate **300–500+ tokens** (Prompts 1–3), since short 50–150 token replies are skewed by first-token latency and reasoning-to-prose transitions.

### 1. Code Generation (High MTP Acceptance — Upper-Bound Real Speed)
*Expected on Apple M4 16 GB (`Qwen4-35B-A3B-UD-IQ2_XXS`, `KV=turbo4/turbo3`, `MTP max=2`): **40–46 tok/s** (~75–90% MTP acceptance)*

```text
Write a production-quality async Token Bucket + Sliding Window rate limiter class in Python using only the standard library (asyncio, collections, time, dataclasses). Include an in-memory Redis-like TTL cache, per-key rate limits, burst support, an async context manager (`async with limiter.acquire(key):`), and at least 6 thorough unit tests using `unittest.IsolatedAsyncioTestCase`. Output only clean, well-documented, complete code.
```

### 2. Structured JSON Generation (Peak MTP Throughput)
*Expected on Apple M4 16 GB: **44–52 tok/s** (~85–95% MTP acceptance — practical 120 GB/s bandwidth ceiling)*

```text
Generate a valid JSON array of 25 products for an e-commerce REST API. Every product must contain the exact fields: `id` (formatted as `PRD-001`), `sku`, `name`, `category`, `price_usd`, `stock`, `rating`, `tags` (array of 3 strings), `dimensions_cm` (`width`, `height`, `depth`), and `is_active`. Output only valid JSON with no extra explanation.
```

### 3. Long-Form Technical Prose (Sustained Natural Language Decode)
*Expected on Apple M4 16 GB: **35–40 tok/s** (~55–70% MTP acceptance — steady-state prose over 600+ tokens)*

```text
Write a comprehensive technical guide explaining KV cache compression, FlashAttention, Mixture-of-Experts (MoE) routing, and Multi-Token Prediction (MTP) in modern large language models. In each section, contrast memory-bandwidth-bound decode with compute-bound prefill, explain why these techniques are critical on 16 GB unified-memory Apple Silicon devices, and walk through long-context (128K+) bottlenecks with concrete numbers. Make it at least 800 words.
```

### 4. Compact Reasoning + Hardware Math (Balanced Thinking & Summary)
*Expected on Apple M4 16 GB: **37–42 tok/s** (balanced reasoning + structured summary)*

```text
When running a 35B-parameter (3B active) MoE model with a 163K context window on a 16 GB Apple M4 Mac mini:
1) Why is token generation speed governed by memory bandwidth (120 GB/s) rather than GPU TFLOPS?
2) Why does MTP speculative decoding yield +45% speedup on code generation but only +15% on free-form chat?
Answer both questions step by step using explicit formulas and numbers.
```

## Quick Start

### Build

```bash
cd llama-cpp-turboquant

# macOS (Metal + OpenMP)
cmake -B build -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target llama-cli

# Linux (CUDA)
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target llama-cli
```

### Run — TurboQuant+ only (model fits in RAM)

```bash
./build/bin/llama-cli \
    -m model.gguf -ngl 99 -c 4096 \
    --cache-type-k turbo4 --cache-type-v turbo3 \
    -cnv -sys "You are a helpful assistant."
```

### Run — Full TurboTuning (model larger than RAM)

```bash
# macOS
./run_turboquant_demo_macos.sh

# Linux
./run_turboquant_demo_linux.sh
```

The demo scripts compile the engine, present a model menu, download if needed, run a validation pass (50-token generation), and launch the interactive session.

---

## Supported Models (Updated to `llama.cpp` `b13494`)

| Model | Disk size | Notes |
|---|---|---|
| **Qwen4-35B-A3B** (`UD-IQ2_XXS`) | ~22 GB (11 GB Engram lazy-loaded) | Native `qwen4exp` + `--lazy-mode` + `draft-mtp` + QSA sparse attention; **196K ctx on 16 GB M4** (`turbo4/turbo3`, `--no-turbo-async`, 12.7 GB RSS, 264 tok/s prefill @ 11K, 39.7 tok/s decode, 100% needle recall) |
| **Inkling-2-Mini-Uncensored** (`AD-IQ2_M`) | ~8.7 GB | Native `inkling2_loop` (26.4B MoE / 3.4B active); fits 16 GB RAM with 256K+ ctx via `turbo4/turbo3` |
| **Muse-Glimmer-1.5-30B-Uncensored** (`IQ2_M`) | ~9.9 GB | Native `muse-glimmer` (30B dense, 2 KV heads); up to 512K–1M ctx via `turbo4/turbo2` |
| Llama 3.1 8B Instruct Q4_K_M | ~5 GB | Default; fits 16 GB RAM |
| Qwen 2.5 32B Instruct Q4_K_M | ~20 GB | Needs 24 GB+ with TurboTuning |
| Command R+ 104B Q2_K | ~43 GB | Needs 16 GB+ with TurboTuning |
| GPT 20B Q4_K_M | ~12 GB | No chat template |
| Gemma 4 31B Q4_K_M | ~18 GB | Native `gemma4` |
| Qwen 2.5 Coder 7B Q4_K_M | ~5 GB | Code tasks |

### Long-Context KV Scaling (`turbo4/turbo3`)

| Model | Attention / KV Layout | Native Context | Est. KV @ 1M (`turbo4/turbo3`) | Notes |
|---|---|---|---|---|
| **Qwen4-35B-A3B** | 10 full-attn + 30 recurrent (~63 MiB fixed) + `q8_0` QSA indexer | 1M (`1,048,576`) | ~7.3 GiB | **196K live-verified on 16 GB M4** (12.5–12.7 GB RSS); 1M fits 24–32 GB RAM on paper |
| **Inkling-2-Mini** | 20 SWA (1024) + 8 looped global KV slots | 1M (`1,048,576`) | ~7.0 GiB | `AD-IQ2_M` (8.7 GB) fits 24 GB RAM @ 1M on paper |
| **Muse-Glimmer-1.5-30B** | 39 SWA (2048) + 13 global (2 KV heads) | 1M (`1,048,576`) | ~3.0 GiB | Lowest KV footprint (512K fits 16 GB on paper), dense 30B decode speed |
| **Gemma 4 26B-A4B** | Interleaved SWA (1024) + global K=V (`head_dim=512`) | **256K** (`262,144`) | N/A (capped at 256K) | Native training limit is 256K |

> **Reality check for 1M context:** Memory math holds on 24–32 GB unified memory machines, and exact needle-in-a-haystack recall with `turbo4/turbo3` + Metal QSA `use_sparse` has been **live-verified up to 128K (`126,637` tokens @ `216.6 tok/s` prefill, `38.92 tok/s` decode, 100% exact match on 16 GB M4)**. However, full-1M prefill on a base M4 takes hours (making prompt caching essential) and 256K–1M RULER/needle benchmarks are still to be run.

### Prebuilt Release Packages & `qwen4-mac` Integration

Prebuilt `llama-server`, `llama-cli`, and `llama-bench` bundles (self-contained with `@executable_path` / `$ORIGIN` RPATH, starting from `v1.2.0-b13494`) are published under [GitHub Releases](https://github.com/alicangnll/turboquant_plus/releases):

- `turboquant-llama-macos-arm64.tar.gz` (Apple Silicon Metal, embedded kernels)
- `turboquant-llama-linux-x64.tar.gz` / `turboquant-llama-linux-arm64.tar.gz` (Linux CPU)
- `turboquant-llama-linux-x64-cuda.tar.gz` (Linux NVIDIA CUDA 12.8)
- `turboquant-llama-linux-x64-vulkan.tar.gz` (Linux Vulkan — AMD/Intel/NVIDIA)
- `turboquant-llama-windows-x64.zip` (Windows x64)

In [`alicangnll/qwen4-mac`](https://github.com/alicangnll/qwen4-mac), **TurboQuant+ is the default engine** (`ENGINE=turboquant`). Install in one command via **Homebrew** (macOS Apple Silicon / Linuxbrew) or `install.sh` / `install.ps1`:

```bash
# Install via Homebrew:
brew install alicangnll/tap/qwen4

# Setup & daily controls:
qwen4 engine turboquant            # Auto-downloads OS-appropriate release + sets 160K–256K ctx
qwen4 upgrade                      # Auto-updates both qwen4 CLI (brew) & latest TurboQuant+ release
qwen4 context 160k                 # Set custom context window (64k / 128k / 160k / 196k / 256k / 1m)
qwen4 kv turbo4/turbo3             # Change KV cache quantization anytime
qwen4 llmtuning [status|on|off]    # Toggle 3-stage LLMTuning SSD weight paging
qwen4 engine default               # Switch back to stock llama-server anytime
```

---

## References

1. Turney, T. (2026). *TurboQuant+: Extreme-Efficiency Inference Engine for Large Language Models*. GitHub repository. [https://github.com/TheTom/turboquant_plus](https://github.com/TheTom/turboquant_plus)
2. *PolarQuant Algorithm*. ICLR 2026. (arXiv:2504.19874)

---

## License

Apache 2.0. Based on [llama.cpp](https://github.com/ggml-org/llama.cpp).
