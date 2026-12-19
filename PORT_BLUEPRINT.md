# TurboQuant+ & LLMTuning → `llama.cpp` `b13494` Port Blueprint

## Baseline Metadata

- **Worktree branch:** `alicangnll/tq-b13494-base`
- **Untouched `main` SHA (reference source):** `6a2272d11b51951061d15951f114ab5b8ec7a373`
- **Upstream `ggml-org/llama.cpp` tag:** `b13494` (`22089e2be17c78565b3a63f3d3a2285ff008f83e`)
- **Clean `b13494` base commit on this branch:** `f7c0f6083f9a8e59187b367d41b65920339313c5`
- **Verified native architectures in `src/llama-arch.h`:**
  - `LLM_ARCH_QWEN4EXP` (`qwen4exp`, line 56)
  - `LLM_ARCH_GEMMA4` / `LLM_ARCH_GEMMA4_ASSISTANT` (lines 72–73)
  - `LLM_ARCH_MUSE_GLIMMER` / `LLM_ARCH_MUSE_SPARK` (lines 90–91)
  - `LLM_ARCH_INKLING2` / `LLM_ARCH_INKLING2_LOOP` (lines 201–202)
- **Verified native features:** `--lazy-mode` (`LLAMA_LAZY_MODE_*`), `draft-mtp` (`COMMON_SPECULATIVE_TYPE_DRAFT_MTP`)
- **Reading any original `main` file:** `git show main:llama-cpp-turboquant/<relpath>`

---

## Phase 2 Ownership & Shared ABI Contract (Zero File Overlap)

| Worker | Owned Path Scope | Shared Contract Owned By |
|---|---|---|
| **GLM (Section A)** | `llama-cpp-turboquant/ggml/**` | Exposes `ggml.h`, `ggml-cpu.h`, `ggml-quants.h` APIs below |
| **Antigravity (Section B)** | `llama-cpp-turboquant/include/**`, `src/**`, `common/**`, `tools/**`, `tests/**` | Consumes Section A APIs; never edits under `ggml/` |

### Cross-Scope Contract (Both Workers Must Match Exactly)

1. **`enum ggml_type` in `ggml/include/ggml.h`**
   - **Collision in `b13494`:** IDs `41`, `42`, `43` (used by `TURBO3_0`/`TURBO4_0`/`TURBO2_0` on `main`) are now occupied by `GGML_TYPE_Q1_0 = 41`, `GGML_TYPE_Q2_0 = 42`, `GGML_TYPE_F8_E4M3 = 43`, and `GGML_TYPE_PTQ1_0 = 143` with `GGML_TYPE_COUNT = 144`.
   - **Agreed numbering:** Place Turbo types in the unused gap immediately after `F8_E4M3` so `GGML_TYPE_COUNT` stays `144`:
     ```c
     GGML_TYPE_TURBO3_0 = 44, // type_name = "turbo3"
     GGML_TYPE_TURBO4_0 = 45, // type_name = "turbo4"
     GGML_TYPE_TURBO2_0 = 46, // type_name = "turbo2"
     ```
2. **`enum ggml_op` & WHT API in `ggml/include/ggml.h`**
   - Append `GGML_OP_TURBO_WHT` at the end of `enum ggml_op` (after `GGML_OP_SIGMOID_BACK`, bumping `GGML_OP_COUNT` from `101` to `102`).
   - Declare `GGML_API struct ggml_tensor * ggml_turbo_wht(struct ggml_context * ctx, struct ggml_tensor * a, int direction, int group_size, struct ggml_tensor * scale);`
3. **TQR Repack Hijack API in `ggml/include/ggml-cpu.h`**
   - `GGML_BACKEND_API void   ggml_cpu_repack_register_tqr(void * addr, size_t size);`
   - `GGML_BACKEND_API void   ggml_cpu_repack_unregister_tqr(void);`
   - `GGML_BACKEND_API bool   ggml_cpu_repack_is_hijacked(void);`
   - `GGML_BACKEND_API void * ggml_cpu_repack_get_tqr_addr(void);`
4. **CPU Quantization Entrypoints in `ggml/src/ggml-quants.h`**
   - `quantize_turbo{2,3,4}_0`, `quantize_row_turbo{2,3,4}_0{,_ref}`, `dequantize_row_turbo{2,3,4}_0` (included by `src/llama-llmtuning.cpp`).

---

## Section A — `ggml/` Scope (GLM Worker)

### A.1 Upstream Hadamard / FWHT Collision Warning (READ FIRST)

`b13494` introduces native **un-signed Hadamard / FWHT acceleration** via `GGML_HINT_SRC0_IS_HADAMARD = 1` on `GGML_OP_MUL_MAT` across all major backends:
- **Header:** `ggml/include/ggml.h` (`GGML_HINT_SRC0_IS_HADAMARD`)
- **CPU:** `ggml/src/ggml-cpu/ggml-cpu.c` + `ops.cpp` (`ggml_compute_forward_fwht`, `ggml_fwht_load`)
- **Metal:** `ggml/src/ggml-metal/ggml-metal-common.{h,cpp}` (`ggml_metal_op_mul_mat_use_fwht`), `ggml-metal-ops.{h,cpp}` (`ggml_metal_op_fwht`), `ggml-metal-device.{h,cpp,m}` (`ggml_metal_library_get_pipeline_fwht`), `ggml-metal-impl.h` (`ggml_metal_kargs_fwht`), `kernels/misc.metal` (`kernel_fwht`, `kernel_fwht_tg`, `kernel_fwht_<type>_<N>`)
- **CUDA:** `ggml/src/ggml-cuda/fwht.{cu,cuh}` (`ggml_cuda_op_fwht`, `ggml_cuda_op_mul_mat_use_fwht`), `mm.cu`, `ggml-cuda.cu`
- **BLAS / Hexagon:** `ggml-blas.cpp`, `ggml-hexagon/*`

**Rule:** Do **NOT** modify, reuse, or collide with upstream `fwht` / `GGML_HINT_SRC0_IS_HADAMARD` symbols. TurboQuant+ uses **randomized double-sign-flipped WHT** (`turbo_wht_s1`/`s2`) + optional InnerQ scaling via dedicated `GGML_OP_TURBO_WHT` / `ggml_turbo_wht` / `ggml_compute_forward_turbo_wht` / `ggml_metal_op_turbo_wht` / `kernel_turbo_wht` / `turbo-wht.cu`.

---

### A.2 Core `ggml` Files (`ggml/include/` & `ggml/src/`)

| File (under `llama-cpp-turboquant/`) | Action | What Changed on `main` vs `b13494` Caveats |
|---|---|---|
| `ggml/include/ggml.h` | Port | Add `GGML_TYPE_TURBO3_0 = 44`, `GGML_TYPE_TURBO4_0 = 45`, `GGML_TYPE_TURBO2_0 = 46` (keep `GGML_TYPE_COUNT = 144`). Add `GGML_OP_TURBO_WHT` right before `GGML_OP_COUNT` (`102`). Declare `ggml_turbo_wht(...)`. |
| `ggml/include/ggml-cpu.h` | Port | Re-add the 4 `GGML_BACKEND_API ggml_cpu_repack_*_tqr` declarations at end of `extern "C"` block. |
| `ggml/include/ggml-rpc.h` | **NEW FIX** | Line 14 has `static_assert(GGML_OP_COUNT == 101, ...)`. Update to `102` (and bump `RPC_PROTO_PATCH_VERSION` if needed) so compilation succeeds when `GGML_OP_TURBO_WHT` is added. |
| `ggml/src/ggml-common.h` | Port | Re-add `QK_TURBO{2,3,4}`, `block_turbo{2,3,4}_0` structs and `static_assert` size checks. |
| `ggml/src/ggml-quants.h` | Port | Re-add `quantize_row_turbo{2,3,4}_0{,_ref}`, `dequantize_row_turbo{2,3,4}_0`, `quantize_turbo{2,3,4}_0` prototypes. |
| `ggml/src/ggml-turbo-quant.c` | Restore | Copy directly from `main:llama-cpp-turboquant/ggml/src/ggml-turbo-quant.c`. Verify `#include` paths and `GGML_TYPE_TURBO*` usage. |
| `ggml/src/ggml.c` | Port | Add `[GGML_TYPE_TURBO{3,4,2}_0]` entries to `type_traits[GGML_TYPE_COUNT]` (C99 designated initializers; `type_name` = `"turbo3"`, `"turbo4"`, `"turbo2"`). Add `"TURBO_WHT"` to both `GGML_OP_NAME` and `GGML_OP_SYMBOL` (at the end, matching enum position) and update BOTH `static_assert(GGML_OP_COUNT == 101, ...)` at lines 1133 & 1250 to `102`. Add `ggml_turbo_wht()` builder and `GGML_TYPE_TURBO*` cases in `ggml_quantize_chunk()`. |
| `ggml/src/CMakeLists.txt` | Port | Add `ggml-turbo-quant.c` right after `ggml-quants.h` in `ggml-base` sources. |

---

### A.3 CPU Backend (`ggml/src/ggml-cpu/`)

| File | Action | Notes & `b13494` Shifts |
|---|---|---|
| `ggml/src/ggml-cpu/ggml-cpu.c` | Port | Add `[GGML_TYPE_TURBO{3,4,2}_0]` entries to `type_traits_cpu` (`from_float`, `vec_dot = ggml_vec_dot_turbo{2,3,4}_0_f32`, `vec_dot_type = GGML_TYPE_F32`). Handle `GGML_OP_TURBO_WHT` in dispatch switch (`ggml_compute_forward_turbo_wht`), `n_tasks` switch (`n_threads`), and workspace size switch (`cur = 0`). Keep `GGML_HINT_SRC0_IS_HADAMARD` / `ggml_compute_forward_fwht` untouched. |
| `ggml/src/ggml-cpu/ops.h` | Port | Declare `void ggml_compute_forward_turbo_wht(const struct ggml_compute_params * params, struct ggml_tensor * dst);`. |
| `ggml/src/ggml-cpu/ops.cpp` | Port | Port `turbo3_cpu_wht_group_size` hook in `ggml_compute_forward_set_rows` and port `turbo_wht_s1/s2` + `ggml_compute_forward_turbo_wht_f32` / `ggml_compute_forward_turbo_wht`. |
| `ggml/src/ggml-cpu/repack.h` | Port | Re-add the 4 `ggml_cpu_repack_*_tqr` declarations. |
| `ggml/src/ggml-cpu/repack.cpp` | Port | Port `g_tqr_addr` / `g_tqr_size` state, the 4 TQR functions, the hijack check in `ggml_backend_cpu_repack_buffer_set_tensor` (skip repack if `base == g_tqr_addr`), and `ggml_backend_cpu_repack_buffer_type_alloc_buffer` (wrap `g_tqr_addr` via `ggml_backend_cpu_buffer_from_ptr`). Note `b13494` `ggml_backend_buffer_type_i` added `alloc_buffer_n` / `get_alloc_size_n`, which stays `nullptr` — `alloc_buffer` and `set_tensor` signatures are unchanged. |

---

### A.4 Metal Backend (`ggml/src/ggml-metal/`) — MAJOR `b13494` RESTRUCTURE

**Critical architectural change:** `ggml-metal.metal` **NO LONGER EXISTS** in `b13494`. It has been split into **44 modular shader files** under `ggml/src/ggml-metal/kernels/`, compiled either into per-kind embedded ASM libraries (`GGML_METAL_EMBED_LIBRARY=ON`, default) or per-file `.air` objects linked into `default.metallib` (`GGML_METAL_EMBED_LIBRARY=OFF`).

#### New `b13494` Metal File Layout & Where Each TurboQuant+ Piece Goes

| Original `main` Location | `b13494` Target File(s) | Critical Details |
|---|---|---|
| `ggml-metal/turbo-matrices.h`, `turbo-wht.h` | `ggml-metal/kernels/turbo-matrices.h`, `kernels/turbo-wht.h` (or inline into `kernels/`) | **BUILD TRAP:** In `ggml-metal/CMakeLists.txt`, `GGML_METAL_EMBED_LIBRARY=ON` only concatenates/strips `#include` for headers explicitly listed in `HEADERS_FOR_SRC` (`common.h`, `dequantize.h`, `quantize.h`, `fa_common.metal`, `fa_vec_common.metal`). If you add new `#include "turbo-*.h"`, you **MUST** add matching `file(STRINGS ...)` + `HEADERS_FOR_SRC` + `sed` strip rules in `CMakeLists.txt` (both the `if (GGML_METAL_EMBED_LIBRARY)` and `else()` branches!). |
| `ggml-metal.metal` dequantizers (`dequantize_turbo*`) | `ggml-metal/kernels/dequantize.h` | Shared by FA and other kernels. |
| `ggml-metal.metal` quantizers (`quantize_turbo*`) | `ggml-metal/kernels/quantize.h` | Shared by `quantize.metal`. |
| `ggml-metal.metal` `kernel_set_rows_*turbo*` | `ggml-metal/kernels/quantize.metal` | All `kernel_set_rows_*` templates now live here (lines 700+). |
| `ggml-metal.metal` `kernel_turbo_wht` | `ggml-metal/kernels/misc.metal` (or new `kernels/turbo_wht.metal`) | Upstream `kernel_fwht` / `kernel_fwht_tg` live in `kernels/misc.metal` lines 545–695. Keep `kernel_turbo_wht` distinct. |
| `ggml-metal.metal` FA non-vec specializations (`kernel_flash_attn_ext_turbo*`) | **New** `kernels/fa_turbo.metal` (or `fa_turbo{2,3,4}_0.metal`) + `kernels/fa_common.metal` | Follow `kernels/fa_q4_0.metal` pattern (`#include "common.h"`, `"dequantize.h"`, `"fa_common.metal"`). Check `fa_common.metal` for any `TURBO_USE_4MAG` / `TURBO_SPARSE_V` / smem hooks. |
| `ggml-metal.metal` FA vec specializations (`kernel_flash_attn_ext_vec_turbo*`) | **New** `kernels/fa_vec_turbo.metal` (or `fa_vec_turbo{2,3,4}_0.metal`) + `kernels/fa_vec_common.metal` | Follow `kernels/fa_vec_q4_0.metal` pattern (`#include "common.h"`, `"dequantize.h"`, `"fa_vec_common.metal"`). Note `b13494` added `_q1_ne2`, `_q2_ne2`, `_q4_ne4` vec variants — verify `ggml-metal-device.cpp` pipeline lookup names match! |
| `ggml-metal/CMakeLists.txt` + `ggml-metal-device.m` | Both files | **MUST** register any new `.metal` file in BOTH `METALLIB_KERNEL_SOURCES` (`CMakeLists.txt`) AND the `GGML_METAL_LIBS` X-macro (`ggml-metal-device.m` lines 115–160). |
| `ggml-metal-impl.h` | Port | **COLLISION:** `#define FC_TURBO_WHT 1700` on `main` now collides with upstream `#define FC_NORM 1700` (upstream goes up to `#define FC_GROUP_NORM 2500`). **Renumber to `#define FC_TURBO_WHT 2600`**. Re-add `ggml_metal_kargs_turbo_wht` (do not collide with `ggml_metal_kargs_fwht`). |
| `ggml-metal-device.{h,cpp,m}` | Port | Add `ggml_metal_library_get_pipeline_turbo_wht`, turbo FA/set_rows pipeline support, `GGML_OP_TURBO_WHT` & turbo types in `ggml_metal_device_supports_op`. Port `TURBO_USE_4MAG` / `TURBO_SPARSE_V` preprocessor macros in `ggml-metal-device.m` (`prep` dictionary around line 465; note `prep` is used when `GGML_METAL_EMBED_LIBRARY=ON` compiles embedded sources at runtime). |
| `ggml-metal-ops.{h,cpp}` | Port | Add `ggml_metal_op_turbo_wht` + dispatch case for `GGML_OP_TURBO_WHT`. Update `ggml_metal_op_set_rows` for turbo types + WHT group_size param. Update `ggml_metal_op_flash_attn_ext_use_vec` (port `TURBO_FORCE_NONVEC` and mixed K/V turbo rules). **NEW in `b13494`:** Check `ggml_metal_op_flash_attn_ext_use_tensor()` (line 3333 — MUST return `false` for turbo K/V types on M5+ so `fa_tensor.metal` is not dispatched!), `ggml_metal_op_flash_attn_ext_kv_type()` / `dequant_kv()` (lines 3458–3505), and `FATTN_SMEM` / threadgroup memory sizing. |

---

### A.5 CUDA / HIP Backends (`ggml/src/ggml-cuda/`, `ggml/src/ggml-hip/`, `ggml/cmake/common.cmake`)

| File | Action | Notes & `b13494` Shifts |
|---|---|---|
| `ggml/cmake/common.cmake` | **NEW LOCATION** | In `b13494`, FA template instance selection moved out of `ggml-cuda/CMakeLists.txt` and `ggml-hip/CMakeLists.txt` into `function(ggml_cuda_fattn_instances DIR OUT_SRCS)` in `ggml/cmake/common.cmake` (lines 60+). Register turbo FA combinations (`turbo{2,3,4}_0` × `turbo{2,3,4}_0`/`q8_0`) here (or append in `ggml-cuda`/`ggml-hip` CMakeLists). |
| `ggml/src/ggml-cuda/turbo-quant.cuh`, `turbo-wht.{cu,cuh}`, `turbo-innerq.{cu,cuh}` | Restore | Copy from `main`. Note `ggml-cuda/CMakeLists.txt` globs `*.cu` / `*.cuh`, so new `.cu` files are picked up automatically. Keep separate from upstream `fwht.{cu,cuh}`. |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-*turbo*.cu` (15 files) | Restore | Copy all 15 files from `main`. Verify macro/template signature against `b13494` `fattn-vec.cuh` + **new `fattn-vec-quant.cuh`**. |
| `ggml/src/ggml-cuda/convert.cu`, `dequantize.cuh`, `set-rows.cu`, `fattn.cu`, `fattn-common.cuh`, `fattn-vec.cuh`, `fattn-vec-quant.cuh`, `fattn-mma-f16.cuh`, `ggml-cuda.cu` | Port | Port turbo quant/dequant, `set-rows` WHT, `GGML_OP_TURBO_WHT` dispatch in `ggml-cuda.cu`, and FA vec/MMA hooks. Note `b13494` split quantized FA vec helpers into `fattn-vec-quant.cuh` and added `fattn-tile.{cu,cuh}`. |

---

## Section B — `src/`, `common/`, `include/`, `tools/` Scope (Antigravity Worker)

### B.1 Critical `b13494` API & Architecture Shifts (READ FIRST)

1. **Upstream `b13494` Auto-Enables Hadamard KV Rotation on ALL Quantized KV Types — DOUBLE-ROTATION HAZARD!**
   - In `src/llama-kv-cache.cpp` lines 311–326:
     ```cpp
     bool attn_rot_k = !attn_rot_disable && n_embd_head_k_all > 0 && ggml_is_quantized(type_k) && hparams.n_embd_head_k() % 64 == 0;
     const bool attn_rot_v = !attn_rot_disable && n_embd_head_v_all > 0 && ggml_is_quantized(type_v) && hparams.n_embd_head_v() % 64 == 0;
     ```
   - Because `GGML_TYPE_TURBO{2,3,4}_0` have `is_quantized = true`, `b13494` will automatically create `k_rot`/`v_rot` Hadamard matrices and run `llama_mul_mat_hadamard()` in `src/llama-graph.cpp` (`build_attn` lines 3585–3636, `build_attn_iswa_impl` lines 3868–3930)!
   - **MANDATORY FIX:** Exclude `GGML_TYPE_TURBO2_0`, `GGML_TYPE_TURBO3_0`, `GGML_TYPE_TURBO4_0` from `attn_rot_k` and `attn_rot_v` in `src/llama-kv-cache.cpp` so TurboQuant+'s own `ggml_turbo_wht` + fused `set_rows` WHT runs without double-rotation or head-dim padding conflicts!
2. **Upstream `--lazy-mode` vs TurboQuant+ `use_lazy`/`lazy_window`:**
   - `b13494` added `--lazy-mode` (`LLAMA_LAZY_MODE_AUTO/ON/OFF` in `include/llama.h`, `common/arg.cpp`, `src/llama-model-loader.h`) for on-demand tensor loading. This is completely unrelated to TurboQuant+'s hot/cold KV cache `use_lazy` / `lazy_window` (`TURBO_LAZY_WINDOW` env var in `src/llama-kv-cache.cpp`). Keep them strictly separate and do not touch `params.lazy_mode`.
3. **Model Builders Moved to `src/models/` & New `b13494` Attention Paths:**
   - All model builders live in `src/models/*.cpp` (including `qwen4exp.cpp`, `gemma4.cpp`, `gemma4-assistant.cpp`, `inkling2.cpp`, `inkling2-loop.cpp`, `muse-glimmer.cpp`, `muse-spark.cpp`).
   - `gemma4.cpp` and `muse-glimmer.cpp` use `build_attn_inp_kv_iswa()` → `llm_graph_context::build_attn(...)` → `build_attn_iswa_impl(...)` in `src/llama-graph.cpp`.
   - `qwen4exp.cpp` uses `build_attn()` for standard full-attention layers AND a custom `llama_model_qwen4exp::graph::build_attn_qsa()` (lines 1239–1315) that calls `mctx_cur->cpy_k/v`, `get_k/v`, and `build_attn_mha()` directly for QSA sparse attention layers! Check whether `build_attn_qsa` needs the same turbo Q/output `ggml_turbo_wht` guard if turbo KV is enabled on `qwen4exp`.
4. **Expanded KV Cache & Memory Hierarchy in `b13494`:**
   - New memory subclasses exist: `llama-kv-cache-dsa.{h,cpp}`, `llama-kv-cache-dsa-iswa.{h,cpp}`, `llama-kv-cache-dsv4.{h,cpp}`, `llama-kv-cache-msa.{h,cpp}`, `llama-memory-hybrid-idx.{h,cpp}`, `llama-memory-hybrid-iswa.{h,cpp}`.
   - `llama-memory.h` virtual methods (`get_layer_k`/`get_layer_v`, `get_turbo_rot_*`, `get_turbo_innerq_scale_inv`) have default `return nullptr` implementations, so only `llama-kv-cache.{h,cpp}`, `llama-kv-cache-iswa.{h,cpp}`, `llama-memory-hybrid.{h,cpp}`, and `llama-memory-hybrid-iswa.{h,cpp}` need overrides to support standard, SWA (Gemma4/Muse), and Hybrid (Qwen4/Qwen3.5) models.
5. **CLI & `llama-bench` Refactors in `b13494`:**
   - `LLAMA_ASCII_LOGO` and the startup banner moved from `tools/cli/cli.cpp` into **`tools/cli/cli-context.cpp`** (lines 42, 429).
   - `tools/llama-bench/llama-bench.cpp` no longer has its own hardcoded cache-type string switch — it now calls `common_parse_kv_cache_type(t)` from `common/arg.cpp` (`kv_cache_types` vector, lines 281–301). Adding `GGML_TYPE_TURBO{2,3,4}_0` to `kv_cache_types` in `common/arg.cpp` automatically enables `-ctk`/`-ctv turbo2|turbo3|turbo4` in `llama-cli`, `llama-server`, AND `llama-bench`!
   - `tools/server/*.cpp` had **zero** C++ TurboQuant+ changes on `main` (only `bundle.js`/`bundle.css` matched unrelated strings).

---

### B.2 File-by-File Port Plan (`include/`, `src/`, `common/`, `tools/`, `tests/`)

| File (under `llama-cpp-turboquant/`) | Action | What Changed on `main` vs `b13494` Integration Notes |
|---|---|---|
| `include/llama.h` | Port | Add `bool turbo_async;` and `float sparse_v_thresh;` to `struct llama_context_params` (place `float sparse_v_thresh;` near `type_k`/`type_v` and `bool turbo_async;` in the trailing `bool` group per the struct alignment comment in `b13494`). |
| `src/llama-llmtuning.h`, `src/llama-llmtuning.cpp` | Restore & Verify | Copy from `main`. All `llama_layer` tensor fields it accesses (`wq`, `wk`, `wv`, `wo`, `wqkv`, `attn_norm`, `ffn_gate`, `ffn_down`, `ffn_up`, `ffn_norm`) still exist unchanged in `b13494` `src/llama-model.h` (lines 281–361). Verify `#include "../ggml/src/ggml-quants.h"` and `memory->get_layer_k/v(il)`. |
| `src/llama-repack.h`, `src/llama-repack.cpp` | Restore & Verify | Copy from `main`. Verify `model->layers[i]` access and `ggml_backend_buffer_is_host(t->buffer)`. |
| `src/turbo-rotation-data.h`, `src/turbo-rotation-data-32.h` | Restore | Copy directly from `main`. |
| `src/CMakeLists.txt` | Port | Add `llama-llmtuning.cpp` and `llama-repack.cpp` to `llama` library sources. |
| `src/llama-memory.h` | Port | Add virtual `get_turbo_rot_forward()`, `get_turbo_rot_inverse()`, `get_turbo_innerq_scale_inv()` to `llama_memory_context_i` and `get_layer_k(int32_t il)`, `get_layer_v(int32_t il)` to `llama_memory_i`. |
| `src/llama-memory-hybrid.{h,cpp}` (+ check `llama-memory-hybrid-iswa.{h,cpp}`) | Port | Delegate `get_turbo_rot_*` / `get_turbo_innerq_scale_inv` to `ctx_attn` (and `get_layer_k/v` to `mem_attn` so LLMTuning KV compression works on hybrid models like Qwen4/Qwen3.5). |
| `src/llama-kv-cache.{h,cpp}` | Port | **1)** Exclude `GGML_TYPE_TURBO{2,3,4}_0` from upstream `attn_rot_k` / `attn_rot_v` (lines 311–326) to prevent double-rotation! **2)** Port 128-aligned head-dim padding for turbo types in K/V allocation, `cpy_k`/`cpy_v` (passing WHT group_size via `op_params`), and `get_k`/`get_v`. **3)** Port per-layer type override (`TURBO_LAYER_TYPES`), lazy hot/cold zone (`TURBO_LAZY_WINDOW`), rotation/InnerQ tensors (`turbo_rotation`, `turbo_rotation_inv`, `turbo_innerq_scale_inv`), and `get_layer_k`/`get_layer_v` overrides. |
| `src/llama-graph.cpp` | Port | Port turbo Q padding + forward `ggml_turbo_wht(ctx0, q, 0, 128, ...)` and attention output inverse `ggml_turbo_wht(ctx0, cur, 1, 128, ...)` in: **(a)** `build_attn(llm_graph_input_attn_kv *, ...)` (lines 3570–3645), **(b)** `build_attn(llm_graph_input_attn_k *, ...)` (MLA K-only, lines 3677–3770), **(c)** `build_attn_iswa_impl(...)` (lines 3840–3940 — covers Gemma4 & Muse-Glimmer!). Check `build_attn_mha` (line 3257) for turbo contiguity/layout guards. Note `b13494` `build_attn_mha` gained `kv_rows`, `bias_idxs`, `k_scale`, `v_scale` params. |
| `src/llama-model.{h,cpp}` | Port | Add `tqr_addr`, `tqr_size`, `tqr_mapping_path` to `llama_model` (`llama-model.h`) and cleanup (`munmap`, `ggml_cpu_repack_unregister_tqr()`, `unlink`) in `~llama_model()` (`llama-model.cpp`). |
| `src/llama.cpp` | Port | In `llama_model_load(...)` (line 316, signature gained `metadata`, `set_tensor_data`, `set_tensor_data_ud` in `b13494`), port early `.tqr` detection (`llama_mmap_file` + `ggml_cpu_repack_register_tqr` + assign `model_ptr->tqr_*`). Include `"llama-repack.h"` and `"ggml-cpu.h"`. |
| `src/llama-context.{h,cpp}` | Port | Add `llama-llmtuning.h`, `tuning_eval_callback`, `attn_ends`, `ffn_ends`, `std::unique_ptr<llama_tuning_session> tuning_session` to `llama_context`. In `llama_context::llama_context`, wire `cparams.turbo_async`, `cparams.sparse_v_thresh`, auto-enable `tuning_session` when turbo cache type or `TURBO_ASYNC_PIPELINE` is set, and hook `tuning_eval_callback` into `sched` eval callback. Remember `llama_context_default_params()` in `llama-context.cpp` (around line 4849) for default values (`turbo_async = false`, `sparse_v_thresh = 1e-6f`). |
| `common/common.{h,cpp}` | Port | Add `bool turbo_async = false;` and `float sparse_v_thresh = 1e-6f;` to `common_params`; propagate to `cparams` and set `TURBO_SPARSE_V_THRESHOLD` env var in `common_context_params_to_llama()`. |
| `common/arg.cpp` | Port | Add `GGML_TYPE_TURBO2_0`, `GGML_TYPE_TURBO3_0`, `GGML_TYPE_TURBO4_0` to `kv_cache_types` (lines 281–292). Add `--turbo-async` / `--no-turbo-async` (`LLAMA_ARG_TURBO_ASYNC`) and `--sparse-v-threshold` (`LLAMA_ARG_SPARSE_V_THRESHOLD`). In `-ctk`/`--cache-type-k` (line 2481) and `-ctv`/`--cache-type-v` (line 2494) handlers, auto-set `params.turbo_async = true` when a turbo type is selected. Do **NOT** touch `-lzm` / `--lazy-mode`. |
| `tools/cli/cli-context.cpp` | Port | Suppress `LLAMA_ASCII_LOGO` banner (line 429) when turbo mode is active (this logic moved here from `tools/cli/cli.cpp`). |
| `tools/llama-bench/llama-bench.cpp` | Verify Only | Already calls `common_parse_kv_cache_type(t)` (lines 616, 635) — works automatically once `common/arg.cpp` adds turbo types to `kv_cache_types`! |
| `tests/test-turbo-quant.c`, `scripts/turbo-quality-gate.sh` | Optional Restore | Restore from `main` if desired for Phase 3 verification (check `tests/CMakeLists.txt` if registering `test-turbo-quant`). |

---

## Verification Checklist for Phase 2 Integration

1. **Zero overlap check:** GLM touches only `llama-cpp-turboquant/ggml/**`; Antigravity touches only `include/**`, `src/**`, `common/**`, `tools/**`, `tests/**`.
2. **Build check (macOS Metal + CPU):** `cmake -B build -DGGML_METAL=ON` compiles cleanly (both `GGML_METAL_EMBED_LIBRARY=ON` and `OFF` if tested), with no `GGML_OP_COUNT` `static_assert` failures in `ggml.c` or `ggml-rpc.h` and no `FC_TURBO_WHT` constant collision.
3. **Smoke test:** Run `llama-cli -m <model> --cache-type-k turbo4 --cache-type-v turbo3` (and `turbo2`) and verify:
   - `n_rot_k = 0, n_rot_v = 0` in logs (no upstream Hadamard double-rotation).
   - `llama-bench -ctk turbo4 -ctv turbo3` parses cleanly.
   - New architectures (`qwen4exp`, `gemma4`, `inkling2_loop`, `muse-glimmer`) remain intact.
