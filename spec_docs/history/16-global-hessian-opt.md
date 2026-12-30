# Global Hessian Calibration & PTQ Solver Optimization Study

- **Branch**: `feat/global-hessian-opt` (based on `639781d`)
- **Date**: 2026-12-30
- **Goal**: Systematically evaluate, implement, and benchmark Phase 0 (Global Hessian calibration) and Phase 1 (PTQ solver, AWQ-Lite, metrics) optimizations across both NVIDIA CUDA and AMD ROCm hardware.
- **Adoption Policy**:
  - **Lossless or quality-neutral + faster** → adopt as default.
  - **Large speedup with minor quality trade-off** → expose as opt-in option.
  - **Small speedup with measurable quality loss or high complexity** → reject and document here.

---

## 1. Test Environment & Workload

| Host | GPU (tested solo for timings, 3–4× for pixel `compare`) | Architecture / Stack | Checkpoint | Storage |
|---|---|---|---|---|
| `ai-45` | 4× NVIDIA RTX 3090 24 GiB | Ampere `SM 8.6`, CUDA, Triton 3.9.0 | `anima-turbo-v1.0.safetensors` (224 quant / 280 cal layers) | `/tmp` on SATA SSD (`/dev/sdc2`, cold reads via `ColdSafetensorsReader`) + `/dev/shm` tmpfs check |
| `ai-12` | 4× AMD Radeon AI PRO R9700 32 GiB | RDNA4 `gfx1201`, ROCm, Triton 3.9.0 | `anima-turbo-v1.2b.safetensors` (224 quant / 280 cal layers) | `/tmp` on 61 GiB tmpfs |

- **Calibration workload**: 32 prompts (`default-64.txt`[:32]), `resolution: 1024`, `aspect_ratios: ["1:1", "2:3", "3:2"]`, `steps: 8`, `cfg: 1.0`, `seed: 0`, `hessian_dtype: fp32` (~3.2 GiB bundle), `compute_dtype: auto`.
- **Multi-resolution VRAM check**: `resolution: [1024, 1536]`, `aspect_ratios: ["1:1", "2:3", "3:2"]` (6 buckets), 12 prompts on RTX 3090.
- **Quality evaluation**: 32-sample multi-AR (`1024px`, `1:1, 2:3, 3:2`) `main.py compare --pixels final --no-cache` against `spec_docs/benchmarks/data/anima-eval32.json` (`steps=8, cfg=1.0`). Note that `comfy_kitchen` executes algebraically exact W4A4 NVFP4+AWQ (`quantize_nvfp4` → `dequantize_nvfp4` → `F.linear`) on pre-Blackwell / RDNA4 GPUs, so pixel fidelity metrics match Blackwell W4A4 numerically.

---

## 2. Executive Summary of Decisions

| Phase / Item | Files | Speedup (Verified) | Parity / 32-Sample Quality | Decision |
|---|---|---|---|---|
| **A-1**: `inference_mode` zero-probe dedup, `_DeltaSharedTracker` fix, cached `_pause_malloc_graph`, alias `input_amax` skip | `dedup.py`, `hooks.py` | Phase 0 `-4.6s` to `-9.5s` (`-7.5%` to `-15.4%` overhead) | Bit-exact (`0.000e+00`) | **Adopted (default)** |
| **A-2**: SYRK lower-tri L2 swizzle (`GROUP_M=8`), vendor warps/stages, zero-alloc `vector_norm(inf)` | `syrk.py`, `hooks.py` | SYRK+amax `1.22×–1.70×`; Phase 0 additional `-5.5s` to `-7.1s` | Bit-exact (`0.000e+00`) | **Adopted (default)** |
| **A-3**: Bucket-grouped largest-area-first prompt order | `calibration.py` | Phase 0 additional `-1.8s` to `-2.8s`; multi-res peak VRAM `-0.68 GiB` (`-10.8%`) | Exact `input_amax`, `rel_diff ~1.6e-6` (FP32 sum order) | **Adopted (default)** |
| **A-4**: Zero-copy inner `otfg` loop, cached `_scale_zero` (35,840 syncs removed), strided `nvfp4_sweep_diag_inplace`, binary-search Triton `w4a8_fit` | `ldlq.py`, `gptq.py`, `nvfp4.py`, `nvfp4_sweep.py`, `w4a8_fit.py` | `asym_w4a8_int8` **`2.69×`** (3090) / **`1.46×`** (R9700); `nvfp4`+AWQ `1.37×` / `1.27×` | Byte-exact NVFP4 (`0/1797`), exact W4A8 (`100.00%` FP8 bit match) | **Adopted (default)** |
| **A-5**: Async batched `metrics.measure_async`, diagnostic `_tf32` in `weighted()`, single-chunk reuse | `metrics.py`, `pipeline.py` | Phase 1 `-0.6s` to `-1.0s` (eliminates ~224–600 syncs) | Byte-exact (`0/1133`, `0/1797`) | **Adopted (default)** |
| **B-1**: `AWQ-Lite` strided `N_sub=1024` + exact `O(K)` global `s_global` + 2-stage coarse-to-fine `alpha` search | `awq.py` | AWQ search **`3.21×`** (3090) / **`2.69×`** (R9700); Phase 1 `nvfp4`+AWQ **`2.50×`** (3090) / **`1.77×`** (R9700) | Quality-neutral / slight gain (`+0.36` / `+0.51 dB` SNR on v1.0 / v1.2b); `N_sub=512` regressed (`-0.14` to `-0.27 dB`) | **Adopted (`max_rows=1024, two_stage=True`)** |
| **B-2**: Trajectory-preserving step striding (`step_stride=2`, `even` / `stagger`) | Prototype only | Phase 0 `-14.8%` to `-15.4%` (`~17s`) | 4-bit `convrot_w4a4` regressed on both models (`-0.29` to `-0.58 dB` SNR, tail `min_snr 2.97→-1.96` & `3.84→1.09`, `lpips_max 0.545→0.658`) | **Rejected** |
| **C**: Bucket-wise (`W×H`) atomic cache shards | Analysis only | `0%` exact reuse when adding ARs at fixed prompt count | Lossless, but 3×–6× FP32 disk bloat (`60–120 GiB`/model) + complex cache divergence | **Rejected** |
| **Other**: `CombinedLinear` bypass | ComfyUI audit | `0.00s` on target DiTs (only `comfy/ldm/sensenova` uses it) | N/A | **Not applicable** |
| **Other**: Prompt micro-batching (`B=2..4`), Phase 1 multi-GPU | Analysis only | Situational (high VRAM / I/O bound) | Variable-length CLIP padding risk; Phase 1 already `11.5–17.0s` compute on `/dev/shm` | **Deferred** |

---

## 3. Baselines (`639781d`) & Bottleneck Profile

### Pure BF16 Floor vs Phase 0 Baseline (32p × 8s, 1024px 3-AR, FP32 Hessian)

| Stage | RTX 3090 (`anima-turbo-v1.0`) | AMD R9700 (`anima-turbo-v1.2b`) |
|---|---|---|
| Pure BF16 sampling loop (round-robin / grouped) | `63.30 s` / `63.75 s` (total `67.25 s`) | `68.00 s` / `67.51 s` (total `73.02 s`) |
| Phase 0 Global cal (no AWQ) | `124.2 s` cal (`157.04 s` wall; **`+60.9 s`** overhead) | `129.6 s` cal (`132.79 s` wall; **`+61.6 s`** overhead) |
| Phase 0 Global cal (with AWQ piggyback) | `130.5 s` cal (`163.26 s` wall) | `133.6 s` cal (`137.15 s` wall) |

### Phase 1 Baseline (`639781d`, 224 quantized layers, LDLQ)

| Format / Config | RTX 3090 (`/tmp` SATA SSD) | AMD R9700 (`/tmp` tmpfs) |
|---|---|---|
| `int8_tensorwise` (`mse, actorder: true`) | `25.8 s` (`28.75 s` wall; `39.03 dB, w_err 0.22%`) | `16.4 s` (`19.16 s` wall; `39.01 dB, w_err 0.22%`) |
| `convrot_w4a4` (`mse, actorder: true`) | `20.1 s` (`22.91 s` wall; `16.82 dB, w_err 2.52%`) | `17.8 s` wall (`16.82 dB, w_err 2.52%`) |
| `asym_w4a8_int8` (`amax, actorder: group`) | `74.3 s` (`77.18 s` wall; `20.49 dB, w_err 1.65%`) | `29.6 s` (`32.28 s` wall; `20.49 dB, w_err 1.67%`) |
| `nvfp4`+AWQ (`amax, actorder: group`) | `49.3 s` (`52.27 s` wall; `18.42 dB, w_err 1.94%`) | `46.3 s` (`49.14 s` wall; `18.45 dB, w_err 1.98%`) |

Baseline `nvfp4`+AWQ 224-layer profile breakdown:
- **RTX 3090** (SATA SSD): `H_load+unpack 16.06 s (35.3%)`, `AWQ search 12.03 s (26.5%)`, `LDLQ solve 16.02 s (35.2%)`, `metrics 1.33 s (2.9%)`. (INT8 LDLQ: `solve 7.87 s`, `metrics 1.47 s (15.8%)`.)
- **AMD R9700** (tmpfs): `H_load+unpack 1.74 s (4.1%)`, `AWQ search 17.66 s (41.5%)`, `LDLQ solve 21.83 s (51.3%)`, `metrics 1.36 s (3.2%)`.

---

## 4. Phase A — Lossless Optimizations

### Step A-1: `inference_mode` Zero-Probe Dedup & Hook Fast Path (`dedup.py`, `hooks.py`)
- **Root cause**: Under `torch.inference_mode()`, `x.is_inference()` is `True`, so `_tensor_version(x)` returned `None`. On every forward step, `SharedInputTracker` computed `_tensor_probe(x)` on owners and ran `bool(torch.equal(...))` on aliases (~28,416 forced GPU→CPU stream synchronizations per 32p×8s Anima run). Additionally, `_DeltaSharedTracker.try_dedup()` computed and discarded `_tensor_probe(rf)` every call, `_pause_malloc_graph()` re-ran `import comfy.model_prefetch` ~71,680 times, and alias hits still launched redundant `torch.maximum` ops for `input_amax`.
- **Change**:
  - Matched `AWQCollector`'s proven invariant in `SharedInputTracker` and `_DeltaSharedTracker`: verify `_tensor_probe` during Call 0 `_discover` (and always on CPU), hold a strong reference to `raw_x` in `_rewind` (preventing allocator `data_ptr()` ABA reuse), and skip steady-state CUDA/HIP GPU→CPU probes.
  - Cached `_pause_malloc_graph()` lookup via `sys.modules.get("comfy.model_prefetch")`.
  - Skipped redundant per-step `input_amax` updates on steady-state alias hits while preserving exact `input_amax` upon divergence via `_prev_owner_amax` + `on_materialize` callback.
- **Verified results** (bit-exact `0.000e+00` Hessian & exact `input_amax` on both GPUs):
  - RTX 3090: Phase 0 `124.2 s → 118.6 s` (`-5.6 s`); with AWQ `130.5 s → 123.7 s` (`-6.8 s`).
  - AMD R9700: Phase 0 `129.6 s → 125.0 s` (`-4.6 s`); with AWQ `133.6 s → 124.1 s` (`-9.5 s`).

### Step A-2: SYRK L2 Swizzling, Launch Tuning & Zero-Alloc `input_amax` (`syrk.py`, `hooks.py`)
- **Kernel ablation (critical negative findings)**:
  - **`COALESCE_A` (`tl.trans(a_t)`)**: Regressed performance by **7–63%** on both RTX 3090 and AMD R9700 because Triton already lowers transposed `a` loads directly to hardware `ldmatrix.trans` (NVIDIA) / WMMA LDS instructions (AMD); explicit `tl.trans` forced extra shared-memory round-trips. **Rejected.**
  - **In-loop `UPDATE_AMAX` (`tl.max(tl.abs(b))` + `atomic_max` on diagonal tiles)**: Increased register pressure across all tiles in the single compiled kernel, slowing down off-diagonal tiles more than the standalone `amax` cost. **Rejected.**
- **Adopted winner across both vendors**:
  - Exact bijective 2D lower-triangular L2 cache swizzling (`GROUP_M=8` when `tile >= 128 and t_tiles > 4`) with zero wasted CTAs (column-major rectangular strips + local diagonal-corner triangle map).
  - Vendor-tuned launch parameters: `num_warps=4, num_stages=3` for NVIDIA CUDA BF16/FP16; `num_warps=8, num_stages=2` for AMD ROCm and FP32 (avoiding RDNA4 LDS spills).
  - Replaced `x.abs().amax().float()` with zero-allocation single-pass `_abs_amax(x) = torch.linalg.vector_norm(x, ord=float("inf")).float()` (`2.4×–2.9×` faster, bit-exact on CPU/CUDA/ROCm) in `HessianCollector` and `InputAmaxCollector`.
- **Standalone SYRK + `amax` microbenchmark**:
  - RTX 3090: `4096×8192`: `4.43 → 3.33 ms` (`1.33×`); `8704×8192`: `9.09 → 6.64 ms` (`1.37×`); overall `1.22×–1.70×` across tested shapes.
  - AMD R9700: `4096×8192`: `4.27 → 3.12 ms` (`1.37×`); `8704×8192`: `9.65 → 6.98 ms` (`1.38×`); overall `1.03×–1.38×`.
- **Verified end-to-end Phase 0** (bit-exact `0.000e+00`):
  - RTX 3090: `118.6 s → 113.1 s` (`-11.1 s` vs base); with AWQ `123.7 s → 119.2 s` (`-11.3 s` vs base).
  - AMD R9700: `125.0 s → 117.9 s` (`-11.7 s` vs base); with AWQ `124.1 s → 117.1 s` (`-16.5 s` vs base).

### Step A-3: Bucket-Grouped Largest-Area-First Prompt Ordering (`calibration.py`)
- **Change**: Added `_bucket_grouped_order(buckets, indices)` sorting prompts by `(-w * h, -w, -h, pos)` in `_collect`, `calibrate_input_amax`, and `calibrate_awq`. Running identical `(W, H)` shapes contiguously avoids per-prompt SDPA/RoPE workspace reallocations, and running largest-area buckets first lets the PyTorch caching allocator allocate peak buffers once without fragmenting around smaller buckets.
- **Verified results** (exact `input_amax`, `max_rel_diff ~1.6e-6` from FP32 summation order):
  - RTX 3090 (1024px 3-AR 32p): `113.1 s → 110.3 s` (`WALL 134.24 s` vs `157.04 s`; **`-13.9 s` cal / `-22.8%` Phase 0 overhead**).
  - AMD R9700 (1024px 3-AR 32p): `117.9 s → 116.1 s` (`WALL 124.44 s` vs `132.79 s`; **`-13.5 s` cal / `-21.9%` Phase 0 overhead**).
  - Multi-resolution `[1024, 1536] × 3 AR` 12p (RTX 3090): `64.75 s → 62.80 s` (`-3.0%`), peak VRAM reserved **`6.30 GiB → 5.62 GiB`** (**`-0.68 GiB / -10.8%`**).

### Step A-4: Group-Scale PTQ Solver & Kernel Optimizations (`ldlq.py`, `gptq.py`, `nvfp4.py`, `nvfp4_sweep.py`, `w4a8_fit.py`)
- **Root causes discovered**:
  1. `ldlq.py` / `gptq.py` allocated `.contiguous()` copies of `Tg`, `Wg`, `Lug` and copied outputs back on every 16-column `otfg` group (~512× per `K=8192` layer), even though `launch_ptq_block` already accepts arbitrary 2D strides.
  2. `nvfp4.py:fit_group` checked `if float(s.float()) == 0.0:` on every single 16-column group — triggering **35,840 forced GPU→CPU stream synchronizations** per Anima build!
  3. `nvfp4_sweep_diag` ran ~16 kernels + temporary allocations per group before scattering into `block_scale`, `_total`, and `_inv`.
  4. `w4a8_fit.py` cast via `.to(tl.float8e4nv)`, forcing SM 8.0/8.6 (RTX 3090/A100) and RDNA3 onto the slow Python loop fallback (`74.3 s` on RTX 3090).
- **Changes**:
  - Removed inner `.contiguous()` / `empty_like` / copy-back in `ldlq.py` and `gptq.py`, passing strided views of the 128-column panel directly to `launch_ptq_block`.
  - Cached `"_scale_zero"` once in `NVFP4.freeze()` and added strided fused `nvfp4_sweep_diag_inplace()` writing `block_scale`, `_total`, and `_inv` in place (collapsing 16 kernels + 1 sync + temp allocs per group to 2 kernels + 0 syncs + 0 allocs).
  - Replaced `tl.float8e4nv` in `w4a8_fit.py` with a 7-step binary search over the 128-entry `fp8_tbl_ptr`, unlocking fused Triton `w4a8_fit` on SM 8.0/8.6 and RDNA3 (verified **100.00% FP8 bit-exact `0.00e+00`** vs PyTorch fallback on RTX 3090).
- **Verified results** (byte-exact `0/1797` & `0/1798` diff tensors for NVFP4; exact metrics for W4A8):
  - RTX 3090 (`/tmp` SATA SSD): `asym_w4a8_int8` **`74.3 s → 27.6 s`** (**`2.69×`**, `-46.7 s`; **`14.3 s`** on `/dev/shm`!); `nvfp4`+AWQ `49.3 s → 36.0 s` (**`1.37×`**, `-13.3 s`).
  - AMD R9700 (`/tmp` tmpfs): `asym_w4a8_int8` **`29.6 s → 20.3 s`** (**`1.46×`**, `-9.3 s`); `nvfp4`+AWQ `46.3 s → 36.6 s` (**`1.27×`**, `-9.7 s`).

### Step A-5: Async Batched Metrics & Diagnostic TF32 (`metrics.py`, `pipeline.py`)
- **Change**: Enabled `_tf32` inside diagnostic `metrics.weighted()` (zero effect on quantized weights), reused single-chunk `orig.float()`/`d` when `N <= 4096`, replaced `d.abs().max()` with `vector_norm(inf)`, and added `measure_async()` + `resolve_metrics()` so `metrics_mode == "summary"` performs a single batched GPU→CPU `.tolist()` transfer after all layers finish instead of stalling the pipeline per layer.
- **Verified results** (byte-exact checkpoints: `0/1133`, `0/1133`, `0/1797`):
  - RTX 3090: `int8` `25.8 s → 25.0 s` (`/dev/shm`: `13.7 s`), `convrot_w4a4` `20.1 s → 19.5 s` (`/dev/shm`: `11.5 s`).
  - AMD R9700: `int8` `16.4 s → 15.7 s`, `convrot_w4a4` `17.8 s → 16.8 s` (`15.5–15.6 s` warm).

---

## 5. Phase B — Approximate Optimizations

### Phase B-1: `AWQ-Lite` Row Subsampling + Exact Global Scale + 2-Stage Search (`awq.py`) — **ADOPTED**
- **Design**: `alpha` is a single scalar shared across all `N` output rows. Computing full-matrix channel scale `w_sc` and column-max `w_col_amax = w.abs().amax(dim=0).float()` once preserves exact candidate scales `s_j(alpha)` and exact `O(K)` global tensor scale `s_global = qtype.make_scale((w_col_amax / pqs_safe).unsqueeze(0), ctx)` while evaluating the W4A4 MSE objective on `max_rows = 1024` evenly strided output channels (`torch.linspace(0, N - 1, max_rows).round().long()`). When `len(alphas) >= 7`, a 2-stage coarse-to-fine search evaluates stride-2 points + endpoints (`6` points at `alpha_step=0.1`) followed by the two immediate neighbors around the coarse optimum (`7–8` evaluations vs `11`).
- **Standalone AWQ search timing (224 layers)**:
  - RTX 3090: `12.63 s (base)` → `8.65 s (full_2s)` → **`3.94 s (sub1024_2s, 3.21×)`** / `2.73 s (sub512_2s, 4.63×)`.
  - AMD R9700: `18.50 s (base)` → `12.36 s (full_2s)` → **`6.87 s (sub1024_2s, 2.69×)`** / `5.52 s (sub512_2s, 3.35×)`.
- **End-to-end Phase 1 `nvfp4`+AWQ LDLQ (committed `awq.py`)**:
  - RTX 3090 (`/tmp` SATA SSD): `49.3 s (base)` → `36.0 s (Phase A)` → **`19.7 s`** (`WALL 22.55 s`, **`2.50×`** total; **`17.0 s`** / `WALL 19.76 s` on `/dev/shm`).
  - AMD R9700 (`/tmp` tmpfs): `46.3 s (base)` → `36.6 s (Phase A)` → **`26.2 s`** (`WALL 28.99 s`, **`1.77×`** total).

#### 32-Sample Multi-AR Pixel `compare` — RTX 3090 (`anima-turbo-v1.0`)

| Variant | Latent SNR (dB) | `snr_p10` | `snr_min` | PSNR (dB) | MS-SSIM | `ms_min` | Paired Wins vs `base` (SNR / MS-SSIM / PSNR) |
|---|---:|---:|---:|---:|---:|---:|---|
| `base` (full `N`, 11 alphas) | `8.48` | `4.28` | `2.55` | `15.82` | `0.6871` | `0.3784` | — |
| `full_2s` (full `N`, 2-stage) | `8.47` (`-0.01`) | `4.90` | `2.63` | `15.80` (`-0.03`) | `0.6868` | `0.3774` | `14/32` / `16/32` / `13/32` |
| **`sub1024_2s`** (`N_sub=1024`, 2-stage) | **`8.84` (`+0.36`)** | **`4.71`** | **`2.87`** | **`15.97` (`+0.15`)** | **`0.6957`** | **`0.3928`** | **`18/32` / `19/32` / `17/32`** |
| `sub512_2s` (`N_sub=512`, 2-stage) | `8.21` (`-0.27`) | `4.43` | `1.12` | `15.50` (`-0.32`) | `0.6737` | `0.2897` | `14/32` / `13/32` / `15/32` |

#### 32-Sample Multi-AR Pixel `compare` — AMD R9700 (`anima-turbo-v1.2b`)

| Variant | Latent SNR (dB) | `snr_p10` | PSNR (dB) | MS-SSIM | LPIPS (`max`) | DISTS | Paired Wins vs `base` |
|---|---:|---:|---:|---:|---:|---:|---|
| `base` (full `N`, 11 alphas) | `8.08` | `4.22` | `15.19` | `0.7004` | `0.2874` (`0.5521`) | `0.0932` | — |
| **`sub1024_2s`** (`N_sub=1024`, 2-stage) | **`8.60` (`+0.51`)** | **`4.83`** | **`15.64` (`+0.45`)** | **`0.7189`** | **`0.2677` (`0.5106`)** | **`0.0896`** | **19–21 / 32 across all metrics** |
| `sub512_2s` (`N_sub=512`, 2-stage) | `7.94` (`-0.14`) | — | `15.01` (`-0.18`) | — | `0.2885` | — | Slight dip |

**Conclusion**: `N_sub=1024` + exact `O(K)` global scale + 2-stage search is the clear empirical sweet spot — matching or slightly beating exhaustive full-matrix search on both checkpoints while cutting AWQ search time by `2.7×–3.2×`. `N_sub=512` consistently degraded tail metrics on both models and was rejected.

---

### Phase B-2: Trajectory-Preserving Step Striding (`step_stride=2`) — **REJECTED**
- **Idea**: Run the full 8-step denoising trajectory without altering sampler integration, but pause `HessianCollector` on every other step (`even`: steps `{0, 2, 4, 6}`; `stagger`: alternating `{0, 2, 4, 6}` / `{1, 3, 5, 7}` by prompt index so every timestep is covered by half the prompts).
- **Phase 0 calibration timing (vs Phase A `110.3 s` / `116.1 s`)**:
  - RTX 3090: `110.3 s → 94.03 s (even)` / `93.22 s (stagger)` (**`-14.8%` to `-15.5%`**, saving `~17 s`; pure BF16 forward pass `63.3 s` cannot be skipped).
  - AMD R9700: `116.1 s → 92.17 s (even)` / `98.16 s (stagger)` (**`-15.4%`** on same GPU 0).

#### 32-Sample Multi-AR Pixel `compare` — RTX 3090 (`anima-turbo-v1.0`)

| Model | Latent SNR (dB) | `snr_p10` | `snr_min` | PSNR (dB) | MS-SSIM | `ms_min` | Paired vs `base` (SNR / MS-SSIM / PSNR) |
|---|---:|---:|---:|---:|---:|---:|---|
| `int8` (base, 8/8 steps) | `15.65` | `11.00` | `8.69` | `21.74` | `0.9000` | `0.7221` | — |
| `int8_even` (`{0,2,4,6}`) | `15.95` (`+0.30`) | `11.31` | **`6.39`** | `21.85` | `0.8992` | **`0.5975`** | `17/32` / `17/32` / `17/32` |
| `int8_stagger` (alternating) | `15.98` (`+0.33`) | `10.23` | `8.80` | `22.02` | `0.9035` | `0.7153` | `16/32` / `17/32` / `18/32` |
| `convrot_w4a4` (base, 8/8 steps) | **`6.37`** | **`3.63`** | **`2.97`** | **`14.10`** | **`0.5716`** | **`0.3574`** | — |
| `convrot_w4a4_even` | `6.04` (`-0.33`) | `3.13` | `0.35` | `13.79` (`-0.31`) | `0.5513` (`-0.0202`) | `0.3676` | `13/32` / `13/32` / `13/32` |
| `convrot_w4a4_stagger` | **`5.79` (`-0.58`)** | `3.14` | **`-1.96`** | **`13.47` (`-0.63`)** | **`0.5453` (`-0.0263`)** | **`0.3113`** | **`11/32` / `14/32` / `10/32`** |

#### 32-Sample Multi-AR Pixel `compare` — AMD R9700 (`anima-turbo-v1.2b`)

| Model | Latent SNR (dB) | `snr_p10` | `snr_min` | PSNR (dB) | MS-SSIM (`min`) | LPIPS (`max`) | DISTS (`max`) | Paired vs `base` (SNR / LPIPS / MS-SSIM) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `int8` (base, 8/8 steps) | `15.83` | `9.94` | `7.54` | `21.65` | `0.9052` (`0.7196`) | `0.0930` (`0.2420`) | `0.0390` (`0.0765`) | — |
| `int8_even` | `15.78` | `9.06` | `6.44` | `21.64` | `0.9066` (`0.6438`) | `0.0933` (**`0.3156`**) | `0.0377` (`0.0950`) | `15/32` / `12/32` / `14/32` |
| `int8_stagger` | `15.70` | `9.55` | `7.27` | `21.54` | `0.9086` (`0.7105`) | `0.0914` (`0.2458`) | `0.0383` (`0.0820`) | `13/32` / `13/32` / `16/32` |
| `convrot_w4a4` (base, 8/8 steps) | **`6.93`** | **`4.64`** | **`3.84`** | **`14.53`** | **`0.6246` (`0.4556`)** | **`0.3869` (`0.5454`)** | **`0.2256` (`0.3315`)** | — |
| `convrot_w4a4_even` | `6.64` (`-0.29`) | `4.67` | `3.30` | `14.27` (`-0.25`) | `0.6162` (`0.4387`) | `0.3934` (`0.5618`) | `0.2278` (`0.3128`) | **`10/32` / `13/32` / `10/32`** |
| `convrot_w4a4_stagger` | `6.83` (`-0.10`) | **`3.95`** | **`1.09`** | `14.44` (`-0.09`) | `0.6239` (`0.4046`) | `0.3934` (**`0.6581`**) | `0.2277` (`0.3536`) | `14/32` / `15/32` / `16/32` |

**Why rejected**:
1. Skipping step 7 (`even`) omits clean-image final denoising activations, hurting worst-case tail fidelity even on INT8 (`lpips_max 0.242→0.316`, `ms_min 0.722→0.598`).
2. Halving per-timestep prompt coverage (`stagger`) reduces per-bucket per-timestep diversity (`~5` prompts per bucket per step across 3 ARs), causing consistent 4-bit degradation (`-0.29` to `-0.58 dB` SNR) and severe tail collapse (`min_snr 2.97→-1.96` on v1.0, `3.84→1.09` & `lpips_max 0.545→0.658` on v1.2b).
3. A ~15% Phase 0 saving does not justify adding a new config key, splitting Hessian cache keys (`stride=2`), or risking 4-bit tail collapse when Phase A already delivers `-22%` losslessly and `--gpus` scales linearly across GPUs.

---

## 6. Phase C & Other External Review Proposals (Rejected / Deferred)

1. **Bucket-wise (`W×H`) atomic Hessian cache shards — Rejected**:
   - **Non-subtractability under `idx % len(buckets)`**: Moving from `1024 (1:1)` (32p) to `1024 (1:1, 2:3, 3:2)` (32p = 11+11+10p) yields **0% exact reuse** because a summed 32p matrix cannot subtract the 21 extra `1:1` prompts (`32 > 11` fails `missing_prompt_indices`). Even doubling to 64p across `[1024, 1536]` fails because `idx % 2` assigns even indices `{0, 2, ..., 62}` to `1024`, not `{0..31}`.
   - **Disk amplification**: Storing separate FP32 cumulative shards per `(W, H)` bucket multiplies bundle disk usage by **3×–6×** (60–120 GiB for an 8B–12B model), while duplicating complex matching logic between `ditquant/ptq/calibration.py` and `webui/services/inspect.py`.
2. **`CombinedLinear` forced un-fusing bypass — Not applicable**:
   - Auditing ComfyUI's `comfy/ldm/` shows only `comfy/ldm/sensenova/model.py` instantiates `comfy.ops.CombinedLinear` (it is primarily used inside `comfy/text_encoders/`). None of Anima, Flux, MOSS, Z-Image, Wan, Qwen-Image, or SD3 use `CombinedLinear` in the diffusion backbone (`0.00 s` impact).
3. **Prompt micro-batching (`B = 2..4`) — Deferred**:
   - Cross-attention conditioning tensors have variable prompt sequence lengths across CLIP/LLM encoders (Qwen3, T5, CLIP-L, Gemma, Mistral), requiring per-architecture padding & attention-mask collation to batch without silently corrupting conditioning, while multiplying activation VRAM by `B` (hurting 16–24 GiB DynamicVRAM GPUs at `1536px`).
4. **Phase 1 multi-GPU sharding — Deferred**:
   - After Phase A + B-1, Phase 1 compute on RTX 3090 (`/dev/shm`) is already **`11.5–17.0 s`** across all four formats (`int8`, `w4a4`, `w4a8`, `nvfp4`+AWQ), and on SATA/mid-tier storage Phase 1 is dominated by cold FP32 bundle I/O rather than GPU compute. Revisit only if 12B–25B models on fast NVMe become Phase-1-bound.

---

## 7. End-to-End Summary (`639781d` Baseline vs `feat/global-hessian-opt`)

| Benchmark (Anima Turbo, 32p 1024px 3-AR, FP32 H) | RTX 3090 Base | RTX 3090 Final | Speedup | AMD R9700 Base | AMD R9700 Final | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| Phase 0 Global cal (no AWQ) | `124.2 s` (`157.0 s` wall) | **`110.3 s`** (`134.2 s` wall) | **`-22.8%` overhead** (`1.17×` wall) | `129.6 s` (`132.8 s` wall) | **`116.1 s`** (`124.4 s` wall) | **`-21.9%` overhead** |
| Phase 0 Global cal (with AWQ) | `130.5 s` | **`119.2 s`** (A-2) | `-11.3 s` | `133.6 s` | **`117.1 s`** (A-2) | `-16.5 s` |
| Phase 1 `int8_tensorwise` LDLQ | `25.8 s` (`/tmp`) | `25.0 s` (`/tmp`) / **`13.7 s`** (`/dev/shm`) | `1.03×` (I/O-bound on SATA) | `16.4 s` | **`15.7 s`** | `1.04×` |
| Phase 1 `convrot_w4a4` LDLQ | `20.1 s` (`/tmp`) | `19.5 s` (`/tmp`) / **`11.5 s`** (`/dev/shm`) | `1.03×` (I/O-bound on SATA) | `17.8 s` | **`15.5–16.8 s`** | `1.06–1.15×` |
| Phase 1 `asym_w4a8_int8` LDLQ | `74.3 s` (`/tmp`) | **`27.6 s`** (`/tmp`) / **`14.3 s`** (`/dev/shm`) | **`2.69×`** (`/tmp`) | `29.6 s` | **`20.3 s`** | **`1.46×`** |
| Phase 1 `nvfp4`+AWQ LDLQ | `49.3 s` (`/tmp`) | **`19.7 s`** (`/tmp`) / **`17.0 s`** (`/dev/shm`) | **`2.50×`** (`/tmp`) | `46.3 s` | **`26.2 s`** | **`1.77×`** |
