# PTQ Pipeline, Solver, Storage & Format Optimization Benchmarks

Consolidated reference of verified engineering optimizations (speed, host RAM, disk I/O) and format/algorithm quality ablations across the `ditquant` PTQ pipeline.

Full per-experiment logs and step-by-step provenance live in [benchmarks.md](benchmarks.md) (chronological log) and [history/](history/).

---

## 1. Global Hessian Calibration (Phase 0) & PTQ Solver (Phase 1) Optimizations

Verified on `anima-turbo` (224 quantized / 280 calibrated layers, 32p 3-AR `1024px` FP32 Hessian) across NVIDIA RTX 3090 (`SATA SSD` + `/dev/shm`) and AMD R9700 (`tmpfs`). Full ablation log: [history/16-global-hessian-opt.md](history/16-global-hessian-opt.md).

| Item | Change | Verified Speedup / Savings | Parity / Quality | Decision |
|---|---|---|---|---|
| **A-1** | `inference_mode` zero-probe dedup (`SharedInputTracker`, `_DeltaSharedTracker`), cached `_pause_malloc_graph`, alias `input_amax` skip | Phase 0 `-4.6s` to `-9.5s` (`-7.5%` to `-15.4%` overhead) | Bit-exact (`0.000e+00`) | **Adopted** |
| **A-2** | SYRK lower-tri 2D L2 swizzle (`GROUP_M=8`), vendor warps/stages, zero-alloc `vector_norm(inf)` | SYRK+amax `1.22×–1.70×`; Phase 0 additional `-5.5s` to `-7.1s` | Bit-exact (`0.000e+00`) | **Adopted** |
| **A-3** | Bucket-grouped largest-area-first prompt order | Phase 0 additional `-1.8s` to `-2.8s`; multi-res peak VRAM `-0.68 GiB` (`-10.8%`) | Exact `input_amax`, FP32 sum `~1.6e-6` | **Adopted** |
| **A-4** | Zero-copy inner `otfg` loop, cached `_scale_zero` (35,840 syncs removed), strided `nvfp4_sweep_diag_inplace`, binary-search Triton `w4a8_fit` (SM 8.0/8.6 & RDNA3) | `asym_w4a8_int8` **`2.69×`** (3090: `74.3 → 27.6 s`, `14.3 s` tmpfs) / **`1.46×`** (R9700); `nvfp4+AWQ` `1.37×` / `1.27×` | Byte-exact NVFP4 (`0/1797`), exact W4A8 (`100.00%` FP8 bit match) | **Adopted** |
| **A-5** | Async batched `metrics.measure_async`, diagnostic `_tf32` in `weighted()`, single-chunk reuse | Phase 1 `-0.6s` to `-1.0s` (removes ~224–600 syncs) | Byte-exact (`0/1133`, `0/1797`) | **Adopted** |
| **B-1** | `AWQ-Lite` strided `N_sub=1024` + exact `O(K)` `s_global` + 2-stage `alpha` search | AWQ search **`3.21×`** (3090) / **`2.69×`** (R9700); `nvfp4+AWQ` Phase 1 **`2.50×`** / **`1.77×`** | Neutral / slight gain (`+0.36` / `+0.51 dB` SNR on 32-sample compare) | **Adopted** |
| **B-2** | Trajectory-preserving step striding (`step_stride=2`) | Phase 0 `-14.8%` to `-15.4%` | 4-bit `w4a4` regressed (`-0.29` to `-0.58 dB` SNR, tail `min_snr 2.97→-1.96`) | **Rejected** |
| **C** | Bucket-wise (`W×H`) atomic cache shards | `0%` reuse when adding ARs at fixed prompt count | 3×–6× FP32 disk bloat (`60–120 GiB`/model) | **Rejected** |

---

## 2. Storage, Caching & Host RAM Optimizations

### 2.1 `corr16` Hessian Bundle, `refit_channel` Cache & Shared CLIP Pre-Encoding

Full study: [history/17-next-gen-ptq-opt.md](history/17-next-gen-ptq-opt.md).

| ID | Feature | Verified Improvement | Parity / Stability |
|---|---|---|---|
| **E2** | Diagonal-separated Hessian storage (`hessian_dtype: corr16`, FP32 `diag` + INT16 `corr`) | Disk **`-50.0%`** (`4.6 → 2.4 GiB`); SATA SSD Phase 1 **`1.56×`** (`24.2 → 15.5 s`, 3090); NVMe Phase 1 **`1.35×`** (`14.2 → 10.5 s`, 5090); GPU Triton pack `5.75×` | **FP32-identical Cholesky stability** (`1` escalation vs `81/169` on legacy `fp16`), `mean_sqnr 38.84 dB` (`0.00 dB` diff) |
| **E1a** | `refit_channel` `state_cache` Cholesky reuse (`H_rot` cached) | Sibling `prepare()` calls **`280 → 169` (`-39.6%`)**, `1.04×` Anima / `1.07×` `K=4096` Q/K/V | **100% bit-exact** (`0 / 1,245` tensor diffs) |
| **E3** | Multi-GPU calibration 1-shot shared CLIP pre-encoding (`_cal_worker.py --encode`) | Skips `(N-1)` redundant CLIP loads (saves up to `54 GiB` peak RAM on 4-GPU `qwen3.5_9b`) | `weights_only=True` verified, zero parent VRAM leak, auto-fallback |

### 2.2 Host RAM Reduction Across Auto-Plan, Global Hessian & Compare (`a8b5673`, 2026-12-31)

Eliminates OOMs on 32 GiB RAM workstations when quantizing/planning 10B+ DiT + 9B CLIP models (`MossYume_v02` + `qwen3.5_9b_bf16`):

| Path | Key Mechanism | Before Peak RAM | After Peak RAM | Verification |
|---|---|---:|---:|---|
| **Auto-Plan (`main.py plan`)** | `ComfyEnv(dynamic=True)` + `_backward_cast_guard()`, inter-phase cleanup + `malloc_trim(0)`, isolated `--_encode-clip` subprocess when non-dynamic | `38.68 GiB` *(OOM on 32 GB)* | **`2.69 GiB`** (RTX 5090) · **`2.46 GiB`** (R9700) | Exact plan allocation match |
| **Global Hessian (fresh FP32)** | GPU→disk streaming (`stream_packed_to`), CLIP-before-DiT load, `release_host_memory()` | `9.93 GiB` | **`2.95 GiB`** | Bit-exact bundle |
| **Global Hessian (cumulative extend)** | 1-layer streaming merge (`stream_merge_bundles`, `fold_bundle_into`) | `17.35 GiB` | **`2.84 GiB`** | Bit-exact merge |
| **Global Hessian (2× R9700 parent)** | Streaming worker shard fold + shared CLIP pre-encode | `23.32 GiB` | **`1.26 GiB`** | Exact multi-GPU parity |
| **Compare (`main.py compare`)** | `discard_non_dynamic_patcher()` (no VRAM→CPU copy on discard), incremental latent scoring & pruning, shared multi-GPU CLIP worker | Retained all latents + discarded weights in RAM | Bounded to active batch + incremental scores | Full `pytest` (`825 passed`) |

### 2.3 Block-Diagonal Hessian (`calibration.global.hessian_block: 256`, 2026-12-31)

Fast, low-VRAM alternative to full `K×K` LDLQ/GPTQ for 8–12 GiB GPUs (`RTX 3060`, `Intel B580`, etc.), using Triton packed block-diagonal SYRK, bijective `layout: block_triangle` (`fp32`/`corr16`) bundles, exact `ConvRot-256` block commutation, batched `[K/B, B, B]` Cholesky, and zero-cross-block LDLQ/GPTQ solvers.

**Cold End-to-End Build Resource Footprint (`Anima Turbo v1.2b`, 280L, `1024px` 3-AR, `corr16`, RTX 5090)**:

| Setup | Cold Phase 0+1 Wall | Phase 0 Peak VRAM | Phase 1 Peak VRAM | Bundle Disk Size | Sim 12 GiB GPU Passes |
|---|---:|---:|---:|---:|---:|
| **RTN (`amax`)** | `4.7–5.6 s` | — | `0.32–0.43 GiB` | `0` | — |
| **Block-Diag `B=256`, `8p`** | **`23.1 s`** (`3.0×` vs Full) | **`0.51 GiB`** (`9.6×` less) | **`0.39–0.59 GiB`** | **`129.1 MiB`** (`18.2×` vs corr16 / `36.5×` vs fp32) | **`1` pass** (`est 8.8 GiB`) |
| **Block-Diag `B=256`, `16p`** | **`30.5 s`** (`2.3×` vs Full) | **`0.51 GiB`** | **`0.39–0.59 GiB`** | **`129.1 MiB`** (`253.7 MiB` fp32) | **`1` pass** |
| **Full `K×K`, `32p`** | `69.4 s` | `4.92 GiB` | `1.78–2.53 GiB` | `2,355.8 MiB` (`4.6 GiB` fp32) | `2` passes (`est 10.9 GiB`) |

**32-Sample Multi-AR Quality (`Anima Turbo v1.2b`, `1024px` × `1:1, 2:3, 3:2`, native Blackwell W4A4/W8A8)**:

- **Matched 64p `[1024, 1536]` multi-AR prototype** (`B=256` vs RTN vs Full LDLQ):
  - `nvfp4` (+AWQ): RTN `6.85 dB` (`MS 0.6354`) → Full `7.18 dB` (`MS 0.6584`) → **`B=256` `7.44 dB` (`MS 0.6724`, beats Full `+0.26 dB`)**
  - `mxfp8`: RTN `9.13 dB` (`MS 0.7484`) → Full `10.01 dB` (`MS 0.7742`) → **`B=256` `10.60 dB` (`MS 0.7970`, beats Full `+0.59 dB`)**
  - `convrot_w4a4` (W4A4): RTN `5.48 dB` (`amax`) / `4.96 dB` (`mse`) → Full `7.20 dB` (`MS 0.6501`) → **`B=256` `7.26 dB` (`MS 0.6584`, beats Full `+0.06 dB`)**
  - `asym_w4a8_int8`: RTN `6.65 dB` (`MS 0.6319`) → **`B=256` `9.23 dB` (`MS 0.7399`, `min 4.61`)** vs Full `9.45 dB` (`MS 0.7455`, `min 3.42`)
  - `int8_tensorwise` (ConvRot): RTN `14.42 dB` (`amax`) / `13.96 dB` (`mse`) → **`B=256` `15.69 dB` (`MS 0.9106`, `ms_min 0.6976`)** vs Full `16.31 dB` (`MS 0.9097`, `ms_min 0.6164`)
- **Cold Low-Prompt Scaling (`1024px` 3-AR `corr16`, `4p / 8p / 16p / 32p`)**:
  - `int8_tensorwise`: RTN(`amax`) `14.42 dB` (`PSNR 20.67`) → `B=256 4p` `15.06 dB` (`21.05`) → **`B=256 8p` `15.18 dB` (`21.35`)** → **`B=256 16p` `15.29 dB` (`21.51`)** vs Full `32p` `15.41 dB` (`21.38`)
  - `convrot_w4a4` (W4A4): RTN(`amax`) `5.48 dB` (`MS 0.5548`) → `B=256 4p` `6.61 dB` (`0.6277`) → `B=256 8p` `6.72 dB` (`0.6349`) → **`B=256 16p` `7.05 dB` (`p10 4.32`, `MS 0.6511`)** vs Full `32p` `7.21 dB` (`p10 3.48`, `MS 0.6591`)
  - `nvfp4` (+AWQ): RTN(0-cal) `6.77 dB` (`MS 0.6258`) → **`B=256 8p` `6.96 dB` (`PSNR 14.31`, beats Full `8p` `6.79 dB`)** → **`B=256 16p` `7.28 dB` (`min 3.20`, `PSNR 14.51`)** vs Full `32p` `7.42 dB` (`PSNR 14.62`)
  - `asym_w4a8_int8`: RTN `6.65 dB` (`MS 0.6319`) → **`B=256 8p` `7.89 dB` (`MS 0.6921`, 23/32 wins)** → `B=256 32p` `8.06 dB` (`0.6932`) vs Full `32p` `8.85 dB` (`0.7298`)

**RTX 3090 (SM 8.6, 24 GiB, `anima-turbo-v1.0`, `int8`, `corr16`, 1 GPU) Cold Speed**:
- `Full 32p×8s`: `130.52 s` (`2,355.8 MiB`) → `B=256 32p×8s`: `91.97 s` (`1.42×`, `129.1 MiB`) → **`B=256 8p×8s`: `37.27 s` (`3.50×`)** → **`B=256 4p×4s`: `23.99 s` (`5.44×`)**.

### 2.4 Hessian Correlation Shrinkage (`calibration.ptq.hessian_shrinkage`, 2026-12-31)

Phase 1 regularization `H^(λ) = (1 - λ) H + λ diag(H)` (`λ ∈ [0, 1]` or `"auto"`, default `0.0`) applied non-destructively before rotation/Cholesky on both full `K×K` and `BlockDiagHessian` bundles (0 re-calibration, exact PSD & diagonal preservation, commutes with AWQ `pqs`). On `nvfp4`, `16×16` Local-Hessian scale sweeps use unshrunk blocks while shrinkage applies to the wider error-feedback matrix (dual-scope shrinkage). `"auto"` applies closed-form per-block OAS correlation shrinkage (`n_eff = max(16, 32 * n_prompts)`), automatically adapting per layer/block (e.g. Anima 8p: attention blocks `λ ≈ 0.15–0.22` vs structured MLP blocks `λ ≈ 0.02–0.06`).

**32-Sample Multi-AR Quality Impact on `B=256` (`8p×8s`, `Anima Turbo v1.2b`, RTX 5090 + 4× R9700)**:

| Format / Domain | `λ = 0.0` (Base `B=256 8p`) | Shrunk `λ` | Delta & Notes |
|---|---|---|---|
| `nvfp4` + AWQ (`sta`, RTX 5090 W4A4) | `6.96 dB` (`min 2.20`, `PSNR 14.32`, `ms_min 0.368`) | **`λ=0.15`: `7.44 dB`** (`min 3.43`, `PSNR 14.73`, `ms_min 0.444`) | **`+0.48 dB`**, beats Full 32p LDLQ (`7.42 / 14.62`) using only 8 prompts! |
| `nvfp4` + AWQ (`dyn`, RTX 5090 W4A4) | `6.67 dB` (`ms_min 0.350`) | **`λ=0.15`: `7.23 dB`** (`ms_min 0.445`) | **`+0.56 dB`** |
| `nvfp4` + AWQ **OOD (`photo-64`)** | `min 1.34`, `ms_min 0.276` | **`λ=0.15`: `min 2.57`, `ms_min 0.432`** | Rescues OOD tail collapse |
| `mxfp8` (RTX 5090 W8A8) | `10.50 dB` (`20/32` wins) | **`λ=0.15`: `10.62 dB`** (`24/32` wins) | **`+0.12 dB`** in-domain |
| `mxfp8` **OOD (`photo-64`)** | `10.36 dB` (`p10 5.19`) | **`λ=0.15`: `10.86 dB`** (`p10 7.35`, `24/32` wins) | **`+0.50 dB`**, `p10 +2.16 dB` |
| `asym_w4a8_int8` (R9700) | `8.38 dB` (`PSNR 15.38`, `LPIPS 0.276`, `lp_max 0.550`) | **`λ=0.15`: `8.50 dB`** (`PSNR 15.59`, `LPIPS 0.270`, `lp_max 0.512`) | **`+0.12 dB`**, tighter tails |
| `int8_tensorwise` (ConvRot-256, 5090) | `15.18 dB` (`p10 9.75`, `PSNR 21.35`) | **`λ=0.05`: `15.33 dB`** (`p10 12.02`, `MS 0.9053`) | **`+0.15 dB`**, highest `p10` (`λ ≥ 0.10` trades in-domain mean for OOD tails) |
| `convrot_w4a4` (W4A4, 5090) | `6.72 dB` (`MS 0.6349`) | **`λ=0.05`: `6.89 dB`** (`PSNR 14.08`, `MS 0.6399`) | **`+0.17 dB`** |

### 2.5 SYRK-Free 1D `Diag-LDLQ` (`calibration.global.hessian_block: "diag"`, 2026-12-31)

Ultra-fast, minimum-VRAM PTQ mode collecting only per-channel input energy `d_j = Σ_t x_{t,j}²` via chunked `vector_norm(ord=2, dim=0)^2` (**zero 2-D SYRK**, always exact FP32 `layout: diag` bundles). Under ConvRot formats (`int8_tensorwise`, `convrot_w4a4`, `w*a8_int8`), `DiagHessian.rotate_convrot(g)` computes the exact dense block-diagonal rotated covariance `Bᵀ diag(d_m) B` in `O(K·g²)` and feeds the batched Block-Diagonal LDLQ/GPTQ solver; on unrotated formats (`nvfp4`, `mxfp8`, `float8_*`), `DiagFactor` takes a zero-Cholesky, zero-column-loop vectorized fast path (running `nvfp4` `d`-weighted 126-scale sweep in **5.80 s** cached — matching RTN speed).

**Cross-GPU Cold End-to-End Speed & Footprint (`Anima Turbo`, 280L, `1024px` 3-AR `1:1, 2:3, 3:2`, single GPU)**:

| Mode / Recipe | Bundle Disk | RTX 5090 (`v1.2b`) | RTX 3090 (`v1.0`) | AMD R9700 (`v1.2b`) | Cold Speedup vs Full 32p | Phase 0 Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| **RTN (`amax`)** | `0` | `4.8 s` | — | — | `~14×` | `0` |
| **`diag` `4p×4s` (`int8 amax`)** | **`2.18 MiB`** | **`13.85 s`** | **`20.56 s`** | **`19.30 s`** | **`5.0× – 6.9×`** | **`0.20–0.39 GiB`** |
| **`B=256` `8p×8s` (`int8 corr16`)** | **`129.1 MiB`** | **`23.1 s`** | **`37.27 s`** | **`37.82 s`** | **`3.0× – 3.5×`** | **`0.51–0.54 GiB`** |
| **`diag` `8p×8s` (`nvfp4 + AWQ`)** | **`2.18 MiB`** | **`25.51 s`** *(cached `11.5s`, no-AWQ `5.8s`)* | **`42.74 s`** | **`46.36 s`** | **`~2.7× – 3.2×`** | **`0.21–0.40 GiB`** |
| **`B=256` `8p×8s` (`nvfp4 + AWQ λ=0.15`)** | **`129.1 MiB`** | **`28.74 s`** | — | — | **`~2.8×`** | **`0.52 GiB`** |
| **`diag` `32p×8s` (`int8`)** | `2.18 MiB` | — | `85.82 s` | — | `1.52×` *(0-SYRK floor)* | `0.20 GiB` |
| **Full `K×K` `32p×8s` (`int8 corr16`)** | `2,355.8 MiB` | `69.4 s` | `130.52 s` | `133.09 s` | `1.0×` *(ref)* | `4.92–4.95 GiB` |

**Real E2E 32-Sample Multi-AR Quality (`Anima Turbo v1.2b`, `samples/anime-danbooru-64.json`, `1024px` 3-AR, RTX 5090 native W4A4/INT8)**:

| Format | RTN (`4.8–5.2 s`) | `diag 4p×4s` (`13.85 s` cold / `5.8–9.5 s` cached, `2.18 MiB`) | `B=256 + Shrinkage 8p×8s` (`23–28.7 s` cold / `9.1 s` cached, `129 MiB`) |
|---|---|---|---|
| **`int8_tensorwise`** (`scale: amax` for `diag`) | `15.25 dB` (`min 6.12`, `PSNR 22.34`, `MS 0.9059`, `ms_min 0.658`) | **`15.90 dB` (`+0.65 dB`)**, `min 7.80`, `PSNR 23.07`, `MS 0.9123`, `ms_min 0.712` | **`15.87 dB`**, `p10 11.68`, `min 8.30`, **`MS 0.9206`**, **`ms_min 0.772`** (`λ=0.05`) |
| **`convrot_w4a4`** (W4A4, `scale: amax`) | `4.54 dB` (`min 1.12`, `PSNR 12.90`, `MS 0.5454`) | **`5.80 dB` (`+1.26 dB`)**, `min 2.39`, `PSNR 13.97`, `MS 0.6040` | `dit-natural`: `6.89 dB`, `PSNR 14.08`, `MS 0.6399` (`λ=0.05`) |
| **`asym_w4a8_int8`** | `7.33 dB` (`min 2.66`, `PSNR 15.42`, `MS 0.6888`, `ms_min 0.420`) | **`8.12 dB` (`+0.79 dB`)**, `min 2.93`, `PSNR 16.16`, `MS 0.7210`, `ms_min 0.452` | R9700: `8.50 dB`, `LPIPS 0.270`, `lp_max 0.512` (`λ=0.15`) |
| **`nvfp4`** (W4A4) | `6.93 dB` (`min 2.14`, `PSNR 14.98`, `MS 0.6647`, `ms_min 0.418`) | **`no-AWQ`: `7.22 dB` (`+0.29 dB`)**, `PSNR 15.23`, `MS 0.6735`, `ms_min 0.442` (`5.80 s` cached) | **`+AWQ λ=0.15`: `7.42 dB` (`+0.49 dB`)**, **`min 3.34`**, **`PSNR 15.40`**, **`MS 0.6864`**, **`ms_min 0.457`** |

*Recipe note (updated post-`ac49477`; full 3-GPU Pareto tables in [ptq-efficiency-guide.md](ptq-efficiency-guide.md))*: After commit `345933b` fixed `diag + ConvRot + scale: mse` to weight by `H_rot.diagonal()` instead of collapsed Schur `D_jj`, `scale: mse` no longer regresses and is strongly preferred on 4-bit `convrot_w4a4` (`LPIPS 0.3985` vs `0.4426` `amax` on W4A8, `0.5017` vs `0.5525` on native W4A4), while `scale: amax` remains slightly faster with tighter `p90` tail on `int8_tensorwise`. On `nvfp4` under `diag`, keep `awq: false` (`6.37 dB`, `13.5 s` vs `6.22 dB`, `17.1 s` with AWQ). For maximum 4-bit / tail quality across domains, use `hessian_block: 256` with `hessian_shrinkage: auto` (`8p×8s` or `16p×8s`).

### 2.6 AWQ Cache 7.9× Size Reduction, Cross-Layout Key Sharing & Cold Streaming (`db61b1b`, 2027-01-01)

`*-awq.safetensors` previously accounted for `2.12 GiB` on Anima 1.2B (`15.7×` larger than a `B=256 corr16` Hessian bundle) and `4–6 GiB` on Flux/Krea-class models because `99.8%` of the file was BF16 `x_sub` (`max_calls=16 × tokens_per_step=128 = 2048` rows) and every `hessian_block` layout hashed a separate cache file.

| Optimization (`ditquant/ptq/awq.py`, `calibration.py`, `pipeline.py`) | Before | After | Fidelity / Compatibility |
|---|---:|---:|---|
| `activation_key` excludes `hessian_block` (`full`/`256`/`diag` share 1 AWQ & `input_amax` cache) | Up to `3×` duplicate files (`>6.3 GiB`) | **1 shared cache** | 100% lossless (`AWQStats` is layout-independent) |
| Channel-normalized `int8` `x_sub` reusing `act_amax_ch` (`meta dtype="awq_int8"`, 0 extra scale bytes) | `2 B/elem` (BF16) | **`1 B/elem` (`2.0×`)** | Legacy BF16/FP8 caches remain readable; sibling alias dedup preserved in multi-GPU merge |
| Default `tokens_per_step: 128 → 32` (`512` rows) + per-call spatial phase rotation | `2.12 GiB` (Anima) | **`~270 MiB` (`7.9×` smaller)**, AWQ search `>2×` faster | `95%` `±0.1` `alpha` agreement on Anima (`0.00 dB` E2E parity) |
| Cold-streaming `AWQBundle` (1-owner LRU + zero-`x_sub` `get_amax()`) in Phase 1 | `2–4 GiB` host RAM | **`8–16 MiB` host RAM** | Identical Phase 1 results |

---

## 3. Format & Solver Quality Ablations

### 3.1 Next-Gen Quality Proposals (All Tested on Anima Turbo 32-Sample Multi-AR, True W4A4 / W8A8)

Full tables & root-cause proofs: [history/17-next-gen-ptq-opt.md](history/17-next-gen-ptq-opt.md).

| ID | Proposal | Empirical Outcome | Decision |
|---|---|---|---|
| **Q1** | NVFP4 joint `(alpha, input_scale)` sweep & 15-step STE OSFP4 `pqs` | Degrades unseen tails (`snr_p10 4.97 → 4.21..4.58`, `ms_min 0.445 → 0.392..0.433`), loses paired wins (`12–18/32`), adds `+20–46 s` Phase 1 | **Rejected** |
| **Q2** | MXFP8 `exp` vs `exp - 1` 2-candidate MSE sweep | `E8M0` power-of-2 is bijectively invariant on normal FP8 E4M3 values: only `0.00004%` (RTN) / `0.00055%` (LDLQ) blocks change; true W8A8 LDLQ regressed **`-0.24 dB`** (`10.86 → 10.62 dB`) | **Rejected** |
| **Q3** | Post-LDLQ fused Triton Coordinate Descent (CDQuant, 2 passes) | Cuts calib `w_err -2.5%..-3.3%` (`+2.9–5.0 s`), but overfits calibration set (`nvfp4` unseen SNR **`7.30 → 7.12 dB`**, weight `sqnr 17.75 → 17.57 dB`) | **Rejected** |
| **Q5** | Data-Free HQQ ($L_p$ scale search, $p=0.7, 1.0$) vs `amax`/`mse` ($p=2.0$) | Aggressively clips large weights (quadratic output distortion `tr(ΔW H ΔWᵀ)`): regressed across all 4 RTN formats (`int8` `14.42 → 9.10 dB`, `w4a4` `5.48 → 1.62 dB`, `fp8` `10.63 → 9.81 dB`, `nvfp4` `6.77 → 5.91 dB`, 10/32 wins) | **Rejected** |
| **Q6** | Data-Free Norm-Scale Proxy (`RMSNorm`/`LayerNorm` affine weights as `d_j`) | Modern AdaLN DiTs (`Anima`, Flux, SD3, etc.) use parameter-free `LayerNorm` driven by dynamic timestep modulation: `0 / 280` `Anima` diffusion layers carry static `norm.weight` | **Rejected** |

### 3.2 Earlier Adopted Solver & Format Upgrades (Chronological Highlights in [benchmarks.md](benchmarks.md))

- **Optimization passes `499d7fd`–`40eef68` (2026-12-22)**: packed lower-triangle Triton SYRK (`~2×K²` VRAM), Copy-on-Divergence sibling dedup, flip-Cholesky FP32-first/FP64-fallback, fused Triton PTQ block kernel, cold streaming I/O (`8.46×` end-to-end speedup over initial prototype).
- **NVFP4 Four-Over-Six + 126-candidate FP8 sweep + AWQ-Lite (2026-12-22)**: adopted as default `scale_sweep: true, four_over_six: true`; AWQ-Lite (`options.awq: true`) improves Anima NVFP4 without hurting inference speed.
- **MXFP8 direct FP32 RCEIL packing + `ldlq` + `actorder: true` (2026-12-23)**: eliminates BF16/FP16 intermediate round-trip; `mxfp8` + `ldlq` wins `24–25/32` prompts over RTN (`+1.42 dB` SNR, `-0.042` LPIPS).
- **Auto-chained block-to-block sequential propagation (2026-12-24)**: eliminates O(blocks) full-model re-runs in `sequential` / `gptaq` mode via `BlockChainProbe` while keeping exact output parity.
- **Cross-architecture NVFP4 `input_scale` headroom, AWQ-Lite gate & compact formats (2027-01-01, `edd4d46`+)**: Across 6 Blackwell NVFP4 architectures, static `input_scale: 1.25–1.5` beats `1.0×` (`+0.08` to `+0.19 dB` mean, 0% speed cost) while `off (dynamic)` adds `+9.1%` latency; Auto-Plan now emits `input_scale: 1.25` by default and enforces a `≥2` prompts/bucket floor when `calib_steps ≤ 4` across `≥4` buckets. AWQ-Lite now applies a conservative `min_rel_gain = 3%` RTN MSE acceptance gate (retaining `78%` of Anima and `64%` of Krea2 outlier layers while pruning `50%` of marginal `<3%` layers on fused MossTard/Flux blocks). Full tables in [ptq-efficiency-guide.md §5](ptq-efficiency-guide.md#5-cross-architecture-generalization--compact-weight-ladder-edd4d46-2027-01-01) and [mixed-precision-benchmarks.md §4.3](mixed-precision-benchmarks.md#43-cross-architecture-auto-plan-stability-nvfp4-awq-lite-split--compact-candidates-edd4d46-2027-01-01).

---

## 4. Calibration Sensitivity & Early Algorithm Diagnostics

Key settled findings from archived diagnostic studies (full narratives in `history/`):

- **GPTQ Hessian factor bug & `carry` fix ([history/11-gptq-hessian-factor.md](history/11-gptq-hessian-factor.md))**: dividing by dense `H⁻¹` instead of upper-triangular Cholesky factor `U` (`UᵀU = H⁻¹`) was invisible at 8-bit but broke 4-bit GPTQ; fixing `U` and `carry` restored GPTQ parity (and `ldlq` remains both faster and slightly stronger on DiTs).
- **W4A8 grid & on-the-fly `fit_group` ([history/07-w4a8-why-ptq-loses.md](history/07-w4a8-why-ptq-loses.md))**: freezing group scales before GPTQ/LDLQ caused a path asymmetry against RTN's ALS refit; on-the-fly FP8 `s_rel` `fit_group` (`actorder: group`) closed the gap and made calibrated `asym_w4a8_int8` decisively beat RTN.
- **Calibration prompt sensitivity ([history/10-calibration-sensitivity.md](history/10-calibration-sensitivity.md))**: `ldlq` is insensitive to prompt-file draw (`-0.02 dB`, `17/32` wins between disjoint sets); `prompts/default-64.txt` generalizes across natural and tag domains (`model-benchmarks.md` §1B). With explicit `per_block`, prompt file length is free and `per_block` is the cost axis.
