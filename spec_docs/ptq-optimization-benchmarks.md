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

---

## 3. Format & Solver Quality Ablations

### 3.1 Next-Gen Quality Proposals (All Tested on Anima Turbo 32-Sample Multi-AR, True W4A4 / W8A8)

Full tables & root-cause proofs: [history/17-next-gen-ptq-opt.md](history/17-next-gen-ptq-opt.md).

| ID | Proposal | Empirical Outcome | Decision |
|---|---|---|---|
| **Q1** | NVFP4 joint `(alpha, input_scale)` sweep & 15-step STE OSFP4 `pqs` | Degrades unseen tails (`snr_p10 4.97 → 4.21..4.58`, `ms_min 0.445 → 0.392..0.433`), loses paired wins (`12–18/32`), adds `+20–46 s` Phase 1 | **Rejected** |
| **Q2** | MXFP8 `exp` vs `exp - 1` 2-candidate MSE sweep | `E8M0` power-of-2 is bijectively invariant on normal FP8 E4M3 values: only `0.00004%` (RTN) / `0.00055%` (LDLQ) blocks change; true W8A8 LDLQ regressed **`-0.24 dB`** (`10.86 → 10.62 dB`) | **Rejected** |
| **Q3** | Post-LDLQ fused Triton Coordinate Descent (CDQuant, 2 passes) | Cuts calib `w_err -2.5%..-3.3%` (`+2.9–5.0 s`), but overfits calibration set (`nvfp4` unseen SNR **`7.30 → 7.12 dB`**, weight `sqnr 17.75 → 17.57 dB`) | **Rejected** |

### 3.2 Earlier Adopted Solver & Format Upgrades (Chronological Highlights in [benchmarks.md](benchmarks.md))

- **Optimization passes `499d7fd`–`40eef68` (2026-12-22)**: packed lower-triangle Triton SYRK (`~2×K²` VRAM), Copy-on-Divergence sibling dedup, flip-Cholesky FP32-first/FP64-fallback, fused Triton PTQ block kernel, cold streaming I/O (`8.46×` end-to-end speedup over initial prototype).
- **NVFP4 Four-Over-Six + 126-candidate FP8 sweep + AWQ-Lite (2026-12-22)**: adopted as default `scale_sweep: true, four_over_six: true`; AWQ-Lite (`options.awq: true`) improves Anima NVFP4 without hurting inference speed.
- **MXFP8 direct FP32 RCEIL packing + `ldlq` + `actorder: true` (2026-12-23)**: eliminates BF16/FP16 intermediate round-trip; `mxfp8` + `ldlq` wins `24–25/32` prompts over RTN (`+1.42 dB` SNR, `-0.042` LPIPS).
- **Auto-chained block-to-block sequential propagation (2026-12-24)**: eliminates O(blocks) full-model re-runs in `sequential` / `gptaq` mode via `BlockChainProbe` while keeping exact output parity.

---

## 4. Calibration Sensitivity & Early Algorithm Diagnostics

Key settled findings from archived diagnostic studies (full narratives in `history/`):

- **GPTQ Hessian factor bug & `carry` fix ([history/11-gptq-hessian-factor.md](history/11-gptq-hessian-factor.md))**: dividing by dense `H⁻¹` instead of upper-triangular Cholesky factor `U` (`UᵀU = H⁻¹`) was invisible at 8-bit but broke 4-bit GPTQ; fixing `U` and `carry` restored GPTQ parity (and `ldlq` remains both faster and slightly stronger on DiTs).
- **W4A8 grid & on-the-fly `fit_group` ([history/07-w4a8-why-ptq-loses.md](history/07-w4a8-why-ptq-loses.md))**: freezing group scales before GPTQ/LDLQ caused a path asymmetry against RTN's ALS refit; on-the-fly FP8 `s_rel` `fit_group` (`actorder: group`) closed the gap and made calibrated `asym_w4a8_int8` decisively beat RTN.
- **Calibration prompt sensitivity ([history/10-calibration-sensitivity.md](history/10-calibration-sensitivity.md))**: `ldlq` is insensitive to prompt-file draw (`-0.02 dB`, `17/32` wins between disjoint sets); `prompts/default-64.txt` generalizes across natural and tag domains (`model-benchmarks.md` §1B). With explicit `per_block`, prompt file length is free and `per_block` is the cost axis.
