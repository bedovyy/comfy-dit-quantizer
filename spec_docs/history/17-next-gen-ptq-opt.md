# 17 — Next-Generation PTQ Efficiency & Format Quality Ablations

Empirical evaluation of the post-`16-global-hessian-opt` next-generation proposals across efficiency (Hessian storage I/O, Cholesky sibling caching, multi-GPU CLIP pre-encoding) and 4-bit / 8-bit format quality (NVFP4 joint `(alpha, input_scale)` & OSFP4, MXFP8 `exp`/`exp-1` sweep, Post-LDLQ Coordinate Descent / CDQuant).

All quality ablations were evaluated on **Anima Turbo** (280 quantized linear layers under `blocks.`, 32-prompt multi-AR calibration `1024px` × `["1:1", "2:3", "3:2"]`, `steps=8`, `cfg=1.0`, `seed=0`) over the 32-sample multi-AR evaluation set (`spec_docs/benchmarks/data/anima-eval32.json`). On non-Blackwell GPUs (`R9700 gfx1201`, `RTX 3090 SM 8.6`), NVFP4 and MXFP8 evaluations patched ComfyUI's `get_disabled_quant_formats` at runtime so `comfy_kitchen` executed **true algebraic W4A4 / W8A8 activation quantization** rather than W4A16/W8A16 weight-only fallback.

---

## Summary of Decisions

| ID | Proposal | Decision | Headline Result |
|---|---|---|---|
| **E2** | Diagonal-separated Hessian bundle (`hessian_dtype: corr16`, FP32 `diag` + INT16 `corr`) | **Adopted** | **-50.0% disk size** (`4.6 → 2.4 GiB`), **-36.0% Phase 1 SATA SSD time** (`24.2s → 15.5s`, `1.56×`), **FP32-identical Cholesky stability** (`1` escalation vs `81` on `fp16`) and `mean_sqnr 38.84 dB` (`0.00 dB` diff) |
| **E1a** | `refit_channel` `state_cache` Cholesky reuse (`H_rot` cached) | **Adopted** | Cuts sibling `prepare()` Cholesky + rotation calls **`280 → 169` (`-39.6%`)**, `1.04×` Anima / `1.07×` `K=4096` Q/K/V, **100% bit-exact** (`0 / 1,245` tensor diffs) |
| **E3** | Multi-GPU calibration 1-shot shared CLIP pre-encoding | **Adopted** | Encodes unique prompts once in a short-lived GPU subprocess (`weights_only=True` verified), avoiding `(N-1)` redundant CLIP loads (saves up to `54 GiB` peak RAM on 4-GPU `qwen3.5_9b`) with zero parent VRAM leak and graceful fallback |
| **E1b** | Rotated-space metrics (skipping `qt.dequantize()`) | **Rejected** | `dequantize()` is `~1.2s` / 280L; orthogonal ConvRot does not preserve `rel_max` (`L_inf`); keeping `qt.dequantize()` validates the actual packed checkpoint tensors |
| **Q1** | NVFP4 joint `(alpha, input_scale)` sweep & 15-step STE OSFP4 `pqs` | **Rejected** | Degrades unseen tail stability (`snr_p10 4.97 → 4.21..4.58`, `ms_min 0.445 → 0.392..0.433`), loses paired win-rate (`12–18/32`), and adds `+20–46s` Phase 1 overhead |
| **Q2** | MXFP8 `exp` vs `exp - 1` 2-candidate MSE sweep | **Rejected** | `E8M0` power-of-2 scaling is bijectively invariant on normal `FP8 E4M3` grid points; only `23 / 55.05M` (`0.000042%`) RTN and `304 / 55.05M` (`0.00055%`) LDLQ blocks change, and true W8A8 LDLQ **regressed `-0.24 dB` SNR** (`10.86 → 10.62 dB`) |
| **Q3** | Post-LDLQ fused Triton Coordinate Descent (CDQuant, 2 passes) | **Rejected** | Cuts calibration `w_err` by `-2.5%` to `-3.3%` in `+2.9–5.0s`, but overfits calibration set (`nvfp4` weight `sqnr 17.75 → 17.57 dB`; 32-sample unseen SNR **`7.30 → 7.12 dB`**) |
| **Q4** | GPTAQ-LDLQ hybrid & timestep-weighted SYRK | **Deferred** | Adds new config/calibration surface; left for a dedicated algorithm study if needed |

---

## 1. Adopted Optimizations

### E2 — Diagonal-Separated Normalized Hessian Bundle (`hessian_dtype: corr16`)

**Motivation**: Legacy `hessian_dtype: fp16` stores a single scalar `H_scale = max(|H|)` per layer. On high-dynamic-range DiT layers (channel diagonal energy spanning `10^6×`–`10^8×`), smaller channels underflow in FP16, destroying positive-definiteness and triggering massive Cholesky damping escalations. Conversely, `fp32` bundles are 2× larger (`4.6–4.9 GiB` on Anima, `>10 GiB` on 12B–25B DiTs), making SATA SSD Phase 1 I/O account for ~40% of Phase 1 runtime.

**Design**:
- Decompose symmetric PSD `H` into exact IEEE FP32 diagonal `d = diag(H)` (`[K]`, e.g. `32 KiB` for `K=8192`) and unit-bounded correlation lower triangle `C_ij = H_ij / sqrt(d_i d_j) in [-1, 1]`, quantized to signed `int16` (`round_half_away(C * 32767)`, 15+ bits of precision relative to each channel pair — 32× finer than TF32's 10-bit mantissa).
- Stored as `{layer}.H` (`int16` 1-D lower triangle) + `{layer}.H_diag` (`float32` `[K]`) with shared-input alias deduplication preserved.
- Fused Triton kernels `pack_corr16_tril_1d_gpu` and `unpack_tril_1d_gpu(..., diag=...)` pack and unpack directly on GPU with zero dense `K×K` host allocation, restoring exact IEEE FP32 diagonals (`out[r, r] = d[r]`).
- User-facing CLI / config / WebUI expose only `fp32` (default) and `corr16`, completely replacing legacy scalar-scaled `fp16` for all new writes. Legacy `hessian_dtype: fp16` configs and `--hessian-dtype fp16` flags transparently map to `corr16`, while `Bundle` retains read compatibility for existing on-disk `.H_scale` FP16 files. Precision hierarchy `fp32 (2) >= corr16 (1) >= fp16 (0)` is enforced identically across core (`calibration._bundle_dtype_ok`) and WebUI (`inspect._bundle_dtype_matches`), so stale on-disk FP16 cache files cleanly rebuild in `corr16`.

**Micro-benchmark (`ai-45` RTX 3090, 169 unique layers of Anima Turbo v1.0, SATA SSD)**:

| Bundle Format | Disk Size | Read + Unpack | Cholesky Time | Cholesky FP64 / Damp Escalations | `int8` `w_err` (25L) | `w4a4` `w_err` (25L) |
|---|---:|---:|---:|---:|---:|---:|
| `fp32` | `4.936 GB` | `10.57 s` | `1.80 s` | `1` (`blocks.12.mlp.layer2`) | `0.1645%` | `1.8458%` |
| **`corr16`** | **`2.470 GB` (-50.0%)** | **`2.00 s`** | **`1.58 s`** | **`1` (identical layer)** | **`0.1645%`** (`0.0000%` diff) | **`1.8459%`** (`+0.0001%`) |
| `fp16` (legacy) | `2.468 GB` | `1.94 s` | `6.70 s` (`4.2×` slower) | **`81 / 169` escalated** | `0.1682%` | `1.9017%` |

**End-to-End Phase 1 Benchmark (`ai-45` RTX 3090, SATA SSD, 280L `int8_tensorwise` `ldlq` `scale: mse` `convrot: true`)**:

| Bundle Format | Bundle Size | Phase 1 Write Time | Total CLI Wall | Cholesky Fallbacks | `mean_sqnr` | `min_cos` | `mean_w_err` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fp32` | `4.6 GiB` | `24.2 s` | `27.06 s` | `1` / `1` | `38.84 dB` | `0.999914` | `0.23%` |
| **`corr16`** | **`2.4 GiB` (-50%)** | **`15.5 s` (-36.0%, `1.56×`)** | **`18.23 s` (-32.6%)** | **`1` / `1`** | **`38.84 dB`** | **`0.999914`** | **`0.23%`** |

*Packing speed (`save_bundle` on 169 unique FP32 layers): CPU `13.10s` → GPU Triton fast path `2.28s` (`5.75×`), total `save_bundle(..., dtype="corr16")` = `3.97s`.*

**RTX 5090 (Blackwell SM 12.0, NVMe) Verification (`Anima Turbo v1.2b`, 280L, 32p multi-AR `1024px`)**:

| Workload (NVMe + RTX 5090) | `fp32` bundle (`4.6 GiB`) | `corr16` bundle (`2.4 GiB`, -50%) | Parity / Notes |
|---|---:|---:|---|
| Phase 0 calib (`32p + AWQ`, peak RAM) | `70.9 s` (`11.1 GiB`)* | **`60.4 s` (`8.9 GiB`)** | Peak RAM `-2.2 GiB`, disk `-50%` |
| Phase 1 `int8_tensorwise` (`ldlq`, `mse`, `convrot`) | `14.2 s` | **`10.5 s` (`1.35×`, -26.1%)** | `mean_sqnr 38.83 dB`, `w_err 0.24%`, `0` Cholesky fallbacks |
| Phase 1 `mxfp8` (`ldlq`) | — | **`10.4 s`** | `mean_sqnr 28.58 dB`, `w_err 0.69%`, `0` fallbacks |
| Phase 1 `nvfp4 + AWQ` (`ldlq`, `actorder: group`) | `15.0 s` *(in-mem)* | **`17.9 s`** (`1.58×` vs pre-opt `28.3 s`) | `mean_sqnr 18.20 dB`, `w_err 2.18%` (`fp32`: `18.19 dB / 2.18%`) |

*\*First `fp32` run included cold Triton JIT compilation.*

Native Blackwell hardware tensor-core inference compare (`main.py compare`, 16-sample multi-AR `anima-eval32.json`, zero patches): `orig 0.985 s/img`, `int8_corr16 0.661 s/img` (SNR `13.90 dB`, PSNR `20.75`, MS-SSIM `0.8891`), `mxfp8_corr16 0.783 s/img` (SNR `10.05 dB`, PSNR `17.29`, MS-SSIM `0.7719`), `nvfp4_fp32 0.791 s/img` (SNR `6.23 dB`, PSNR `13.97`, MS-SSIM `0.6178`), `nvfp4_corr16 0.789 s/img` (SNR `6.58 dB`, PSNR `14.18`, MS-SSIM `0.6516`). Full SM 12.0 test suite: `818 passed, 1 skipped, 0 failed`.

---

### E1a — `refit_channel` `state_cache` Cholesky Reuse (`ditquant/layer_runner.py`)

Previously, `can_cache` excluded `refit_channel` because `qtype.refit_channel(w_work, wq, H, ...)` needed the rotated Hessian `H` after `algorithm.run()`, causing every shared-input sibling (`q/k/v`, `gate/up`) to re-rotate `H` and re-factorize Cholesky. Storing `"H_rot": H` inside `state_cache` when `refit` is active (safe because `_try_cholesky` / `_try_upper_factor` copy `H` and never mutate it in place, and cleared on every canonical group transition):

- **Anima Turbo v1.0 (280L `int8_rowwise` `ldlq` `refit_channel: ls`, RTX 3090 warm)**:
  - `LDLQ.prepare()` calls: **`280 → 169` (`-39.6%`)**
  - Warm Phase 1 wall time: `23.96s → 23.12s` (`1.04×`, `-0.84s`; larger savings when FP64 fallback or `K >= 4096` triggers)
  - `K=4096` 3-way Q/K/V sibling group (`refit_channel: ls`): `208.4ms → 194.0ms` (`1.07×`)
  - **Bit-exactness**: `1,245 / 1,245` output tensors bit-exact (`0` diffs).

---

### E3 — Multi-GPU Calibration 1-Shot Shared CLIP Pre-Encoding (`ditquant/ptq/_cal_worker.py`, `calibration.py`)

In `collect_multigpu()`, when `calibration.clip` is configured, a single short-lived subprocess (`_cal_worker.py --encode`) runs on `gpu_ids[0]` before spawning workers:
1. Loads CLIP once, encodes `negative` and all unique calibration prompts, detaches every nested tensor to plain non-inference CPU memory, unloads CLIP, and saves `encoded_prompts.pt` inside `tmp_dir`.
2. Verifies `torch.load(..., map_location="cpu", weights_only=True)` before committing the file; if any custom ComfyUI CLIP returns a non-`weights_only`-safe object, the file is skipped and workers seamlessly fall back to per-worker CLIP loading.
3. Because the encoder exits before workers start, parent VRAM/RAM leak is `0` bytes, and `N` workers skip `(N-1)` redundant CLIP loads (e.g., saving `~54 GiB` peak host RAM and `~15–20s` startup on 4-GPU `qwen3.5_9b`).

Verified end-to-end on `ai-45` (4× RTX 3090, Anima Turbo v1.0 + `qwen_3_06b_base`, 32 unique prompts).

---

## 2. Rejected Quality Proposals (Empirical Evidence on Anima Turbo)

### Q1 — NVFP4 Joint `(alpha, input_scale)` Sweep & OSFP4 15-Step STE `pqs` Refinement

**Setup**: Anima Turbo v1.2b, 280L `nvfp4` `ldlq` (`scale: mse`, `actorder: group`, `awq: true`, `input_scale: true`), `ai-12` (4× AMD R9700), **true algebraic W4A4** (`NG_FORCE_W4A4=1`), 32-sample multi-AR pixel compare:

| Variant (280L, True W4A4) | Phase 1 | Latent SNR (`p10` / `min`) | PSNR | MS-SSIM (`min`) | LPIPS (`max`) | DISTS (`max`) | Patch LPIPS | Paired Wins vs `base` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`nvfp4_base`** (`gamma=1.0`) | **`~27s`** | `7.61` (**`4.97` / `3.39`**) | `14.73` | **`0.6887` (`0.4450`)** | `0.3028` (**`0.5049`**) | **`0.1115`** (`0.1644`) | `0.5897` | — |
| `nvfp4_gamma_cons` (`0.65..1.05`) | `46.5s` | `7.77` (`4.58` / `3.06`) | `14.90` | `0.6873` (`0.3917`) | `0.3021` (`0.5379`) | `0.1127` (`0.1500`) | `0.5765` | SNR `18/32`, MS-SSIM `14/32`, DISTS `16/32` |
| `nvfp4_gamma_wide` (`0.25..1.05`) | `57.6s` | `7.75` (`4.42` / `3.12`) | `14.79` | `0.6807` (`0.4093`) | `0.3084` (`0.5381`) | `0.1147` (`0.1604`) | `0.5704` | SNR `15/32`, MS-SSIM `15/32`, DISTS `14/32` |
| `nvfp4_osfp4` (`gamma_cons` + 15-step STE) | `73.4s` | `7.83` (`4.21` / `3.33`) | `15.03` | `0.6874` (`0.4326`) | `0.3027` (`0.5097`) | `0.1124` (`0.1622`) | `0.5670` | SNR `14/32`, PSNR `15/32`, DISTS `12/32` |

**Root Cause**:
1. `comfy_kitchen.quantize_nvfp4` computes dynamic per-16 FP8 E4M3 block scales (`16,384×` range) with a hardcoded divisor `6.0`. Shrinking global `input_scale` by `gamma < 1.0` does **not** tighten precision on normal blocks (dynamic block scales merely rise by `1/gamma` to cancel it out); it only saturates extreme blocks (`> 448 * 6 * input_scale`), which clips unseen evaluation spikes and degrades tail metrics (`snr_p10`, `snr_min`, `ms_min`, `lpips_max`).
2. Optimizing `K = 2048..8192` free per-channel `pqs` parameters via 15-step STE Adam on `2,048` `x_sub` tokens overfits calibration activations (only `14/32` SNR / `12/32` DISTS wins while tripling Phase 1 time to `73.4s`).

---

### Q2 — MXFP8 `exp` vs `exp - 1` 2-Candidate MSE Sweep

**Setup**: Anima Turbo v1.2b, 280L `mxfp8` (55,050,240 total 32-element blocks), `ai-12` (4× AMD R9700), **true algebraic W8A8** (`NG_FORCE_W4A4=1`), 32-sample multi-AR pixel compare:

**Weight-level block diff across all 55,050,240 blocks**:
- `mxfp8_rtn_base` vs `mxfp8_rtn_sweep2`: **`23 / 55,050,240` blocks (`0.000042%`)** changed; `mean_sqnr = 31.47 dB == 31.47 dB` (`sweep3` identical).
- `mxfp8_ldlq_base` vs `mxfp8_ldlq_sweep2`: **`304 / 55,050,240` blocks (`0.000552%`)** changed; `mean_sqnr = 28.54 dB == 28.54 dB`, `mean_w_err = 0.67% == 0.67%`.
- `mxfp8_ldlq_sweep2` + on-the-fly `fit_group` (`actorder: group`): **regressed** `mean_w_err 0.67% → 0.72%` (`13.2s → 23.9s`) because losing column-level `actorder: true` hurt far more than 0.0005% blocks.

**32-Sample True W8A8 Pixel Compare (`anima-eval32.json`)**:

| Variant (280L, True W8A8) | Latent SNR (`p10` / `min`) | PSNR | MS-SSIM (`min`) | LPIPS (`max`) | DISTS | Patch LPIPS | Paired Wins vs `rtn_base` |
|---|---:|---:|---:|---:|---:|---:|---|
| `mxfp8_rtn_base` | `9.44` (`6.68` / `3.68`) | `16.41` | `0.7564` (`0.4495`) | `0.2390` (`0.4922`) | `0.0845` | `0.5146` | — |
| `mxfp8_rtn_sweep2` | `9.40` (`6.56` / `4.28`) | `16.38` | `0.7555` (`0.4851`) | `0.2381` (`0.4805`) | `0.0844` | `0.5299` | SNR `14/32` (`-0.04 dB`), DISTS `13/32` |
| **`mxfp8_ldlq_base`** | **`10.86` (`5.32` / `4.15`)** | **`17.56`** | **`0.7922` (`0.4972`)** | **`0.1968`** (`0.4891`) | **`0.0699`** | **`0.4595`** | **SNR `24/32` (`+1.42 dB`), LPIPS/DISTS/MS-SSIM/PSNR `25/32`** |
| `mxfp8_ldlq_sweep2` | `10.62` (`4.79` / `3.43`) | `17.44` | `0.7822` (`0.4320`) | `0.2059` (`0.4840`) | `0.0724` | `0.4691` | SNR `20/32` (`+1.18 dB`; **`-0.24 dB` vs `ldlq_base`**) |

**Mathematical Proof**: In MXFP8, the block scale is a pure power of two (`E8M0 = 2^e`) and elements are **floating-point** `FP8 E4M3`. Multiplying by `2^(e-1)` instead of `2^e` shifts every normal element's FP8 exponent by `+1` while mapping onto the **exact same real numbers** across a `28,672×` normal dynamic range (`[2^-6, 448]`). Thus `exp - 1` adds **zero** mantissa bits to normal values (unlike fixed-point MXINT8), only rescues subnormals carrying `~10^-9` block energy, and clips outlier weights slightly above `448 * 2^(e-1)` — explaining why `mxfp8_ldlq_sweep2` regressed `-0.24 dB` SNR on unseen prompts.

---

### Q3 — Post-LDLQ Fused Triton Blocked Coordinate Descent (CDQuant)

**Setup**: Anima Turbo v1.0, 280L `convrot_w4a4` and `nvfp4` (`ldlq`, `scale: mse`, `actorder: true/group`), `ai-45` (RTX 3090), fused Triton `_cd_block_kernel` (2 full coordinate-descent passes over `R = (Q - W) H` on frozen grids; `+2.9s` on `w4a4`, `+5.0s` on `nvfp4`), 32-sample multi-AR pixel compare (true W4A4 for NVFP4):

| Variant (280L) | Calib `w_err` | Weight `sqnr` | Latent SNR (`p10` / `min`) | PSNR | MS-SSIM (`min`) |
|---|---:|---:|---:|---:|---:|
| `w4a4_base` | `2.75%` | `17.56 dB` | `5.99` (`3.13` / `-0.84`) | `13.63` | `0.5551` (`0.3457`) |
| `w4a4_cd2` (`+2.9s`) | `2.68%` (`-2.5%`) | `17.51 dB` | `6.04` (`2.81` / `-1.69`) | `13.68` | `0.5596` (`0.3210`) |
| **`nvfp4_base`** | `2.11%` | **`17.75 dB`** | **`7.30`** (`3.95` / `3.47`) | **`14.79`** | **`0.6287`** (`0.3856`) |
| `nvfp4_cd2` (`+5.0s`) | `2.04%` (`-3.3%`) | `17.57 dB` | `7.12` (`-0.18 dB`) | `14.70` | `0.6214` (`0.4531`) |

**Root Cause**: Even with a fast fused Triton kernel, 2 passes of greedy coordinate descent push quantized codes further from the true weight (`sqnr 17.75 → 17.57 dB`) to cancel residual error specifically along the 32-prompt calibration Hessian `H`. That mild calibration overfitting fails to generalize to unseen prompts (tail `snr_min` dropped on `w4a4`, and mean SNR / PSNR / MS-SSIM all regressed on `nvfp4`).
