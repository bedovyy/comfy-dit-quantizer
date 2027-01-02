# 01 — Decision log

Settled for the v2 design. This document takes precedence over the code; when changing anything, fix this file first.

## Scope

| # | Decision |
|---|---|
| 1 | input = original ComfyUI checkpoint, output = a single safetensors loaded as-is by ComfyUI |
| 2 | No output sharding (ComfyUI `load_torch_file` loads the entire single file) |
| 3 | MoE/3D tensors excluded — quantize only 2D weights, keep the rest as originals |
| 4 | Streaming cold I/O: read source weights and Hessian bundles via `ColdSafetensorsReader` (offset reads + `POSIX_FADV_DONTNEED`, direct Disk→GPU DMA via `comfy_aimdo` or a single pinned staging buffer) and stream quantized outputs directly to disk via `StreamingSafetensorsWriter` (pre-reserved header, bounded background writer thread, atomic rename) — neither input nor output accumulates in Host RAM or Linux page cache |
| 5 | VRAM: split Phase 0 (calibration) and Phase 1 (quantization) with an unload between them; Phase 1 keeps only one layer on the GPU |
| 6 | `dequantize()` uses the original dtype. fp32 only inside metric-computation chunks |

## Formats

| # | Decision |
|---|---|
| 7 | Format = one file, `ditquant/quant_type/<name>.py`; auto-discovery via `pkgutil` + `@register` |
| 8 | ~~nvfp4 4/6 scale search dropped~~ **implemented (2026-12-22)**: `NVFP4` defaults to Four-Over-Six (`E4M3_MAX_46 = 256.0`) + 126-candidate FP8 E4M3 Triton block-scale sweep (`nvfp4_sweep.py`: MSE for RTN, Local-Hessian `H_b` in `freeze`, exact diagonal `D_jj` on-the-fly in `fit_group`) packed via `NVFP4._pack()` into 100% stock `TensorCoreNVFP4Layout` checkpoints with zero ComfyUI / `comfy_kitchen` changes (`four_over_six: false, scale_sweep: false` reproduces legacy) |
| 9 | `w3a8_int8/asym_w4a8_int8/w5a8_int8/w6a8_int8` included (one ck call each; loader supported by ComfyUI v0.32.0+) |
| 10 | `awq_w4a16`, `svdquant_w4a4`, `mxfp4` are registered but raise an explicit error at config validation |
| 11 | int8 is one policy, `int8_tensorwise` (the comfy_kitchen format string): rowwise scale + 256-wide ConvRot by default. `per_channel`, `convrot`, `convrot_groupsize` are experimental rule options, not separate policies |
| 12 | Embedding tables (`embed`, `embed_tokens`, `word_embeddings`, `token_embedding`) are protected by default in `selection.py` `DENY` (no separate `skip` root key — explicit exclusions use `rules[].policy: keep`, while presets like `te_gemma-4-*` that intentionally name `embed_tokens` in FP8 still work) |

## Scale / algorithm

| # | Decision |
|---|---|
| 13 | `scale` and `algorithm` are orthogonal axes, both under a rule |
| 14 | `scale` default = `amax` |
| 15 | `algorithm` default = `rtn`. Every implemented format accepts the algorithm family (rtn / gptq / ldlq / gptaq; see `08`) |
| 16 | ~~GPTQ for nvfp4/mxfp8/convrot_w4a4/asym_w4a8_int8 deferred~~ done: each format freezes its grid in `freeze()` and joins the family through `quantize_block` + `quantize(..., prepared=True)` |
| 17 | Impossible combinations are a **config validation stage error**. No runtime fallback |

## config

| # | Decision |
|---|---|
| 18 | YAML by default. Existing JSON is also readable |
| 19 | `container: comfy_quant \| metadata`; `comfy_quant` when unspecified |
| 20 | `protected` dropped → `policy: keep` |
| 21 | `match: []` is a validation error (dead rule), `match: [""]` matches everything |
| 22 | Unknown policy/key/regex errors are validation errors (no silent pass-through of typos) |
| 23 | Rules take the first match from the top. YAML sequence order is preserved |
| 24 | Per-rule regex matching via `regex: true` |
| 25 | `downcast_fp32` is top-level; `output`/`report` sections removed → CLI options |
| 26 | `replace_names` retained (TE prefix rewriting) |

## PTQ

| # | Decision |
|---|---|
| 27 | Calibration accepts bf16/fp16/fp32 originals (FP32 preserved by default via `compute_dtype: auto`/`fp32`, or downcast with a warning under `bf16`); already-quantized sources error unless `--requantize` is passed |
| 28 | Calibration uses `sys.path` insertion + `comfy.sample.sample()` without modifying ComfyUI code |
| 29 | CLIP path/type are specified in the config; a `--detect-clip` that only suggests was planned and never built |
| 30 | Hessian bundles are format-independent → content-addressed cache, skip Phase 0 on a key hit (`--hessian-dir`) |
| 31 | Hessian memory cap defaults to 8GB; abort when exceeded |
| 32 | ~~Sequential propagation (block mode) excluded from v1~~ done: `calibration.mode: sequential` (default stays `global`) |
| 33 | `input_scale` is **off by default** and configured per rule under **`rules[].options.input_scale`** (no global CLI flag) exclusively on formats that support it (`nvfp4`, `float8_e4m3fn`, `float8_e5m2`). Accepts `false`, `true`/`"max"` (`max_amax / format_max`), or a positive headroom multiplier (e.g. `1.25`). Reuses `meta["input_amax"]` from Hessian bundles or `AWQCollector` when present, or runs a fast 0-Hessian `InputAmaxCollector` pass. On `nvfp4`, per-16 dynamic FP8 block scales absorb timestep spread cleanly, delivering **4–12% lower latency** (`1.93×–1.97×` on Anima `cfg=5`, `2.20×` on Klein 4B) with equal or better quality |
| 34 | Default prompts come from `prompts/default-64.txt`; `load_prompts()` reads the file (no built-in constants) |
| 35 | `tests/` holds unit tests that run without a model; `tools/` holds tools that need a model/GPU |
| 36 | Hessian bundles are lower-triangular + fp32 by default (updated 2026-12-29 from fp16: keeps cumulative extensions exact and avoids Cholesky damping escalation on high-dynamic-range DiTs like Moss; switch with `--hessian-dtype fp16` when disk or host RAM is tight); bf16 excluded for poor tail quality |
| 37 | pinv fallback is forbidden on Cholesky failure — retry with damping raised 10x at a time, and error if it still fails |
| 38 | Calibration group splitting is automatic (`packed_tile_bytes` `~2×K²` on Triton or `4×K²` fallback vs `hooks.gpu_budget`, which counts evictable `comfy-aimdo` VBAR pages, and bundle size vs available host RAM), forced with `-g N`. Results are bit-identical |
| 39 | Evaluation results are viewed in the WebUI; no separate HTML report, the tools emit only JSON + PNG (or opt-in lossless WebP via `DITQUANT_COMPARE_WEBP=1`, with both formats read transparently) |
| 40 | Sample inputs live in `samples/*.json` (model-agnostic; CLI/WebUI supply CLIP/VAE); `tools/compare_latents.py` reports latent metrics (`snr_db`, `snr_p10`, `snr_min`, `cos`, `var_ratio`, etc.), optional VAE-decoded pixel metrics (`psnr`, `ssim`, `ms_ssim`/`ms_min`, `lpips`/`lpips_max`, `dists`/`dists_max`), and paired head-to-head prompt win-rates |
| 41 | ~~**mixed precision automation dropped.**~~ **Superseded by Decision 52 (`main.py plan`).** Layer-local error alone failed (`history/13-mixed-speed-gate.md`, `history/14-keep-list.md`), but `history/14-keep-list.md` left gradient saliency open; 1-Backward Fisher output sensitivity combined with real target-GPU per-shape latency measurement resolves both quality and speed constraints automatically. Built-in presets (`configs/*.yaml`) remain curated defaults, while `main.py plan` generates target-GPU configs on demand |

## v2 TODO

1. ~~nvfp4 / mxfp8 / convrot_w4a4 / asym_w4a8_int8 GPTQ~~ — done (every format freezes its grid; `08`)
2. ~~`auto` section: auto-promote sensitive layers~~ — replaced by standalone `main.py plan` (`tools/plan_mixed.py`, decision 52); no dead `auto:` config key
3. ~~Sequential propagation (block mode) calibration~~ — done (`calibration.mode: sequential`, decision 32)
4. ~~T2 latent evaluation harness (`tools/compare_latents.py`)~~ — done
5. int8 K-blockwise scales — requires adding ComfyUI/ck formats first
6. ~~Re-measure after the review fixes: LDLQ `actorder` (permutation direction corrected) and the nvfp4 algorithm rows of `08`~~ — done (`benchmarks.md`, 2026-12-20)

Done: 6 lower-triangular + fp16 (decision 36) · 7 group splitting (decision 38) · 8 lazy load (no measured gain, reverted)

## Policy naming and options (2026-12-17)

| # | Decision |
|---|---|
| 42 | Policy names equal the `comfy_quant` format strings (`w3a8_int8`, `asym_w4a8_int8`, `w5a8_int8`, `w6a8_int8`, `convrot_w4a4`, `int8_tensorwise`). Sizes that used to be module constants (`group_size`, `convrot_groupsize`) and the int8 `per_channel`/`convrot` switches are experimental rule options; the defaults are the measured configuration and only `spec_docs` mentions them |

## Consumer-hardware target, FP32 safety & multi-metric evaluation (2026-12-22)

| # | Decision |
|---|---|
| 43 | Target hardware floor is consumer ≥16 GB VRAM / 32 GB host RAM: achieved via optimization passes `499d7fd`–`40eef68` (`cudaMallocAsync`, `comfy-aimdo` DynamicVRAM with `pause_malloc_graph` around hooks and `vbars_analyze()` multi-pass accounting, packed Triton SYRK + CoD dedup, flip-Cholesky + fused Triton PTQ kernels, and streaming cold I/O). Verified up to 24.76 GiB `max_K=16384` (`krea2-turbo`) |
| 44 | FP32 checkpoints and FP32 layers are preserved by default (`calibration.compute_dtype: auto`): BF16/FP16 layers use fast FP32 Cholesky (with FP64 fallback), while FP32 layers stay in FP32/FP64 (IEEE FP32 SYRK + FP64 factorization); explicit `compute_dtype: bf16` downcasts with a stderr warning |
| 45 | Quantization quality is judged by multi-metric fidelity rather than mean latent SNR alone: perceptual pixel metrics (`LPIPS`, `DISTS`, `MS-SSIM`), worst-case tail metrics (`snr_p10`, `snr_min`, `lpips_max`, `dists_max`, `ms_min`), `var_ratio`, paired prompt win-rates (`compare_latents.py`), and Hessian-weighted layer error (`mean_w_err`/`max_w_err` in `ditquant/metrics.py`) |
| 46 | ModelOpt-derived PTQ upgrades (Stage 1–3, 2026-12-22): (a) NVFP4 4/6 + 126-candidate FP8 sweep + OTF `D_jj` (`nvfp4_sweep.py`), (b) W3A8–W6A8 Triton-fused `D_jj`-weighted `fit_group` (`w4a8_fit.py`, 2.5–2.8× faster end-to-end) and `calibration.ptq.refit_channel` modes (`false \| true \| ls \| energy \| unit_gain`, default `false`), (c) `convrot_w4a4` `scale: mse`/`percentile` + Hessian/diagonal `D_jj`-weighted `scale: mse` (25 clipping ratios `0.40..1.00`, zero extra VRAM under LDLQ/GPTQ) + automatic partial-unseen (0-token dormant branch) preservation (`meta["unseen"]`) |
| 47 | Calibration sub-block schema & Option B rule-scoped format options (2026-12-23): `calibration:` groups role-specific keys strictly under `global` (`hessian_dir`, `hessian_dtype`, `groups`), `sequential` (`per_block`), `ptq` (`damp`, `actorder`, `block`, `carry`, `refit_channel`, `rtn_frozen`), `gptaq` (`alpha`, `trust`), and `awq` (`alpha_step`, `tokens_per_step`, `max_calls`) with no legacy flat aliases. Format-specific options (`four_over_six`, `scale_sweep`, `convrot`, `input_scale`, `awq`) live exclusively in `rules[].options` (no format-specific global CLI flags like `--input-scale` or `--awq`) |
| 48 | NVFP4 AWQ-Lite (`pre_quant_scale`) in `ditquant/ptq/awq.py` + `AWQCollector` (2026-12-23): enabled per rule via `rules[].options.awq: true` on `nvfp4` only (matches stock ComfyUI `QUANT_ALGOS["nvfp4"]["parameters"]`). Collects per-channel `act_scale`/`act_amax_ch` + bounded reservoir-sampled BF16 token subsample in 1 pass (0 Hessian VRAM), searches `alpha ∈ [0, 1]` under true W4A4 NVFP4 output MSE, and emits BF16 `<layer>.pre_quant_scale` when `best_alpha > 0`. Works with both `rtn` (0 Hessian VRAM) and `ldlq`/`gptq`/`gptaq` (transforming `H' = diag(pqs) H diag(pqs)` and `dXXT' = diag(pqs) dXXT diag(pqs)` without mutating cached `H`), in both `global` and `sequential` modes (installing effective `W_q * pqs` to the live model). `Source.SIDECARS` skips `.pre_quant_scale` and `Source.dequantize` folds it back on `--requantize` |
| 49 | Decoupled custom model loaders (`tools/custom_loaders.py`, 2026-12-25): third-party ComfyUI quantization nodes (FITQ, GGUF, `user/loaders/*.py`) stay strictly outside `ditquant/` core and are **never imported by default**. `tools/custom_loaders.py` wraps `ComfyEnv.load_diffusion_model()` externally (via `load_model()` / `LoaderRegistry`); `--loader auto` performs header-only detection (<2 ms, zero torch) and omits custom cache tags when all models resolve natively |
| 50 | Zero-requantization checkpoint patching & namespaced metadata (`tools/patch_checkpoint.py`, 2026-12-26): edits only parameters that are mathematically independent of packed weight codes (`input_scale` multiply/set/drop/inject, `comfy_quant.full_precision_matrix_mult`, `comfy_quant.linear_dtype` on `convrot_w4a4`, donor layer replacement with logical-shape & prefix-alignment checks, drop, unquantized FP32 downcast, prefix rename). Weight-baked parameters (`pre_quant_scale` AWQ-Lite, `weight_scale*`, `format`, `convrot*`, `group_size`) are hard-locked; injecting `input_scale` onto AWQ layers requires an AWQ cache (`*-awq.safetensors`) to compute post-smoothing `max(\|act_amax_ch * pqs\|)`. Static `input_scale` writes its headroom multiplier under `comfy_quant["ditquant"]["input_scale"]` (verified ignored by stock ComfyUI `comfy/ops.py` `.get()` decoding) so `inspect-models` and `patch` track multiplier changes accurately; the same `comfy_quant["ditquant"]` namespace conditionally stores `orig_shape` (only on padded NVFP4/MXFP8 layers) and `orig_dtype` (only when non-BF16) for exact `--requantize` / `compare-weights` / `inspect-models` roundtrips |
| 51 | Two-tier runtime estimation (`ditquant/timing.py`, 2026-12-26): pure stdlib (zero-torch, bottom `import-linter` tier) shared by CLI (`--validate-only`, `quantize`, `patch --dry-run`) and WebUI (`webui/services/timing.py`). Combines analytic first-run priors (GPU speed factor, VRAM offloading, `sum(K³)` solver cost, disk bandwidth) with EMA self-calibration stored atomically in `<work-dir>/timing_history.json` (plus `results/*.json` fallback for Compare), surfacing slow-operation warnings in Model Patch and Overwrite confirmation dialogs |
| 52 | Hardware-aware mixed-precision auto-planner (`main.py plan`, `tools/plan_mixed.py`, WebUI **✦ Auto-Plan…**, 2026-12-29; supersedes Decision 41): replaces layer-local error heuristics with 1-Backward Hutchinson output sensitivity (`ω_l`, `comfy.model_management.in_training = True` with automatic block-level activation checkpointing on OOM) paired with real target-GPU ComfyUI `MixedPrecisionOps.Linear` and fused `comfy.ops.linear_input_act` (`situ`/`swiglu`/`gelu_tanh`/`rms_norm`/residual) microbenchmarks at exact runtime `(M, N, K)` shapes so both fused INT8 gains and eager NVFP4/BF16 fallback costs are measured directly. Emits `Plan.resolve`-verified YAML configs for `--profile quality` (`int8` + `bf16` at INT8-class speed) and `--profile speed` (hardware-fastest 4-bit `nvfp4`/`convrot_w4a4` + `int8` + `bf16`) within `--max-slowdown` (default `0.05`). Lives in `tools/` rather than a config-time `auto:` key so configs stay explicit and reproducible |
| 53 | Video & audio-video calibration, evaluation, and WebUI support (`feat/video-calibration`, 2027-01-02): `ditquant/ptq/latents.py` generalizes latent creation, slicing, and stream traversal across 4-D image tensors, 5-D video tensors (`[B, C, T, H, W]`), and joint AV `NestedTensor`s (`MiniMax H3`) via `calibration.frames` / `--frames` / `--audio-vae`. Spatial bucket alignment is configurable via `resolution_multiple ∈ {16, 32, 64}` (`64` default; backward-compatible cache keys append `%32`/`%16` only on non-square non-64 buckets). Video comparison extracts adaptive evenly-spaced lossless PNG frames skipping frame 0 (`8` for `≤32f`, `16` for `33–160f`, `24` for `>160f`; `--video-frames`), micro-batches pixel metrics (`_MICRO_BATCH = 4`), writes H.264/AAC MP4 previews, adds temporal (`t_psnr`, `t_err`) and audio (`aud_snr`, `aud_stft`, `aud_cos`) metrics, and provides synchronized Video/Frames playback, speed control, Left/Right audio channel selection, and nearest-lossless-PNG export in WebUI Visual A/B |
| 54 | Empirical video calibration knee & Auto-Plan NVFP4 activation scoring (`tools/plan_mixed.py`, 2027-01-02; [video-benchmarks.md](video-benchmarks.md)): (a) Auto-Plan scores NVFP4 with real per-channel E2M1 activation quantization noise (`_nvfp4_act_err` / `act_err_plain`) alongside weight error; (b) `recommend_calibration_recipe` caps video calibration at `min(frames, 39)` (`5f`/`22f` under-calibrate temporal correlations; `73f` saturates), preserves `calib_steps = min(steps, 8)` under `B=256 + OAS auto` for high-shift video schedules (`4s` loses `-0.93 dB` on NVFP4), switches video NVFP4 to dynamic activation scaling (`input_scale: false`, `awq: false`; static `1.25×` loses `-0.54 dB` on large cross-step activation swings while dynamic costs only `+1.4%` at 120f), and never routes unrotated NVFP4 to 1-D `diag` (which regresses `-0.45 dB*` below RTN on outlier-heavy models, whereas `diag + scale: amax` excels on rotated INT8); (c) `ComfyEnv` exposes `DITQUANT_DISABLE_PINNED_MEMORY`, `DITQUANT_MAX_PINNED_GB`, and `DITQUANT_ASYNC_OFFLOAD` so multi-GPU ROCm offloading of 37.5 GiB video checkpoints stays at ~1.2 GiB parent RAM |
