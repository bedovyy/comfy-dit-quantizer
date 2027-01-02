# 02 — Structure

## Modules

```
main.py                 unified CLI entry point (repo root)
ditquant/
  __main__.py          subcommand dispatcher (`main.py <command>`)
  cli.py               argparse → config → pipeline (--help works without torch)
  gpu_env.py           pre-torch GPU allocator (`cudaMallocAsync`) + CUDA/ROCm multi-GPU discovery & worker helpers (torch-free)
  catalog.py           policy/algorithm/scale/dtype names only (torch-free)
  config.py            YAML/JSON loading, schema validation, Config/Rule
  policy.py            layer name → (QuantType, QuantContext). first match
  pipeline.py          global / RTN orchestration, validation, self_test
  sequential.py        block-by-block sequential & GPTAQ orchestration (DynamicVRAM-aware)
  layer_runner.py      shared single-layer quantization, gating, and finish helpers (below pipeline & sequential)
  paths.py             model name → actual file (ComfyUI folder_paths preferred)
  provenance.py        build record in the checkpoint header
  streaming.py         ColdSafetensorsReader (offset reads + POSIX_FADV_DONTNEED + aimdo/pinned GPU DMA) and StreamingSafetensorsWriter
  source.py            cold streaming checkpoint reader + dequantization (--requantize)
  checkpoint.py        streaming or in-memory writer (comfy_quant | metadata), replace_names
  metrics.py           sqnr/cos/rel_err, w_err (activation-weighted), fp32 per chunk
  sample_input.py      load_prompts(); reference images for editing models go here too
  selection.py         structural rules: block membership, denylist, shape gate
  memory.py            VRAM/RAM estimate, warnings, peak tracker (torch-free import)
  timing.py            zero-torch 2-tier runtime estimator + local EMA history (`timing_history.json`)
  safetensors_meta.py  zero-torch safetensors header reader, canonical sidecar suffixes, and `_sha_index.json` cache
prompts/default-64.txt 64 default calibration prompts (plus anime/illustration/photo/sdxl-short/video-default/minimax-h3)
samples/               model-agnostic evaluation sample presets (`*.json`)
ditquant/
  scale/__init__.py    amax | percentile | mse (scalar/rowwise; 25-point 0.40..1.00 grid, optional 1-D D_jj or 2-D H weighting)
  quant_type/
    base.py            QuantType contract + registry + option validation
    fp8.py int8.py nvfp4.py mxfp8.py convrot_w4a4.py w4a8.py
    offline.py         unimplemented format names (for validation errors)
  ptq/
    __init__.py        empty (config imports ptq.algo before anything else)
    calibration.py     calibrate()/calibrate_extras()/prepare_bundle()/calibrate_input_amax()/calibrate_awq():
                       load ComfyUI → hooks → save bundle; pass splitting; verify
    _cal_worker.py     multi-GPU prompt-sharded calibration worker & FP32 shard merger (`--gpus`)
    awq.py             NVFP4 AWQ-Lite (`pre_quant_scale`) alpha grid search under W4A4 output MSE
    cumulative.py      cumulative bundle identity and prompt-subset merge
    comfy_env.py       sys.path insertion, args_parsing=False, load/unload, ROCm/CUDA pinned-memory & async-offload env guards
    inputs.py          empty_latent / sample / encode (via comfy.sample; image, 5-D video, joint AV)
    latents.py         unified 4-D image / 5-D video / joint AV NestedTensor latent helpers, adaptive compare frame sampling (8/16/24)
    hooks.py           forward_pre_hook → packed lower-triangle SYRK + shared-input
                       dedup + ref-counted `comfy_force_forward` + `input_amax`; `InputAmaxCollector`; `AWQCollector`; `NativeCapture`
    hessian.py         bundle save/load with `aliases` dedup, PackedTriangle, GPU/CPU triangle pack/unpack
    dedup.py           Copy-on-Divergence shared-input Hessian deduplication (Q/K/V, gate/up)
    kernels/           Triton kernels: syrk.py (packed SYRK & GPU pack/unpack), ptq_block.py (in-register deterministic GPTQ/LDLQ/GPTAQ), nvfp4_sweep.py (126-candidate FP8 E4M3 MSE/diag/Hessian sweep), w4a8_fit.py (fused 2-step D_jj ALS + ±1 ULP FP8 s_rel)
    stages.py          gptaq dependency-stage inference (`StageProbe` default + optional `user/architectures/<model_arch>.yaml`)
    progress.py        progress lines / tqdm bars
    algo/              gptq.py ldlq.py gptaq.py + rtn (algorithm axis)
webui/bridge.py        thin facade re-exporting `webui/services/*` (single CLI boundary)
webui/services/        env.py, config_cli.py, timing.py, runs.py, inspect.py, patch.py
webui/jobs.py          reconnectable background JobManager + SSE event ring buffer
webui/server.py        thin stdlib HTTP + SSE transport delegating to bridge.py & jobs.py
webui/index.html       UI shell (links static assets)
webui/static/          api.js, style.css, js/{main,state,modals,jobs,quantize,layers,plan_modal,compare,results,ab_viewer,ab_export,inspector,patch}.js
tools/_compare_multigpu.py multi-GPU model/sample-sharded compare worker & orchestrator (`--gpus`)
tools/_pixel_metrics.py    shared persistent GPU spatial pixel metrics (PSNR/MS-SSIM/LPIPS/patch_lp/DISTS, micro-batched) & AsyncPngWriter
tools/video_media.py       chunked video RGB→MP4 encoder (`libx264`/AAC), audio VAE decode/WAV muxer, and chunked temporal/audio metrics (`t_psnr`, `t_err`, `aud_snr`, `aud_stft`)
tools/export_video.py      composite side-by-side / 16:9 multi-row H.264 MP4 & lossy Animated WebP exporter (CPU cached clips or isolated GPU latent re-decode)
tools/compare_cache.py     shared content-addressed compare latent/PNG/MP4 cache + refcount cleanup
tools/custom_loaders.py    opt-in third-party ComfyUI model loader plugins (`--loader auto`, Type A/B/C)
tools/inspect_models.py    zero-torch safetensors & GGUF header layer inspector and multi-model diff
tools/patch_checkpoint.py  zero-requantization streaming safetensors checkpoint patcher (`main.py patch`)
tools/compare_weights.py   GPU weight/Hessian-space NMSE (cold I/O, canonical H reuse, AWQ pre_quant_scale aware)
tools/compare_latents.py   latent + GPU pixel fidelity (SNR/p10/min, var_ratio, LPIPS/patch_lp/DISTS/MS-SSIM tails, paired win-rates)
tools/compare_images.py    offline GPU image scoring on `--images` PNGs (threaded prefetch + ref feature cache)
tools/contact_sheet.py     visual triage grid (`--worst N`, metric overlays, `--diff` 5x residual heatmap)
tools/time_inference.py    median-of-N inference time
tools/check_comfy_load.py  verify actual ComfyUI load
tools/check_matrix.py      format x algorithm x scale on a small tensor (GPU)
tools/inspect_bundle.py    zero-torch Hessian calibration bundle inspector (`main.py inspect-bundle`)
tools/fetch_captions.py    fetch Danbooru tag calibration/eval prompt sets (`main.py fetch-captions`)
tools/profile_quantize.py  profile quantization kernels on synthetic layers (`main.py profile`)
tools/bench_formats.py     per-layer ComfyUI MixedPrecisionOps.Linear microbenchmark across all formats (NVIDIA/AMD)
tools/plan_mixed.py        auto mixed-precision YAML planner (`main.py plan`): 1-Backward Fisher + target-GPU latency
tools/quant_fixtures.py    golden per-layer (w, H) quantization regression fixtures (--write / --check)
tools/sampling.py          shared CLI sampling-override arguments for `compare` and `time-inference`
tests/                 pytest (no model needed, torch required)
```

## Pipeline

```
run(cfg, srcs, dst)
  ├─ needs_hessian? → load bundle or calibrate()
  ├─ for src: Source(src)                # ColdSafetensorsReader, zero mmap/page-cache bloat
  │    for key in weights:
  │      layer = key - ".weight"
  │      qtype, ctx = plan.resolve(layer)     # scope/rules/default
  │      w = get_on_device() / dequantize()   # header-only gate skips unnecessary reads
  │      qtype=None → add_plain(downcast(w))
  │      not 2D → add_plain + warning once
  │      w.to(device) → [gptq] → qtype.quantize → add_quantized
  │      metrics: compare(w, qt.dequantize())
  └─ writer.save(dst)
```

## QuantType contract

```python
class QuantType:
    name: str                      # the policy value in the config
    comfy_format: str              # comfy_quant "format"
    scales: frozenset[str]         # {"amax","mse","percentile"} / {"amax","none"}
    algorithms: frozenset[str]     # informational only: the real gate is family-based (see below)
    option_types: dict[str, Any]   # rules[].options: name -> type or validator; unknown keys fail
    algo_block: int | None         # block cap for block-local (carry off) runs; block_limit(ctx) overrides
    offline: bool                  # offline calibration required → error
    supports_input_scale: bool     # whether ComfyUI accepts static <layer>.input_scale (nvfp4, fp8)
    supports_awq: bool             # whether ComfyUI accepts <layer>.pre_quant_scale (nvfp4)

    def check(ctx)                          # config validation (with error messages)
    def check_options(ctx)                  # unknown option key / wrong type → UnsupportedError
    def input_scale_multiplier(ctx) -> float | None  # resolved headroom multiplier from options.input_scale
    def uses_awq(ctx) -> bool               # True when supports_awq and options.awq is True
    def block_limit(ctx) -> int | None      # algo_block, or the option-derived group size
    def make_input_scale(amax, ctx) -> Tensor | None  # optional static FP32 [1] input_scale
    def make_scale(w, ctx, H=None) -> Tensor      # scalar or [N,1] (optional 1-D D_jj or 2-D H)
    def freeze_needs_hessian(ctx) -> bool         # True when freeze() uses H (scale: mse or nvfp4 sweep)
    def freeze(w, ctx, *, rotated=False, H=None) -> grid  # freeze the grid before the loop
    def on_the_fly_group_size(grid) -> int | None # optional per-group refit width (w*a8 & nvfp4 = 16)
    def fit_group(w_group, grid, g, col_weight=None) -> None  # refit group g right before quantizing (with exact D_jj)
    def quantize_block(w, grid, col=None) -> Tensor  # one column, fixed grid
    def quantize(w, ctx, *, scale=None, prepared=False, orig_dtype=None) -> QuantizedTensor
    def grid_step(grid) -> float | None     # actual step size used by the trust region
    def refit_channel(w, wq, H, *, mode="ls") -> (Tensor, Tensor) | None  # absorb fp32 channel scale (ls|energy|unit_gain)
    def rotation_block_size(ctx) -> int | None  # block-diagonal ConvRot block size, or None
    def rotation(k, ctx) -> Tensor | None   # dense K x K matrix (compat / inspection)
    def rotate_weight(w, ctx) -> Tensor     # O(N*K*g) FP32 block-diagonal rotation
    def rotate_matrix(m, ctx) -> Tensor     # O(K^2*g) IEEE FP32 block-diagonal A^T M A
    def comfy_conf(qt) -> dict
    def state_dict(qt, prefix) -> dict      # key convention owned by ck
    @classmethod load(prefix, get, conf) -> Tensor   # --requantize
```

A format joins the algorithm axis under three conditions: `freeze` hands back a grid,
`quantize_block` receives **one column**, and `quantize(..., prepared=True)` stores the codes
chosen by the loop. `algorithms` is now informational, and the gate is decided by
`algorithm_family()` (e.g., ldlq/gptaq → gptq family).
`tools/check_matrix.py` runs every format × algorithm × scale combination through the real path.

## Format matrix

| policy | comfy format | scale | algorithm | notes |
|---|---|---|---|---|
| `float8_e4m3fn` / `float8_e5m2` | same | amax/mse/percentile | rtn/gptq family | scale injection possible; option `input_scale` |
| `int8_tensorwise` | int8_tensorwise | ditto | rtn/gptq family | defaults: rowwise scale + 256 ConvRot; options `per_channel`, `convrot`, `convrot_groupsize` |
| `nvfp4` | nvfp4 | ditto (tensor scale) | rtn/gptq family | defaults: `four_over_six: true` (`E4M3_MAX_46=256`), `scale_sweep: true` (126-candidate FP8 Triton sweep: MSE for RTN, Local-Hessian in `freeze`, on-the-fly `D_jj` in `fit_group`), `algo_block=16`; optional `input_scale` and `awq` (`pre_quant_scale`); 100% stock ComfyUI `TensorCoreNVFP4Layout` |
| `mxfp8` | mxfp8 | amax/none | rtn/gptq family | E8M0 block scales frozen by `freeze`, `algo_block=32` |
| `convrot_w4a4` | convrot_w4a4 | amax/mse/percentile/none | rtn/gptq family | option `convrot_groupsize` (default 256); `scale: mse` uses exact `D_jj` weights under LDLQ/GPTQ; supports `refit_channel` |
| `w3a8_int8` / `asym_w4a8_int8` | w3a8_int8 / asym_w4a8_int8 | amax/none | rtn/gptq family | symmetric forced, `algo_block=group_size`; Triton-fused on-the-fly `D_jj`-weighted FP8 E4M3 `s_rel` (±1 ULP) + 1.02× `s_channel` headroom during PTQ (`actorder: false` or `"group"`); options `group_size` (16), `convrot_groupsize` (256) |
| `w5a8_int8` / `w6a8_int8` | w5a8_int8 / w6a8_int8 | amax/none | rtn/gptq family | uniform storage: `freeze` builds the -L..L level table (no codebook stored), Triton-fused on-the-fly `D_jj`-weighted FP8 E4M3 `s_rel` during PTQ |
| `awq_w4a16` / `svdquant_w4a4` / `mxfp4` | — | — | — | **Not implemented**. Only the name is registered, so the config fails with a reason (`quant_type/offline.py`) |

## Error policy

| situation | handling |
|---|---|
| `mxfp8` + `scale: mse` | validation error ("block scale is decided by the kernel") |
| offline format | validation error (with reason) |
| `asym_w4a8_int8` + `options.symmetric: false` | validation error (ComfyUI does not use correction) |
| K not divisible by the rotation group (256) | kept in original precision by `supports_shape` gate (`UnsupportedError` if invoked directly) |
| 3D tensor / non-quantizable dtype | keep original + one warning |
| already-quantized input (no `--requantize`) | error |
| dormant branch with 0 tokens during calibration | omitted from `H`, recorded in `meta["unseen"]` with warning, preserved in original precision (all-dead calibration still raises `RuntimeError`) |

## Adding a format

1. Write `ditquant/quant_type/mxfp4.py`: `@register class MXFP4(QuantType)` + `name`, `comfy_format`, `scales`, `algorithms`, `option_types`, `quantize`, `comfy_conf`, `load` (and `freeze`/`quantize_block`/`grid_step` if it joins the algorithm axis)
2. Add the name to `ditquant/catalog.py` (`POLICIES`; the CLI help is torch-free and reads only that list). A rule in `configs/` is optional.
3. Verify with synthetic tensors via `python main.py quantize <cfg> --test` → `python main.py profile` / `tools/check_matrix.py --type <name>` → loading via `python main.py check-load`
