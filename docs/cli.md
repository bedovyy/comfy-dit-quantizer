# Command line

All workflows go through the unified entry point `python main.py <command>` (also available as `python -m ditquant <command>` or `ditquant <command>` after `pip install -e .`).

## Subcommands

| Command | Aliases | Purpose |
|---|---|---|
| `quantize` | — | Quantize (or calibrate only) a ComfyUI diffusion model |
| `plan` | — | Auto-plan mixed-precision YAML configs via 1-Backward Fisher + target-GPU latency |
| `webui` | `server` | Launch the local WebUI server (see [webui.md](webui.md)) |
| `compare` | `compare-latents` | Compare latent and pixel quality across checkpoints |
| `compare-weights` | — | Weight-space SQNR / Rel L2 / Max Abs / Cosine (+ optional Hessian NMSE) across checkpoints |
| `inspect-models` | — | Zero-torch checkpoint layer inspector & multi-model metadata compare |
| `patch` | — | Inspect modifiability & patch safetensors checkpoints without re-quantizing |
| `compare-images` | — | Score already-rendered image directories (PNG / WebP) on GPU |
| `contact-sheet` | — | Build side-by-side contact sheets (with optional 5× diff heatmaps) |
| `inspect-bundle` | — | Inspect a saved Hessian calibration bundle |
| `fetch-captions` | — | Fetch Danbooru tag calibration/eval prompt sets |
| `check-load` | — | Verify ComfyUI can load a quantized checkpoint |
| `time-inference` | — | Benchmark end-to-end denoising throughput |
| `profile` | — | Profile quantization kernels on synthetic layers |

Run `python main.py <command> --help` for full option lists.

---

## `quantize`

```text
python main.py quantize [CONFIG] SRC... DST [options]
```

`CONFIG` comes first and is optional. Positional arguments after it are one or more source checkpoints to merge, followed by the output path. With `--policy`, no config path is read.

### Selection & format

| Option | Meaning |
|---|---|
| `--policy NAME` | Quantize all eligible layers with one format (no config file). See [formats.md](formats.md). |
| `-a, --algorithm NAME` | `rtn` (default), `gptq`, `ldlq`, `gptaq`. Overrides the config. |
| `-s, --scale NAME` | `amax` (default), `mse`, `percentile`, `none`. Overrides the config. |
| `-d, --downcast-fp32 NAME` | `bf16` or `fp16`. Casts unquantized FP32 weights on write. |
| `--requantize` | Allow rewriting a checkpoint that already contains quantization metadata. |

### Calibration

Only read when a rule uses a calibrated algorithm (`gptq`, `ldlq`, `gptaq`) or an activation-calibrated option (`awq`, `input_scale`). See [calibration.md](calibration.md).

| Option | Meaning |
|---|---|
| `--clip FILE` | Text encoder checkpoint for calibration (overrides `calibration.clip.path`). |
| `--clip-type TYPE` | ComfyUI CLIP type, e.g. `qwen_image`, `flux2` (overrides `calibration.clip.type`). |
| `-m, --mode {global,sequential}` | Overrides `calibration.mode` (`global` default). |
| `--per-block N` | Prompts per block in `sequential` mode (default: `4`; set `calibration.sequential.per_block: null` in YAML for all prompts). |
| `--calibrate-only` | Collect Hessians and write only the bundle (`CONFIG` or `--policy` with one `SRC`, no `DST`; requires `--hessian-dir` or `calibration.global.hessian_dir`). |
| `--hessian-dir DIR` | Directory for reusable Hessian bundles (overrides `calibration.global.hessian_dir`). |
| `--hessian-dtype {fp32,corr16}` | Bundle storage precision: `fp32` (default) or `corr16` (50% size, FP32 diag + INT16 corr; legacy `fp16` maps to `corr16`). |
| `--hessian-block N\|diag\|full` | Hessian structure: `full` (exact K×K), multiple of 32 ≥ 32 (e.g. `256` for `3×–3.5×` faster, `0.5 GiB` VRAM block-diagonal calibration), or `diag` (`1D` channel energy only, 0 SYRK, `<3 MiB` VRAM/disk, `5×–7×` faster cold). |
| `--hessian-shrinkage F\|auto` | Off-diagonal Hessian correlation shrinkage (`0.0` default, `"auto"` for analytic per-block OAS, or float in `[0, 1]`; overrides `calibration.ptq.hessian_shrinkage`). |
| `--compute-dtype {auto,fp32,bf16}` | Precision for FP32 layers and Hessian math (`auto` preserves FP32 layers; `bf16` downcasts with a warning). |
| `-g, --calibration-groups N` | Force global calibration into `N` passes (`1` forces a single pass; omit for auto VRAM-based splitting). |
| `--gpus SPEC` | GPU ID(s) to use (`0,1,2,3`, `0,2`, `1`, or `all`). With ≥2 GPUs, shards `mode: global` Hessian calibration (and piggybacked AWQ / `input_scale`) across parallel workers and merges shards in FP32. |
| `--prompts FILE` | Calibration prompt file (one prompt per line; default `prompts/default-64.txt`). |
| `--calib-steps N` | Sampling steps used during calibration. |
| `--calib-resolution N[,N...]` | Calibration resolution(s) in pixels (e.g. `1024` or `1024,1536`). |
| `--calib-ratios W:H[,W:H...]` | Calibration aspect ratio buckets (e.g. `1:1,2:3,3:2`; default `1:1`). |
| `--calib-multiple {16,32,64}` | Spatial pixel alignment multiple for non-square calibration buckets (`16`, `32`, or `64`; default `64`). |
| `--calib-frames N` | **Setting `N ≥ 2` treats the model as a video / audio-video model** (e.g. `21` for Wan, `39` for MiniMax H3). **Omit for image models** (including 3D-VAE image models such as Anima / Qwen-Image / MiniMax H3 Image). |
| `--actorder / --no-actorder / --actorder-group` | Column order (`true` global, `false` sequential, `group` group-preserving with on-the-fly `fit_group`; overrides `calibration.ptq.actorder`). |
| `--comfyui DIR` | ComfyUI checkout path for this run (overrides `COMFYUI_PATH`). |

`--mode sequential` cannot be combined with `--calibrate-only` or `--hessian-dir`. Merging multiple sharded `SRC...` checkpoints is supported for data-free RTN only (calibrated runs and activation options require a single checkpoint). Format-specific switches (`four_over_six`, `scale_sweep`, `convrot`, `input_scale`, `awq`) live under `rules[].options` — see [config.md](config.md#per-format-options).

### Output & diagnostics

| Option | Meaning |
|---|---|
| `--metrics {summary,layer,off}` | Print totals + worst layers (`summary`, default), per-layer lines only (`layer` / `-v`), or skip metric calculation (`off`; cannot combine with `--fail-under`). |
| `--fail-under KEY=VALUE` | Exit `3` if any layer falls below the threshold (`sqnr`, `cos`, `rel_fro`, `rel_max`). |
| `--metrics-json FILE` | Write per-layer metrics and peak memory stats as JSON. |
| `--dump-resolved-config FILE` | Write the resolved per-layer policy map as JSON. |
| `--verify` | Re-read and validate output structure before exiting. |
| `--no-metadata` | Omit `ditquant` provenance JSON and `ditquant_config` YAML from `__metadata__` (source custom metadata is still preserved). |
| `-q, --quiet` | Errors and progress only. |
| `--validate-only` | Validate config and print peak VRAM/RAM & runtime estimates if `SRC` is given, without quantizing. |
| `--dump-paths` | Print all model paths ComfyUI resolves (including `extra_model_paths.yaml`) as JSON. |
| `-t, --test` | Smoke-test every policy in the config on a synthetic tensor. |
| `--version` | Print version without importing PyTorch. |

## `plan`

```text
python main.py plan SRC.safetensors --clip CLIP.safetensors --clip-type TYPE [options]
```

Measure 1-Backward Fisher output sensitivity and real target-GPU per-shape GEMM latencies, then emit `Plan.resolve`-verified mixed-precision YAML configs (`quality`: INT8 + BF16 at INT8-class speed; `speed`: hardware-fastest 4-bit `nvfp4`/`convrot_w4a4` + INT8 + BF16).

| Option | Meaning |
|---|---|
| `--profile {quality,speed,both}` | Target profile(s) to emit (default `both`). |
| `--max-slowdown F` | Allowed GEMM slowdown fraction vs. peak speed (default `0.05`, i.e. 5%). |
| `--algorithm {auto,ldlq,gptq,gptaq,rtn}` | Target algorithm written to the YAML (default `ldlq`; `auto` picks Pareto-optimal PTQ settings from GPU VRAM, model size, and video/image workload; `--hessian` scores with actual `ldlq`/`gptq`). |
| `--resolution N[,N...]` / `--aspect-ratios W:H[,...]` / `--resolution-multiple {16,32,64}` | Target inference resolution(s), aspect ratios, and bucket alignment multiple for shape/latency capture (default `1024`, `1:1`, `64`). |
| `--frames N` | **Setting `N ≥ 2` treats the model as a video / audio-video model (omit for image models).** Under `--algorithm auto`, automatically caps emitted calibration at `≤39f` and `≤8s`, preserves user target resolution(s), sets dynamic NVFP4 (`input_scale: false`, `awq: false`), enforces `≥2 prompts/bucket` on `≥4` buckets, and auto-selects `prompts/minimax-h3-default-32.txt` (when `--clip-type minimax`) or `prompts/video-default-32.txt` if `--prompts` is omitted. |
| `--cfg F` / `--steps N` / `--attention {default,sdpa,flash,ck,sage}` | Workload settings used for shape capture and YAML calibration block. |
| `--max-vram-gb GB` / `--target-bpw F` | Optional file/VRAM size cap or average bit-width budget. |
| `--hessian BUNDLE` | Optional cached Hessian bundle for exact Hessian-weighted Fisher & PTQ scoring. |
| `--out FILE` / `--json FILE` | Output YAML path (or prefix when `--profile both`) and full JSON report. |

## `compare`

```text
python main.py compare ORIG QUANT [QUANT...] --input SAMPLES.json [options]
```

Evaluate one or more quantized checkpoints against a reference checkpoint (`ORIG`). Pass RTN first among `QUANT...` so the paired head-to-head table measures gains over RTN. See [evaluation.md](evaluation.md) for metric interpretation and cache details.

| Option | Meaning |
|---|---|
| `--input FILE` | Sample spec JSON (e.g. `samples/default-64.json`, required). |
| `--comfyui DIR` | ComfyUI checkout path (default: `COMFYUI_PATH`). |
| `--clip FILE` / `--clip-type TYPE` / `--vae FILE` / `--audio-vae FILE` | Override CLIP / CLIP type / VAE / Audio VAE (for joint AV models such as MiniMax H3; omittable when recorded in quantized checkpoint metadata). |
| `--pixels {none,final,all}` | Compute decoded pixel metrics (`psnr`, `ms_ssim`, `lpips`, `dists`, `patch_lp`, plus video `t_psnr`/`t_err` and audio `aud_snr`/`aud_stft`; default `none`). Prefer `final`. |
| `--cache-dir DIR` / `--no-cache` | Reuse content-addressed per-model latents, extracted frames, and MP4 previews; `--no-cache` forces fresh sampling. |
| `--images DIR` / `--images-steps {auto,final,all}` / `--video-frames N` | Save decoded images (PNG by default; lossless WebP with `DITQUANT_COMPARE_WEBP=1`) and MP4 previews to `DIR` (or `cache` with `--cache-dir`). `--video-frames` overrides the adaptive lossless frame count extracted per video (default: `8` for `≤32f`, `16` for `33–160f`, `24` for `>160f`, skipping frame 0). |
| `--calib-prompts FILE` | Warn if any evaluation prompt also appears in this calibration prompt file. |
| `--json FILE` / `--force` | Write the full comparison report JSON (`--force` overwrites an existing file). |
| `--max-samples N` / `--sample-order {sequential,random}` / `--samples NAMES` | Select a subset of samples from the spec. |
| `--steps N` / `--cfg F` / `--width PX` / `--height PX` / `--size PX` / `--resolution PX[,PX]` / `--aspect-ratios R[,R]` / `--resolution-multiple {16,32,64}` / `--frames N` / `--sampler S` / `--scheduler S` / `--seed N` | Override sampling parameters without editing `samples/*.json`. `--resolution` + `--aspect-ratios` + `--resolution-multiple` assign aligned area-preserving buckets by each sample's original spec index (cache-invariant across `--max-samples` / `--sample-order`; mutually exclusive with `--width`/`--height`/`--size`). **Setting `--frames N` (`N ≥ 2`) treats the run as a video / audio-video model** (omit for image models). |
| `--attention {default,sdpa,flash,ck,sage}` | Select ComfyUI attention backend (`default`/`sdpa`: PyTorch SDPA; `ck`: `--use-ck-attention` INT8; `flash`: `--use-flash-attention`; `sage`: `--use-sage-attention`). Non-default backends isolate `--cache-dir` keys automatically. Also supported on `time-inference`. |
| `--gpus SPEC` | GPU ID(s) to use (`0,1,2,3`, `0,2`, `1`, or `all`). With ≥2 GPUs, shards models (when active models ≥ GPUs) or samples across parallel workers into the shared cache — running diffusion sampling (plus image VAE decoding) concurrently across GPUs while final-step video 3D VAE / MP4 / audio decoding runs once in the parent without redundant worker decodes. |
| `--loader SPEC` | Opt-in third-party custom-node loader (`auto`, `NodeDir`, `NodeDir:Class`, or plugin `.py`; see [Custom loaders](#custom-loaders-compare-check-load-time-inference)). |

## `inspect-models`

```text
python main.py inspect-models [--ref ORIG.safetensors] CKPT [CKPT...] \
    [--diff-only] [--anomalies-only] [--filter PATTERN] [--all-tensors] [--json OUT.json]
```

Instant (zero-torch, header-only) checkpoint layer inspector and multi-model compare. Reads safetensors JSON headers plus small sidecar tensors (`*.comfy_quant`, scale tensors capped at 2 MiB), as well as GGUF v2/v3 binary headers (`Q4_K`, `Q6_K`, `Q8_0`, `BF16`, …) — never a weight matrix, never imports torch — so inspecting a 20 GB checkpoint takes milliseconds and needs no GPU or ComfyUI.

For every `.weight` tensor it reports the quantization format (from `.comfy_quant`, `_quantization_metadata`, or inferred: `nvfp4`, `fp8_legacy`, `int8_legacy`, `keep`), scale granularity (`per-tensor` / `per-channel` / `blockwise` + `group_size`), activation scaling (`static` / `dynamic` / `none`), flags (`awq_lite`, `has_zeros`, `has_correction`, `structural_reject`), sidecar scale stats (min / median / max / numel / nan / inf / zero counts, exact `value` for scalars), and anomaly codes (`nan_or_inf_scale`, `zero_scale`, `missing_comfy_quant`, `unexpected_quantized_non_linear`, `shape_mismatch`).

| Option | Meaning |
|---|---|
| `--ref ORIG.safetensors` | Optional reference checkpoint (BF16 / FP16 / FP32); becomes model index 0 and enables `shape_mismatch` anomalies. |
| `--diff-only` | Show only layers whose format / dtype / shape / granularity / act_quant / flags differ across models. |
| `--anomalies-only` | Show only layers with an anomaly code. |
| `--filter PATTERN` | Substring filter on layer name or format. |
| `--all-tensors` | Also list non-weight tensors (biases, norms, sidecars) as `tensor` rows. |
| `--json OUT.json` | Write the structured `{ok, models, layers, summary}` comparison JSON (also consumed by the WebUI Model Compare view). |

## `patch`

```text
python main.py patch SRC --inspect [--replace-from DONOR] [--bundle CACHE] [--json]
python main.py patch SRC [DST] [options...] [--dry-run]
python main.py patch SRC DST --spec patch.yaml [--dry-run]
```

Zero-requantization, streaming safetensors checkpoint patcher (no GPU, no ComfyUI). Reads headers and tiny sidecars to report which parameters can be edited safely vs. which are baked into weights (`pre_quant_scale` AWQ-Lite, `weight_scale*`, `comfy_quant.format`, `convrot*`, `group_size`), previews diffs with `--dry-run`, and streams patched checkpoints atomically from disk to disk with bounded RAM.

| Option | Meaning |
|---|---|
| `--inspect` | Print per-layer modifiability, `comfy_quant` runtime flags, and AWQ-Lite lock status without writing. |
| `--dry-run` | Plan all changes and show per-layer diffs and blocked layers without writing `DST`. |
| `--spec FILE` | YAML/JSON file with ordered `ops` (and optional `donor`, `bundle`). |
| `--match PATTERN` | Filter layers by substring or `/regex/` (repeatable; default matches all layers). |
| `--input-scale-mult FACTOR` | Multiply existing `input_scale` scalars (safe even on AWQ-Lite layers). |
| `--input-scale-set VAL` | Set explicit F32 `input_scale` on `nvfp4` / `float8_e4m3fn` / `float8_e5m2`. |
| `--drop-input-scale` | Remove `input_scale` to revert to dynamic activation quantization. |
| `--bundle CACHE` | Hessian or AWQ (`*-awq.safetensors`) bundle used by `--inspect` and `--inject-input-scale`. |
| `--inject-input-scale [MULT]` | Inject `input_scale` from `--bundle` (plain Hessian bundle works on non-AWQ layers; AWQ-Lite layers with `pre_quant_scale` require an AWQ cache `*-awq.safetensors`). |
| `--full-precision-mm {true,false}` | Toggle `comfy_quant.full_precision_matrix_mult` (keep quantized weights in VRAM, run BF16/FP16 matmul; all quantized formats, including AWQ-Lite). |
| `--linear-dtype {int4,int8}` | Toggle `comfy_quant.linear_dtype` on `convrot_w4a4` layers (`int4` = W4A4, `int8` = W4A8). |
| `--replace-from DONOR` | Swap matched layers from another checkpoint (auto-aligns wrapper prefixes, checks logical shape, removes stale sidecars). |
| `--drop` | Remove matched layers/tensors (requires `--match`). |
| `--downcast-fp32 {bf16,fp16}` | Downcast unquantized FP32 tensors while preserving FP32 quantization scales. |
| `--rename-prefix OLD=NEW` | Rewrite tensor key prefixes (repeatable). |
| `--json` | Emit `--inspect` or `--dry-run` output as structured JSON. |
| `--force` | Allow atomic in-place overwrite when `DST == SRC`. |

## `compare-weights`

```text
python main.py compare-weights ORIG BUNDLE CKPT [CKPT...]          # legacy positional form
python main.py compare-weights --orig ORIG [--bundle BUNDLE] --ckpts CKPT [CKPT...] [--worst N] [--json OUT.json]
```

Weight-space error analysis against a reference checkpoint. Always computes per layer: `sqnr_db` (exact-match kept layers are `null` with `exact: true`), `rel_l2`, `max_abs`, `cos_sim`. With `--bundle` (a Hessian calibration bundle) it also computes the Hessian-weighted `nmse` / `w_err` (the objective GPTQ/LDLQ minimizes) and `by_k` breakdowns.

Third-party checkpoints without `comfy_quant` metadata but with a legacy `.weight_scale` / `.scale_weight` tensor next to float8/int8 weights are dequantized with `weight.float() * scale.float()` (per-tensor or rowwise). Layers that still cannot be dequantized are recorded with a `dequant_error` string instead of aborting the run.

| Option | Meaning |
|---|---|
| `--orig ORIG` | Reference checkpoint (flag form; the positional form takes `ORIG BUNDLE CKPT...`). |
| `--bundle BUNDLE` | Optional Hessian bundle file; enables NMSE / w_err. |
| `--ckpts CKPT [CKPT...]` | Candidate checkpoints to score. |
| `--worst N` | Print the worst N layers per checkpoint (default 5; 0 hides). |
| `--json OUT.json` | Write `{orig, bundle, "<ckpt>": {layers, kept, scored, mean/median/min sqnr, mean_rel_l2, max_abs, mean_cos_sim, [nmse stats, by_k], per_layer[]}}`. |

## Custom loaders (`compare`, `check-load`, `time-inference`)

Third-party ComfyUI quantization custom nodes (e.g. FITQ, GGUF, custom ops) are **never imported by default**. Pass repeatable `--loader SPEC` flags (or set `DITQUANT_LOADERS`, `;`-separated) to opt in when evaluating or benchmarking external checkpoints:

```text
[PATTERN=]SPEC
```

- **Auto-detection (`--loader auto`)**: Inspects only each checkpoint header (zero torch, zero custom-node imports) and automatically selects `ComfyUI-GGUF:UnetLoaderGGUF` for GGUF files, `ComfyUI-FITQ` for FITQ checkpoints, or any matching user plugin under `<user_dir>/loaders/*.py` that defines `detect(path[, comfyui_path=...])`. Native BF16/`ditquant` models resolve to stock ComfyUI with zero custom nodes imported and unchanged cache keys. Combine explicit overrides before `--loader auto` (first match wins) to customize options on specific models.
- **Scoping**: Unscoped `SPEC` applies to candidate checkpoints (not the reference model in `compare`). Use `ref=SPEC` to match the reference, or `PATTERN=SPEC` with a glob (`*.gguf`, `*fitq*`) or case-insensitive substring; first match wins.
- **Type A — Import-only custom node** (`<node_dir>`, e.g. `ComfyUI-FITQ`): imports `<COMFYUI_PATH>/custom_nodes/<node_dir>` once per process and loads via standard `comfy.sd.load_diffusion_model()`.
- **Type B — Generic loader node** (`<node_dir>:<NodeClass>[:k=v,...]`, e.g. `ComfyUI-GGUF:UnetLoaderGGUF` or `ComfyUI-GGUF:UnetLoaderGGUFAdvanced:dequant_dtype=float16`): imports `<node_dir>`, invokes `<NodeClass>` with `INPUT_TYPES()` defaults + overrides and automatic `folder_paths` bridging, and unwraps the returned `ModelPatcher`.
- **Type C — User Python plugin** (`<name>.py` resolved as given or under `<user_dir>/loaders/<name>.py`, optional `:k=v,...`): calls `mod.load(env, path[, **kwargs]) -> ModelPatcher`. Optionally define `mod.detect(path, *, comfyui_path=None) -> dict | str | None` to participate in `--loader auto` and WebUI Auto mode.

```bash
# Auto-detect FITQ, GGUF, and user/loaders/*.py plugins alongside native BF16 / NVFP4
python main.py compare orig.safetensors nvfp4.safetensors fitq.safetensors model-Q4_K_M.gguf \
    --comfyui "$COMFYUI_PATH" --input samples/default-64.json --max-samples 16 \
    --loader auto

# Override one loader's options while auto-detecting the rest
python main.py compare orig.safetensors fitq.safetensors model-Q4_K_M.gguf \
    --comfyui "$COMFYUI_PATH" --input samples/default-64.json \
    --loader "*.gguf=ComfyUI-GGUF:UnetLoaderGGUFAdvanced:dequant_dtype=float16" \
    --loader auto

# Verify load or time throughput for a GGUF checkpoint
python main.py check-load model-Q4_K_M.gguf --comfyui "$COMFYUI_PATH" --loader auto
python main.py time-inference orig.safetensors model-Q4_K_M.gguf \
    --comfyui "$COMFYUI_PATH" --input samples/default-64.json --loader auto
```

## Environment variables

| Variable | Effect & purpose |
|---|---|
| `COMFYUI_PATH` | Default ComfyUI checkout path (overridden by `--comfyui`). |
| `DITQUANT_USER_DIR` | Directory for user-owned `configs/`, `prompts/`, `samples/`, `loaders/`, and `architectures/` (default `<repo>/user`; bare preset names check `user/<kind>/` before built-in `<kind>/`). |
| `DITQUANT_WORK_DIR` | Base directory for runtime outputs (`results/`, `hessians/`, `compare_cache/`) and local self-calibrating `timing_history.json` (default `<repo>/output`; also used as `--work-dir` fallback by `webui`; override timing path directly via `DITQUANT_TIMING_FILE`). |
| `DITQUANT_COMPARE_CACHE_DIR` | Override directory for shared comparison cache and `_sha_index.json` checkpoint fingerprint index (default `<work-dir>/compare_cache`; also used as `--compare-cache-dir` fallback by `webui`). |
| `DITQUANT_COMPARE_WEBP=1` | Save newly decoded `compare` images as lossless WebP instead of PNG (existing cached PNGs/WebPs are read seamlessly in either mode). |
| `DITQUANT_LOADERS` | Default `--loader` specs (`;`-separated) for `compare`, `check-load`, and `time-inference` (CLI `--loader` flags take precedence; unset = zero custom-node imports). |
| `DITQUANT_DISABLE_CUDA_MALLOC=1` | Disable automatic `cudaMallocAsync` allocator (fallback to PyTorch's default caching allocator on driver/GPU issues; mirrors ComfyUI's `--disable-cuda-malloc`). |
| `DITQUANT_DISABLE_TRITON=1` | Force PyTorch fallback for Triton SYRK and PTQ block kernels (troubleshooting or verifying numerical parity without Triton). |
| `DITQUANT_DISABLE_DYNAMIC_VRAM=1` | Disable `comfy-aimdo` DynamicVRAM inside `ComfyEnv` (fallback to standard ComfyUI memory loading if DynamicVRAM causes issues). |
| `DITQUANT_DISABLE_PINNED_MEMORY=1` | Disable pinned host memory in ComfyUI (`--disable-pinned-memory`); recommended on multi-GPU ROCm hosts when offloading large video checkpoints (>VRAM) to avoid pinned-RAM exhaustion. |
| `DITQUANT_MAX_PINNED_GB=N` | Cap ComfyUI pinned host memory to `N` GiB (`--max-pinned-memory`) as a softer alternative to disabling pinned memory completely. |
| `DITQUANT_ASYNC_OFFLOAD=N` | Enable ComfyUI async offloading streams (`--async-offload N`, e.g. `2`) for large offloaded models. |
| `DITQUANT_DISABLE_BLOCK_CHAIN=1` | Disable auto-chained block-to-block propagation in sequential mode (re-capture per block for debugging or custom branching architectures). |
| `DITQUANT_DISABLE_BLOCK_REPLAY=1` | Disable isolated single-block replay in sequential GPTAQ (use full-model stage passes for troubleshooting). |
| `DITQUANT_DISABLE_PREFETCH=1` | Disable 1-slot CPU NVMe prefetching of next-layer weights and packed Hessians during CUDA quantization. |

## Exit codes

| Code | Meaning |
|---|---|
| `0` | Success |
| `2` | Config or usage error (`quantize` / unknown command; other subcommands exit `1` or `2` on error) |
| `3` | `--fail-under` threshold not met (`quantize`) |
| `130` | Interrupted (`Ctrl+C`) |

## Examples

```bash
# Data-free RTN (no ComfyUI needed)
python main.py quantize --policy int8_tensorwise model.safetensors out.safetensors

# Generic calibrated preset with CLI CLIP flags
python main.py quantize configs/all-mxfp8-ldlq.yaml model.safetensors out.safetensors \
    --clip qwen_3_06b_base.safetensors --clip-type qwen_image

# Sequential calibration with 2 prompts per block
python main.py quantize configs/all-int8-convrot-ldlq.yaml model.safetensors out.safetensors \
    --clip qwen_3_06b_base.safetensors --clip-type qwen_image \
    --mode sequential --per-block 2

# Calibrate once, reuse across multiple format builds
python main.py quantize configs/all-int8-convrot-ldlq.yaml model.safetensors \
    --clip qwen_3_06b_base.safetensors --clip-type qwen_image \
    --calibrate-only --hessian-dir output/hessians/
python main.py quantize configs/all-nvfp4.yaml model.safetensors out-nvfp4.safetensors \
    --algorithm ldlq --clip qwen_3_06b_base.safetensors --clip-type qwen_image \
    --hessian-dir output/hessians/

# Enforce a quality floor in batch jobs
python main.py quantize configs/anima-int8.yaml model.safetensors out.safetensors \
    --fail-under sqnr=32 --metrics-json out.json

# Merge & quantize sharded safetensors checkpoints into one file
python main.py quantize configs/all-fp8.yaml \
    model-00001-of-00003.safetensors model-00002-of-00003.safetensors model-00003-of-00003.safetensors \
    model-fp8.safetensors

# Validate config and inspect resolved model paths
python main.py quantize configs/anima-int8.yaml --validate-only
python main.py quantize --dump-paths
```
