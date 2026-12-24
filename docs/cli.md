# Command line

All workflows go through the unified entry point `python main.py <command>` (also available as `python -m ditquant <command>` or `ditquant <command>` after `pip install -e .`).

## Subcommands

| Command | Aliases | Purpose |
|---|---|---|
| `quantize` | — | Quantize (or calibrate only) a ComfyUI diffusion model |
| `webui` | `server` | Launch the local Studio WebUI server (see [webui.md](webui.md)) |
| `compare` | `compare-latents` | Compare latent and pixel quality across checkpoints |
| `compare-weights` | — | Compare Hessian-weighted layer error across checkpoints |
| `compare-images` | — | Score already-rendered PNG directories on GPU |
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
| `--per-block N` | Prompts per block in `sequential` mode (default: all prompts in file). |
| `--calibrate-only` | Collect Hessians and write only the bundle (`CONFIG SRC`, no `DST`; requires `--hessian-dir`). |
| `--hessian-dir DIR` | Directory for reusable Hessian bundles (overrides `calibration.global.hessian_dir`). |
| `--hessian-dtype {fp16,fp32}` | Bundle storage precision (default `fp16`). |
| `--compute-dtype {auto,fp32,bf16}` | Precision for FP32 layers and Hessian math (`auto` preserves FP32 layers; `bf16` downcasts with a warning). |
| `-g, --calibration-groups N` | Split global calibration into `N` passes (default: auto). |
| `--prompts FILE` | Calibration prompt file (one prompt per line; default `prompts/default-64.txt`). |
| `--calib-steps N` | Sampling steps used during calibration. |
| `--calib-resolution N` | Calibration resolution in pixels. |
| `--actorder / --no-actorder` | Hessian-ordered columns (overrides `calibration.ptq.actorder`). |
| `--comfyui DIR` | ComfyUI checkout path for this run (overrides `COMFYUI_PATH`). |

`--mode sequential` cannot be combined with `--calibrate-only` or `--hessian-dir`, and accepts a single `SRC` checkpoint. Format-specific switches (`four_over_six`, `scale_sweep`, `convrot`, `input_scale`, `awq`) live under `rules[].options` — see [config.md](config.md#per-format-options).

### Output & diagnostics

| Option | Meaning |
|---|---|
| `--metrics {summary,layer,off}` | Print totals + worst layers (`summary`, default), every layer (`layer` / `-v`), or totals only (`off`). |
| `--fail-under KEY=VALUE` | Exit `3` if any layer falls below the threshold (`sqnr`, `cos`, `rel_fro`, `rel_max`). |
| `--metrics-json FILE` | Write per-layer metrics and peak memory stats as JSON. |
| `--dump-resolved-config FILE` | Write the resolved per-layer policy map as JSON. |
| `--verify` | Re-read and validate output structure before exiting. |
| `-q, --quiet` | Errors and progress only. |
| `--validate-only` | Validate config (and print peak VRAM/RAM estimate if `SRC` is given) without quantizing. |
| `--dump-paths` | Print all model paths ComfyUI resolves (including `extra_model_paths.yaml`) as JSON. |
| `-t, --test` | Smoke-test every policy in the config on a synthetic tensor. |
| `--version` | Print version without importing PyTorch. |

## Environment variables

| Variable | Effect & purpose |
|---|---|
| `COMFYUI_PATH` | Default ComfyUI checkout path (overridden by `--comfyui`). |
| `DITQUANT_USER_DIR` | Directory for user-owned `configs/`, `prompts/`, and `samples/` (default `<repo>/user`; bare preset names check `user/<kind>/` before built-in `<kind>/`). |
| `DITQUANT_DISABLE_CUDA_MALLOC=1` | Disable automatic `cudaMallocAsync` allocator (fallback to PyTorch's default caching allocator on driver/GPU issues; mirrors ComfyUI's `--disable-cuda-malloc`). |
| `DITQUANT_DISABLE_TRITON=1` | Force PyTorch fallback for Triton SYRK and PTQ block kernels (troubleshooting or verifying numerical parity without Triton). |
| `DITQUANT_DISABLE_DYNAMIC_VRAM=1` | Disable `comfy-aimdo` DynamicVRAM inside `ComfyEnv` (fallback to standard ComfyUI memory loading if DynamicVRAM causes issues). |
| `DITQUANT_DISABLE_BLOCK_CHAIN=1` | Disable auto-chained block-to-block propagation in sequential mode (re-capture per block for debugging or custom branching architectures). |
| `DITQUANT_DISABLE_BLOCK_REPLAY=1` | Disable isolated single-block replay in sequential GPTAQ (use full-model stage passes for troubleshooting). |

## Exit codes

| Code | Meaning |
|---|---|
| `0` | Success |
| `2` | Config or usage error |
| `3` | `--fail-under` threshold not met |
| `130` | Interrupted |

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

# Merge & quantize a sharded Hugging Face text encoder into one ComfyUI file
python main.py quantize configs/te_gemma-4-fp8.yaml \
    model-00001-of-00003.safetensors model-00002-of-00003.safetensors model-00003-of-00003.safetensors \
    gemma-4-fp8.safetensors

# Validate config and inspect resolved model paths
python main.py quantize configs/anima-int8.yaml --validate-only
python main.py quantize --dump-paths
```
