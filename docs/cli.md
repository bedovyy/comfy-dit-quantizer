# Command line

```
python main.py quantize [CONFIG] SRC... DST [options]
# Also available as `python -m ditquant quantize ...` or `ditquant quantize ...`
# Other subcommands: `webui` (alias `server`), `compare`, `compare-weights`, `compare-images`,
# `contact-sheet`, `inspect-bundle`, `fetch-captions`, `check-load`, `time-inference`, `profile`.
```

The config comes first and is optional. Everything after it is positional: one
or more checkpoints to read, then the file to write. Several sources are merged
into the one output — that is how a model split across shards, or a checkpoint
plus its text encoder, becomes a single file.

With `--policy` there is no config path to consume, so every positional is a
source or the destination.

## Choosing what to quantize

| option | meaning |
|---|---|
| `--policy NAME` | quantize every layer with one format, no config file. See [formats.md](formats.md). The three reserved names (`awq_w4a16`, `mxfp4`, `svdquant_w4a4`) are rejected with a reason. |
| `-a, --algorithm NAME` | `rtn`, `gptq`, `ldlq`, `gptaq`. Default `rtn`. `ldlq`/`gptaq` are GPTQ variants and need the same calibration. |
| `-s, --scale NAME` | `amax`, `mse`, `percentile`, `none`. Default `amax`. |
| `-d, --downcast-fp32 NAME` | `bf16` or `fp16`. Casts fp32 weights that stay unquantized on the way out. Unset leaves them as they are. |
| `--requantize` | the source already carries quantization metadata; rewrite it instead of refusing. |

`--policy` builds a one-rule config in memory. Command-line `--scale` and
`--algorithm` override the config's values in both modes.

`--policy` and `default:` mean the same thing — a format for the layers no rule
names — so the structural defaults still apply: output heads, embedders,
timestep MLPs, norms and the `adaln`/`modulation` branches stay in their original
precision. See [config.md](config.md#what-a-rule-cannot-make-quantizable).

## Calibration

Only formats that accept a calibrated algorithm need this; see the `algorithms`
column in [formats.md](formats.md). [calibration.md](calibration.md) covers the
two modes, their cost, and which one suits which algorithm. Calibration runs the
model on real prompts and records the second moment of each linear layer's input.

| option | meaning |
|---|---|
| `-m, --mode {sequential,global}` | Overrides `calibration.mode`. `global` is one pass over the clean model; `sequential` is block by block, on the blocks already quantized. Default: the config's value, `global` when it sets none. |
| `--per-block N` | Prompts per block in sequential mode. Overrides `calibration.sequential.per_block`; default: all prompts in the resolved prompt file (auto). |
| `--calibrate-only` | collect the Hessians, write nothing but the bundle: the base bundle when the config needs it and it is missing, the extras overlay when the config names layers past the base set; a bundle that already exists is verified. Takes `CONFIG SRC` and no DST, and needs `--hessian-dir`. |
| `--hessian-dtype {fp16,fp32}` | bundle storage. Overrides `calibration.global.hessian_dtype`; `fp32` doubles the file. |
| `--compute-dtype {auto,fp32,bf16}` | compute precision for FP32 layers/models and Hessian math (overrides `calibration.compute_dtype`). `auto` (default) preserves FP32 checkpoints and layers while using fast FP32 Cholesky with FP64 fallback for BF16/FP16 layers; `bf16` downcasts FP32 models/layers with a warning. |
| `--hessian-dir DIR` | directory of bundles: reuse the base bundle this run's calibration settings name (and its overlay for layers the config names past the base set), measure what is missing. Overrides `calibration.global.hessian_dir`. |
| `-g, --calibration-groups N` | split calibration into N passes (overrides `calibration.global.groups`). Default is automatic when the Hessians fit in neither VRAM nor RAM. |
| `--prompts FILE` | calibration prompts: a text file (or preset name under `prompts/`, default `prompts/default-64.txt`), one per line. Blank lines and `#` comments are skipped. |
| `--calib-steps N` | sampling steps used during calibration. |
| `--calib-resolution N` | calibration resolution in pixels. |
| `--comfyui DIR` | ComfyUI checkout for this run. Sets `COMFYUI_PATH`, which the calibration, the tools and the WebUI all read. |
| `--actorder / --no-actorder` | Hessian-ordered columns. Overrides `calibration.ptq.actorder`. |

The text encoder, the VAE, the prompt file and every other calibration value are
config keys, not flags: they describe the model, so they belong in the file that
names the model. Format-specific switches (`four_over_six`, `scale_sweep`,
`convrot`, `input_scale`, `awq`) likewise live in `rules[].options` rather than
as global CLI flags — see [config.md](config.md#per-format-options).

`--mode sequential` and `--calibrate-only` are mutually exclusive: sequential
calibrates as it goes, so there is nothing left to hand back. `--mode
sequential` with `--hessian-dir` is refused for the same reason: its Hessians
belong to the run that measured them. Sequential
quantizes the first source only.

## Output

| option | meaning |
|---|---|
| `--metrics {summary,layer,off}` | `summary` prints totals (`mean_sqnr`, `min_cos`, plus `mean_w_err`/`max_w_err` when calibrated) and the worst layers; `layer` prints all of them; `off` prints the totals. Default `summary`. `-v` means `layer`. |
| `--fail-under KEY=VALUE` | exit 3 if any layer misses it. Keys: `sqnr`, `cos`, `rel_fro`, `rel_max`. Example: `--fail-under sqnr=30`. |
| `--metrics-json FILE` | per-layer metrics as JSON (`{"layers": [...], "memory": {...}}`), for looking at a build after the fact; `memory` carries the estimate, the measured peak and per-phase peaks. |
| `--dump-resolved-config FILE` | write the config with every layer's resolved policy, so a mixed build can be read back. |
| `--verify` | re-read the output and check its structure before reporting success. |
| `-q, --quiet` | errors and progress only. |

Calibration shows two progress lines on a terminal: prompts (blocks in
sequential mode) and the sampler steps of the pass that is running; the
quantization pass shows one line, the layer being quantized and the weights
done (sequential mode quantizes each block inside its block line, so the block
count is the progress). ComfyUI's own per-call bar is turned off. Piped output
gets plain lines instead (`prompt N/M`, `[i/N] block ...`) and quantization
progress as one-line `PROGRESS {...}` JSON, which the WebUI follows.

## Other

| option | meaning |
|---|---|
| `--validate-only` | parse and check the config, print the resolved JSON, quantize nothing. CLI flags are merged into the config first, so `--mode sequential --hessian-dir DIR --validate-only` reports the conflict. With a SRC checkpoint it also adds a `memory` block: the peak VRAM/RAM estimate, free hardware memory, and warnings. With `--validate-only` every positional is a source; a trailing DST placeholder that does not exist, repeats a source, or is a previous output (carries the `ditquant` record) is ignored. It still imports the model stack, so unlike `--help` it needs torch. |
| `--dump-paths` | print every model ComfyUI resolves as JSON, with absolute paths, and exit. `extra_model_paths.yaml` is included, which is how you find the name to put in a config. Pass a CONFIG too and its `calibration.folders` are added, so the list matches what that build will see. |
| `-t, --test` | quantize a synthetic tensor with every policy in the config, to check the code path on a new machine. |
| `--version` | print the version. Also works without torch. |

## Environment variables

| variable | effect |
|---|---|
| `COMFYUI_PATH` | Default ComfyUI checkout path (overridden by `--comfyui`). |
| `DITQUANT_DISABLE_CUDA_MALLOC=1` | Skip setting `PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync` before torch import (ignored if `PYTORCH_CUDA_ALLOC_CONF` already specifies `backend:`). |
| `DITQUANT_DISABLE_TRITON=1` | Force the PyTorch fallback for Hessian SYRK, triangle pack/unpack, and GPTQ/LDLQ/GPTAQ block loops. |
| `DITQUANT_DISABLE_DYNAMIC_VRAM=1` | Disable `comfy-aimdo` DynamicVRAM in `ComfyEnv` (useful for troubleshooting ComfyUI/aimdo compatibility). |

## Exit codes

| code | meaning |
|---|---|
| 0 | success |
| 2 | config or usage error — the message names the key and the allowed values |
| 3 | `--fail-under` was not met |
| 130 | interrupted |

## Examples

```bash
# int8 with a rotation, everything else left alone
python main.py quantize --policy int8_tensorwise model.safetensors out.safetensors

# LDLQ on a preset: one global calibration pass, then the quantization
python main.py quantize configs/all-int8-convrot-ldlq.yaml model.safetensors out.safetensors

# the same, block by block, with two prompts per block
python main.py quantize configs/all-int8-convrot-ldlq.yaml model.safetensors out.safetensors \
    --mode sequential --per-block 2

# keep the Hessians, then reuse them across builds
python main.py quantize configs/all-int8-convrot-ldlq.yaml model.safetensors \
    --calibrate-only --hessian-dir output/hessians/
python main.py quantize configs/all-int8-convrot-ldlq.yaml model.safetensors out.safetensors \
    --hessian-dir output/hessians/

# which models ComfyUI can see, with their absolute paths
python main.py quantize --dump-paths

# fail a batch job on a quality floor
python main.py quantize configs/anima-turbo.yaml model.safetensors out.safetensors \
    --fail-under sqnr=32 --metrics-json out.json

# see what the config actually resolves to, without loading a model
python main.py quantize configs/anima-turbo.yaml --validate-only
```
