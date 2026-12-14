# Command line

```
quantize.py [CONFIG] SRC... DST [options]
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
| `-m, --scale NAME` | `amax`, `mse`, `percentile`, `none`. Default `amax`. `--method` is an accepted alias. |
| `-d, --downcast-fp32 NAME` | `bf16` or `fp16`. Casts fp32 weights that stay unquantized on the way out. Unset leaves them as they are. |
| `--requantize` | the source already carries quantization metadata; rewrite it instead of refusing. |

`--policy` builds a one-rule config in memory. Command-line `--scale` and
`--algorithm` override the config's values in both modes.

`--policy` and `default:` mean the same thing — a format for the layers no rule
names — so the structural defaults still apply: output heads, embedders,
timestep MLPs, norms and the `adaln`/`modulation` branches stay in their original
precision. See [config.md](config.md#what-a-rule-cannot-make-quantizable).

## Calibration

Only formats that accept `gptq` need this; see the `algorithms` column in
[formats.md](formats.md). Calibration runs the model on real prompts, one block
at a time, and records the second moment of each linear layer's input.

| option | meaning |
|---|---|
| `--sequential` | quantize block by block, calibrating each against a model that already holds the earlier quantized blocks. On by default when the config sets `calibration.comfyui_path`. |
| `--per-block N` | prompts per block under `--sequential`. Default 2. |
| `--calibrate-only` | collect the Hessians, write nothing. Takes `CONFIG SRC` and no DST. Produces a bundle for `--hessian-load`. |
| `--hessian-load DIR` | reuse a bundle instead of measuring again. |
| `--hessian-dtype {fp32,fp16}` | bundle storage. `fp16` halves the file; it is the default. |
| `-g, --calibration-groups N` | split calibration into N passes. Default is automatic when the Hessians fit in neither VRAM nor RAM. |
| `--prompts FILE` | calibration prompts: a text file, one per line. Blank lines and `#` comments are skipped. |
| `--calib-steps N` | sampling steps used during calibration. |
| `--calib-resolution N` | calibration resolution in pixels. |
| `--clip FILE`, `--clip-type TYPE` | text encoder path and ComfyUI CLIP type. |
| `--comfyui DIR` | ComfyUI checkout to import the model from. |
| `--actorder / --no-actorder` | Hessian-ordered columns. Overrides `calibration.actorder`. |

`--sequential` and `--calibrate-only` are mutually exclusive: sequential
calibrates as it goes, so there is nothing left to hand back. `--sequential`
with `--hessian-load` is refused for the same reason. Sequential quantizes the
first source only.

## Output

| option | meaning |
|---|---|
| `--metrics {summary,layer,off}` | `summary` prints the worst layers, `layer` prints all of them, `off` prints the totals. Default `summary`. `-v` means `layer`. |
| `--fail-under KEY=VALUE` | exit 3 if any layer misses it. Keys: `sqnr`, `cos`, `rel_fro`, `rel_max`. Example: `--fail-under sqnr=30`. |
| `--metrics-json FILE` | per-layer metrics as JSON, for looking at a build after the fact. |
| `--dump-resolved-config FILE` | write the config with every layer's resolved policy, so a mixed build can be read back. |
| `--verify` | re-read the output and check its structure before reporting success. |
| `-q, --quiet` | errors and progress only. |

## Other

| option | meaning |
|---|---|
| `--validate-only` | parse and check the config, print the resolved JSON, quantize nothing. It still imports the model stack, so unlike `--help` it needs torch. |
| `-t, --test` | quantize a synthetic tensor with every policy in the config, to check the code path on a new machine. |
| `--version` | print the version. Also works without torch. |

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
python quantize.py --policy int8_convrot model.safetensors out.safetensors

# GPTQ on a preset: calibration is implied by calibration.comfyui_path
python quantize.py configs/anima-base.yaml model.safetensors out.safetensors

# separate the two halves of a calibration, to reuse it across builds
python quantize.py configs/anima-base.yaml model.safetensors --calibrate-only
python quantize.py configs/anima-base.yaml model.safetensors out.safetensors \
    --hessian-load hessians/

# fail a batch job on a quality floor
python quantize.py configs/anima-turbo.yaml model.safetensors out.safetensors \
    --fail-under sqnr=32 --metrics-json out.json

# see what the config actually resolves to, without loading a model
python quantize.py configs/anima-turbo.yaml --validate-only
```
