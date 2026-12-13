# 03 — config schema

## Minimal config

```yaml
rules:
  - {match: [""], policy: nvfp4}
```

`container=comfy_quant`, `scale=amax`, `algorithm=rtn`, `default=keep`.

## Overall

```yaml
version: 1                    # reserved (currently unused)
container: comfy_quant        # comfy_quant | metadata
downcast_fp32: bf16           # null | bf16 | fp16
scope: []                     # empty = all. substring match on layer names
skip: [".embed", "embed_tokens", "word_embeddings", "token_embedding"]
regex: false                  # default interpretation of scope/match (per-rule override)
default: keep                 # keep | error | <policy>
scale: amax                   # amax | mse | percentile | none
algorithm: rtn                # rtn | gptq
replace_names:                # rewrite output key prefixes
  "model.language_model": "model"

rules:                        # first match from the top
  - match: ["blocks.0.", "blocks.1."]
    policy: keep
  - match: ["v_proj", ".mlp"]
    policy: float8_e4m3fn
    scale: mse
  - match: ["^blocks\\.\\d+\\.attn\\.to_out\\.0$"]
    regex: true
    policy: int8_convrot
    algorithm: gptq
    options: {convrot_groupsize: 256}
  - match: ["k_proj", "q_proj", "output_proj"]
    policy: nvfp4

calibration:                  # only when algorithm=gptq
  comfyui_path: /opt/ComfyUI
  clip:
    path: models/text_encoders/qwen_3_06b_base.safetensors
    type: qwen_image
  prompts: null               # null → 64 built-in
  steps: 8
  resolution: 512
  damp: 0.01
  max_gb: 8
  save: hessians/<name>

auto:                         # reserved (v2)
  enabled: false
```

## Paths: a file name alone is fine

The config file **contains no absolute paths.** Model files are located the way ComfyUI
locates them:

1. If the value is an actual file path, use it as-is (absolute or relative).
2. Otherwise, search under `comfyui_path/models/`. `$COMFYUI_PATH` is also checked.
   - diffusion model → `diffusion_models/`, `unet/`
   - clip → `text_encoders/`, `clip/`
   - vae → `vae/`

Inside `ComfyEnv` we query ComfyUI's own `folder_paths` first, so
paths added via `extra_model_paths.yaml` are recognized too. On failure, the error records
**where it searched** exactly as-is.

If `calibration.prompts` is a relative path, the **directory containing the config file** is checked first.
This makes it possible to ship a config and its prompt set together.

**The VAE is not in the config.** Calibration runs in latent space, so no decoding is needed,
and the VAE is only used by the evaluation spec that produces images (`compare_latents.py --images`). In other words,
the only things a build needs are `comfyui_path` + `clip`.

`configs/example-*.yaml` are written this way: only model names are listed, so
dropping the files into `models/` makes them run without any edits.


## Rule interpretation

- `match` is a substring match on layer names (`...blocks.0.self_attn.q_proj`); with `regex: true`, `re.search`.
- `match: []` → validation error (dead rule). `match: [""]` → matches everything.
- If `policy` is `keep`, the layer is not quantized and kept as-is (only the downcast is applied).
- With `default: error`, stop on any layer that matches no rule.
- `scale`/`algorithm`/`options`: rule values override the global defaults.
- `skip` is applied before rules (embedding protection).
- Unknown keys/policies/regexes are **an error at load time**.

## What validation catches

```yaml
rules:
  - {policy: nvfp4, match: []}          # dead rule
  - {policy: nvfp5, match: ["x"]}       # unknown policy
  - {policy: mxfp8, match: ["x"], algorithm: gptq}   # impossible combination
float8_e4m3fn_auto_fallback: {enable: true}          # unknown key
```

## CLI

```
python quantize.py CONFIG SRC [SRC...] DST
    [--policy NAME] [-m amax|mse|percentile|none] [-a rtn|gptq]
    [-d bf16|fp16] [--requantize] [--calibrate-only] [--hessian-load DIR]
    [--hessian-dtype fp32|fp16] [-g N]
    [--metrics summary|layer|off] [--fail-under sqnr=30]
    [--dump-resolved-config FILE] [--validate-only] [--verify]
    [-q] [-v] [-t]

python quantize.py --policy nvfp4 SRC DST        # no config
python quantize.py CONFIG --validate-only        # JSON result, exit 0/2
python quantize.py CONFIG --test                 # format smoke test with synthetic tensors
```

- `-v` is the same as `--metrics layer`.
- `--validate-only` gives `{"ok":true,"config":{...}}` or `{"ok":false,"errors":[...]}`.
- Prints `PROGRESS {"i":n,"n":total,"layer":"..."}` one line at a time (parsed by the WebUI).
- Exit codes: 0 success, 2 config/unsupported error, 3 `--fail-under` not met.

## container

| value | output |
|---|---|
| `comfy_quant` (default) | `<layer>.comfy_quant` uint8 JSON per layer |
| `metadata` | header `_quantization_metadata = {"format_version":"1.0","layers":{...}}` |

Both confirmed to load in ComfyUI v0.48. `metadata` is read by `convert_old_quants()` and converted to `comfy_quant`.
