# Config

A config is a YAML (or JSON) mapping. It is validated completely before a
checkpoint is opened: an unknown key, an unknown policy, an unsupported rule
option, or a bad regex fails immediately and names the key and the allowed
values.

## Quick start

Most builds only need a few lines — start from one of these two and add options
only when you need them.

### Minimal RTN (no calibration, no ComfyUI)

```yaml
scale: amax                     # scale method (amax | mse | percentile | none)
algorithm: rtn                  # round-to-nearest; no calibration pass or ComfyUI needed
rules:
  - match: [""]                 # catch-all: quantize every eligible linear layer (defaults keep norms/adaLN/embeddings)
    policy: int8_tensorwise     # rowwise INT8 + 256-wide ConvRot
```

### Simple calibrated config (LDLQ)

```yaml
scale: amax                     # scale method
algorithm: ldlq                 # Hessian-guided PTQ (gptq | ldlq | gptaq)
rules:
  - match: [""]                 # catch-all: quantize every eligible linear layer
    policy: int8_tensorwise

calibration:
  clip: {path: qwen_3_06b_base.safetensors, type: qwen_image}  # text encoder for encoding calibration prompts
  cfg: 1.0                      # CFG scale (use 1.0 for distilled/turbo models; default 5.0 doubles step cost)
  steps: 4                      # sampling steps per calibration prompt
  max_prompts: 16               # use the first 16 prompts of the bundled prompt file
  # resolution_multiple: 32     # optional bucket alignment multiple (16 | 32 | 64; default 64)
  # frames: 39                  # optional video frame count for video/AV models (omit for images)
```

```bash
python main.py quantize my.yaml model.safetensors out.safetensors
```

## Schema at a glance

```yaml
container: comfy_quant          # comfy_quant (default) | metadata
downcast_fp32: null             # null (default, keep) | bf16 | fp16 — cast unquantized FP32 tensors
scope: []                       # list[str] — top-level prefixes or /regex/; [] = all layers
regex: false                    # false (substring) | true (regex search)
default: keep                   # keep | error | <policy name>
scale: amax                     # amax (default) | mse | percentile | none
algorithm: rtn                  # rtn (default) | gptq | ldlq | gptaq
replace_names: {}               # {old_prefix: new_prefix} applied to output tensor keys

rules:                          # ordered list; first match wins
  - match: ["adaln_modulation"] # required: non-empty list[str]
    policy: keep                # required: keep | drop | error | <policy name>
    # regex: false              # optional: overrides root regex
    # scale: amax               # optional: overrides root scale
    # algorithm: ldlq           # optional: overrides root algorithm
    # options:                  # optional: format-specific options (see below)
    #   # int8_tensorwise:
    #   #   per_channel: true         # true (rowwise [N,1]) | false (scalar)
    #   #   convrot: true             # true (256-wide ConvRot) | false
    #   #   convrot_groupsize: 256    # power of 4 dividing K (4, 16, 64, 256, ...)
    #   # convrot_w4a4:
    #   #   convrot_groupsize: 256    # power of 4 dividing K
    #   #   linear_dtype: int4        # int4 (native W4A4) | int8 (W4A8 runtime GEMM)
    #   # w3a8_int8 / asym_w4a8_int8 / w5a8_int8 / w6a8_int8:
    #   #   group_size: 16            # int (16 recommended for fast CUDA kernel)
    #   #   convrot_groupsize: 256    # power of 4 dividing K
    #   # nvfp4:
    #   #   scale_sweep: true         # true (126-candidate FP8 Triton sweep) | false (legacy)
    #   #   four_over_six: true       # true (E4M3_MAX_46=256, requires scale_sweep: true) | false (448)
    #   #   input_scale: false        # false | true | "max" | positive float (e.g. 1.25)
    #   #   awq: false                # false | true (AWQ-Lite pre_quant_scale smoothing)
    #   # float8_e4m3fn / float8_e5m2:
    #   #   input_scale: false        # false | true | "max" | positive float (e.g. 1.25)

calibration: {}                 # see calibration.md (only read when PTQ / awq / input_scale is used)
```

## Root keys

| key | default | meaning |
|---|---|---|
| `container` | `comfy_quant` | how the per-layer format is stored. `comfy_quant` writes a `<layer>.comfy_quant` tensor per layer; `metadata` writes one `_quantization_metadata` blob into `__metadata__`. |
| `downcast_fp32` | unset | `bf16` or `fp16`. Casts FP32 tensors that stay unquantized (kept weights, biases, norms). Unset leaves them untouched. |
| `scope` | all | Top-level layer prefixes (dot-segment boundary, e.g. `["blocks", "last"]` or `["blocks."]`) or inline `/regex/` patterns (e.g. `["/^blocks\\./"]`). A layer outside the scope is copied as is. |
| `regex` | `false` | Treat `match` entries as regexes (searched, not anchored) instead of substrings. Rules can override it. |
| `default` | `keep` | What an in-scope layer gets when no rule matches: `keep` (copy), `error` (fail the build), or any policy name. |
| `scale` | `amax` | Scale search for every rule that does not override it (`amax`, `mse`, `percentile`, `none`). |
| `algorithm` | `rtn` | Algorithm for every rule that does not override it (`rtn`, `gptq`, `ldlq`, `gptaq`). |
| `rules` | `[]` | Ordered list of per-layer rules; see below. |
| `calibration` | `{}` | Sampling, mode, PTQ, GPTAQ and AWQ settings; see [calibration.md](calibration.md). |
| `replace_names` | `{}` | Prefix → prefix renaming applied to every written tensor key. |

## Rules

| key | required | meaning |
|---|---|---|
| `policy` | yes | A policy name (see [formats.md](formats.md)), `keep`, `drop` (omit matching tensors from output), or `error`. |
| `match` | yes | Substrings of layer names, or inline `/regex/` patterns (case-sensitive, searched; e.g. `["blocks.0", "/.*mlp.*[0-9]/"]`). Empty is rejected: a rule that can never apply is a bug. |
| `regex` | no | Overrides the root `regex` for this rule (treats all `match` entries as regexes without needing `/.../`). Compiled at load time. |
| `scale` | no | Overrides the root `scale`. |
| `algorithm` | no | Overrides the root `algorithm`. |
| `options` | no | Format-specific mapping validated strictly against the chosen policy's schema. |

`keep`, `drop`, and `error` take no `scale`, `algorithm` or `options`.

`policy: drop` omits every matched tensor (including `.weight`, `.bias`, and non-weight tensors, plus any existing quantization sidecars under `--requantize`) from the output checkpoint and excludes those layers from calibration. Named `drop` rules match both layer names and full tensor keys (e.g. `["last.down", "last.up"]` or `["last.down.weight", "last.up.weight"]`) and apply even outside `scope` so unused non-block weights can be stripped without widening `scope`.

### Per-format `options`

Format-specific switches live on the rule (not as global CLI flags or top-level
calibration keys) so mixed-precision configs can set them per policy without
leaking across incompatible formats. Passing an option a format does not support
fails immediately at validation.

| policy | option | default | allowed values & meaning |
|---|---|---|---|
| `int8_tensorwise` | `per_channel` | `true` | `true` (rowwise `[N, 1]` scale) or `false` (single scalar scale). |
| `int8_tensorwise` | `convrot` | `true` | `true` (block-diagonal ConvRot before quantization) or `false`. |
| `int8_tensorwise` | `convrot_groupsize` | `256` | Power of 4 dividing `K` (`256` hits the fused CUDA kernel). |
| `convrot_w4a4` | `convrot_groupsize` | `256` | Power of 4 dividing `K` (`quant_group_size` stays `64`). |
| `convrot_w4a4` | `linear_dtype` | `"int4"` | Runtime activation GEMM dtype stored in `comfy_quant`: `"int4"` (native W4A4 on SM 7.5–8.x / AMD RDNA 3–4; automatic W4A8 fallback on Hopper/Blackwell) or `"int8"` (force W4A8 INT8 activations on every GPU for higher quality at 4-bit weight size). |
| `w3a8_int8` / `asym_w4a8_int8` / `w5a8_int8` / `w6a8_int8` | `group_size` | `16` | Group width (`16` hits the fast W4A8 decode GEMV kernel). |
| `w3a8_int8` / `asym_w4a8_int8` / `w5a8_int8` / `w6a8_int8` | `convrot_groupsize` | `256` | Power of 4 dividing `K`. |
| `nvfp4` | `scale_sweep` | `true` | `true` runs the 126-candidate FP8 E4M3 Triton block-scale sweep (MSE for RTN, Local-Hessian / on-the-fly `D_jj` for PTQ); `false` reproduces legacy `amax_16 / 6 / s` (and forces `four_over_six` off to `448`). |
| `nvfp4` | `four_over_six` | `true` | `true` uses `E4M3_MAX_46 = 256` headroom (Four-Over-Six, active only when `scale_sweep: true`); `false` uses standard `448`. |
| `nvfp4` / `float8_e4m3fn` / `float8_e5m2` | `input_scale` | `false` | Calibrate and store static `<layer>.input_scale` (FP32 `[1]`): `false` (dynamic runtime `amax`), `true`/`"max"` (`max_amax / format_max`), or a positive headroom multiplier (e.g. `1.25`). Reuses `meta["input_amax"]` from Hessian bundles when available, or runs a fast 0-Hessian pass, and records the multiplier under `comfy_quant.ditquant.input_scale` for inspection/patching. |
| `nvfp4` | `awq` | `false` | `true` runs AWQ-Lite (`pre_quant_scale`) channel smoothing before weight quantization (works with both `rtn` at 0 Hessian VRAM and `ldlq`/`gptq`/`gptaq` by transforming `H' = diag(pqs) H diag(pqs)`). Tuning parameters live under `calibration.awq`. |

### Matching order

For each layer name, in this order:

1. `scope` set and not matched → copied, done.
2. Rules top to bottom; the first match wins.
3. `default`.

So a broad rule placed above a narrow one shadows it. Put `keep` rules for
sensitive layers first — that is what every preset does with `adaln_modulation`.

Patterns match the layer name without the `.weight` suffix, as it appears in the
checkpoint, e.g. `model.diffusion_model.blocks.5.self_attn.q_proj`.

### What a rule cannot make quantizable

Two limits hold regardless of the config, because they are properties of the
kernels rather than taste:

- the weight must be 2-D;
- `in_features` must divide the format's active block size:
  - `int8_tensorwise`: `convrot_groupsize` (default `256`) when `convrot: true`; no alignment requirement when `convrot: false`
  - `convrot_w4a4`: `convrot_groupsize` (default `256`)
  - `w3a8_int8` / `asym_w4a8_int8` / `w5a8_int8` / `w6a8_int8`: `16`, `group_size` (default `16`), and `convrot_groupsize` (default `256`)
  - `mxfp8`: `32`
  - `nvfp4` / `float8_*`: no alignment constraint (`nvfp4` pads)

Everything else is a default that a rule can override:

| default rule | keeps |
|---|---|
| `small-N` | very narrow linear layers (`out_features < 8`, launch-bound where quantized kernels lose) |
| not inside a numbered block | output heads, patch embedders, top-level adapters, top-level token embeddings |
| `denylist` | embedding tables (`embed`, `embed_tokens`, `word_embeddings`, `token_embedding`), rope and position tables, embedders, gate/router logits, timestep MLPs, `adaln`/`modulation` branches, norms |

"A rule can override" means a rule that *names* the layer. `match: [""]` is how a
preset says "everything", the same intent as `default:`, so it does not count as
naming — the two tables above still apply to it. Writing the catch-all as a rule
rather than as `default` therefore changes nothing.

The denylist is stricter than the other defaults, because it is what makes a
broad pattern safe: a rule may quantize a denied layer only when its pattern
contains the word that fired.

| rule | `blocks.0.adaln_modulation_self_attn.1` |
|---|---|
| `match: ["blocks."]` | kept — `adaln` is not in the pattern |
| `match: ["self_attn"]` | kept |
| `match: ["adaln_modulation"]` | quantized, with the warning below |
| `match: ["modulation"]` | quantized, with the warning below |

So `match: ["blocks."]` means "every GEMM in the blocks", which is what the
person writing it meant. To quantize the modulation branches as well, name them.
The other defaults (`not-in-indexed-block`, `small-N`) are not that strict: a
pattern that matches the layer is enough, because it could only have matched by
naming something the layer actually is.

When a rule does quantize a layer the defaults would keep, the console says so:

```
warning: blocks.0.adaln_modulation_self_attn.1 is quantized because a rule names it
         denylist: quality may suffer
```

Only a layer you asked for by name reaches this point, so the warnings are one
per decision rather than one per layer a broad pattern happened to sweep up.

## Calibration

`calibration:` is only read when a run needs real activations — either a
calibrated algorithm (`gptq`, `ldlq`, `gptaq`) or a format rule option that
calibrates activations (`nvfp4` `options.awq`, or `nvfp4`/`float8_*`
`options.input_scale`). A plain `rtn` config without those options ignores
`calibration:` completely and never imports ComfyUI.

Calibration knobs are organized strictly by role into sub-blocks (`global:`,
`sequential:`, `ptq:`, `gptaq:`, `awq:`) alongside common sampling settings
(`clip`, `prompts`, `steps`, `cfg`, `resolution`, ...):

```yaml
calibration:
  mode: global
  clip: {path: qwen_3_06b_base.safetensors, type: qwen_image}
  steps: 4
  cfg: 1.0
  global:
    hessian_dir: /srv/hessians
  ptq:
    damp: 0.01
    actorder: false
```

See **[calibration.md](calibration.md)** for the complete `calibration:` schema
(with inline comments), `global` vs `sequential` modes, Hessian bundle caching,
costs, and prompt handling.

## Advanced examples

### NVFP4 with AWQ-Lite + static `input_scale`

Works with both `algorithm: rtn` (0 Hessian VRAM, ~19 s on a 1.2B model) and
`algorithm: ldlq` (AWQ smoothing combined with Hessian error feedback):

```yaml
scale: amax
algorithm: ldlq                 # or rtn for 0-Hessian fast AWQ-Lite
rules:
  - match: [""]
    policy: nvfp4
    options:
      four_over_six: true
      scale_sweep: true
      awq: true
      input_scale: 1.25

calibration:
  mode: global
  clip: {path: qwen_3_06b_base.safetensors, type: qwen_image}
  cfg: 1.0
  steps: 4
  max_prompts: 16
  global:
    hessian_dir: /srv/hessians
  awq:
    alpha_step: 0.1
    tokens_per_step: 32
    max_calls: 16
```

### Complete mixed-precision config

```yaml
container: comfy_quant
scope: ["model.diffusion_model.blocks."]
default: keep
scale: amax
algorithm: ldlq

rules:
  # keep the modulation layers in original precision (highest sensitivity)
  - match: ["adaln_modulation"]
    policy: keep
  # attention in 4-bit (scale: mse strongly beats amax at 4-bit), MLP in int8
  - match: ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
            "self_attn.output_proj"]
    policy: convrot_w4a4
    scale: mse
  - match: [".mlp"]
    policy: int8_tensorwise

calibration:
  mode: global
  clip:
    path: qwen_3_06b_base.safetensors
    type: qwen_image
  vae:
    path: qwen_image_vae.safetensors
  prompts: prompts/anime-danbooru-64.txt
  cfg: 5.0
  steps: 8
  resolution: 1024
  sampler: euler
  scheduler: simple
  global:
    hessian_dir: /srv/hessians
    hessian_dtype: fp32
  ptq:
    actorder: true
```

`--dump-resolved-config FILE` writes the config back out with every layer's
resolved policy, which is the honest record of what a mixed build did.

## Provenance

Every written checkpoint preserves non-quantization source `__metadata__` keys
(such as custom node metadata) and writes two `ditquant` entries:

- `ditquant` (JSON): version, UTC timestamp, source file name/hash (never a path),
  resolved settings, attention backend, and calibration inputs.
- `ditquant_config` (YAML): a complete, portable, directly re-loadable config YAML
  with every default expanded (including per-format rule options and calibration
  sub-blocks, with machine-specific paths stripped) so builds stay reproducible
  even if defaults change later.

Pass `--no-metadata` (or uncheck **save metadata** in the WebUI) to omit both
`ditquant` and `ditquant_config` while still preserving source custom metadata.

`per_block` in `ditquant` is `null` for global builds and the integer actually
used for sequential builds (default `4`; explicit `per_block: null` writes the
resolved prompt count N, not `null`).

`attention` is worth watching when two builds of one config disagree. ComfyUI
picks its kernel when it imports, and the choice is not numerically neutral:
on Anima, `ck_int8` moves the Hessians of the layers behind attention by about
4e-3 and the final latent by 3e-2. `null` means the build never loaded ComfyUI,
so no attention ran.
