# Config

A config is a YAML (or JSON) mapping. It is validated completely before a
checkpoint is opened: an unknown key, an unknown policy, or a bad regex fails
immediately and names the key and the allowed values.

## Root keys

| key | default | meaning |
|---|---|---|
| `container` | `comfy_quant` | how the per-layer format is stored. `comfy_quant` writes a `<layer>.comfy_quant` tensor per layer; `metadata` writes one `_quantization_metadata` blob into `__metadata__`. |
| `downcast_fp32` | unset | `bf16` or `fp16`. Casts fp32 tensors that stay unquantized. Unset leaves them untouched. |
| `scope` | all | Substrings of layer names to consider. A layer outside the scope is copied as is. |
| `skip` | embedding tables | Substrings that are never quantized, checked before `scope`. Default: `.embed`, `embed_tokens`, `word_embeddings`, `token_embedding`. |
| `regex` | `false` | Treat `match` entries as regexes (searched, not anchored) instead of substrings. Rules can override it. |
| `default` | `keep` | What an in-scope layer gets when no rule matches: `keep` (copy), `error` (fail the build), or any policy name. |
| `scale` | `amax` | Scale search for every rule that does not override it. |
| `algorithm` | `rtn` | Algorithm for every rule that does not override it. |
| `rules` | `[]` | Ordered list; see below. |
| `calibration` | `{}` | See below. |
| `replace_names` | `{}` | Prefix → prefix renaming applied to every written tensor key. |

## Rules

```yaml
rules:
  - match: ["blocks.0.", "blocks.27.", "adaln_modulation"]
    policy: keep
  - match: ["self_attn\\.(q|k|v|output)_proj"]
    policy: convrot_w4a4
    regex: true
    algorithm: gptq
  - match: [".mlp"]
    policy: int8_tensorwise
```

| key | required | meaning |
|---|---|---|
| `policy` | yes | A policy name, or `keep`, or `error`. |
| `match` | yes | Substrings (or regexes with `regex: true`) of layer names. Empty is rejected: a rule that can never apply is a bug. |
| `regex` | no | Overrides the root `regex` for this rule. Compiled at load time. |
| `scale` | no | Overrides the root `scale`. |
| `algorithm` | no | Overrides the root `algorithm`. |
| `options` | no | Free-form mapping passed to the format, e.g. a block size. |

`keep` and `error` take no `scale`, `algorithm` or `options`.

### Order

For each layer name, in this order:

1. `skip` matched → copied, done.
2. `scope` set and not matched → copied, done.
3. Rules top to bottom; the first match wins.
4. `default`.

So a broad rule placed above a narrow one shadows it. Put `keep` rules for the
sensitive layers first — that is what every preset does with `adaln_modulation`.

Patterns match the layer name without the `.weight` suffix, as it appears in the
checkpoint, e.g. `model.diffusion_model.blocks.5.self_attn.q_proj`.

### What a rule cannot make quantizable

Two limits hold regardless of the config, because they are properties of the
kernels rather than taste:

- the weight must be 2-D;
- `in_features` must divide the format's block (256 for `int8_tensorwise`,
  `convrot_w4a4` and the `asym_w4a8_int8` family, 32 for `mxfp8`; `nvfp4` pads instead).

Everything else is a default that a rule can override:

| default rule | keeps |
|---|---|
| not inside a numbered block | output heads, patch embedders, top-level adapters |
| `denylist` | rope and position tables, embedders, gate/router logits, timestep MLPs, `adaln`/`modulation` branches, norms |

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

Only read when some rule asks for a calibrated algorithm (`gptq`, `ldlq`,
`gptaq`). The ComfyUI checkout is not part of it — it comes from `$COMFYUI_PATH`
or `--comfyui`. [calibration.md](calibration.md) explains the two modes, what a
run costs, and what the measurements say; this is the schema.

| key | default | meaning |
|---|---|---|
| `mode` | `global` | `global` collects the Hessians in one pass over the clean model; `sequential` collects them block by block, on the blocks already quantized. `gptaq` requires `sequential`. |
| `sequential.per_block` | all prompts in the resolved file (`null` = auto) | Prompts per block in sequential mode. Omitted or `null` means every prompt in the resolved prompt file (N), so calibration costs about N times the `per_block: 1` arm. The sample count is `blocks x per_block x steps`. |
| `cfg` | `5.0` | Classifier-free guidance used to collect the activations. Above 1 the sampler also runs the unconditional pass, so a step costs two model evaluations; a distilled checkpoint that always runs at cfg 1 should say `cfg: 1.0`. |
| `clip.path`, `clip.type` | from the checkpoint | Text encoder and its ComfyUI CLIP type. |
| `vae.path` | from the checkpoint | VAE, needed only when the comparison tools render images. |
| `prompts` | bundled set | Text file, one prompt per line. A relative path is resolved next to the config first. |
| `max_prompts` | unset (whole file) | Use only the first N prompts of the prompt file. |
| `negative` | `worst quality, blurry, jittery, artifacts, distorted` | The unconditional prompt of the same run. Ignored at `cfg: 1.0`. |
| `seed` | 39 | Noise seed for every calibration prompt (the same seed for each prompt). Part of the bundle key. |
| `steps` | 30 | Sampling steps during calibration. |
| `resolution` | 1024 | Calibration resolution in pixels. |
| `sampler` | `euler` | ComfyUI sampler name. A name ComfyUI does not have fails when the sampler is built. |
| `scheduler` | `simple` | ComfyUI scheduler name. |
| `folders` | ComfyUI's own | Folder overrides for resolving model names. |
| `global.hessian_dir` | unset | Directory of calibration bundles (`mode: global` only; sequential refuses it): reuse the base bundle this run's settings name (and its overlay for layers the config names past the base set), measure what is missing. Unset means a temporary file, removed when the run ends. |
| `max_gb` | 8 | RAM cap for the Hessians; above it calibration splits into passes. Only applies when the accumulators cannot stay on the GPU. |
| `groups` | auto | Number of passes, overriding the automatic split. |
| `hessian_dtype` | `fp16` | Bundle storage. `fp32` doubles the file. |
| `compute_dtype` | `auto` | Compute precision for FP32 layers/models and Hessian math: `auto` keeps FP32 checkpoints and FP32 layers in FP32/FP64 while using fast FP32 Cholesky (with automatic FP64 fallback) for BF16/FP16 layers; `fp32` forces FP64 Hessian factorization everywhere; `bf16` loads/computes FP32 checkpoints and layers in BF16 with a warning for lower VRAM/RAM. |
| `damp` | 0.01 | Damping added to the Hessian diagonal. Raised automatically if the Cholesky fails. |
| `actorder` | `false` | Quantize columns in Hessian order rather than left to right. |
| `block` | 128 | Columns per group for GPTQ error feedback. |
| `carry` | `true` | Carry the rounding error into the next group. |
| `alpha` | 1.0 | GPTAQ correction strength; 1.0 is the exact solution of the proxy objective. The paper defines no default, the reference implementation ships 0.25. Ignored by other algorithms. |
| `refit_channel` | `false` | Re-fit the per-channel scale after quantizing. |
| `trust` | `true` | Use the trust-region path when solving with the Hessian. |
| `rtn_frozen` | `false` | Keep the round-to-nearest solution instead of letting the algorithm move it. |

Two keys belong to one mode only, so they are nested under it: `hessian_dir`
under `global` (sequential measures its own Hessians and never reuses a
bundle), `per_block` under `sequential` (global runs a single pass). The flat
spelling — `calibration.per_block`, `calibration.hessian_dir` — is still read,
for configs written before the blocks existed; naming one in both places is an
error. Either way the mode block of the mode that is not running is ignored, so
one file can be run both ways with `mode` or `--mode`.

```yaml
calibration:
  mode: sequential
  sequential:
    per_block: 1
  global:
    hessian_dir: /srv/hessians   # ignored here, used with mode: global
```

## Provenance

Every written checkpoint carries a `ditquant` entry in `__metadata__`: version,
UTC timestamp, source file name (never a path), the scale and algorithm, the
attention backend ComfyUI ran, the rules, and the calibration inputs (prompt
file name, CLIP type, steps, resolution, cfg, sampler, scheduler, negative
prompt, mode, per_block, damp, block, carry, trust, hessian_dtype, compute_dtype, alpha). It is enough to
reproduce a build without recording where the machine kept its files.
`per_block` in that record is the integer actually used: with `per_block`
omitted (`null`, auto) the sequential run writes the resolved prompt count N,
not `null`.

`attention` is worth watching when two builds of one config disagree. ComfyUI
picks its kernel when it imports, and the choice is not numerically neutral:
on Anima, `ck_int8` moves the Hessians of the layers behind attention by about
4e-3 and the final latent by 3e-2. `null` means the build never loaded ComfyUI,
so no attention ran.

## A complete example

```yaml
container: comfy_quant
scope: ["model.diffusion_model.blocks."]
skip: [".embed", "embed_tokens"]
default: keep
scale: amax
algorithm: gptq

rules:
  # the modulation layers are the most sensitive thing in the model
  - match: ["adaln_modulation"]
    policy: keep
  # attention in a rotation format, MLP in int8
  - match: ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
            "self_attn.output_proj"]
    policy: convrot_w4a4
  - match: [".mlp"]
    policy: int8_tensorwise

calibration:
  mode: global
  clip:
    path: qwen_3_06b_base.safetensors
    type: qwen_image
  prompts: prompts/anima-base-64.txt
  cfg: 5.0
  steps: 30
  resolution: 1024
  sampler: euler
  scheduler: simple
  actorder: true
  global:
    hessian_dir: /srv/hessians
```

`--dump-resolved-config FILE` writes this back out with every layer's resolved
policy, which is the honest record of what a mixed build did.
