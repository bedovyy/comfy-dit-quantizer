# Calibration

Three algorithms need calibration: `gptq`, `ldlq` and `gptaq`. They decide each
weight column using the second moment of the layer's real input — the Hessian —
instead of only the weights. `rtn` needs none of this, and neither does any
config that leaves `algorithm` at its default.

Calibration runs the model on real prompts and records those moments. It needs
a ComfyUI checkout (to load the model), a text encoder, and a source
checkpoint. Nothing else in the tool does.

## One setting for ComfyUI

```bash
export COMFYUI_PATH=/opt/ComfyUI          # Windows: set COMFYUI_PATH=C:\ComfyUI
```

`--comfyui DIR` overrides it for a single run. There is no config key for it: a
machine path in a shared file is how two people calibrate against different
checkouts without noticing. The WebUI, the calibration, and `--dump-paths` all
read the same variable.

## Two modes

`calibration.mode` decides how the Hessians are collected.

| mode | what it does | time, 1.2B on a 5090 | int8, final-step SNR |
|---|---|---|---|
| `global` (default) | one pass over the clean model, all layers at once | ~5 min | ldlq 16.71 dB, gptq 12.79 dB |
| `sequential` | one pass per block, on a model that already holds the earlier quantized blocks | ~26 min | ldlq 16.57 dB, gptq 15.33 dB |

Measured on anima-turbo-v1.2b, 32 held-out prompts, against the unquantized
model. Both LDLQ rows use the same 254-layer selection (`anima-base.yaml` with
`-a ldlq`) and the same evaluation prompts, but not the same calibration
prompts: the global row's Hessians came from a 16-prompt danbooru bundle, the
sequential row's from the 64-prompt `anima-calib.txt`. Read the two as the same
ballpark rather than a controlled A/B. The catch-all preset selects 280 layers
and has not been measured end to end. Details and the per-prompt spread are in
[spec_docs/04-ptq.md](../spec_docs/04-ptq.md#what-sequential-buys-on-32-danbooru-prompts).

**`gptq` and `mode: global` are a poor pair.** 12.79 dB is below plain RTN
(14.55 dB): the correction is fitted on inputs the quantized model will never
produce, and at int8 that costs more than the correction buys. Use
`mode: sequential` for `gptq`. LDLQ does not have the problem — it is the one
case where global is both faster and slightly better — which is why the shipped
`all-int8-convrot-ldlq.yaml` uses it.

The tool does not warn about this at run time: the mode is one line in the
config and the numbers are here.

## Options

Everything below lives under `calibration:` and every key is optional.

| key | default | meaning |
|---|---|---|
| `mode` | `global` | `global` or `sequential`; see above. |
| `per_block` | `1` | Prompts per block in sequential mode. The sample count is `blocks x per_block x steps`, so this multiplies the calibration time. |
| `clip.path`, `clip.type` | from the checkpoint | Text encoder and its ComfyUI CLIP type, e.g. `qwen_image` or `flux2`. |
| `vae.path` | from the checkpoint | VAE, needed only by the comparison tools that render images. |
| `prompts` | bundled 64 | Text file, one prompt per line. Blank lines and `#` comments are skipped. A relative path is resolved next to the config first. |
| `steps` | `8` | Sampling steps during calibration. |
| `resolution` | `512` | Calibration resolution in pixels. |
| `folders` | ComfyUI's own | Folder overrides, e.g. `{diffusion: [unet]}`. |
| `save` | unset | Where the bundle is written. Unset means a temporary directory, deleted when the run ends. |
| `max_gb` | `8` | RAM cap for the Hessians. Above it, calibration splits into passes. |
| `groups` | automatic | Number of passes, overriding the automatic split. |
| `hessian_dtype` | `fp16` | Bundle storage. `fp32` doubles the file. |
| `damp` | `0.01` | Damping added to the Hessian diagonal. Raised automatically if the Cholesky fails. |
| `actorder` | `false` | Quantize columns in Hessian order rather than left to right. At int8 it costs about 0.4 dB on turbo and gains about 0.7 dB on base 1.0 — measure before turning it on. |
| `block` | `128` | Columns per group for GPTQ error feedback. |
| `carry` | `true` | Carry the rounding error into the next group. |
| `alpha` | `1.0` | GPTAQ correction strength. |
| `refit_channel` | `false` | Re-fit the per-channel scale after quantizing. |
| `trust` | `true` | Use the trust-region path when solving with the Hessian. |
| `rtn_frozen` | `false` | Keep the round-to-nearest solution instead of letting the algorithm move it. |

## A simple config

```yaml
scale: amax
algorithm: ldlq
rules:
  - {match: [""], policy: int8_convrot}

calibration:
  clip: {path: qwen_3_06b_base.safetensors, type: qwen_image}
```

```bash
python quantize.py my.yaml model.safetensors out.safetensors
```

That is the whole thing: one pass over the model, then the quantization. On
anima-turbo-v1.2b with the bundled 64 prompts at 1024 px the two halves took
315 s and 86 s; at the default 512 px the calibration pass is quicker.

## A config that picks everything

```yaml
scale: amax
algorithm: ldlq
rules:
  - {match: ["self_attn", ".mlp"], policy: int8_convrot}

calibration:
  mode: sequential            # block by block, on the quantized prefix
  per_block: 2                # two prompts per block
  clip: {path: qwen_3_06b_base.safetensors, type: qwen_image}
  vae: {path: qwen_image_vae.safetensors}
  prompts: prompts/anima-calib.txt
  steps: 8
  resolution: 1024
  save: hessians/anima-turbo
  max_gb: 16
  actorder: true
```

Anything here can be overridden for one run without editing the file:

```bash
python quantize.py my.yaml model.safetensors out.safetensors \
    --mode global --per-block 1 --calib-steps 4
```

## Reusing a bundle

The bundle is format-independent — one calibration serves every format and
every build of that model — so a sweep should measure once.

```bash
# measure only; takes CONFIG SRC and no DST
python quantize.py my.yaml model.safetensors --calibrate-only --hessian-load hessians/anima-turbo

# every build after that reuses it
python quantize.py w4a4.yaml model.safetensors out-w4a4.safetensors \
    --hessian-load hessians/anima-turbo
```

`--calibrate-only` writes to `--hessian-load DIR` when given, else to
`calibration.save`. `--mode sequential` refuses both flags: it calibrates as it
quantizes, so there is nothing to hand back.

## What it costs

| | |
|---|---|
| time | ~5 min global, ~26 min sequential for a 1.2B model on a 5090 with the bundled 64 prompts at 1024 px. Scales with `prompts x steps x resolution`. |
| disk | the bundle is one matrix per layer, `in_features² x 2` bytes at `hessian_dtype: fp16`. An int8 build of a 1.2B model is 3.1 GB; `fp32` doubles it. |
| RAM | `max_gb` (8 by default) caps the accumulators; above it the run splits into `groups` passes and re-runs the sampler for each. |

A bundle written to a temporary directory is deleted at the end of the run. Set
`calibration.save` to keep it.

## Prompts

The bundled set is 64 natural-language captions, and the sample count is
`blocks x per_block x steps` — the file only decides which prompts get drawn. A
longer file therefore buys diversity at no extra cost, which is why 64 ship.

Raising `per_block` is the opposite: it averages the Hessian over more prompts
than any single one actually has, and at w4a4 it measured worse at every step
(1 > 4 > 8 prompts per block). At int8 on base 1.0 it went the other way, +0.8 dB
at `per_block: 4`. The two results disagree, so the default stays at 1 and the
only honest advice is to measure on your own model before raising it.
