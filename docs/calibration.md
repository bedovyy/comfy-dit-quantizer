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

| mode | what it does | time, 1.2B on a 5090 | int8_convrot + ldlq, final-step SNR |
|---|---|---|---|
| `rtn` | no calibration: per-row scales, no second moments | 6 s | 14.96 dB |
| `global` (default) | one pass over the clean model, all layers at once | 5.3 min calibrate + 1.4 min quantize | 15.89 dB |
| `sequential` | one pass per block, on a model that already holds the earlier quantized blocks | ~26 min at `per_block: 1` (×N with all N prompts, the default) | 14.88 dB |

Measured on anima-turbo-v1.2b, the 280-layer catch-all selection, 64 calibration
prompts at 1024 px, against the unquantized model on 32 held-out prompts: same
selection, same prompts, same text encoder, the algorithm and mode the only
differences. Earlier runs on a 254-layer selection and a 16-prompt bundle landed
in a different order (global 16.71, sequential 16.57, rtn 14.55) and do not carry
over. Details and the per-prompt spread are in
[spec_docs/04-ptq.md](../spec_docs/04-ptq.md#what-sequential-buys-on-32-danbooru-prompts).

**Mode comparison needs matched prompts and noise.** Both modes draw a prompt
with `seed` equal to its position in the block's sample (`n`). Sequential walks
the list with `(block * per_block) % len(prompts)`. With `per_block` omitted
(its default: every prompt in the file, N) `start` is always 0, so every block
sees the same `(prompt, seed)` pairs as global and the modes are compared on
the same calibration pairs. With an explicit `per_block: 1` each block sees one
prompt with seed 0, and a global-vs-sequential gap then mixes the source of `H`
with that difference. The measured numbers above used the explicit
`per_block: 1` arm; `spec_docs/benchmarks.md` has matched prompt-pool
comparisons on z_image and flux2 — same prompt pool, but the per-block sample
count still differs (30/25 prompts per layer for global, 1 per block for
sequential).

What the three numbers actually say, since the means hide it:

- **Global LDLQ over RTN: +0.93 dB**, median +0.75. But it wins on only 16 of 32
  prompts and the mean is carried by the tail (best prompt 31.6 vs 26.7 dB). On
  half the prompts the calibration buys nothing you would see.
- **Sequential LDLQ is RTN.** 14.88 against 14.96 mean, 14.27 against 14.32
  median; it wins 20 of 32 prompts, which is a coin toss at this sample size.
  Whatever sequential buys, it is not visible at 280 layers.
- Per-layer error disagrees with sample quality: sequential scored slightly
  better on the layers (mean SQNR 39.20 vs 39.09 dB) and worse on the samples.
  Judge a mode by what it renders.

**`gptq` and `mode: global`.** On the 280-layer selection with 64 prompts, global
gptq measures 16.17 dB against 15.46 sequential — the best int8 arm measured so
far ([spec_docs/04-ptq.md](../spec_docs/04-ptq.md)). An earlier 12.79 dB figure
in this file came from a 16-prompt, 254-layer run before the current fixes and is
not comparable; it is still quoted there only as a warning. The sequential arm
was measured with an explicit `per_block: 1` (the old implicit default), so it
saw one prompt per block while global saw all 64; with the current default
(`per_block` omitted = all prompts) the two modes use the same `(prompt, seed)`
pairs and the prompt-count difference is gone.

## What each algorithm can run in

| algorithm | `mode: global` | `mode: sequential` | Hessian bundle (`hessian_dir`, `--calibrate-only`) |
|---|---|---|---|
| `rtn` | n/a — no calibration | n/a — no calibration | no |
| `gptq` | yes | yes | global only |
| `ldlq` | yes | yes | global only |
| `gptaq` | refused by `validate_plan`: a global pass has no delta | yes | no — sequential builds its own per block |

- `--calibrate-only` needs `calibration.hessian_dir` (or `--hessian-dir`) and
  `mode: global`; the bundle key covers the inputs that change the matrices —
  the source checkpoint, the layer selection and shapes, the text encoder,
  steps, resolution and the prompts — so changing any of them writes a new
  file. The policy (format) and the algorithm are not in the key: one bundle
  serves every format and algorithm for that model.
- `sequential` refuses both `--calibrate-only` and `calibration.hessian_dir`.
- `gptaq` ignores `calibration.actorder` — the correction has no column
  permutation.

**`gptaq` runs only in `sequential`.** Its correction is fitted against the input
the partially quantized model produces, which exists block by block; a global
run has no delta at all, so it is refused rather than quietly becoming `gptq`.
Sequential measures its own Hessians, so `calibration.hessian_dir` does not
apply. Each dependency stage measures its own pair in one pass on the same
quantized-side input `X_q`: `H = X_qᵀX_q` and `dXXT = (X_ref − X_q)ᵀX_q`
(paper Alg. 2, eqs. 9–11); `H` and `dXXT` are never taken from different
inputs. `X_ref` is the block's entry input, not the full-precision model's
input, so the delta covers drift *inside* the block and not the error the block
inherited from quantized upstream layers — narrower than the paper, which
measures against full-precision inputs, because keeping those for 280 layers
would take tens of GB. The reference is kept in fp32, so the delta carries full
single-precision digits. `calibration.actorder` does not apply to `gptaq`: the
correction has no column permutation.

**Stages are inferred, not hardcoded.** A block is quantized stage by stage so
each stage's delta is non-zero; a block quantized in one shot has a zero delta
and `gptaq` returns plain GPTQ. The stage order comes from
`ditquant/architectures/<family>.yaml` when a file exists for the source
(`anima.yaml` pins the six Anima stages), otherwise from the execution order of
the block's linear layers recorded during the native/probe pass (layers sharing
an input tensor share a stage). A one-stage block, or a block whose delta stays
zero, logs a warning. Details: [spec_docs/15-stage-inference.md](../spec_docs/15-stage-inference.md).

## Options

Everything below lives under `calibration:` and every key is optional.

| key | default | meaning |
|---|---|---|
| `mode` | `global` | `global` or `sequential`; see above. |
| `per_block` | all prompts in the resolved file (`null` = auto) | Prompts per block in sequential mode. The sample count is `blocks x per_block x steps`. Omitted or `null` uses every prompt in the file (N), so calibration costs about N times the `per_block: 1` arm. `per_block: 1` is a measured practical trade-off — results disagree by model and bit width ([spec_docs/04-ptq.md](../spec_docs/04-ptq.md#prompts-per-block-more-is-worse), [spec_docs/10-calibration-sensitivity.md](../spec_docs/10-calibration-sensitivity.md), [spec_docs/benchmarks.md](../spec_docs/benchmarks.md)). |
| `clip.path`, `clip.type` | from the checkpoint | Text encoder and its ComfyUI CLIP type, e.g. `qwen_image` or `flux2`. |
| `vae.path` | from the checkpoint | VAE, needed only by the comparison tools that render images. |
| `prompts` | bundled 64 | Text file, one prompt per line. Blank lines and `#` comments are skipped. A relative path is resolved next to the config first. |
| `steps` | `8` | Sampling steps during calibration. |
| `resolution` | `512` | Calibration resolution in pixels. |
| `folders` | ComfyUI's own | Folder overrides, e.g. `{diffusion: [unet]}`. |
| `hessian_dir` | unset | Directory of bundles (`mode: global` only; sequential refuses it): reuse the one this run's settings name, measure it when it is missing. Unset means a temporary file, deleted when the run ends. |
| `max_gb` | `8` | RAM cap for the Hessians. Above it, calibration splits into passes. |
| `groups` | automatic | Number of passes, overriding the automatic split. |
| `hessian_dtype` | `fp16` | Bundle storage. `fp32` doubles the file. |
| `damp` | `0.01` | Damping added to the Hessian diagonal. Raised automatically if the Cholesky fails. |
| `actorder` | `false` | Quantize columns in Hessian order rather than left to right. At int8 it costs about 0.4 dB on turbo and gains about 0.7 dB on base 1.0 — measure before turning it on. |
| `block` | `128` | Columns per group for GPTQ error feedback. |
| `carry` | `true` | Carry the rounding error into the next group. |
| `alpha` | `1.0` | GPTAQ correction strength; 1.0 is the exact solution of the proxy objective, the paper defines no default and the reference implementation ships 0.25. Ignored by other algorithms. |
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
  max_gb: 16
  actorder: true
```

`hessian_dir` is not in that block on purpose: `mode: sequential` refuses it,
because each block's Hessian describes the already-quantized prefix of that run
(see "The bundle cache" below — bundles are for `mode: global`).

Anything here can be overridden for one run without editing the file:

```bash
python quantize.py my.yaml model.safetensors out.safetensors \
    --mode global --per-block 1 --calib-steps 4
```

## The bundle cache

A bundle is format-independent — one calibration serves every format and every
build of that model — so a sweep should measure once. Point `hessian_dir` at a
directory and each run looks for the bundle its settings name:

```bash
# first run: nothing matches, so it measures and keeps the bundle
python quantize.py w4a4.yaml model.safetensors out-w4a4.safetensors \
    --hessian-dir hessians/

# later runs: same model, same calibration settings, no re-measurement
python quantize.py w4a8.yaml model.safetensors out-w4a8.safetensors \
    --hessian-dir hessians/
```

The second run reads the file the first one wrote, because nothing that changes
the matrices changed. Change `steps`, `resolution`, `prompts`, `clip`, the
source checkpoint or the layer selection and the name changes with them: the run
measures a new bundle beside the old one rather than reusing a stale one.
`damp`, `max_gb` and `groups` are not in the name — they change how the numbers
are used, not the numbers — so tuning them is free.

Measuring without quantizing is the same command:

```bash
python quantize.py w4a4.yaml model.safetensors --calibrate-only --hessian-dir hessians/
```

`--calibrate-only` needs a `hessian_dir` and writes nothing else.
`--mode sequential` refuses one: it measures each block against the
already-quantized prefix, so its Hessians describe that run and nothing else.

## What it costs

| | |
|---|---|
| time | ~5 min global, ~26 min sequential at `per_block: 1` for a 1.2B model on a 5090 with the bundled 64 prompts at 1024 px; sequential with `per_block` omitted (all 64 prompts per block) is about 64x that. Global scales with `prompts x steps x resolution`, sequential with `blocks x per_block x steps x resolution`. |
| disk | the bundle is one matrix per layer, `in_features² x 2` bytes at `hessian_dtype: fp16`. An int8 build of a 1.2B model is 3.1 GB; `fp32` doubles it. Each distinct set of calibration settings keeps its own file. |
| RAM | `max_gb` (8 by default) caps the accumulators; above it the run splits into `groups` passes and re-runs the sampler for each. |

Without `hessian_dir` the bundle goes to a temporary directory and is deleted
when the run ends: fine for a one-off, wasteful for a sweep.

## What a bundle is

One safetensors file named `<model hash>-<key>.safetensors`: the lower triangles
of the Hessians as tensors, and the record below as JSON in
`__metadata__["ditquant"]` — the same place a quantized checkpoint keeps its own
record. The key is a hash of the settings that change the matrices, so the file
name is the cache lookup, and the record is what a run checks before using a
single matrix.

A Hessian describes one model's activations; the wrong one produces finite
numbers, a successful build and a worse model, so nothing about it looks like an
error.

| field | checked how |
|---|---|
| `source.sha256_16` | hash of the checkpoint's bytes, so a renamed copy still matches — **error** if it is a different model |
| `selection` | hash of the layer names and shapes — **error** if a calibrated layer changed shape |
| `layers` | every layer the config quantizes must be present — **error**, naming the first one missing |
| `clip` | name, size and hash of the text encoder — **error** if the config names another |
| `steps`, `resolution`, `prompts` | **note** only: they are part of the key, so a mismatch means the file was renamed or edited |
| `damp`, `mode`, `attention`, `n_prompts`, `version`, `created`, `dtype`, `layout` | recorded, not compared |

Extra layers in the bundle are a note rather than an error: a config that
quantizes fewer layers than the bundle holds is using a valid subset.
`tools/inspect_bundle.py` prints the record without importing torch.

## Prompts

The bundled set is 64 natural-language captions. What the file's length costs
depends on `per_block`:

- With an explicit `per_block`, the file length is free: the sample count is
  `blocks x per_block x steps` and the file only decides which prompts get
  drawn, so a longer file buys diversity at no extra cost (which is why 64
  ship).
- With `per_block` omitted (the default, all prompts in the file), the file
  length *is* `per_block`: every block sees the whole file, so calibration
  costs about N times the `per_block: 1` arm — and GPTAQ runs that pass once
  per stage, so it costs more still. A 64-prompt file is 64x the one-prompt
  arm.

Raising `per_block` averages the Hessian over more prompts than any single one
actually has, and at w4a4 it measured worse at every step (1 > 4 > 8 prompts
per block). At int8 on base 1.0 it went the other way, +0.8 dB at
`per_block: 4`. The results disagree by model and bit width, so `per_block: 1`
is kept as an explicit practical trade-off in the sequential presets
([spec_docs/04-ptq.md](../spec_docs/04-ptq.md#prompts-per-block-more-is-worse),
[spec_docs/10-calibration-sensitivity.md](../spec_docs/10-calibration-sensitivity.md),
[spec_docs/benchmarks.md](../spec_docs/benchmarks.md)); the default is every
prompt in the file.
