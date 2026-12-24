# 14. Choosing which layers stay bf16: measured, and the hand list was right for the wrong reason

> **Historical study (pre-optimization `≤ 13063fc`).** Keep-list findings (`adaln_modulation` exemption) remain active; build/eval timings predate optimization passes `499d7fd`–`40eef68` (`benchmarks.md`, 2026-12-22).

The keep-list exempts some layers from quantization so the model keeps its
fidelity where it matters. It was written by hand and never tested, so the
question was whether the exemption could be chosen from data instead.

**Answer: no. The data-driven ranking loses 3 dB at the same byte budget. But
the exercise found something better than either: keeping only the modulation
layers beats the hand list on quality, size and speed at once.**

## Target

Anima Turbo v1.2b, 8 steps, cfg 1.0, 1024 px, euler/simple. RTX 5090 at 400 W,
ComfyUI `35415aed1`, torch 2.15.0+cu132.

Calibration: 8 steps at 1024 px, `--per-block 2`, LDLQ, amax, int8_tensorwise
(row-wise scales), 64 prompts from `anima-calib.txt`.

Evaluation: 64 natural-language prompts from `calib-nl.txt`, which shares
**nothing** with the calibration set (checked), seeds 3000-3063. Headline is the
SNR of the final-step latent against the bf16 model, paired per prompt.

## The metric

Per layer, `||dW X|| / ||W X||` with `H = X^T X`, so `||dW X||^2 = tr(dW H dW^T)`.
This is the objective the Hessian algorithms minimise, and it rides along with
the build at a few milliseconds per layer (`ditquant.metrics.weighted`). A probe
build of all 448 candidate linears (`spec_docs/benchmarks/configs/anima-turbo-v12b-allint8.yaml`,
`--metrics-json`) produces the ranking; a small script spent a byte budget on it
(removed with the automation — git history has it).

The worst layers by this metric were `self_attn.v_proj` in blocks 16-26 and
`cross_attn.q_proj` in blocks 16-17 — 8 MiB each, ~0.005 relative error.

## What was built

| model | bf16 kept | file | build | time/image | final SNR |
|---|---|---|---|---|---|
| bf16 | everything | 4.18 GB | — | 0.94 s | reference |
| all-int8 (no keeps) | 0 | 2.25 GB | 265 s | 0.58 s | 12.33 |
| hand list | 0.75 GiB | 2.65 GB | 223 s | 0.63 s | 15.84 |
| ranked, equal bytes | 0.75 GiB | 2.65 GB | 244 s | 0.66 s | 12.78 |
| ranked, half bytes | 0.38 GiB | 2.45 GB | 254 s | 0.62 s | 12.52 |
| **modulation only** | **0.25 GiB** | **2.42 GB** | 249 s | **0.58 s** | **16.72** |

Paired, per prompt (n = 64):

| pair | delta | t | wins |
|---|---|---|---|
| hand − all-int8 | **+3.51 dB** | 8.24 | 55/64 |
| ranked-equal − all-int8 | +0.45 dB | 1.64 | 37/64 |
| **hand − ranked-equal** | **+3.06 dB** | **6.63** | 51/64 |
| modulation − all-int8 | **+4.40 dB** | 8.00 | 57/64 |
| hand − modulation | −0.88 dB | −1.74 | 31/64 |

## Why the ranking failed

The ranked plan spent its budget on attention projections scattered across the
late blocks and **quantized every `adaln_modulation` layer**. The hand list keeps
all of them. That single difference is the 3 dB.

It makes sense in hindsight. A modulation layer is small, so its relative output
error is unremarkable and it never ranks. But its output scales the whole block's
signal before use, so a small weight error there is not a small error in the
block. Relative error on a layer's own output cannot see that: the metric
normalises by `||W X||`, which is exactly the quantity that is small.

This is the same lesson as `06-mixed-plan.md` §4a, now with a number attached:
layer-local error does not predict end-to-end quality.

## Why the hand list was right by accident

Its exemptions were blocks 0 and 27, the mlp of blocks 1-3, and adaln. Removing
everything except adaln costs **0.88 dB in the wrong direction** — the simpler
model is nominally better, and the difference is not significant (t = −1.74).
So the block and mlp exemptions bought nothing measurable, and keeping them
spent 0.5 GiB of bf16 that showed up as 0.23 GB of file and 8% of speed.

Keeping only the modulation layers is therefore the preset, not a compromise:
best quality measured, smallest file bar the fully-quantized one, and tied with
it for speed.

## Decision

- **Preset: keep `adaln_modulation`, quantize every attention and mlp linear.**
  `configs/anima-turbo.yaml`. 1.62x faster than bf16 at 4.4 dB above the
  fully-quantized model.
- **Mixed-precision automation is dropped** (decision 41). Sensitivity is a
  property of the architecture: the ranking that failed here is a general
  metric, and the class table that would replace it has to be re-measured for
  every model family. That is what a preset is. `configs/*.yaml` carries the
  per-model answer; nothing selects it automatically.
- `--metrics-json` and `metrics.weighted()` stay as diagnostics. The per-layer
  error is worth seeing when a build looks wrong, even though it does not rank
  layers for exemption.
- The hand list is kept as `spec_docs/benchmarks/configs/anima-turbo-v12b-hand.yaml` for the record.

## What would reopen this

A sensitivity measure that is not layer-local *and* not architecture-specific —
which the measurements here give no reason to expect. Per-block ablation (26
builds) and gradient saliency both remain available if a future model makes the
question worth the GPU time.
