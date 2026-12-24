# Third-party checkpoints, measured

> **Historical study (pre-optimization `≤ 13063fc`).** Measured prior to optimization passes `499d7fd`–`40eef68` and the 2026-12-22 multi-metric `compare_latents.py` upgrade (`benchmarks.md`).

Three int8 checkpoints in `/ai/ditquant/others`, built by someone else, compared
against our pipeline on the same bases. The point was to find out whether our
algorithms are behind a shipped checkpoint, and if so by how much.

## What the three checkpoints actually are

Read from their `comfy_quant` blobs and metadata, not assumed:

| file | scale | algorithm | notes |
|---|---|---|---|
| `anima-base-v1.0_int8_gptq` | **per output row** — `weight_scale` is `(2048, 1)` fp32 | GPTQ `act_order: true`, `block 128`, `ls_damp 1e-4` | 224/1133 layers, calibration 182 images / 364 samples / 1.49M tokens per linear, sigma schedule 28 steps |
| `anima-aesthetic-v1.1-int8convrot-gptaq` | per row (`per_row: true` in the conf) | GPTAQ `alpha 1.000` | 280/1245 layers |
| `anima-aesthetic-v1.1-int8convrot-ldlq-all280` | per row | LDLQ | 280/1245 layers |

`int8_tensorwise` in `comfy_quant` is ComfyUI's **legacy name for the int8 layout
family**, not a statement about granularity; our own tool writes the same string
plus an explicit `per_row` flag. ComfyUI's loader (`comfy/ops.py:1401`) reads only
`weight_scale`, `convrot` and `convrot_groupsize`, so granularity is whatever the
scale tensor's shape says — `(N, 1)` is per row. The base file is therefore a
per-row checkpoint, and its missing `per_row` key changes nothing at load time.


So all three checkpoints are per-row, and every one of them is like-for-like
against ours on scale granularity. The base comparison therefore isolates the
algorithm, not the format.

## Ours

`int8_tensorwise` + LDLQ (our best int8 algorithm), rowwise, at `scale: amax` and
`scale: percentile` (`p = 0.999995`, the format's own default). Calibration is our
standard: one prompt per block, 8 sampling steps, ~32k tokens per linear.

## Settings

Base and aesthetic are not distilled models, so the turbo settings do not apply.
Model card: 30-50 steps, CFG 4-5, `euler` called out for the Aesthetic version.
Spec `prompts/anima-eval16-base.json`: **30 steps, CFG 5.0, euler, 1024x1024**, the
first 16 prompts of the turbo set. Latents compared per step against the bf16 base.

## Results

Aesthetic 1.1, snr_db against bf16 (higher is better):

| model | rel_rmse | snr_db | cos |
|---|---|---|---|
| **ours amax** | 4.85e-02 | **38.20** | 0.995788 |
| **ours percentile** | 4.92e-02 | **37.89** | 0.996067 |
| theirs LDLQ | 4.69e-02 | 37.80 | 0.996211 |
| theirs GPTAQ | 5.51e-02 | 35.97 | 0.995484 |

Paired over the 16 prompts:

| comparison | delta | wins | p |
|---|---|---|---|
| ours amax vs theirs LDLQ | +0.16 dB | 8/16 | 1.000 |
| ours amax vs theirs GPTAQ | **+1.82 dB** | 12/16 | 0.077 |
| ours pct vs theirs LDLQ | −0.12 dB | 8/16 | 1.000 |
| ours amax vs ours pct | +0.28 dB | 7/16 | 0.804 |

**Read:** we tie their LDLQ and beat their GPTAQ. The 0.4 dB the means suggest over
their LDLQ is not real; the GPTAQ gap is large but only borderline significant on
16 prompts.

Base 1.0:

| model | rel_rmse | snr_db | cos |
|---|---|---|---|
| **theirs GPTQ** | 3.80e-02 | **39.46** | 0.997535 |
| ours percentile | 4.69e-02 | 38.36 | 0.996508 |
| ours amax | 5.01e-02 | 37.96 | 0.995973 |

| comparison | delta | wins | p |
|---|---|---|---|
| ours pct vs theirs GPTQ | **−1.86 dB** | 3/16 | **0.021** |
| ours amax vs theirs GPTQ | −2.18 dB | 4/16 | 0.077 |
| ours pct vs ours amax | +0.33 dB | 8/16 | 1.000 |

**Read:** on base 1.0 their checkpoint is clearly ahead, 1.86 dB at p=0.02. This is
the one result in the whole comparison that goes against us, and it needs a cause
before it is treated as a verdict on the algorithms.

## Why base loses when aesthetic does not

Ranked by how cheaply they can be tested, not by how plausible they sound:

1. **Calibration steps are wrong for a non-turbo base.** We calibrate at 8 steps,
   which is the turbo schedule. Base 1.0 runs 30 steps, and their build used a
   28-step sigma schedule. An 8-step schedule puts the captured activations at
   different noise levels than the model ever sees in use. This is one config line
   and one build to test.
2. **Calibration volume.** 1.49M tokens per linear against our ~32k is a 45x
   difference. More data is not automatically better here (our own sweep showed
   more prompts per block making things worse), but this is a much larger gap than
   that sweep covered.
3. **Their tensorwise scale may simply be fine.** Rowwise is not automatically
   better than tensorwise at int8; the aesthetic result does not isolate this
   because both of those checkpoints are rowwise.
4. `act_order: true` — measured on our own pipeline and not significant, so it is
   the least likely of the four.

Note what the aesthetic result rules out: our algorithms are not behind. If the
algorithms were the problem, aesthetic would lose the same way base does. What
differs between the two bases is only the model and its native schedule.

## Base 1.0: what the 1.86 dB actually was

The four hypotheses above were each tested. All at int8 rowwise convrot, 16
prompts, 30 steps at CFG 5:

| build | snr_db | paired vs theirs |
|---|---|---|
| theirs GPTQ | 39.46 | — |
| **ours GPTQ + act-order (amax)** | **39.24** | −0.75, 6/16, p=0.455 |
| ours GPTQ + act-order (percentile) | 39.01 | — |
| ours GPTQ, no act-order (amax) | 38.46 | −1.48, 4/16, p=0.077 |
| ours LDLQ (percentile) | 38.36 | −1.86, 3/16, p=0.021 |
| ours GPTQ + act-order, **their** layer scope | 38.77 | −0.75 vs the first row, 9/16, p=0.804 |
| ours GPTQ + act-order, **scalar** scale | 29.43 | −7.22, **0/16, p<1e-4** |

* **The algorithm was the whole gap.** LDLQ loses 1.86 dB; GPTQ with carry and
  act-order loses 0.75 dB and is statistically tied. Our earlier "LDLQ is the int8
  winner" came from a matrix run that predates `carry`.
* **Layer scope is not the cause.** Adopting their scope (cross-attn k/v in bf16)
  made it 0.75 dB *worse*, so quantizing those layers costs nothing.
* **Calibration schedule is not the cause.** A 30-step calibration instead of 8
  moved it by −0.19 dB (p=0.455).
* **Per-row scale is worth 7.2 dB** over one scalar per tensor.
* **act-order helps at int8** (+0.73 dB), unlike at w4a4/asym_w4a8_int8 where it was not
  significant and flipped sign with width.

The honest caveat: 16 prompts cannot resolve differences below roughly 1.5 dB.
Every row is a mean over 16 paired samples, so "tied" means "we cannot tell them
apart", not "identical". A firm int8 verdict needs 32+ prompts.
