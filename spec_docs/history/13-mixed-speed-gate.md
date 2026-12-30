# 13. Mixed precision: measured, and stopped

> **Historical study (pre-optimization `≤ 13063fc`).** Inference speed-gate conclusion (4-bit activations slower than int8 on ComfyUI/comfy_kitchen) remains valid; build timings predate optimization passes `499d7fd`–`40eef68` (`benchmarks.md`, 2026-12-22).

`06-mixed-plan.md` proposed w4a4 + int8 layers as a way to buy speed at some
quality cost, and flagged the central risk itself: *"a byte-count argument is not
a speed argument"*. This document records the measurement that settles it.

**Result: mixed is not faster. w4a4 is not faster than int8 even in pure form.
The work is stopped.**

## Hardware

| | |
|---|---|
| GPU | RTX 5090, 32,607 MiB |
| Power limit | **400 W** (card default 575 W) |
| Driver | 595.99.02 |
| torch | 2.15.0+cu132, CUDA 13.2 |
| ComfyUI | `35415aed1` |
| Model | Anima base 10B (`anima-base-v1.0.safetensors`) |

## Build cost

Calibration 8 steps at 1024 px, `--per-block 2`, 26 groups, LDLQ, amax:

| checkpoint | layers | mean bits | layer SQNR | build |
|---|---|---|---|---|
| int8_tensorwise | 254 | 8.02 | 38.9 dB | ~190 s |
| mixed quarter (7 blocks) | 254 | 6.95 | 32.3 dB | **217 s** |
| mixed half (13 blocks) | 254 | 6.03 | 26.6 dB | **216 s** |

Layer SQNR is the quantization-time figure over the quantized set; it is not an
end-to-end metric and is quoted only to show what the format change cost.

## Speed

30 steps, cfg 5.0, 1024×1024, euler, one prompt and seed, 1 warmup + 3 timed
runs, device synchronised on both sides of the clock. Median reported; the
spread across repeats was ≤0.02 s.

| model | median | vs bf16 | vs int8 | it/s |
|---|---|---|---|---|
| bf16 | 7.17 s | 1.00× | 0.65× | 4.18 |
| **int8_tensorwise** | **4.68 s** | **1.53×** | **1.00×** | **6.40** |
| mixed quarter | 4.87 s | 1.47× | 0.96× | 6.16 |
| mixed half | 4.97 s | 1.44× | 0.94× | 6.04 |
| pure w4a4 | 5.05 s | 1.42× | **0.93×** | 5.94 |

The mixed rows interpolate between int8 and pure w4a4 almost exactly as their
bit counts predict, which is the signature of *no format-specific win*: each
block pays its own format's cost and nothing is shared.

## Why w4a4 does not win here

ComfyUI's `_INT8_COMPUTE_FORMATS` contains both `int8_tensorwise` and
`convrot_w4a4`, so a 4-bit weight still runs through the INT8 compute path. There
is no 4-bit GEMM to reach. What w4a4 changes is the weight representation — and
the rotation plus unpacking costs more than the bandwidth it saves at these
sizes. 4-bit weights buy **file size** (1.88 GB vs 2.65 GB), not time.

## The qkv question, checked in code

The concern was that ComfyUI fuses q/k/v and upcasts when their formats differ,
which would erase any gain. That is not what happens, for two separate reasons:

- **Anima does not fuse.** `comfy/ldm/anima/model.py` holds four independent
  `operations.Linear` (`q_proj`, `k_proj`, `v_proj`, `output_proj`); there is no
  combined weight, no concatenation, and no `CombinedLinear`.
- **`CombinedLinear` does not upcast, it declines.** In `comfy/ops.py` its
  `prepare()` fuses only when every member is a `MixedPrecisionOp` whose
  `quant_format` is in `("int8_tensorwise", "asym_w4a8_int8", "w6a8_int8")`.
  Otherwise it returns without fusing and each member runs its own kernel. Note
  that `convrot_w4a4` is **not** in that list, so on the models that do use
  `CombinedLinear` (sensenova, llama, qwen35) a w4a4 member would disable the
  fusion for its group — a reason to avoid w4a4 there, not to expect an upcast.

Verified on the built checkpoint: loading `mixed-quarter` reports
`{'convrot_w4a4': 68, 'int8_tensorwise': 186}` modules and **0 full-precision
fallbacks**. Both formats dispatch independently, so the timing above is a real
measurement of the mixed model and not of a silent dequantize.

## Decision

Stop. The proposal traded quality for speed; there is no speed to trade. Pure
int8_tensorwise is both the fastest and the most accurate option measured, and
int8 already delivers 1.53× over bf16 — the actual speed story of this project.

`spec_docs/benchmarks/configs/anima-base10-mixed-{quarter,half}.yaml` are kept as the record of the
experiment. They are not presets and should not be offered to users.

## What would reopen this

A runtime that exposes a genuine 4-bit compute path for these shapes (a fused
dequant-GEMM with no rotation overhead, or a hardware 4-bit format that ComfyUI
dispatches separately from INT8). Until then, the measurement stands.
