# Why GPTQ and GPTAQ lose to RTN at asym_w4a8_int8

> **Historical study (pre-optimization `≤ 13063fc`).** Root cause and fixes landed before `13063fc` (see `08-format-algorithm-matrix.md` and `11-gptq-hessian-factor.md`). Kept as design provenance.

Static reading of the code plus the numbers in an actual asym_w4a8_int8 checkpoint. No new
runs. Four mechanisms, ranked by how much they can explain, and one outright bug.

## 1. RTN and GPTQ do not use the same grid (path asymmetry)

`w4a8.py:130` — RTN calls `_quantize_weight()`, which is comfy_kitchen's
`quantize_w4a8_int8_weight`. It picks the codebook, picks the codes and **refits
the group scale by ALS** against those codes.

`w4a8.py:121-129` — the algorithm path passes `prepared=True`, which packs *our*
codes (`_codes()`) against the scale frozen from the **unquantized** weight. The
refit is skipped deliberately, and the comment says why: repacking through ck
would refit the scales and void the loop.

So the two paths are not compared on equal terms. RTN's scale is fitted to the
values that end up stored; GPTQ's is fitted to the values before quantization.
With 255 levels (int8) that difference is a fraction of a level. With 16 levels
it is a first-order effect, because one level *is* the unit of error.

## 2. GPTQ's feedback is divided by `Hinv[j,j]`; LDLQ's is not

`gptq.py:44` — `Err1[:, j] = (col - q) / Hinv1[j, j]`, then
`W1[:, j+1:] -= Err1[:, j] * Hinv1[j, j+1:]`.

`ldlq.py:53` — `target += (W[:, k+1:] - Q[:, k+1:]) @ Lu[k+1:, k]`. No division.

The error at 4 bits is about 16x the error at 8 bits, and GPTQ multiplies it by
`1/Hinv[j,j]`, which is >= 1 and grows as the input becomes more correlated. The
pushed columns therefore travel several level-widths. With 16 levels the `argmin`
in `quantize_block` saturates at the outermost codebook entries, so the
compensation turns into clipping rather than error cancellation. LDLQ's feedback
goes through a unit lower-triangular factor, so it is scale-stable.

This is the sharpest structural difference between the two algorithms and it
predicts the measured ordering exactly: ldlq 8.77 > rtn 7.65 > gptq 7.18.

## 3. The stored scale is fp8 e4m3, so part of the compensation is discarded

Measured in `anima-asym_w4a8_int8-gptq.safetensors`, block 1 `cross_attn.k_proj`:

| tensor | dtype | values |
|---|---|---|
| `weight_codebook` | fp32 | 16 levels, normalised to ±0.98, spacing ≈ 0.13 |
| `weight_s_rel` | **float8_e4m3** | 52, 104, 104, 104, 88, 96 |
| `weight_s_channel` | fp32 | ≈ 1.06e-4 |

The real step between adjacent levels is `0.13 × s_rel × s_channel`, which is
about **13.5 × s_channel**. The scale that carries it, `s_rel`, has a 3-bit
mantissa, so its relative precision is about 6% — around 6 int8 units, or **half
a level**, at these values.

GPTQ compensates against the exact scale, but the checkpoint stores an
fp8-rounded one. Compensation finer than half a level cannot survive that. The
int8 path has no such loss: `int8_tensorwise` stores a plain fp32 `weight_scale`.

## 4. GPTQ deliberately correlates the error, and at 4 bits the correlation compounds

Inside a layer GPTQ makes later columns absorb earlier errors. The residual is
small in the H-norm but the weight field is further from `W`. With sequential
propagation over 26 blocks × 8 steps those correlated errors stack.

At 8 bits the per-block error is small and the cancellation is accurate on the
calibration distribution. At 4 bits the per-block error is ~16x larger, so what
remains after cancellation is calibration-specific, and the next block spends its
own budget compensating for a signal the sampler never produces. RTN's errors, by
contrast, are independent and partly cancel.

GPTAQ intensifies this trade rather than adding anything: its objective
`‖ŴX̃ − WX‖²` explicitly rewards a `Ŵ` that is *not* close to `W` as long as the
calibration output matches. On a 16-level grid the only way to satisfy it is
large moves, which is why gptaq (6.87) lands below gptq (7.18).

## Bug: the trust region's unit is wrong for asym_w4a8_int8

`w4a8.py:93-96`:

```python
def grid_step(self, grid):
    s = grid.get("s_channel")
    return None if s is None else float(s.float().abs().mean())
```

`s_channel` is the per-row factor, not the step. The step is
`codebook_spacing × s_rel × s_channel`, about 13.5x larger for the values above.
So GPTAQ's correction on asym_w4a8_int8 is capped at roughly 1/27 of the intended half
step, which makes it nearly inert — and explains why its layer sqnr is identical
to GPTQ's (22.26 dB for both) while the end-to-end numbers differ only slightly.

On `int8_tensorwise` the same function returns the tensorwise scale, which *is* the
step, so the cap behaved as designed there. The seam was added for asym_w4a8_int8 and the
override got the unit wrong.

## What this predicts, and what would settle it

If mechanism 1 or 3 dominates, RTN's advantage is an artefact of the two paths
using different scales, and GPTQ should recover most of it once it is allowed a
refit or the scale is stored in fp32. If mechanism 2 dominates, the fix is
algorithmic: bound the feedback the way LDLQ does.

Three cheap experiments, in this order:

1. RTN with the ALS refit disabled (equalise the comparison).
2. Store `s_rel` as fp32 for both paths (removes mechanism 3).
3. GPTQ with the `/Hinv[j,j]` division replaced by LDLQ-style unit-lower feedback.

Mechanism 2 alone already predicts the ldlq > rtn > gptq ordering, so it is the
one to test first.

## Resolution

Mechanism 1 was the one. Fixing the two things that made the comparison unfair
moved GPTQ from below RTN to level with it:

| model | before | after | delta |
|---|---|---|---|
| rtn | 7.65 | 7.65 | — (model is bit-identical, so this is also the harness's control) |
| gptq | 7.18 | **7.66** | +0.48 |
| gptaq | 6.87 | **7.71** | +0.84 |
| ldlq | 8.77 | 8.58 | -0.19 |

The changes, all now defaults:

* `algo_block = GROUP` for the packed formats. Our algorithm block was 128 while
  the group scale covers 16 columns, so the error feedback crossed eight scale
  regimes and every pushed column was re-quantized against a scale fitted before
  the push. GPTQModel sets its block equal to its group size for the same reason.
* `grid_step` now returns the codebook spacing times both scales. It returned
  `s_channel` alone, understating the step by the whole `s_rel` factor (50-100),
  which turned GPTAQ's half-step bound into a no-op.
* GPTAQ re-derives both the corrected and the plain result and keeps whichever
  lowers its own objective. `alpha` defaults to 0.25, matching the reference.
* An optional per-row gain refit on the fp32 channel scale. Its multipliers land
  within a couple of percent, so it is close to a no-op in practice.

LDLQ's -0.19 is inside the noise of this metric and its scales moved by 0.06%.

### The four worst samples cannot rank anything

Restricting the test to the four lowest-SNR prompts gave rtn 4.89, gptaq 4.33,
gptq 3.89, ldlq 3.29 — the opposite of the 32-prompt result. Per prompt the
swings are up to 2.3 dB from a 0.06% change in one scale. At 3-6 dB the sampler
is on a knife edge and the metric measures which trajectory it fell into, not
the quantization. RTN's numbers are identical to the last decimal across runs,
which rules out measurement noise: the divergence is real, and real divergence
at that SNR is not a quality signal. Rankings need the full prompt set.
