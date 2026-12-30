# Why GPTQ lost to RTN: the Hessian factor was the wrong object

> **Historical study (pre-optimization `≤ 13063fc`).** The mathematical derivation and carry findings still hold; `hessian_factor` was later accelerated in commit `499d7fd` with flip-Cholesky + FP32-first/FP64-fallback (`benchmarks.md`, 2026-12-22).

The question was why GPTQ and GPTAQ trail plain round-to-nearest at 4 bits while
winning at 8, when GPTQ is the standard choice in LLMs. The answer is not about
DiTs, activation quantization, block size or calibration. It is a one-line
deviation from the reference implementation, and it was invisible at 8-bit by
construction.

## The bug

GPTQ's column loop needs `U` with `UᵀU = H⁻¹` and `U` upper triangular:

* `U[j, j]` is the pivot the rounding error is divided by,
* `U[j, j+1:]` are the coefficients that spread column `j`'s error forward.

Both are conditional coefficients of a triangular system. They are **not** entries
of `H⁻¹`. The reference chain is three steps:

```python
L    = torch.linalg.cholesky(H + damp)
Hinv = torch.cholesky_inverse(L)
U    = torch.linalg.cholesky(Hinv, upper=True)   # <- this step
```

(The implementation now computes the mathematically identical `U` via
flip-Cholesky + in-place `solve_triangular`: with reversal matrix `J`,
`L_rev L_revᵀ = J (H + damp) J` gives `U = J L_rev⁻¹ J`, upper triangular with
`UᵀU = (H + damp)⁻¹`, avoiding the dense `H⁻¹` allocation and cutting peak
factorization VRAM by 2–4×.)

We stopped at step two and handed the loop the dense symmetric inverse.

Both reference implementations agree on the chain:

* GPTQModel, `utils/mlx_linalg.py:inverse_cholesky_factor` — "returns the
  GPT-QModel Hessian factor `U` with `U^T U = H^-1` and `U` upper triangular --
  the object produced by the classic `cholesky -> cholesky_inverse ->
  cholesky(upper)` sequence".
* llm-compressor, `modifiers/gptq/helpers.py:factorize_hessian` — same three
  steps, with an identity-Hinv RTN fallback when the Cholesky fails.

## How much it costs

Synthetic layer, 64 in-features, correlated inputs (`X = shared + noise` so H is
far from diagonal), 32 output rows, per-row uniform grid. Objective is the
H-weighted error `tr(Δ H Δᵀ)`, which is exactly what GPTQ claims to minimise.

| | 8-bit | 4-bit |
|---|---|---|
| RTN | 2.974e-04 (1.000×) | 1.152e-01 (1.000×) |
| GPTQ, factor `U` | 3.375e-05 (**0.113×**) | 1.148e-02 (**0.100×**) |
| GPTQ, dense `H⁻¹` | 1.277e-04 (0.429×) | 4.565e-02 (0.396×) |

The dense inverse is **3.8× worse than the correct factor**, at both widths. It is
not a rounding difference; it is a different update.

## Why it looked like "GPTQ is just bad at 4-bit"

Three things conspired:

1. **At 8-bit the step is small.** Both variants improve on RTN there, and the
   frozen-grid path differs from RTN's ALS refit in ways that dominate a 3.8×
   difference in a small compensation. The int8 ranking (ldlq 16.57 > gptq 15.33 >
   rtn 14.55) never had to discriminate.
2. **On a near-diagonal H both variants collapse to RTN.** With `H` diagonal,
   `H⁻¹` is diagonal, its Cholesky factor is diagonal, and both have zero
   off-diagonals — no feedback either way. That is exactly our matrix harness:
   Gaussian `X` with a small perturbation gives a nearly diagonal Hessian, which
   is why `gptq` came out bit-identical to `rtn` there for asym_w4a8_int8 and only
   marginally different elsewhere. The harness could not see the bug.
3. **LDLQ was unaffected**, because it never uses `H⁻¹`: it takes the unit
   lower-triangular factor of `H` (`_unit_lower`) and quantizes last-to-first.
   That is the same solver in its correct factorization, which is why LDLQ won at
   every width while GPTQ and GPTAQ lost. It was never evidence that "PTQ does not
   work at 4-bit"; it was evidence that one of the two implementations was right.

GPTAQ inherits the bug through `inverse()`, and its accept-gate then compared a
broken correction against a broken baseline — which is why it kept landing
bit-identical to GPTQ.

## What this invalidates

Every GPTQ and GPTAQ number produced before this fix:

| run | gptq | gptaq | rtn (control) |
|---|---|---|---|
| int8, 32p | 15.33 | 14.66 | 14.55 |
| asym_w4a8_int8 v2, 32p | 7.66 | 7.71 | 7.65 |
| w4a4, 32p | 5.16 | 5.09 | 5.84 |

The RTN and LDLQ numbers stand: neither touches `H⁻¹`. The `gptaq` column also
predates the later block-tail fix, which is worth another +0.57 dB on int8
(14.66 → 15.23); the current four-arm table is in
[../04-ptq.md](../04-ptq.md#gptaq-correct-and-still-behind-gptq).

Also invalidated: the `carry` decision. Cross-block propagation was measured worse
and left off, but it was tested with the dense inverse, where the cross-block term
`Err @ Hinv[i0:i1, i1:]` mixes backward influence into a forward update. With the
triangular factor that term is the correct one, and llm-compressor treats it as
mandatory (`gptq_quantize.py:128-129`), noting that in exact arithmetic any block
size gives the same result *because* the cross-block term is present. `carry`
needs a fresh measurement; so does `algo_block`.

## The activation axis, re-read

The earlier claim that activation precision explains the ladder was wrong as
stated, because int8 in this stack is **W8A8**, not weight-only:
`int8_linear` "quantizes x dynamically per-row". So:

* int8 → asym_w4a8_int8 changes only the weight width (8→4) and the algorithms fall from a
  win to a tie,
* asym_w4a8_int8 → w4a4 changes only the activation width (8→4) and they fall from a tie to
  a loss.

Two separate steps, and the first one is weight-side. With the factor fixed, both
need re-measuring before either is called a cause.

## External corroboration

The regime result is published, independently of our bug:

* **AMD Quark, SVDQuant docs (FLUX.1-dev, a DiT, W4A4):** "GPTQ mainly helps for
  NVFP4; for w4a4 and mxfp4 it does not reliably improve over RTN". Their table:
  RTN W4A4 CLIP 27.50 vs GPTQ W4A4 27.40 — GPTQ slightly worse.
* **NestQuant (2502.09720):** "in the presence of activation quantization, the LDLQ
  and GPTQ algorithms for weight quantization become significantly suboptimal" —
  their objective minimises weight-MSE, which stops tracking the output error once
  activations are noisy too.
* **QuaRot (2404.00456) A.7:** after Hadamard rotation the GPTQ-over-RTN gap at
  W4A4 shrinks with model size (2.27 ppl at 7B, 0.34 at 70B) — the rotation removes
  most of what GPTQ was compensating for, which is relevant here because every
  4-bit format we use is rotated.
* **GPTQModel issues #6498, #4393, #6597:** GPTQ 4-bit losing to RTN by 3× on small
  Llama models, root-caused to one Hessian column with a diagonal ~40,000× the
  median whose error act-order propagates everywhere. A different failure mode,
  same shape: the 4-bit loss is a specific defect, not a law.

So the published picture is: GPTQ's advantage at 4-bit is conditional on
calibration and factorization being right, and it shrinks or vanishes in the
rotated / activation-quantized / DiT regime. Our measurements were consistent with
that — but they were also produced by a broken factor, so they prove nothing until
re-run.

## Next

1. ~~Re-run asym_w4a8_int8 and w4a4 with the fixed factor, RTN as the control.~~ **Done.**
   The factor alone changed nothing (asym_w4a8_int8 +0.16 dB, 17/32, p=0.86; w4a4 still
   −0.80 dB, 6/32, p=0.0005). It was correct but it was not the cause.
2. ~~Re-measure `carry` and `algo_block` on the corrected factor.~~ **`carry` done,
   and it is the answer.** With the factor, cross-block propagation is worth
   **+1.42 dB at asym_w4a8_int8** (25/32, p=0.002, CI [+0.67,+2.16]) and **+0.62 dB at w4a4**
   (22/32, p=0.05, CI [+0.11,+1.13]). That moves GPTQ from below RTN to above it
   at both widths, and to a statistical tie with LDLQ (+0.49 dB asym_w4a8_int8 p=0.60;
   +0.20 dB w4a4 p=0.22). It is now on by default. `algo_block` is still unmeasured
   on its own.
3. `act-order` was measured at both widths and does **not** earn a default: +0.45 dB
   at w4a4 (p=0.60) but −0.41 dB at asym_w4a8_int8 (p=0.38). The sign flips with width, which
   fits the mechanism — asym_w4a8_int8's scale is per 16-column group, so permuting columns
   scatters a block across group boundaries, while w4a4's scale is per row and is
   indifferent. Kept as an option, off by default.
4. GPTAQ's `alpha` was 0.25, borrowed from gptqmodel's `alpha` — which is the AWQ
   smoothing exponent and unrelated to this correction. It was raised to 1.0 here,
   which lowered the true objective (0.986x vs GPTQ) where 0.25 raised it (1.005x),
   gained +0.36 dB end to end at w4a4, and matched the third-party aesthetic checkpoint.
   *(Later reverted to default `0.25` after adopting dual-stream target-shifted GPTAQ;
   see `05-paper-deltas.md`.)* Even so
   GPTAQ ties GPTQ (−0.26 dB, p=1.00) and LDLQ (−0.06 dB, p=0.60): the correction
   is now correct but not measurably useful on this model.
5. Then, and only then, revisit the remaining llm-compressor deltas: dead input
   columns are **zeroed** rather than damped (we damp), and the weight scale comes
   from an importance-weighted MSE grid search (we use amax / percentile / mse).
