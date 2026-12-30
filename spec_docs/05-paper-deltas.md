# Where our implementation differs from the papers

Every difference below is either forced by what the checkpoint format can store,
or was measured. Nothing here is an accident, and the ones that could go either
way are called out with the number that decided them.

## GPTQ — Frantar et al., arXiv:2210.17323

The paper's Algorithm 1 is what `ditquant/ptq/algo/gptq.py::_loop` implements:
blocked columns, `Hinv = cholesky_inverse(cholesky(H + λI))`, then per column
`E[:, j] = (W[:, j] − Q(W[:, j])) / Hinv[j, j]` and
`W[:, j:(i+B)] −= E[:, j] · Hinv[j, j:(i+B)]`. Differences:

| # | Paper | Here | Why |
|---|---|---|---|
| 1 | scale/zero refit inside the loop | grid frozen before the loop (`qtype.freeze`) | the checkpoint fixes the stored scale and codebook; the loop may only choose which point on that grid |
| 2 | fixed `λ` added to the diagonal | `damp · mean(diag H)`, ×10 per retry | a bf16-rounded `H` can be indefinite; a relative damp scales with the layer |
| 3 | `pinv` as a fallback | no `pinv` | its off-diagonals blow up and the column updates diverge into garbage |
| 4 | feedback limited to the block | `carry` on by default | without it the compensation stops at the block edge and the algorithm is block-local. It once measured worse (int8 39.5 → 33.8 dB) but that run divided by a dense inverse instead of the triangular factor, so the term steered the wrong way. With the factor: **+1.42 dB at asym_w4a8_int8** (25/32, p=0.002) and **+0.62 dB at w4a4** (22/32, p=0.05) |
| 5 | one pass per block | `calibration.mode: sequential` does that, `global` is the default | the reference implementation (`llama.py`) re-runs the layer per group and replaces weights in place, so later groups see the quantized prefix. Measured: 32-prompt mean 15.33 vs 14.46 for one-shot. Since the mode became an explicit config key the default is `global`; the measured arms are in 04-ptq |

`--per-block` (prompts per calibration group) is ours; the reference uses 128
sequences per block. More prompts measured worse here at w4a4 (1 → 4 → 8 prompts
per block gave 15.33 → 14.52 → 13.76), but at int8 on base 1.0 it went the
other way (+0.8 dB at 4), so `per_block` is a per-model knob. The default is
`4` (set `calibration.sequential.per_block: null` in YAML to use every prompt
in the resolved prompt file). Measured settings vary by preset and model —
anima-turbo's 16.72 dB headline used `per_block: 2` (see `history/14-keep-list.md`).

## LDLQ — Chee et al., arXiv:2307.13304

The paper's Algorithm 3, `Ŵ_k = Q(W_k + (W − Ŵ) Ǔ_k)`, walks the columns last to
first and feeds the error of the columns already done through the block-LDL
factor of `H`. `ditquant/ptq/algo/ldlq.py` follows the reference implementation
in `quip-sharp`, not the paper's pseudocode, because the two differ in ways that
cost 5 dB (documented in `04-ptq.md`). Differences:

| # | Paper | Here | Why |
|---|---|---|---|
| 1 | block size = codebook size (4 for D4) | block size 1 | our `quantize_block` handles one column; int8 has no lattice codebook |
| 2 | `actorder` via greedy coordinate descent inside the loop | static sort by ascending `diag(H)` before the loop (the loop walks last-to-first, so the heaviest column is quantized first) | the greedy variant was not implemented; the static sort is QuIP's LDLQ-RG first half. The first implementation sorted descending, which put the least important column first; the 8-bit comparison measured with that order (16.15 vs 16.57) is invalid and has to be re-run |
| 3 | incoherence processing (random/Hadamard rotations) as part of QuIP | the format's own rotation (`int8_tensorwise`) | the rotation belongs to the format so the checkpoint can describe it; LDLQ sees only the rotated weight |

## GPTAQ — arXiv:2504.02692

The paper minimises `‖ŴX̃ − WX‖²` instead of `‖ŴX̃ − WX̃‖²`. The current
implementation (`ditquant/ptq/algo/gptaq.py`) uses exact target-shifted
asymmetric PTQ: shifting the quantization target once up front to
`W* = W + α · (W · dXXT) H⁻¹` (using the same Cholesky factor `U` with
`UᵀU = (H + λI)⁻¹`, capped by per-row trust region, default `α = 0.25`) and
running the standard GPTQ/Triton column loop on `W*`, guarded against the
unshifted GPTQ branch by `objective(w, fixed, H, dXXT) < objective(w, plain, H, dXXT)`.
(An earlier revision folded `P = α · ((ΔXXᵀ L) ⊙ M_U) Lᵀ` into the column loop
directly; the target-shifted form is algebraically equivalent to the paper's
minimum without an extra `O(K²)` inner-loop term.)

| # | Paper | Here | Why |
|---|---|---|---|
| 1 | `ΔXXᵀ = (X̃ − X)Xᵀ` | `(X − X̃)ᵀX̃` | measured on a synthetic problem with realistic input noise: `0.983×` the GPTQ objective against `1.043×` for the paper's operand. The reference code uses this one too |
| 2 | `L = Inverse_Cholesky(H + λI)`, meaning a square root of `H⁻¹` | same | using the plain inverse instead puts `P` on 1/act² and the correction becomes inert — bit-identical output to GPTQ |
| 3 | `α` unspecified | `0.25` (default; earlier `1.0`) | matches reference GPTAQ (`fasterquant(..., alpha=0.25)`) and `GPTQModel` (`GPTAQConfig.alpha = 0.25`); `1.0` over-corrects under dual-stream propagation on finite calibration sets while `0.25`–`0.5` is robust on DiT |
| 4 | no bound on the correction | capped at half a quantization step | the derivation assumes an unbounded grid. On blocks 13-15 the minimiser sits outside the grid and the loop ran away (sqnr −12 dB); with the cap the loop stays in range (worst layer 28.15 dB) |
| 5 | layer-by-layer propagation assumed | dynamic dependency stages per block inferred by `StageProbe` (e.g. 6 stages on Anima; overridable via `user/architectures/<model_arch>.yaml`) | at block granularity `ΔX` is exactly 0 and GPTAQ reduces to GPTQ, byte-identical checkpoints |
| 6 | dead-column neutralisation (gptqmodel rewrites the diagonal and zeroes the weight column) | not needed | a column of `X` that is zero in every sample zeroes that row of `H`, so the row of the triangular factor above the diagonal is zero too and `err * U[j, :]` is zero whatever `err` is. Measured: 591 dead columns in `blocks.3.mlp.layer2`, and neutralising the diagonal changed 0 of 280 layers -- in both modes. gptqmodel needs it because its loop indexes the dense inverse |
| 7 | `H = X_qᵀX_q` from the quantized-side stage input, with `dXXT = (X_ref − X_q)ᵀX_q` in the same pass | same: per dependency stage, `H` and `dXXT` accumulated together on the quantized-side input against dual-stream FP reference `X_ref` across contiguous block chains | the objective needs both on the same `X_q`. With auto-chained dual-stream `FP+Q` propagation (`BlockChainProbe` / `advance_block_calls`), `X_ref` carries genuine unquantized FP activations across every block in a chain (falling back to block-entry `X_ref` only across chain breaks or when `DITQUANT_DISABLE_BLOCK_CHAIN=1`) |

One implementation detail is not a paper difference: the correction's `L` is
`Uᵀ` from the same factorization the loop indexes (`hessian_factor`), not a
second `cholesky(H⁻¹)` — the earlier build paid another O(K³) per layer for the
same matrix.

## The caveat that explains the end-to-end results

QuIP §5.2 points out that LDLQ is only optimal on an unbounded grid: with a
finite grid and clamping it is not. int8 with an amax/percentile clip is exactly
that case, and so is a 4-bit codebook. This is the honest reading of our own
numbers — GPTQ cut the H-weighted layer error by 10-90× over RTN while the
32-prompt result moved by about ±1 dB, and LDLQ improved the layer objective
another 1.6-2.4× for +1.2 dB. Layer objectives and sampler output are only
loosely coupled, so a change has to be judged end to end.
