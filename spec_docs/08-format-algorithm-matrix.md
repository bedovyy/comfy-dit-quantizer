# Which formats run which algorithms

A format joins the algorithm axis by honouring three contracts:

1. `freeze(w, ctx)` returns a grid describing the stored quantization;
2. `quantize_block(w, grid, col)` quantizes **one column** on that grid;
3. `quantize(w, ctx, scale=grid, prepared=True)` stores the codes the loop chose.

`tests/test_algo_all_types.py` walks the real `_quantize` path for every
(format, algorithm) pair, so a missing contract fails in a second instead of
after a 400-second build.

## Coverage

| format | rtn | gptq | ldlq | gptaq | notes |
|---|---|---|---|---|---|
| int8_tensorwise | ✓ | ✓ | ✓ | ✓ | |
| int8_rowwise | ✓ | ✓ | ✓ | ✓ | |
| int8_convrot | ✓ | ✓ | ✓ | ✓ | rowwise scale (per_channel) plus a 256-wide rotation |
| convrot_w4a4 | ✓ | ✓ | ✓ | ✓ | |
| w3a8 | ✓ | ✓ | ✓ | ✓ | 3-bit codebook |
| w4a8 | ✓ | ✓ | ✓ | ✓ | `algo_block = 16` |
| w5a8 | ✓ | — | — | — | uniform storage, no level table (see below) |
| w6a8 | ✓ | — | — | — | same |
| float8_e4m3fn | ✓ | ✓ | ✓ | ✓ | |
| float8_e5m2 | ✓ | ✓ | ✓ | ✓ | |
| mxfp8 | ✓ | ✓ | ✓ | ✓ | `algo_block = 32` |
| nvfp4 | ✓ | ✓ | ✓ | ✓ | `algo_block = 16` |
| awq_w4a16, mxfp4, svdquant_w4a4 | — | — | — | — | offline-only: we can load but not produce them |

## What each format had to add

- **float8**: `quantize_block` took `(w, scale)` and the loop passes a column
  index as the third argument, so the declared support was dead code — it would
  have raised `TypeError` on the first column.
- **nvfp4**: had no `quantize_block` at all and declared `rtn` only. Also
  `_pad` indexed dimension 1, so it crashed on the 1-D column the loop hands
  over.
- **mxfp8**: the grid is E8M0 exponents, so the inherited `grid_step` returned
  the mean *exponent* (~127) as if it were a step. Overridden to decode the
  scale first.
- **w4a8 / mxfp8 / nvfp4**: gained `algo_block` equal to their block size. A
  scale fitted before the loop must not see a column the loop pushed; crossing
  the boundary is what made w4a8's GPTQ lose to RTN.

## Why w5a8 and w6a8 are refused

Their storage is uniform: the codes decode to the integers `-15..15` (5-bit) or
`-31..31` (6-bit) and the kernel keeps no level table, so `freeze` gets
`codebook=None`. Synthesising the implied table from `s_rel` and rounding on it
does **not** reproduce the kernel's own quantization — measured directly, the
relative disagreement is far above the 2% the round-trip test allows. Since a
loop that optimises against a grid the checkpoint does not use would produce
numbers that look plausible and mean nothing, they raise
`UnsupportedError("uniform storage, no codebook to freeze")` instead. Revisiting
this needs the kernel's own scale convention for the uniform path, not a guess.

## Scope note

`comfy_kitchen` registers layouts of its own (`awq_w4a16`, `mxfp4`,
`svdquant_w4a4`). They are offline-only here — we can read a checkpoint that uses
them but cannot produce one — so they are excluded from the matrix rather than
silently skipped.

## The matrix tool

`tests/check_matrix.py` runs a small tensor through every
(format, algorithm, scale) triple on one command and prints sqnr, plain relative
error, the calibration-metric error and cosine, plus whether the packed form is
describable. Unset dimensions mean all; `--help` lists what is supported.

    python tests/check_matrix.py --type int8row        # algo/scale/rot all
    python tests/check_matrix.py --scale amax --algo gptq,ldlq

The `H-rel` column is the one that matters for the GPTQ family. Plain L2 error
usually gets *worse* with a loop, because the loop spends it to cancel the output
error; judging a loop by unweighted sqnr reads as "the algorithm does nothing"
when it is in fact doing its job.

### What it says about the current tree

90 combinations ran, 6 refused, 0 errors. Best algorithm by `H-rel`:

| width | formats | best |
|---|---|---|
| 8-bit | float8_e4m3fn, float8_e5m2, int8_rowwise, int8_tensorwise, mxfp8 | **ldlq** |
| 8-bit | int8_convrot (amax) | gptq |
| 4-bit | convrot_w4a4, w3a8, w4a8, nvfp4 | **rtn** |
| 5/6-bit | w5a8, w6a8 | rtn (the rest refused) |

The 4-bit row is the important one: at that width the grid is coarse enough that
the loops stop paying. On w4a8 the GPTQ result is *identical* to RTN here — the
column loop's compensation is re-rounded onto the same codes, so it has no effect
at all — and on w4a4 and nvfp4 it is measurably worse. This reproduces on
synthetic tensors what the model-level runs showed, which means it is a property
of the width and not of the calibration.
