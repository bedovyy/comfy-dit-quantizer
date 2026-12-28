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
| int8_tensorwise | ✓ | ✓ | ✓ | ✓ | rowwise scale + 256 ConvRot by default; options below |
| convrot_w4a4 | ✓ | ✓ | ✓ | ✓ | `scale: mse` uses `D_jj`-weighted MSE under LDLQ/GPTQ; supports `refit_channel` |
| w3a8_int8 | ✓ | ✓ | ✓ | ✓ | 3-bit codebook |
| asym_w4a8_int8 | ✓ | ✓ | ✓ | ✓ | `algo_block = group_size` (16) |
| w5a8_int8 | ✓ | ✓ | ✓ | ✓ | uniform levels -15..15, no stored codebook |
| w6a8_int8 | ✓ | ✓ | ✓ | ✓ | uniform levels -31..31 |
| float8_e4m3fn | ✓ | ✓ | ✓ | ✓ | |
| float8_e5m2 | ✓ | ✓ | ✓ | ✓ | |
| mxfp8 | ✓ | ✓ | ✓ | ✓ | `algo_block = 32` |
| nvfp4 | ✓ | ✓ | ✓ | ✓ | `algo_block = 16`; default 4/6 + 126-candidate FP8 sweep + OTF `D_jj` |
| awq_w4a16, mxfp4, svdquant_w4a4 | — | — | — | — | unimplemented / reserved names only (fail fast with reason; neither readable nor writable; `mxfp4` has no `comfy_kitchen` layout) |

Policy names are the `comfy_quant` format strings, so `policy` in a config can be
grepped straight out of a checkpoint's `comfy_quant` JSON.

## Policy options (`rules[].options`)

Format-specific options are configured per rule under `rules[].options` (see
`docs/config.md#per-format-options`). Defaults are the measured configuration;
unknown options or options unsupported by the chosen policy fail fast at config
validation.

| policy | option | default | allowed |
|---|---|---|---|
| `int8_tensorwise` | `per_channel` | `true` (rowwise `[N,1]` scale) | `false` → one scalar scale |
| `int8_tensorwise` | `convrot` | `true` | `false` → no rotation |
| `int8_tensorwise` | `convrot_groupsize` | 256 | power of 4 (4,16,64,256,1024…), divides K |
| `w3a8_int8` / `asym_w4a8_int8` / `w5a8_int8` / `w6a8_int8` | `group_size` | 16 | positive integer dividing `K` (fast CUDA decode GEMV requires `group_size >= 16` and `% 16 == 0`) |
| `w3a8_int8` / `asym_w4a8_int8` / `w5a8_int8` / `w6a8_int8` | `convrot_groupsize` | 256 | power of 4 (`4, 16, 64, 256, ...`) dividing `K`; shape gate also requires `K % 16 == 0` |
| `convrot_w4a4` | `convrot_groupsize` | 256 | power of 4, divides K (`quant_group_size` stays 64) |
| `nvfp4` | `four_over_six` | `true` | `false` → legacy `E4M3_MAX = 448` tensor scale |
| `nvfp4` | `scale_sweep` | `true` | `false` → legacy `amax_16 / 6 / s` block scales (no 126-candidate sweep or OTF refit) |
| `nvfp4` | `awq` | `false` | `true` → AWQ-Lite (`pre_quant_scale`) channel smoothing (0-Hessian RTN or combined with PTQ via `H' = diag(pqs) H diag(pqs)`) |
| `nvfp4` / `float8_e4m3fn` / `float8_e5m2` | `input_scale` | `false` | `false` \| `true` \| `"max"` \| positive float headroom multiplier (e.g. `1.25`) |

Speed caveats from the kernels (cuda backend): the fused ConvRot kernels and the
w4a8 decode GEMV are gated on `convrot_groupsize == 256`, `group_size >= 16` and
`group_size % 16 == 0`, `correction is None` and fp8 `s_rel`; anything else falls
back to the slower generic path. `algo_block` follows `group_size` for the w4a8
family so GPTQ feedback stays inside one group.

## What each format had to add

- **float8**: `quantize_block` took `(w, scale)` and the loop passes a column
  index as the third argument, so the declared support was dead code — it would
  have raised `TypeError` on the first column.
- **nvfp4**: defaults to Four-Over-Six (`E4M3_MAX_46 = 256.0`) and a fused
  126-candidate FP8 E4M3 Triton block-scale sweep (`nvfp4_sweep.py`): RTN
  minimizes per-block MSE, `freeze()` initializes with Local-Hessian `H_b`, and
  `gptq`/`ldlq`/`gptaq` refit each 16-column block on-the-fly under exact
  post-feedback diagonal weights `D_jj` right before quantizing it (`actorder`
  `false` or `"group"`), packing into stock `TensorCoreNVFP4Layout` via `_pack()`.
- **convrot_w4a4**: supports `scale: mse` / `percentile` (25 clipping ratios
  `0.40..1.00`, `D_jj`-weighted under LDLQ/GPTQ) and `refit_channel` (`ls`,
  `energy`, `unit_gain`).
- **mxfp8**: the grid is E8M0 exponents, so the inherited `grid_step` returned
  the mean *exponent* (~127) as if it were a step. Overridden to decode the
  scale first.
- **w3a8_int8 / asym_w4a8_int8 / w5a8_int8 / w6a8_int8 (Triton on-the-fly FP8 `s_rel`)**:
  `freeze()` adds 2% `s_channel` headroom and fits FP8 E4M3 `s_rel` via a single
  fused Triton kernel (`w4a8_fit.py`: 2-step `D_jj`-weighted ALS + ±1 ULP E4M3
  search) directly on the FP32 rotated weight; when `actorder` is `false` or `"group"`,
  `gptq`/`ldlq`/`gptaq` keep a wide outer panel (`128`) for BLAS-3 `addmm_`
  while calling `fit_group(..., col_weight=D_jj)` per 16-column group right
  before quantizing it, and `quantize(..., prepared=True)` stores `weight_s_rel`
  as `float8_e4m3fn` (preserving ComfyUI's fast W4A8 decode GEMV path).
- **asym_w4a8_int8 / mxfp8 / nvfp4**: gained `algo_block` equal to their block size. A
  scale fitted before the loop must not see a column the loop pushed; crossing
  the boundary is what made asym_w4a8_int8's GPTQ lose to RTN. The cap only
  applies with `carry: false` (block-local): with `carry` on the loop is exact
  GPTQ and the block size is a tiling parameter, so the pipeline does not cap.
  `validate_plan` refuses `actorder` + `carry: false` on these formats.

## How w5a8_int8 and w6a8_int8 joined the axis

Their storage is uniform: the codes decode to the integers `-15..15` (5-bit) or
`-31..31` (6-bit) and the checkpoint keeps no codebook. comfy_kitchen's eager
decoder (`backends/eager/w4a8_int8.py`, `_dequant_int4_grouped_to_int8`) makes
the convention explicit: `level = q - 2^(bits-1)`, then
`round(clamp(level * s_rel, -127, 127)) * s_channel` — exactly what the
codebook path does with its table, so `_W4A8.freeze()` supplies the uniform
table `arange(-L, L+1)` (L = 2^(bits-1) - 1) in place of the codebook and the
loop runs unchanged. Two details follow from the kernel, not from a guess:

- the stored code is the level index + 1 (`1..31` / `1..63`); `quantize(...,
  prepared=True)` adds the offset before packing and passes `codebook=None` to
  the layout, because ComfyUI rejects a `weight_codebook` for uniform widths;
- the level table is never written to the checkpoint.

Verified on the GPU: rounding on the frozen grid reproduces the kernel's own
quantizer (code match 1.0 at 5-bit, 0.998 at 6-bit with identical
reconstructions) — `tests/test_algo_all_types.py::test_frozen_grid_reproduces_the_kernel`.

## Scope note

`awq_w4a16`, `mxfp4`, and `svdquant_w4a4` are registered in `ditquant/quant_type/offline.py`
only as reserved unimplemented names so configs naming them fail fast with an
explicit reason rather than silently leaving layers unquantized (none implement
`load()` or `quantize()`, and `mxfp4` has no `comfy_kitchen` layout at all). They
are excluded from the matrix rather than silently skipped.

## The matrix tool

`tools/check_matrix.py` runs a small tensor through every
(format, algorithm, scale) triple on one command and prints sqnr, plain relative
error, the calibration-metric error and cosine, plus whether the packed form is
describable. Unset dimensions mean all; `--help` lists what is supported.

    python tools/check_matrix.py --type int8           # algo/scale/rot all
    python tools/check_matrix.py --scale amax --algo gptq,ldlq

The `H-rel` column is the one that matters for the GPTQ family. Plain L2 error
usually gets *worse* with a loop, because the loop spends it to cancel the output
error; judging a loop by unweighted sqnr reads as "the algorithm does nothing"
when it is in fact doing its job.

### What it says about the current tree

80 combinations ran, 0 refused, 0 errors, with the snapshot's settings
(`carry: true`, `alpha: 1.0` [current CLI/pipeline default is `0.25`], `refit_channel: false`, `actorder: false`; the
`--no-carry`, `--actorder`, `--refit-channel` and `--alpha` flags measure the
variants). Best algorithm by `H-rel`:

| width | formats | best |
|---|---|---|
| 8-bit | float8_e4m3fn, float8_e5m2, mxfp8, int8_tensorwise | **gptq / ldlq** (int8: 0.69% at amax vs rtn 0.83%; rtn keeps 0.74% at mse) |
| 4-bit | convrot_w4a4, w3a8_int8, asym_w4a8_int8, nvfp4 | **gptq / ldlq** (asym_w4a8_int8 6.71% vs rtn 7.28%; nvfp4 7.59% vs rtn 8.12% [legacy 8.93%/9.51%]; w4a4 9.82–9.86% at mse vs 12.19% amax / rtn 10.48% mse; w3a8 13.76% vs rtn 14.91%) |
| 5/6-bit | w5a8_int8, w6a8_int8 | **gptq / ldlq** (3.77%, 1.91% vs rtn 4.04%, 2.05%) |

With `carry` on — the default — the loop is exact GPTQ and beats RTN on H-rel
at every width here; gptq and ldlq land at the same value to two decimals (one
walks forward, one backward, both solve the same triangular system), and gptaq
trails slightly (its correction is capped and gated). The earlier version of
this table showed the loops *losing* at 4-bit: that harness hardcoded
`carry: false` and `alpha: 0.25` — the block-local variant — and evaluated the
H-rel column of rotated formats against the rotated H. With the defaults and
the original-basis metric the matrix agrees with the model-level result in
04-ptq (carry is worth +1.42 dB at asym_w4a8_int8).
