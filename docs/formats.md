# Formats

A policy name is both the quantizer to run and the format ComfyUI will pick at
inference. The name is the `comfy_quant` format string itself: `asym_w4a8_int8`
is 4-bit weights, 8-bit activations. This tool writes weights only — the
activation width is what the kernel does with them.

## The ten policies

| policy | written as | W/A | scales | algorithms | notes |
|---|---|---|---|---|---|
| `convrot_w4a4` | `convrot_w4a4` | 4/4 | amax, none | rtn, gptq | Rotation before 4-bit quantization. Runs on the INT8 compute path — see below. |
| `float8_e4m3fn` | `float8_e4m3fn` | 8/8 | amax, mse, percentile | rtn, gptq | FP8 with 3 mantissa bits; the safer of the two FP8s. |
| `float8_e5m2` | `float8_e5m2` | 8/8 | amax, mse, percentile | rtn, gptq | FP8 with 2 mantissa bits; more range, less precision. |
| `int8_tensorwise` | `int8_tensorwise` | 8/8 | amax, mse, percentile | rtn, gptq | Rowwise scale plus a 256-wide ConvRot: the fastest thing measured on Anima. |
| `mxfp8` | `mxfp8` | 8/8 | amax, none | rtn, gptq | MXFP8: 8-bit with a shared exponent per 32 values. |
| `nvfp4` | `nvfp4` | 4/4 | amax, mse, percentile | rtn, gptq | NVFP4: 4-bit with an FP8 scale per 16 values. |
| `w3a8_int8` | `w3a8_int8` | 3/8 | amax, none | rtn, gptq | 3-bit codes on an 8-level Lloyd-Max codebook, int8 activations. |
| `asym_w4a8_int8` | `asym_w4a8_int8` | 4/8 | amax, none | rtn, gptq | 4-bit codes on a 16-level codebook, int8 activations. |
| `w5a8_int8` | `w5a8_int8` | 5/8 | amax, none | rtn, gptq | Uniform 5-bit storage: codes decode to the integers -15..15, no codebook. |
| `w6a8_int8` | `w6a8_int8` | 6/8 | amax, none | rtn, gptq | Uniform 6-bit storage: codes decode to -31..31, no codebook. |

`int8_tensorwise` is the only int8 policy, and the same name as the container
format ComfyUI loads: one scale per output row plus a 256-wide ConvRot.

## Reading the columns

**scales** — what the format accepts for finding the scale. `percentile` is
generally the one to reach for on weights with outliers; `none` means the format
has no free scale to search (the block exponent is the scale).

**algorithms** — `rtn` is round-to-nearest and always works. `gptq` means the
format can take Hessian-based error feedback; `ldlq` and `gptaq` are GPTQ
variants and are accepted wherever `gptq` is.

`w5a8_int8` and `w6a8_int8` carry no codebook in the checkpoint: the kernel decodes a
uniform code as `q - 2^(bits-1)`, giving the integers -15..15 (5-bit) or
-31..31 (6-bit). comfy_kitchen's eager decoder (`backends/eager/w4a8_int8.py`)
multiplies that level by `s_rel`, rounds to the int8 grid and applies
`s_channel` — the same arithmetic the codebook path does. `freeze()` builds
that uniform table for the loop (level index + 1 is the stored code) and the
written layer still has no `weight_codebook`, which ComfyUI rejects for 5/6-bit.
`tests/test_algo_all_types.py` checks that rounding on the frozen grid
reproduces the kernel's own quantizer for all four widths.

Formats with a fixed group size (`mxfp8` 32, `nvfp4`/`w3a8_int8`–`w6a8_int8` 16) cap the
GPTQ block at that size when `calibration.carry` is off, so block-local error
feedback never crosses a scale group. With `carry` on (the default) the
cross-block term makes the loop exact GPTQ and the block is only a tiling
parameter; `block` in the calibration section is the knob for everything else.

`nvfp4` fixes its per-16 block scales in `freeze()` as well: the GPTQ loop
rounds onto the block scales the kernel would choose for the original weight,
and `quantize(..., prepared=True)` packs on those same scales.

## Reserved names

Three names are registered but **not implemented**. A config that uses one fails
at validation with the reason, instead of leaving the layer in bf16 and saying
nothing. `--policy` offers the ten above; naming a reserved one is rejected.

| name | why it is not producible |
|---|---|
| `awq_w4a16` | Needs per-group scales *and* zero points from an activation-aware search. comfy_kitchen ships `TensorCoreAWQW4A16Layout` with a working `dequantize`, so the kernel exists — the AWQ calibration does not. |
| `svdquant_w4a4` | Needs a smoothing factor and a low-rank branch (`proj_down`, `proj_up`) from an SVD factorization. comfy_kitchen ships `TensorCoreSVDQuantW4A4Layout`; the factorization does not exist here. |
| `mxfp4` | comfy_kitchen has no MXFP4 layout at all — only MXFP8 — so there is nothing to write into. |

## What ComfyUI will load

All ten write a format the target ComfyUI build has an entry for in
`comfy/quant_ops.py`:

```
convrot_w4a4  float8_e4m3fn  float8_e5m2  int8_tensorwise  mxfp8
nvfp4         w3a8_int8      asym_w4a8_int8  w5a8_int8     w6a8_int8
```

Of the reserved three, `awq_w4a16` and `svdquant_w4a4` are **one entry away** on
ComfyUI's side: the layout class is already in comfy_kitchen and the loader is
name-driven, so it needs `register_layout_class(...)`, a `QUANT_ALGOS[...]` entry
and a branch in the per-format loader in `comfy/ops.py` that pops the format's
tensors. That gap is on ComfyUI, not here. `mxfp4` has no kernel on either side.

## 4-bit weights are not 4-bit math

`convrot_w4a4` is supported, and it is in ComfyUI's `_INT8_COMPUTE_FORMATS`
alongside `int8_tensorwise`. So a 4-bit weight still runs through the INT8 GEMM:
there is no 4-bit kernel to reach. What the format changes is the weight
representation, and unpacking plus the rotation costs more than the bandwidth it
saves at these sizes. Measured 5.05 s against int8's 4.68 s on Anima
(`spec_docs/13-mixed-speed-gate.md`) — the same prompt, the same 254 layers, both
formats dispatching with no full-precision fallback.

4-bit weights buy **file size** (1.88 GB against 2.65 GB), not time. That is a
real reason to use them; it is not a speed argument.

## Picking one

- **int8** — `int8_tensorwise`. Rowwise scale plus a 256-wide rotation: the
  fastest thing measured on Anima (1.51x over bf16), 8-bit weights.
- **4-bit weights, 8-bit activations** — `asym_w4a8_int8`. The safest step below 8 bits;
  activations keep their width.
- **4-bit activations** — `convrot_w4a4` or `nvfp4`. Smaller files, and measured
  slower than int8 on this hardware, so check the speed gate before trading
  quality for them.
- **keep a layer out** — `keep` in a rule, not a format.

Quality and speed for each of these on Anima and Anime-Turbo are in
`spec_docs/`, with the hardware and the variance recorded next to the numbers.
