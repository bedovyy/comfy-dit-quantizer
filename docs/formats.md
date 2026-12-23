# Formats

A policy name is both the quantizer to run and the format ComfyUI will pick at
inference. The name is the `comfy_quant` format string itself: `asym_w4a8_int8`
is 4-bit weights, 8-bit activations. This tool writes weights only — the
activation width is what the kernel does with them.

## The ten policies

| policy | written as | W/A | scales | algorithms | notes |
|---|---|---|---|---|---|
| `convrot_w4a4` | `convrot_w4a4` | 4/4 | amax, mse, percentile, none | rtn, gptq | Rotation before 4-bit quantization. Use `scale: mse` (strongly beats `amax` at 4-bit). Runs on the INT8 compute path — see below. |
| `float8_e4m3fn` | `float8_e4m3fn` | 8/8 | amax, mse, percentile | rtn, gptq | FP8 with 3 mantissa bits; the safer of the two FP8s. |
| `float8_e5m2` | `float8_e5m2` | 8/8 | amax, mse, percentile | rtn, gptq | FP8 with 2 mantissa bits; more range, less precision. |
| `int8_tensorwise` | `int8_tensorwise` | 8/8 | amax, mse, percentile | rtn, gptq | Rowwise scale plus a 256-wide ConvRot: the fastest thing measured on Anima. |
| `mxfp8` | `mxfp8` | 8/8 | amax, none | rtn, gptq | MXFP8: FP8 E4M3 with per-32 E8M0 power-of-2 block scales (Blackwell native W8A8). Best with `global` `ldlq` + `actorder: true`. |
| `nvfp4` | `nvfp4` | 4/4 | amax, mse, percentile | rtn, gptq | NVFP4: 4-bit E2M1 with FP8 scale per 16 values. Defaults to Four-Over-Six (`E4M3_MAX_46=256`) + 126-candidate FP8 Triton scale sweep (100% stock ComfyUI compatible). |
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

`nvfp4` enables Four-Over-Six (`E4M3_MAX_46 = 256.0`) and a fused 126-candidate
FP8 E4M3 block-scale Triton sweep by default (`four_over_six: true`,
`scale_sweep: true`): RTN minimizes per-block MSE, `freeze()` initializes with
Local-Hessian `dwᵀ H_b dw`, and `gptq`/`ldlq`/`gptaq` refit each 16-column
block on-the-fly under exact post-feedback diagonal weights `D_jj` right before
quantizing it (`actorder: false`). Two optional activation-calibrated switches
are available under `rules[].options` (see [config.md](config.md#per-format-options)):

- `input_scale: true | "max" | <float>` — calibrates and stores static
  `<layer>.input_scale` (FP32 `[1]`), eliminating runtime `abs+amax` for
  **6–12% faster inference** (`1.93×–1.97×` over BF16 on Anima `cfg=5`,
  `2.20×` on Flux 2 Klein 4B) with equal or better quality. Also supported on
  `float8_e4m3fn` and `float8_e5m2`.
- `awq: true` — runs AWQ-Lite (`pre_quant_scale`) channel smoothing before
  weight quantization (works with both 0-Hessian `rtn` and `ldlq`/`gptq`/`gptaq`
  by transforming `H' = diag(pqs) H diag(pqs)`). On Anima 1.2B, AWQ + LDLQ +
  `input_scale` lifts NVFP4 to **8.42 dB SNR / 0.2829 LPIPS** (`+0.54 dB /
  -0.0224 LPIPS` over LDLQ + `input_scale`, surpassing `convrot_w4a4 / mse`),
  at `+4–11%` inference latency for the extra `pre_quant_scale` multiply.

All `nvfp4` outputs pack straight into stock `TensorCoreNVFP4Layout` with zero
ComfyUI or `comfy_kitchen` runtime changes; set
`options: {four_over_six: false, scale_sweep: false}` to reproduce the legacy
naive `amax_16 / 6 / s` baseline.

`convrot_w4a4` accepts `scale: mse` and `percentile` in addition to `amax`/`none`.
Under `rtn`, `scale: mse` searches 25 clipping ratios (`0.40..1.00`) in L2 space;
under `ldlq`/`gptq`, it minimizes exact `D_jj`-weighted MSE at zero extra VRAM,
substantially improving 4-bit fidelity (`+1.09 dB` SNR, `-0.0503` LPIPS on Anima).

`mxfp8` uses RCEIL E8M0 block scales (`2^ceil(log2(amax / 448))`) matching
`comfy_kitchen` and NVIDIA ModelOpt, packing directly from FP32/BF16/FP16 weights
without an intermediate dtype cast. Because E4M3 already spans 15 normal binades
(`[2^-6, 448]`), 2-way E8M0 (`2^k` vs `2^{k-1}`) scale search yields `+0.000 dB`
on real weights (shifting by `2^-1` preserves every normal E4M3 mantissa grid
point). Instead, MXFP8's quality is governed by E4M3's 3-bit mantissa ceiling and
dynamic W8A8 activation quantization: **`global` `ldlq` with `actorder: true`**
consistently beats RTN and `sequential` (`per_block: 1`) on both Anima 1.2B
(`+2.26 dB` SNR, `snr_min 3.29 → 8.32 dB`, `-30%` LPIPS) and Flux 2 Klein 4B
(`+0.89 dB` SNR, `snr_min 5.05 → 7.96 dB`, `-16%` LPIPS) while running
**1.30×–1.65× faster** than BF16 on Blackwell (see `spec_docs/benchmarks.md`).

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

## 4-bit weights and measured speed

`convrot_w4a4` is in ComfyUI's `_INT8_COMPUTE_FORMATS` alongside `int8_tensorwise`,
and `asym_w4a8_int8`/`w6a8_int8` use fused INT8 decode GEMV kernels on CUDA.
Measured on `anima-turbo-v1.2b` (RTX 5090, 8 steps, 1024 px, median of 3,
`tools/time_inference.py`, `spec_docs/benchmarks.md`):

- `bf16` original: **0.98 s** (1.00×)
- `int8_tensorwise` (2.26 GiB): **0.64 s** (**1.52×**; `0.61 s` native allocator)
- `w6a8_int8` (1.95 GiB): **0.68 s** (**1.43×**)
- `asym_w4a8_int8` (1.54 GiB): **0.69 s** (**1.42×**)
- `convrot_w4a4` (`scale: mse`, 1.44 GiB): **0.73 s** (**1.35×**)
- `nvfp4` (`4/6 + sweep`, 1.54 GiB): **0.80 s** (**1.21×** native allocator;
  `1.02 s` under `cudaMallocAsync` at `1024 px, cfg=1`, where the 1.2B model is
  CPU-dispatch bound despite **453.7 ms** GPU time — at `cfg=5 (B=2)` or
  `1536 px` it reaches **1.80× / 1.56×**, overtaking `int8_tensorwise`, and on
  larger models like `flux-2-klein-4b` it reaches **2.10×–2.20×** even at
  `1024 px, cfg=1`). Enabling `rules[].options.input_scale: true` removes
  runtime `abs+amax` and accelerates `nvfp4` by a further **4–12%** (`0.89 s`
  `cudaMallocAsync` / `0.76 s` native on Anima `1024 cfg=1`; **1.93×–1.97×** at
  `cfg=5`; **2.20×** on Klein 4B, matching the official `flux-2-klein-4b-nvfp4`
  speed while improving quality by `+1.04 dB SNR / -0.0259 LPIPS`).

4-bit formats primarily buy **VRAM / file size** (1.44–1.54 GiB vs 2.26 GiB for
int8), while `asym_w4a8_int8` and `convrot_w4a4` still run **1.35×–1.42× faster
than bf16** on RTX 5090 (and work on non-Blackwell GPUs where `nvfp4` hardware
kernels are unavailable).

## Picking one

- **int8** — `int8_tensorwise`. Rowwise scale plus a 256-wide rotation: the
  fastest and highest-fidelity quantized option measured on Anima (1.52× over
  bf16, 16.79 dB SNR / 0.0841 LPIPS).
- **6-bit weights, 8-bit activations** — `w6a8_int8`. Near-int8 quality (13.78 dB
  SNR / 0.1275 LPIPS), 1.43× faster than bf16, 1.95 GiB.
- **4-bit weights, 8-bit activations** — `asym_w4a8_int8`. The best 4-bit quality
  (9.26–9.58 dB SNR / 0.23–0.24 LPIPS) and 1.42× faster than bf16, 1.54 GiB.
- **4-bit weights and activations** — `convrot_w4a4` with `scale: mse` (smallest
  at 1.44 GiB, 1.35× faster than bf16, works on non-RTX 50xx GPUs) or `nvfp4`
  (Blackwell FP4 native format, default 4/6 + 126-sweep).
- **keep a layer out** — `keep` in a rule, not a format.

Quality and speed for each of these on Anima and Anime-Turbo are in
`spec_docs/`, with the hardware and the variance recorded next to the numbers.
