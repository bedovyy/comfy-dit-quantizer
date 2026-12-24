# Formats

A policy name is both the quantizer selector and the `comfy_quant` format string ComfyUI reads at load time.

## Supported policies

| Policy | W/A | Scales | Algorithms | Notes |
|---|---|---|---|---|
| `int8_tensorwise` | 8/8 | `amax`, `mse`, `percentile` | `rtn`, `gptq` family | Rowwise scale + 256-wide ConvRot by default. Fastest and highest-fidelity option on RTX 30xx–50xx. |
| `mxfp8` | 8/8 | `amax`, `none` | `rtn`, `gptq` family | FP8 E4M3 with per-32 E8M0 power-of-2 block scales (Blackwell native). Best with `global` `ldlq` + `actorder: true`. |
| `float8_e4m3fn` | 8/8 | `amax`, `mse`, `percentile` | `rtn`, `gptq` family | FP8 with 3 mantissa bits; supports `options.input_scale`. |
| `float8_e5m2` | 8/8 | `amax`, `mse`, `percentile` | `rtn`, `gptq` family | FP8 with 2 mantissa bits (wider range, lower precision); supports `options.input_scale`. |
| `nvfp4` | 4/4 | `amax`, `mse`, `percentile` | `rtn`, `gptq` family | FP4 E2M1 with per-16 FP8 scales (Blackwell native). Defaults to Four-Over-Six + 126-candidate FP8 Triton sweep. Supports `options.input_scale` and `options.awq`. |
| `convrot_w4a4` | 4/4 | `amax`, `mse`, `percentile`, `none` | `rtn`, `gptq` family | Rotated 4-bit weights/activations on the INT8 compute path (works on non-Blackwell GPUs). Use `scale: mse`. |
| `w6a8_int8` | 6/8 | `amax`, `none` | `rtn`, `gptq` family | Uniform 6-bit weights (-31..31, no codebook), INT8 activations. |
| `w5a8_int8` | 5/8 | `amax`, `none` | `rtn`, `gptq` family | Uniform 5-bit weights (-15..15, no codebook), INT8 activations. |
| `asym_w4a8_int8` | 4/8 | `amax`, `none` | `rtn`, `gptq` family | 4-bit 16-level codebook weights, INT8 activations. Strongest non-Blackwell 4-bit quality. |
| `w3a8_int8` | 3/8 | `amax`, `none` | `rtn`, `gptq` family | 3-bit 8-level codebook weights, INT8 activations. |

`gptq` family means `gptq`, `ldlq`, and `gptaq` are all accepted. All ten formats write checkpoints that stock ComfyUI loads without modifications.

## Format highlights

- **`nvfp4`**: Packs directly into stock `TensorCoreNVFP4Layout`. Defaults to `four_over_six: true` (`E4M3_MAX_46=256`) and `scale_sweep: true` (126-candidate FP8 E4M3 Triton sweep). Optional per-rule `options.input_scale` removes runtime `abs+amax` (+4–12% faster inference), and `options.awq: true` adds AWQ-Lite (`pre_quant_scale`) channel smoothing. Set `four_over_six: false, scale_sweep: false` to reproduce legacy naive scaling.
- **`mxfp8`**: Uses RCEIL E8M0 block scales matching `comfy_kitchen` and packs directly from FP32 without an intermediate BF16/FP16 round-trip. Use `configs/all-mxfp8-ldlq.yaml` (`global` `ldlq` + `actorder: true`) for best quality.
- **`convrot_w4a4`**: Use `scale: mse` rather than `amax` — it substantially reduces 4-bit error under both `rtn` and `ldlq`/`gptq`.
- **`w5a8_int8` / `w6a8_int8`**: Store no codebook in the checkpoint; the kernel decodes uniform codes directly (`q - 2^(bits-1)`).

## Reserved (unimplemented) names

These names are registered so configs referencing them fail immediately with a clear reason:

| Name | Reason |
|---|---|
| `awq_w4a16` | Requires per-group zero-point AWQ calibration (not implemented here; ComfyUI loader entry also missing). |
| `svdquant_w4a4` | Requires SVD low-rank branch factorization (not implemented here; ComfyUI loader entry also missing). |
| `mxfp4` | No `comfy_kitchen` MXFP4 layout exists. |

## Measured inference speed summary

Median denoising time on `anima-turbo-v1.2b` (RTX 5090, 8 steps, 1024 px, `python main.py time-inference`):

| Format | Approx. size | Speed vs BF16 |
|---|---|---|
| `bf16` (reference) | — | 1.00× (0.98 s) |
| `int8_tensorwise` | 2.26 GiB | **1.52×** |
| `w6a8_int8` | 1.95 GiB | **1.43×** |
| `asym_w4a8_int8` | 1.54 GiB | **1.42×** |
| `convrot_w4a4` (`scale: mse`) | 1.44 GiB | **1.35×** |
| `nvfp4` (`4/6 + sweep` + `input_scale`) | 1.54 GiB | **1.21×** (Anima `1024 cfg=1`) · **1.93×–1.97×** (`cfg=5`) · **2.20×** (`flux-2-klein-4b`) |

Full quality and speed tables across Anima, Anima-Turbo, Flux 2 Klein 4B, and Krea2 are in [spec_docs/benchmarks.md](../spec_docs/benchmarks.md).

## Choosing a format

- **Best overall quality & speed (8-bit)**: `int8_tensorwise` (or `mxfp8` with `global` `ldlq` + `actorder: true` on Blackwell).
- **Near-INT8 quality, smaller file**: `w6a8_int8`.
- **Best 4-bit on non-Blackwell GPUs**: `asym_w4a8_int8` (higher quality) or `convrot_w4a4` with `scale: mse` (smallest).
- **Fastest 4-bit on Blackwell (RTX 50xx)**: `nvfp4` with `options.input_scale: true` (add `options.awq: true` for extra quality on sensitive models).
- **Exclude sensitive layers**: use `policy: keep` in a rule placed above broader rules.
