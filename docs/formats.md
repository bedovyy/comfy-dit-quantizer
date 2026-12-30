# Formats

A policy name is both the quantizer selector and the `comfy_quant` format string ComfyUI reads at load time.

## Supported policies

| Policy | W/A | Scales | Algorithms | Notes |
|---|---|---|---|---|
| `int8_tensorwise` | 8/8 | `amax`, `mse`, `percentile` | `rtn`, `gptq` family | Rowwise scale + 256-wide ConvRot by default. Fastest high-fidelity 8-bit option on RTX 30xx–50xx, AMD RDNA 4, and Intel Arc Battlemage (with `comfy-kitchen-xpu`). |
| `mxfp8` | 8/8 | `amax`, `none` | `rtn`, `gptq` family | FP8 E4M3 with per-32 E8M0 power-of-2 block scales (Blackwell native). Best with `global` `ldlq` + `actorder: true`. |
| `float8_e4m3fn` | 8/8 | `amax`, `mse`, `percentile` | `rtn`, `gptq` family | FP8 with 3 mantissa bits; supports `options.input_scale`. |
| `float8_e5m2` | 8/8 | `amax`, `mse`, `percentile` | `rtn`, `gptq` family | FP8 with 2 mantissa bits (wider range, lower precision); supports `options.input_scale`. |
| `nvfp4` | 4/4 | `amax`, `none` | `rtn`, `gptq` family | FP4 E2M1 with per-16 FP8 scales (Blackwell native). Defaults to 126-candidate FP8 Triton sweep + Four-Over-Six. Supports `options.input_scale` and `options.awq`. |
| `convrot_w4a4` | 4/4 (or 4/8) | `amax`, `mse`, `percentile`, `none` | `rtn`, `gptq` family | Rotated 4-bit weights with INT4 (`linear_dtype: int4`, default) or INT8 (`linear_dtype: int8`) activations. Use `scale: mse`. |
| `w6a8_int8` | 6/8 | `amax`, `none` | `rtn`, `gptq` family | Uniform 6-bit weights (-31..31, no codebook), INT8 activations. |
| `w5a8_int8` | 5/8 | `amax`, `none` | `rtn`, `gptq` family | Uniform 5-bit weights (-15..15, no codebook), INT8 activations. |
| `asym_w4a8_int8` | 4/8 | `amax`, `none` | `rtn`, `gptq` family | 4-bit 16-level codebook weights, INT8 activations. Strongest non-Blackwell 4-bit quality. |
| `w3a8_int8` | 3/8 | `amax`, `none` | `rtn`, `gptq` family | 3-bit 8-level codebook weights, INT8 activations. |

`gptq` family means `gptq`, `ldlq`, and `gptaq` are all accepted. All ten formats write checkpoints that stock ComfyUI loads without modifications.

## Format highlights

- **`nvfp4`**: Packs directly into stock `TensorCoreNVFP4Layout`. Uses `scale: amax` (or `none`; per-16 FP8 block scales perform blockwise clipping internally). Defaults to `scale_sweep: true` (126-candidate FP8 E4M3 Triton sweep) and `four_over_six: true` (`E4M3_MAX_46=256`; requires `scale_sweep: true` and falls back to `448` when `scale_sweep: false`). Optional per-rule `options.input_scale` removes runtime `abs+amax` (+4–12% faster inference), and `options.awq: true` adds AWQ-Lite (`pre_quant_scale`) channel smoothing. Set `scale_sweep: false` to reproduce legacy naive scaling.
- **`mxfp8`**: Uses RCEIL E8M0 block scales matching `comfy_kitchen` and packs directly from FP32 without an intermediate BF16/FP16 round-trip. Use `configs/all-mxfp8-ldlq.yaml` (`global` `ldlq` + `actorder: true`) for best quality.
- **`convrot_w4a4`**: Use `scale: mse` rather than `amax` — it substantially reduces 4-bit error under both `rtn` and `ldlq`/`gptq`. On native-INT4 GPUs (RTX 30xx/40xx, AMD RDNA 3/4), default `options.linear_dtype: int4` quantizes activations to row-wide symmetric INT4 (`-4.2 dB` per-layer SNR vs. W4A8; large quality drop on sensitive layers); set `options.linear_dtype: int8` (or toggle later with `main.py patch --linear-dtype int8`) to run W4A8 with INT8 activations — verified to match Blackwell's W4A8 fidelity on both RTX 3090 and AMD R9700.
- **`w5a8_int8` / `w6a8_int8`**: Store no codebook in the checkpoint; the kernel decodes uniform codes directly (`q - 2^(bits-1)`).

## Reserved (unimplemented) names

These names are registered so configs referencing them fail immediately with a clear reason:

| Name | Reason |
|---|---|
| `awq_w4a16` | Requires per-group zero-point AWQ calibration (not implemented here; ComfyUI loader entry also missing). |
| `svdquant_w4a4` | Requires SVD low-rank branch factorization (not implemented here; ComfyUI loader entry also missing). |
| `mxfp4` | No `comfy_kitchen` MXFP4 layout exists. |

## Per-layer size & fidelity (RTN baseline)

Measured on real `anima-turbo-v1.2b` BF16 weights and captured 1024×1024 step-1 activations across three `blocks.10` layers (`self_attn.q_proj` `4096×2048→2048`, `mlp.layer1` `4096×2048→8192`, `mlp.layer2` `4096×8192→2048`; `72.0 MiB` BF16 weights total). All rows use RTN quantization (`float8_e5m2` omitted because `E5M2 × E5M2` matmul is unsupported). Effective `bpw` counts every tensor in `state_dict` (scales and codebooks included); `Output SNR`, `Cosine`, and `Rel RMSE` are averaged across the 3 layers against FP32 matmul:

| Format (RTN) | Effective bpw | Size vs BF16 | Weight SQNR | Output SNR | Cosine | Rel RMSE |
|---|---:|---:|---:|---:|---:|---:|
| `bf16` *(reference)* | 16.00 | 100.0% | ∞ | 55.68 dB | 0.999999 | 0.16% |
| **`int8_tensorwise`** *(row + convrot)* | 8.01 | 50.1% | **40.50 dB** | **41.42 dB** | **0.999964** | **0.85%** |
| `int8_tensorwise` *(rowwise, plain)* | 8.01 | 50.1% | 38.89 dB | 31.72 dB | 0.999503 | 2.87% |
| **`w6a8_int8`** | 6.51 | 40.7% | 33.63 dB | 36.91 dB | 0.999898 | 1.43% |
| `mxfp8` | 8.25 | 51.6% | 31.47 dB | 33.20 dB | 0.999758 | 2.20% |
| `float8_e4m3fn` *(`scale: amax`)* | 8.00 | 50.0% | 31.52 dB | 33.18 dB | 0.999756 | 2.20% |
| `w5a8_int8` | 5.51 | 34.4% | 27.85 dB | 31.72 dB | 0.999663 | 2.60% |
| **`asym_w4a8_int8`** | 4.51 | 28.2% | 22.72 dB | **26.71 dB** | 0.998934 | 4.63% |
| **`nvfp4`** *(`4/6 + sweep` + `input_scale`)* | 4.50 | 28.1% | 21.79 dB | 22.70 dB | 0.997298 | 7.35% |
| **`convrot_w4a4`** *(`scale: mse`, `linear_dtype: int8` / W4A8)* | **4.01** | **25.1%** | 19.28 dB | 22.60 dB | 0.997133 | 7.50% |
| **`convrot_w4a4`** *(`scale: mse`, `linear_dtype: int4` / W4A4)* | **4.01** | **25.1%** | 19.28 dB | **18.40 dB** | **0.992572** | **12.10%** |
| `convrot_w4a4` *(`scale: amax`, `linear_dtype: int8` / W4A8)* | 4.01 | 25.1% | 16.20 dB | 20.34 dB | 0.995319 | 9.66% |
| `convrot_w4a4` *(`scale: amax`, `linear_dtype: int4` / W4A4)* | 4.01 | 25.1% | 16.20 dB | 17.33 dB | 0.990717 | 13.65% |
| `w3a8_int8` | **3.51** | **21.9%** | 16.53 dB | 20.54 dB | 0.995644 | 9.40% |

Notes:
- **Cross-GPU fidelity parity**: setting `options.linear_dtype: int8` in `comfy_quant` reproduces Blackwell's W4A8 output fidelity identically on RTX 3090 (`22.60 dB` `mse` / `20.34 dB` `amax`) and within `0.01–0.03 dB` on AMD R9700 (`22.61 dB` / `20.37 dB`). Native W4A4 (`linear_dtype: int4`) loses `-4.20 dB` (`mse`) from 4-bit activation quantization across Ampere, RDNA 4, and Battlemage.
- All `w3a8`–`w6a8` variants share the INT8 Tensor Core GEMM path, cleanly trading storage size against fidelity (`w6a8_int8` beats `mxfp8` and `float8_e4m3fn` in both size and SNR).
- Numbers above are RTN-only; `ldlq`/`gptq` + `awq` (`pre_quant_scale`) substantially improve 3–4-bit end-to-end quality, and `nvfp4_linear` fuses `pre_quant_scale` into quantization when AWQ is enabled.

## Benchmarks & per-GPU speed

Per-GPU inference speed and latency depend heavily on hardware MMA support (e.g. Blackwell FP4/FP8 vs. Ampere/RDNA4 INT4 vs. Battlemage INT8) and are maintained separately in `spec_docs/`:

- **Per-GPU inference speed & 17-shape pipelined linear latency** (RTX 5090, RTX 3090, AMD R9700, Intel Arc B580, plus multi-GPU scaling): [spec_docs/gpu-benchmarks.md](../spec_docs/gpu-benchmarks.md)
- **End-to-end model quality** (64-sample RTN vs. Global / Sequential / GPTAQ trade-offs): [spec_docs/model-benchmarks.md](../spec_docs/model-benchmarks.md)
- **Mixed-precision & `main.py plan` target-GPU results**: [spec_docs/mixed-precision-benchmarks.md](../spec_docs/mixed-precision-benchmarks.md)

## Choosing a format

- **Best overall quality & speed (8-bit, all GPUs)**: `int8_tensorwise` (or `mxfp8` on Blackwell) — pair with `global` `ldlq` + `ptq.actorder: true` (16–32 prompts). Run `main.py plan --profile quality` to automatically keep small/sensitive layers in BF16 at INT8-class speed (especially helpful on AMD R9700, where BF16 beats INT8 on `K=2048` attention layers).
- **Near-INT8 quality, smaller file**: `w6a8_int8` (supports `ptq.actorder: group` to preserve on-the-fly `fit_group`).
- **RTX 50xx (Blackwell) fastest 4-bit**: `nvfp4` (`2.5×–4.3×` GEMM) with `global` `ldlq`, `ptq.actorder: group`, and `options.input_scale: true` (add `options.awq: true` for extra quality on sensitive models).
- **RTX 30xx (Ampere) 4-bit**: `asym_w4a8_int8` with `ptq.actorder: group` for best quality at INT8 speed (`1.35×–1.48×`), or `convrot_w4a4` with `scale: mse` for peak speed (`2.0×–3.0×` native INT4 MMA; use `options.linear_dtype: int8` on sensitive layers or models if W4A4 artifacts appear). Avoid `float8_*`, `mxfp8`, and `nvfp4` on Ampere (all fall back to dequantization and run slower than BF16).
- **AMD RDNA 4 (R9700) 4-bit**: `convrot_w4a4` (`scale: mse`) accelerates wide-N projections (`qkv`, `ffn_up`, up to `1.76×` on MOSS), while `options.linear_dtype: int8` is both higher fidelity and faster on `K=8192` down-projections (`1.57×` on MOSS, beating `asym_w4a8_int8` `1.27×`). Avoid `mxfp8` and `nvfp4` (eager dequant fallback).
- **Intel Arc Battlemage (B580/B70, XPU)**: install `comfy-kitchen-xpu` / `comfy-aimdo-xpu` (on Windows, via [ComfyUI-Intel-Arc-XPU](https://github.com/wildersa/ComfyUI-Intel-Arc-XPU)) and use **`int8_tensorwise`** (`convrot: true`) — it is the only format that beats BF16 in latency (`1.06×–1.08×` E2E on Anima, `1.35×–1.42×` GEMM on MOSS, `-47%` VRAM). Sub-8-bit formats (`asym_w4a8_int8`, `w6a8_int8`, `convrot_w4a4`) work as VRAM savers (`0.18×–0.50×`, with `convrot_w4a4` `linear_dtype: int8` both faster and `+4.6 dB` cleaner than `int4`). Avoid `mxfp8` and `nvfp4` (unsupported on XPU).
- **Exclude sensitive layers**: use `policy: keep` in a rule placed above broader rules (or generate a target-GPU mixed-precision config with `main.py plan`).
