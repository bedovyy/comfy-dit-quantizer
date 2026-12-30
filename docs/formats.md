# Formats

A policy name is both the quantizer selector and the `comfy_quant` format string ComfyUI reads at load time.

## Supported policies

| Policy | W/A | Scales | Algorithms | Notes |
|---|---|---|---|---|
| `int8_tensorwise` | 8/8 | `amax`, `mse`, `percentile` | `rtn`, `gptq` family | Rowwise scale + 256-wide ConvRot by default. Fastest high-fidelity 8-bit option on RTX 30xx–50xx and AMD RDNA 4. |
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

## Measured inference speed summary

### End-to-end denoising speed (`anima-turbo`, 8 steps, 1024 px, `main.py time-inference`)

| Format | Approx. size | RTX 5090 (Blackwell) | RTX 3090 (Ampere) | AMD R9700 (RDNA4, CK-attn) |
|---|---:|---|---|---|
| `bf16` (reference) | 3.90 GiB | 1.00× (0.98 s) | 1.00× (1.96 s) | 1.00× (2.15 s) |
| `int8_tensorwise` | 2.26 GiB | **1.52×** | 1.23× | 1.22× (`plan quality`: 1.23×) |
| `w6a8_int8` / `asym_w4a8_int8` | 1.95 / 1.54 GiB | 1.43× / 1.42× | ~1.2× (INT8 GEMM) | ~1.0–1.1× |
| `convrot_w4a4` (`int4` act) | 1.44 GiB | 1.35× *(W4A8 fallback)* | **1.53×** (`1.57×` CK) | 1.16× (`plan speed`: **1.29×**) |
| `convrot_w4a4` (`linear_dtype: int8`) | 1.44 GiB | 1.35× | 1.10× | ~1.18× |
| `nvfp4` (`4/6 + sweep` + `input_scale`) | 1.54 GiB | **1.21×** (Anima `1024 cfg=1`) · **1.93×–1.97×** (`cfg=5`) · **2.20×** (`flux-2-klein-4b`) | *dequant fallback (< 1×)* | *dequant fallback (< 1×)* |

### Cross-GPU DiT linear speedup (pipelined `tools/bench_formats.py`, speedup vs. BF16)

Weighted step-total GEMM speedup across representative workloads (`anima_1024` 28 blocks / `moss_cfg` 42 blocks at 1024 px CFG=2):

| GPU (Architecture) | `fp8+ins` | `mxfp8` | `int8_convrot` | `w6a8` / `w4a8` | `convrot_w4a4` (`int4`) | `convrot_w4a4` (`int8`) | `nvfp4` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **RTX 5090** (Blackwell, SM 12.0) | 1.86× / 2.48× | 1.74× / 2.31× | 2.04× / 2.66× | 1.91× / 2.43× | 1.71× / 2.34× *(W4A8)* | 1.71× / 2.33× | **2.46× / 4.17×** |
| **RTX 3090** (Ampere, SM 8.6) | 0.74× / 0.96× | 0.47× / 0.80× | 1.45× / 1.41× | 1.40× / 1.45× | **2.04× / 2.75×** | 1.10× / 1.55× | 0.72× / 0.91× |
| **AMD R9700** (RDNA4, ROCm 10.2) | 1.06× / 1.39× | 0.27× / 0.60× | 0.93×* / 1.61× | 0.81× / 1.27× | 0.85×* / **1.76×** | 0.86×* / 1.57× | 0.13× / 0.30× |

\* On R9700 `anima_1024`, small attention shapes (`4096×2048→2048`, `cross_kv`) are faster in BF16; mixing BF16 attention with INT8/W4A4 MLP via `main.py plan` beats every uniform format (`1.13×` GEMM on `anima_1024`, `1.86×` on `moss_cfg`).

Full 64-sample RTN vs PTQ tables live in [spec_docs/model-benchmarks.md](../spec_docs/model-benchmarks.md) (complete 17-shape × 13-format 3-GPU tables and ablation studies in [spec_docs/benchmarks.md](../spec_docs/benchmarks.md)).

## Per-layer micro-benchmark (size, fidelity, latency)

Measured on real `anima-turbo-v1.2b` BF16 weights and captured 1024×1024 step-1 activations across three `blocks.10` layers (`self_attn.q_proj` `4096×2048→2048`, `mlp.layer1` `4096×2048→8192`, `mlp.layer2` `4096×8192→2048`; `72.0 MiB` BF16 weights total) using identical inputs on **RTX 5090**, **RTX 3090**, and **AMD R9700**. All formats use RTN quantization (`float8_e5m2` omitted because `E5M2 × E5M2` matmul is unsupported). Effective `bpw` counts every tensor in `state_dict` (scales and codebooks included); `Output SNR`, `Cosine`, and `Rel RMSE` are averaged across the 3 layers against FP32 matmul, while GPU times are pipelined 3-layer sums (`batch=8`):

| Format (RTN) | Effective bpw | Size vs BF16 | Weight SQNR | Output SNR | Cosine | Rel RMSE | RTX 5090 GPU | RTX 3090 GPU | AMD R9700 GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bf16` *(reference)* | 16.00 | 100.0% | ∞ | 55.68 dB | 0.999999 | 0.16% | 1578 µs (1.00×) | 3151 µs (1.00×) | 2810 µs (1.00×) |
| **`int8_tensorwise`** *(row + convrot)* | 8.01 | 50.1% | **40.50 dB** | **41.42 dB** | **0.999964** | **0.85%** | 654 µs (2.41×) | 1971 µs (1.60×) | **2180 µs (1.29×)** |
| `int8_tensorwise` *(rowwise, plain)* | 8.01 | 50.1% | 38.89 dB | 31.72 dB | 0.999503 | 2.87% | 628 µs (2.51×) | 1907 µs (1.65×) | 2010 µs (1.40×) |
| **`w6a8_int8`** | 6.51 | 40.7% | 33.63 dB | 36.91 dB | 0.999898 | 1.43% | 705 µs (2.24×) | 2011 µs (1.57×) | 2719 µs (1.03×) |
| `mxfp8` | 8.25 | 51.6% | 31.47 dB | 33.20 dB | 0.999758 | 2.20% | 706 µs (2.24×) | 5582 µs *(0.56×)* | 8681 µs *(0.32×)* |
| `float8_e4m3fn` *(`scale: amax`)* | 8.00 | 50.0% | 31.52 dB | 33.18 dB | 0.999756 | 2.20% | 721 µs (2.19×) | 3778 µs *(0.83×)* | 2293 µs (1.23×) |
| `w5a8_int8` | 5.51 | 34.4% | 27.85 dB | 31.72 dB | 0.999663 | 2.60% | 704 µs (2.24×) | 2087 µs (1.51×) | 2924 µs (0.96×) |
| **`asym_w4a8_int8`** | 4.51 | 28.2% | 22.72 dB | **26.71 dB** | 0.998934 | 4.63% | 705 µs (2.24×) | 2102 µs (1.50×) | 2798 µs (1.00×) |
| **`nvfp4`** *(`4/6 + sweep` + `input_scale`)* | 4.50 | 28.1% | 21.79 dB | 22.70 dB | 0.997298 | 7.35% | **519 µs (3.04×)** | 3973 µs *(0.79×)* | 18207 µs *(0.15×)* |
| **`convrot_w4a4`** *(`scale: mse`, `linear_dtype: int8` / W4A8)* | **4.01** | **25.1%** | 19.28 dB | 22.60 dB | 0.997133 | 7.50% | 741 µs (2.13×) | 2358 µs (1.34×) | 2507 µs (1.12×) |
| **`convrot_w4a4`** *(`scale: mse`, `linear_dtype: int4` / W4A4)* | **4.01** | **25.1%** | 19.28 dB | **18.40 dB** | **0.992572** | **12.10%** | *(runs W4A8 above)* | **1173 µs (2.69×)** | 2603 µs (1.08×) |
| `convrot_w4a4` *(`scale: amax`, `linear_dtype: int8` / W4A8)* | 4.01 | 25.1% | 16.20 dB | 20.34 dB | 0.995319 | 9.66% | 736 µs (2.14×) | 2292 µs (1.37×) | 2428 µs (1.16×) |
| `convrot_w4a4` *(`scale: amax`, `linear_dtype: int4` / W4A4)* | 4.01 | 25.1% | 16.20 dB | 17.33 dB | 0.990717 | 13.65% | *(runs W4A8 above)* | 1267 µs (2.49×) | 2584 µs (1.09×) |
| `w3a8_int8` | **3.51** | **21.9%** | 16.53 dB | 20.54 dB | 0.995644 | 9.40% | 737 µs (2.14×) | 2139 µs (1.47×) | 2883 µs (0.97×) |

Notes:
- **Cross-GPU fidelity parity**: setting `options.linear_dtype: int8` in `comfy_quant` reproduces Blackwell's W4A8 output fidelity identically on RTX 3090 (`22.60 dB` `mse` / `20.34 dB` `amax`) and within `0.01–0.03 dB` on AMD R9700 (`22.61 dB` / `20.37 dB`). Native W4A4 (`linear_dtype: int4`) likewise matches across RTX 3090 and AMD R9700 (`18.40 dB` vs. `18.40 dB` `mse`; `17.33 dB` vs. `17.34 dB` `amax`), losing `-4.20 dB` (`mse`) from 4-bit activation quantization.
- **Italicized GPU timings** (`< 1×`) indicate dequantize-to-BF16 fallback because the GPU lacks native hardware MMA for that format (`fp8`/`mxfp8`/`nvfp4` on Ampere; `mxfp8`/`nvfp4` on RDNA 4).
- All `w3a8`–`w6a8` variants share the INT8 Tensor Core GEMM path, cleanly trading storage size against fidelity (`w6a8_int8` beats `mxfp8` and `float8_e4m3fn` in both size and SNR).
- Numbers above are RTN-only; `ldlq`/`gptq` + `awq` (`pre_quant_scale`) substantially improve 3–4-bit end-to-end quality, and `nvfp4_linear` fuses `pre_quant_scale` into quantization when AWQ is enabled.

## Choosing a format

- **Best overall quality & speed (8-bit, all GPUs)**: `int8_tensorwise` (or `mxfp8` on Blackwell) — pair with `global` `ldlq` + `ptq.actorder: true` (16–32 prompts). Run `main.py plan --profile quality` to automatically keep small/sensitive layers in BF16 at INT8-class speed (especially helpful on AMD R9700, where BF16 beats INT8 on `K=2048` attention layers).
- **Near-INT8 quality, smaller file**: `w6a8_int8` (supports `ptq.actorder: group` to preserve on-the-fly `fit_group`).
- **RTX 50xx (Blackwell) fastest 4-bit**: `nvfp4` (`2.5×–4.3×` GEMM) with `global` `ldlq`, `ptq.actorder: group`, and `options.input_scale: true` (add `options.awq: true` for extra quality on sensitive models).
- **RTX 30xx (Ampere) 4-bit**: `asym_w4a8_int8` with `ptq.actorder: group` for best quality at INT8 speed (`1.35×–1.48×`), or `convrot_w4a4` with `scale: mse` for peak speed (`2.0×–3.0×` native INT4 MMA; use `options.linear_dtype: int8` on sensitive layers or models if W4A4 artifacts appear). Avoid `float8_*`, `mxfp8`, and `nvfp4` on Ampere (all fall back to dequantization and run slower than BF16).
- **AMD RDNA 4 (R9700) 4-bit**: `convrot_w4a4` (`scale: mse`) accelerates wide-N projections (`qkv`, `ffn_up`, up to `1.76×` on MOSS), while `options.linear_dtype: int8` is both higher fidelity and faster on `K=8192` down-projections (`1.57×` on MOSS, beating `asym_w4a8_int8` `1.27×`). Avoid `mxfp8` and `nvfp4` (eager dequant fallback).
- **Exclude sensitive layers**: use `policy: keep` in a rule placed above broader rules (or generate a target-GPU mixed-precision config with `main.py plan`).
