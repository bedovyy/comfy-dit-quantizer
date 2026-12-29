# Formats

A policy name is both the quantizer selector and the `comfy_quant` format string ComfyUI reads at load time.

## Supported policies

| Policy | W/A | Scales | Algorithms | Notes |
|---|---|---|---|---|
| `int8_tensorwise` | 8/8 | `amax`, `mse`, `percentile` | `rtn`, `gptq` family | Rowwise scale + 256-wide ConvRot by default. Fastest and highest-fidelity option on RTX 30xx–50xx. |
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
- **`convrot_w4a4`**: Use `scale: mse` rather than `amax` — it substantially reduces 4-bit error under both `rtn` and `ldlq`/`gptq`. On native-INT4 GPUs (RTX 30xx/40xx, AMD RDNA 3/4), default `options.linear_dtype: int4` quantizes activations to row-wide symmetric INT4 (large quality drop on sensitive layers); set `options.linear_dtype: int8` (or toggle later with `main.py patch --linear-dtype int8`) to run W4A8 with INT8 activations instead.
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

Full 64-sample RTN vs PTQ tables live in [spec_docs/model-benchmarks.md](../spec_docs/model-benchmarks.md) (historical speed and ablation studies in [spec_docs/benchmarks.md](../spec_docs/benchmarks.md)).

## Per-layer micro-benchmark (size, fidelity, latency)

Measured on an RTX 5090 (SM 12.0) using real `anima-turbo-v1.2b` BF16 weights and captured 1024×1024 step-1 activations across three `blocks.10` layers (`self_attn.q_proj` `4096×2048→2048`, `mlp.layer1` `4096×2048→8192`, `mlp.layer2` `4096×8192→2048`; `72.0 MiB` BF16 weights total). All formats use RTN quantization with zero dequantization fallbacks (`float8_e5m2` omitted because `E5M2 × E5M2` matmul is unsupported). Effective `bpw` counts every tensor in `state_dict` (scales and codebooks included); `Output SNR`, `Cosine`, and `Rel RMSE` are averaged across the 3 layers against FP32 matmul, while `CPU` and `GPU` times are summed across the 3 layers:

| Format | Effective bpw | Size vs BF16 | Weight SQNR | Output SNR | Cosine | Rel RMSE | CPU sum | GPU sum | GPU speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bf16` *(reference)* | 16.00 | 100.0% | ∞ | 55.68 dB | 0.999999 | 0.16% | 18.1 µs | 1745.3 µs | 1.00× |
| **`int8_tensorwise`** *(row + convrot)* | 8.01 | 50.1% | **40.50 dB** | **41.30 dB** | **0.999963** | **0.86%** | **140.7 µs** | 734.2 µs | 2.38× |
| `int8_tensorwise` *(plain tensorwise)* | 8.00 | 50.0% | 27.87 dB | 28.33 dB | 0.999042 | 4.15% | 152.1 µs | 699.9 µs | 2.49× |
| **`w6a8_int8`** | 6.51 | 40.7% | 33.63 dB | 36.80 dB | 0.999895 | 1.45% | 168.8 µs | 784.8 µs | 2.22× |
| `w5a8_int8` | 5.51 | 34.4% | 27.85 dB | 31.63 dB | 0.999655 | 2.63% | 166.2 µs | 781.7 µs | 2.23× |
| `mxfp8` | 8.25 | 51.6% | 31.47 dB | 32.99 dB | 0.999749 | 2.25% | 198.6 µs | 777.3 µs | 2.25× |
| `float8_e4m3fn` | 8.00 | 50.0% | 26.24 dB | 29.26 dB | 0.999409 | 3.44% | 152.3 µs | 779.2 µs | 2.24× |
| **`asym_w4a8_int8`** | 4.51 | 28.2% | 22.72 dB | **26.62 dB** | 0.998911 | 4.67% | 168.8 µs | 785.7 µs | 2.22× |
| **`nvfp4`** *(single-call `nvfp4_linear`, static)* | **4.50** | **28.1%** | 20.50 dB | 22.05 dB | 0.996878 | 7.92% | **148.3 µs** | **432.0 µs** | **4.04×** |
| `nvfp4` *(2-stage, static)* | 4.50 | 28.1% | 20.50 dB | 22.05 dB | 0.996878 | 7.92% | 274.6 µs | 470.3 µs | 3.71× |
| **`w3a8_int8`** | **3.51** | **21.9%** | 16.53 dB | 20.46 dB | 0.995548 | 9.49% | 169.2 µs | 786.0 µs | 2.22× |
| `convrot_w4a4` | 4.01 | 25.1% | 16.20 dB | 20.28 dB | 0.995260 | 9.73% | 181.8 µs | 812.9 µs | 2.15× |

Notes:
- All `w3a8`–`w6a8` variants share the INT8 Tensor Core GEMM path (~2.22× GPU speedup), cleanly trading storage size against fidelity (`w6a8_int8` beats `mxfp8` in size, SNR, and dispatch latency).
- On RTX 5090 (SM 12.0), `convrot_w4a4` runs through the INT8 fallback path (native INT4 MMA is used on SM 8.x and AMD RDNA 3/4).
- Numbers above are RTN-only; `ldlq`/`gptq` + `awq` (`pre_quant_scale`) substantially improve 3–4-bit end-to-end quality, and `nvfp4_linear` also fuses `pre_quant_scale` into quantization when AWQ is enabled.

## Choosing a format

- **Best overall quality & speed (8-bit)**: `int8_tensorwise` (or `mxfp8` on Blackwell) — pair with `global` `ldlq` + `ptq.actorder: true` (16–32 prompts).
- **Near-INT8 quality, smaller file**: `w6a8_int8` (supports `ptq.actorder: group` to preserve on-the-fly `fit_group`).
- **Best 4-bit on non-Blackwell GPUs**: `asym_w4a8_int8` with `ptq.actorder: group` (higher quality) or `convrot_w4a4` with `scale: mse` (smallest).
- **Fastest 4-bit on Blackwell (RTX 50xx)**: `nvfp4` with `global` `ldlq`, `ptq.actorder: group` (keeps per-16 `fit_group` active and outperforms both `false` and `gptq`), and `options.input_scale: true` (add `options.awq: true` for extra quality on sensitive models).
- **Exclude sensitive layers**: use `policy: keep` in a rule placed above broader rules.
