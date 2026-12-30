# GPU Hardware Speed & Compatibility Benchmarks

Cross-GPU runtime latency, end-to-end denoising speed, multi-GPU scaling, and cross-vendor compatibility data across NVIDIA (Blackwell, Ampere), AMD (RDNA 4 / ROCm), and Intel (Battlemage / Windows XPU).

All per-layer tables are measured with `tools/bench_formats.py` using the live ComfyUI `MixedPrecisionOps.Linear` path (`--iters 11 --batch 8` pipelined unless noted) so hardware speedups can be compared apples-to-apples and new GPUs (e.g. RTX 3060, RTX 40xx, Arc B70) can be appended cleanly.

For hardware-independent format size/fidelity specs, see [../docs/formats.md](../docs/formats.md). For 64-sample per-model quality trade-offs, see [model-benchmarks.md](model-benchmarks.md). For target-GPU mixed-precision planning (`main.py plan`), see [mixed-precision-benchmarks.md](mixed-precision-benchmarks.md).

---

## 1. End-to-End Denoising Speed Summary

Measured on `anima-turbo` (`1024×1024`, 8 steps, `euler/simple`, `cfg=1.0`, steady-state time per image via `main.py time-inference`):

| Format | Approx. size | RTX 5090 (Blackwell) | RTX 3090 (Ampere) | AMD R9700 (RDNA4, CK-attn) | Intel Arc B580 (Battlemage, XPU†) |
|---|---:|---|---|---|---|
| `bf16` (reference) | 3.90 GiB | 1.00× (0.98 s) | 1.00× (1.96 s) | 1.00× (2.15 s) | 1.00× (2.24 s / 2.15 s CUTE) |
| `int8_tensorwise` | 2.26 GiB | **1.52×** | 1.23× | 1.22× (`plan quality`: 1.23×) | **1.06×** (2.12 s) · **1.08×** (2.00 s CUTE) |
| `w6a8_int8` / `asym_w4a8_int8` | 1.95 / 1.54 GiB | 1.43× / 1.42× | ~1.2× (INT8 GEMM) | ~1.0–1.1× | *< 1× (VRAM saver)* |
| `convrot_w4a4` (`int4` act) | 1.44 GiB | 1.35× *(W4A8 fallback)* | **1.53×** (`1.57×` CK) | 1.16× (`plan speed`: **1.29×**) | *< 1× (VRAM saver)* |
| `convrot_w4a4` (`linear_dtype: int8`) | 1.44 GiB | 1.35× | 1.10× | ~1.18× | *< 1× (faster than `int4` act)* |
| `nvfp4` (`4/6 + sweep` + `input_scale`) | 1.54 GiB | **1.21×** (`1024 cfg=1`) · **1.93×–1.97×** (`cfg=5`) · **2.20×** (`flux-2-klein-4b`) | *dequant fallback (< 1×)* | *dequant fallback (< 1×)* | *unsupported (`NO_SWIZZLE`)* |

† Intel Arc B580 inference uses [ComfyUI-Intel-Arc-XPU](https://github.com/wildersa/ComfyUI-Intel-Arc-XPU) (`omni_xpu_kernel` + `comfy-kitchen-xpu` + `comfy-aimdo-xpu`, `torch 2.13.0+xpu`). Stock ComfyUI disables XPU INT8 compute (`supports_int8_compute() -> False`) and runs `int8_tensorwise` via BF16 dequantization at `0.65×` (`3.77 s` vs `2.45 s` BF16; `3.55 s` vs `2.23 s` with `--enable-triton-backend`).

---

## 2. Cross-GPU DiT Linear Speedup Summary (`tools/bench_formats.py`, pipelined `11 × 8`)

### Headline comparison (`anima_1024` 28 blocks / `moss_cfg` 42 blocks at 1024 px CFG=2, speedup vs. BF16)

| GPU (Architecture) | `fp8+ins` | `mxfp8` | `int8_convrot` | `w6a8` / `w4a8` | `convrot_w4a4` (`int4`) | `convrot_w4a4` (`int8`) | `nvfp4` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **RTX 5090** (Blackwell, SM 12.0) | 1.86× / 2.48× | 1.74× / 2.31× | 2.04× / 2.66× | 1.91× / 2.43× | 1.71× / 2.34× *(W4A8)* | 1.71× / 2.33× | **2.46× / 4.17×** |
| **RTX 3090** (Ampere, SM 8.6) | 0.74× / 0.96× | 0.47× / 0.80× | 1.45× / 1.41× | 1.40× / 1.45× | **2.04× / 2.75×** | 1.10× / 1.55× | 0.72× / 0.91× |
| **AMD R9700** (RDNA4, ROCm 10.2) | 1.06× / 1.39× | 0.27× / 0.60× | 0.93×* / 1.61× | 0.81× / 1.27× | 0.85×* / **1.76×** | 0.86×* / 1.57× | 0.13× / 0.30× |
| **Intel Arc B580** (Battlemage, XPU†) | 0.67× / 0.42× | *ERR* | 0.95×* / **1.42×** (`1.21× / 1.59×` plain) | 0.18× / 0.38× · 0.20× / 0.43× | 0.20× / 0.35× | 0.35× / 0.50× | *ERR* |

\* On R9700 `anima_1024`, small attention shapes (`4096×2048→2048`, `cross_kv`) are faster in BF16; mixing BF16 attention with INT8/W4A4 MLP via `main.py plan` beats every uniform format (`1.13×` GEMM on `anima_1024`, `1.86×` on `moss_cfg`). On Intel Arc B580 `anima_1024`, `int8_convrot` is `0.95×` in isolated GEMMs (`cross_kv` and `mlp_dn` slightly favor BF16 while `mlp_up` is `1.46×` faster), yet beats BF16 end-to-end (`1.06×–1.08×`) thanks to fused FFN/QKV activation rotation.

### Full 4-workload weighted DiT linear step totals (`ms/step`, speedup vs. BF16)

| Model workload | GPU | `bf16` | `fp8+ins` | `mxfp8` | `int8_rot` | `int8_pln` | `w6a8` | `w4a8` | `w4a4(i4)` | `w4a4(i8)` | `nvfp4` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `anima_1024_28blk` | **RTX 5090** | 70.3 (`1.00×`) | 37.9 (`1.86×`) | 40.5 (`1.74×`) | 34.5 (`2.04×`) | 32.6 (`2.16×`) | 36.8 (`1.91×`) | 39.8 (`1.77×`) | 41.2 (`1.71×`) | 41.2 (`1.71×`) | **28.6 (`2.46×`)** |
| `anima_1024_28blk` | **RTX 3090** | 139.8 (`1.00×`) | 188.4 (`0.74×`) | 297.9 (`0.47×`) | 96.7 (`1.45×`) | 103.5 (`1.35×`) | 99.7 (`1.40×`) | 103.8 (`1.35×`) | **68.7 (`2.04×`)** | 126.5 (`1.10×`) | 193.5 (`0.72×`) |
| `anima_1024_28blk` | **AMD R9700** | 113.2 (`1.00×`) | 106.3 (`1.06×`) | 421.0 (`0.27×`) | 121.2 (`0.93×`) | **101.3 (`1.12×`)** | 140.1 (`0.81×`) | 140.3 (`0.81×`) | 132.4 (`0.85×`) | 131.1 (`0.86×`) | 872.4 (`0.13×`) |
| `anima_1024_28blk` | **Intel Arc B580** | 139.2 (`1.00×`) | 208.6 (`0.67×`) | *ERR* | 147.0 (`0.95×`) | **114.9 (`1.21×`)** | 753.9 (`0.18×`) | 683.8 (`0.20×`) | 699.1 (`0.20×`) | 400.2 (`0.35×`) | *ERR* |
| `anima_1536_28blk` | **RTX 5090** | 151.9 (`1.00×`) | 76.1 (`2.00×`) | 78.2 (`1.94×`) | 75.6 (`2.01×`) | 72.6 (`2.09×`) | 77.6 (`1.96×`) | 77.4 (`1.96×`) | 95.0 (`1.60×`) | 94.7 (`1.60×`) | **44.5 (`3.41×`)** |
| `anima_1536_28blk` | **RTX 3090** | 323.8 (`1.00×`) | 396.5 (`0.82×`) | 561.4 (`0.58×`) | 235.8 (`1.37×`) | 231.5 (`1.40×`) | 237.6 (`1.36×`) | 234.3 (`1.38×`) | **141.1 (`2.29×`)** | 269.2 (`1.20×`) | 422.9 (`0.77×`) |
| `anima_1536_28blk` | **AMD R9700** | 271.2 (`1.00×`) | 239.7 (`1.13×`) | 889.6 (`0.30×`) | 260.6 (`1.04×`) | **223.4 (`1.21×`)** | 306.8 (`0.88×`) | 307.5 (`0.88×`) | 293.8 (`0.92×`) | 263.5 (`1.03×`) | 2138.8 (`0.13×`) |
| `anima_1536_28blk` | **Intel Arc B580** | 294.0 (`1.00×`) | 741.7 (`0.40×`) | *ERR* | 298.2 (`0.99×`) | **230.9 (`1.27×`)** | 1115.9 (`0.26×`) | 1036.4 (`0.28×`) | 1481.6 (`0.20×`) | 805.8 (`0.36×`) | *ERR* |
| `moss_b1_42blk` | **RTX 5090** | 221.0 (`1.00×`) | 84.9 (`2.60×`) | 90.4 (`2.44×`) | 81.0 (`2.73×`) | 77.4 (`2.86×`) | 87.3 (`2.53×`) | 91.0 (`2.43×`) | 95.3 (`2.32×`) | 95.7 (`2.31×`) | **50.9 (`4.34×`)** |
| `moss_b1_42blk` | **RTX 3090** | 420.5 (`1.00×`) | 444.2 (`0.95×`) | 602.0 (`0.70×`) | 274.5 (`1.53×`) | 269.2 (`1.56×`) | 287.0 (`1.47×`) | 284.5 (`1.48×`) | **140.6 (`2.99×`)** | 277.9 (`1.51×`) | 473.4 (`0.89×`) |
| `moss_b1_42blk` | **AMD R9700** | 418.3 (`1.00×`) | 299.6 (`1.40×`) | 717.0 (`0.58×`) | 262.0 (`1.60×`) | 258.3 (`1.62×`) | 335.0 (`1.25×`) | 333.6 (`1.25×`) | **239.5 (`1.75×`)** | 272.2 (`1.54×`) | 1364.5 (`0.31×`) |
| `moss_b1_42blk` | **Intel Arc B580** | 388.0 (`1.00×`) | 771.2 (`0.50×`) | *ERR* | 287.6 (`1.35×`) | **260.0 (`1.49×`)** | 1625.8 (`0.24×`) | 1466.0 (`0.26×`) | 1226.3 (`0.32×`) | 885.1 (`0.44×`) | *ERR* |
| `moss_cfg_42blk` | **RTX 5090** | 432.3 (`1.00×`) | 174.0 (`2.48×`) | 187.5 (`2.31×`) | 162.8 (`2.66×`) | 161.1 (`2.68×`) | 178.1 (`2.43×`) | 180.8 (`2.39×`) | 185.1 (`2.34×`) | 186.0 (`2.33×`) | **103.7 (`4.17×`)** |
| `moss_cfg_42blk` | **RTX 3090** | 862.2 (`1.00×`) | 895.1 (`0.96×`) | 1075.8 (`0.80×`) | 611.8 (`1.41×`) | 577.2 (`1.49×`) | 605.8 (`1.42×`) | 596.0 (`1.45×`) | **313.6 (`2.75×`)** | 557.2 (`1.55×`) | 952.2 (`0.91×`) |
| `moss_cfg_42blk` | **AMD R9700** | 841.6 (`1.00×`) | 606.4 (`1.39×`) | 1407.7 (`0.60×`) | 523.7 (`1.61×`) | 514.9 (`1.63×`) | 663.4 (`1.27×`) | 663.9 (`1.27×`) | **477.6 (`1.76×`)** | 534.2 (`1.57×`) | 2763.6 (`0.30×`) |
| `moss_cfg_42blk` | **Intel Arc B580** | 804.7 (`1.00×`) | 1902.5 (`0.42×`) | *ERR* | 565.0 (`1.42×`) | **504.9 (`1.59×`)** | 2091.2 (`0.38×`) | 1873.0 (`0.43×`) | 2281.3 (`0.35×`) | 1607.1 (`0.50×`) | *ERR* |

- **Why pipelined (`--batch 8`)**: single-call `synchronize()` (`--batch 1`) drains the GPU queue after every iteration and injects `+0.5–0.7 ms` of host-launch bubbles into multi-kernel quantized linears on slower hosts (e.g., on RTX 3090 `anima_1536_attn` `int8_convrot` appeared to be `1.188 ms` single-sync vs. `0.589 ms` pipelined; on RTX 5090 `anima_1024_mlp_dn` `nvfp4` dropped `0.358 → 0.201 ms`).

---

## 3. 3-Layer Micro-Benchmark GPU Latency & Cross-GPU W4A4/W4A8 Fidelity Parity

Evaluated on the **bit-identical** three `blocks.10` layers of `anima-turbo-v1.2b.safetensors` (`self_attn.q_proj` `4096×2048→2048`, `mlp.layer1` `4096×2048→8192`, `mlp.layer2` `4096×8192→2048`; `72.0 MiB` BF16 weights total, captured step-1 1024×1024 BF16 activations, RTN quantization) against FP32 `F.linear`. GPU times are pipelined 3-layer sums (`batch=8`).

| Format (RTN) | `bpw` | W SQNR | **RTX 5090** OutSNR / Cos / RelRMSE (`GPU µs`) | **RTX 3090** OutSNR / Cos / RelRMSE (`GPU µs`) | **AMD R9700** OutSNR / Cos / RelRMSE (`GPU µs`) |
|---|---:|---:|---|---|---|
| `bf16` *(ref)* | 16.00 | ∞ | `55.68 dB` / `0.999999` / `0.16%` (`1578 µs`, `1.00×`) | `55.68 dB` / `0.999999` / `0.16%` (`3151 µs`, `1.00×`) | `55.68 dB` / `0.999999` / `0.16%` (`2810 µs`, `1.00×`) |
| `int8_tensorwise` *(row+convrot)* | 8.01 | `40.50 dB`† | `41.42 dB` / `0.999964` / `0.85%` (`654 µs`, `2.41×`) | `41.42 dB` / `0.999964` / `0.85%` (`1971 µs`, `1.60×`) | `42.23 dB` / `0.999970` / `0.78%` (`2180 µs`, `1.29×`) |
| `int8_tensorwise` *(row, plain)* | 8.01 | `38.89 dB`† | `31.72 dB` / `0.999503` / `2.87%` (`628 µs`, `2.51×`) | `31.72 dB` / `0.999503` / `2.87%` (`1907 µs`, `1.65×`) | `31.82 dB` / `0.999506` / `2.85%` (`2010 µs`, `1.40×`) |
| `w6a8_int8` | 6.51 | `33.63 dB` | `36.91 dB` / `0.999898` / `1.43%` (`705 µs`, `2.24×`) | `36.91 dB` / `0.999898` / `1.43%` (`2011 µs`, `1.57×`) | `37.04 dB` / `0.999901` / `1.41%` (`2719 µs`, `1.03×`) |
| `mxfp8` | 8.25 | `31.47 dB` | `33.20 dB` / `0.999758` / `2.20%` (`706 µs`, `2.24×`) | `33.20 dB` / `0.999758` / `2.20%` (`5582 µs`, *`0.56×`*) | `33.20 dB` / `0.999758` / `2.20%` (`8681 µs`, *`0.32×`*) |
| `float8_e4m3fn` (`scale: amax`) | 8.00 | `31.52 dB` | `33.18 dB` / `0.999756` / `2.20%` (`721 µs`, `2.19×`) | `33.18 dB` / `0.999756` / `2.20%` (`3778 µs`, *`0.83×`*) | `33.18 dB` / `0.999756` / `2.20%` (`2293 µs`, `1.23×`) |
| `w5a8_int8` | 5.51 | `27.85 dB` | `31.72 dB` / `0.999663` / `2.60%` (`704 µs`, `2.24×`) | `31.72 dB` / `0.999663` / `2.60%` (`2087 µs`, `1.51×`) | `31.76 dB` / `0.999666` / `2.58%` (`2924 µs`, `0.96×`) |
| `asym_w4a8_int8` | 4.51 | `22.72 dB` | `26.71 dB` / `0.998934` / `4.63%` (`705 µs`, `2.24×`) | `26.71 dB` / `0.998934` / `4.63%` (`2102 µs`, `1.50×`) | `26.72 dB` / `0.998937` / `4.62%` (`2798 µs`, `1.00×`) |
| `nvfp4` *(4/6 + sweep + `input_scale`)* | 4.50 | `21.79 dB` | `22.70 dB` / `0.997298` / `7.35%` (**`519 µs`, `3.04×`**) | `22.69 dB` / `0.997296` / `7.35%` (`3973 µs`, *`0.79×`*) | `22.69 dB` / `0.997296` / `7.35%` (`18207 µs`, *`0.15×`*) |
| **`convrot_w4a4`** *(`mse`, `linear_dtype: int8`)* | 4.01 | `19.28 dB` | **`22.60 dB`** / `0.997133` / `7.50%` (`741 µs`, `2.13×`) | **`22.60 dB`** / `0.997133` / `7.50%` (`2358 µs`, `1.34×`) | **`22.61 dB`** / `0.997136` / `7.50%` (`2507 µs`, `1.12×`) |
| **`convrot_w4a4`** *(`mse`, `linear_dtype: int4`)* | 4.01 | `19.28 dB` | `22.60 dB` *(W4A8 fallback)* (`741 µs`, `2.13×`) | **`18.40 dB`** / `0.992572` / `12.10%` (**`1173 µs`, `2.69×`**) | **`18.40 dB`** / `0.992582` / `12.09%` (`2603 µs`, `1.08×`) |
| `convrot_w4a4` *(`amax`, `linear_dtype: int8`)* | 4.01 | `16.20 dB` | `20.34 dB` / `0.995319` / `9.66%` (`736 µs`, `2.14×`) | `20.34 dB` / `0.995319` / `9.66%` (`2292 µs`, `1.37×`) | `20.37 dB` / `0.995357` / `9.63%` (`2428 µs`, `1.16×`) |
| `convrot_w4a4` *(`amax`, `linear_dtype: int4`)* | 4.01 | `16.20 dB` | `20.34 dB` *(W4A8 fallback)* (`738 µs`, `2.14×`) | `17.33 dB` / `0.990717` / `13.65%` (`1267 µs`, `2.49×`) | `17.34 dB` / `0.990762` / `13.64%` (`2584 µs`, `1.09×`) |
| `w3a8_int8` | 3.51 | `16.53 dB` | `20.54 dB` / `0.995644` / `9.40%` (`737 µs`, `2.14×`) | `20.54 dB` / `0.995644` / `9.40%` (`2139 µs`, `1.47×`) | `20.55 dB` / `0.995647` / `9.40%` (`2883 µs`, `0.97×`) |

† On AMD R9700 HIP, `quantize_int8_convrot_weight` uses BF16-rounded intermediate rotated rows (`41.07 dB` / `39.27 dB` W SQNR vs. CUDA `40.50 dB` / `38.89 dB`).

- **Parity confirmed**: setting `options.linear_dtype: int8` in `comfy_quant` reproduces Blackwell's W4A8 accuracy **bit-for-bit on RTX 3090** (`22.60 vs 22.60 dB` `mse`, `20.34 vs 20.34 dB` `amax`) and **within `0.01–0.03 dB` on AMD R9700** (`22.61 dB` `mse`, `20.37 dB` `amax`).
- **True W4A4 cost**: native INT4 activations (`linear_dtype: int4`) match identically between RTX 3090 and AMD R9700 (`18.40 dB` `mse`, `17.33–17.34 dB` `amax`), costing **`-4.20 dB`** (`scale: mse`, Rel RMSE `7.50% → 12.10%`) / **`-3.01 dB`** (`scale: amax`, `9.66% → 13.65%`) vs. W4A8.

---

## 4. Per-GPU Detailed Pipelined Tables & Platform Notes

### 4.1 NVIDIA RTX 5090 (Blackwell, SM 12.0)

- **Environment** (`2026-12-30`, commit `4ec6a81`): `PyTorch 2.15.0+cu132` (`CUDA 13.2`), `comfy_kitchen` `cuda` backend, `fast_matmul: nvfp4=True, mxfp8=True`.
- **Takeaway**: `nvfp4` reaches `2.46×–4.34×`, `int8_convrot` reaches `2.01×–2.73×`, and `convrot_w4a4` runs identically under `linear_dtype: int4` and `int8` (`41.2 vs 41.2 ms`, `185.1 vs 186.0 ms`) because Blackwell lacks native INT4 Tensor Cores and always executes the W4A8 INT8 path.

| Shape (`M × K → N`) | `bf16` | `fp8` | `fp8+ins` | `mxfp8` | `int8_rot` | `int8_pln` | `w6a8` | `w5a8` | `w4a8` | `w3a8` | `w4a4(i4)` | `w4a4(i8)` | `nvfp4` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `anima_1024_attn` (`4096×2048→2048`) | 0.180 | 0.091 | 0.090 | 0.103 | 0.082 | **0.078** | 0.086 | 0.143 | 0.103 | 0.092 | 0.108 | 0.108 | 0.082 |
| `anima_1024_cross_kv512` (`512×1024→2048`) | **0.017** | 0.079 | 0.075 | 0.105 | 0.071 | 0.067 | 0.084 | 0.085 | 0.086 | 0.086 | 0.088 | 0.086 | 0.086 |
| `anima_1024_cross_kv77` (`77×1024→2048`) | **0.017** | 0.089 | 0.085 | 0.111 | 0.072 | 0.069 | 0.071 | 0.071 | 0.073 | 0.073 | 0.088 | 0.087 | 0.097 |
| `anima_1024_mlp_up` (`4096×2048→8192`) | 0.677 | 0.291 | 0.290 | 0.289 | 0.281 | 0.262 | 0.294 | 0.293 | 0.294 | 0.294 | 0.284 | 0.284 | **0.153** |
| `anima_1024_mlp_dn` (`4096×8192→2048`) | 0.720 | 0.386 | 0.373 | 0.332 | 0.316 | 0.303 | 0.335 | 0.340 | 0.336 | 0.335 | 0.363 | 0.368 | **0.201** |
| `anima_adaln_m1` (`1×256→6144`) | **0.015** | 0.084 | 0.079 | 0.109 | 0.062 | 0.065 | 0.059 | 0.059 | 0.060 | 0.061 | 0.068 | 0.064 | 0.095 |
| `anima_1536_attn` (`9216×2048→2048`) | 0.369 | 0.184 | 0.183 | 0.172 | 0.187 | 0.185 | 0.192 | 0.192 | 0.193 | 0.193 | 0.280 | 0.280 | **0.096** |
| `anima_1536_mlp_up` (`9216×2048→8192`) | 1.412 | 0.612 | 0.608 | 0.732 | 0.643 | 0.606 | 0.652 | 0.631 | 0.636 | 0.646 | 0.624 | 0.616 | **0.396** |
| `anima_1536_mlp_dn` (`9216×8192→2048`) | 1.764 | 0.847 | 0.864 | 0.820 | 0.793 | 0.745 | 0.799 | 0.792 | 0.800 | 0.803 | 0.915 | 0.917 | **0.444** |
| `moss_b1_qkv` (`4352×3072→9216`) | 1.321 | 0.513 | 0.490 | 0.531 | 0.481 | 0.468 | 0.535 | 0.548 | 0.536 | 0.537 | 0.535 | 0.538 | **0.293** |
| `moss_b1_o` (`4352×3072→3072`) | 0.410 | 0.204 | 0.199 | 0.186 | 0.182 | 0.170 | 0.187 | 0.190 | 0.191 | 0.192 | 0.241 | 0.243 | **0.101** |
| `moss_b1_up` (`4352×3072→16384`) | 2.295 | 0.802 | 0.799 | 0.924 | 0.770 | 0.764 | 0.864 | 0.898 | 0.942 | 0.954 | 0.923 | 0.927 | **0.535** |
| `moss_b1_dn` (`4352×8192→3072`) | 1.236 | 0.559 | 0.531 | 0.511 | 0.495 | 0.440 | 0.493 | 0.498 | 0.497 | 0.505 | 0.571 | 0.569 | **0.283** |
| `moss_cfg_qkv` (`8704×3072→9216`) | 2.552 | 1.000 | 1.005 | 1.126 | 0.979 | 0.970 | 1.052 | 1.049 | 1.060 | 1.060 | 1.051 | 1.056 | **0.616** |
| `moss_cfg_o` (`8704×3072→3072`) | 0.855 | 0.383 | 0.367 | 0.396 | 0.371 | 0.367 | 0.391 | 0.382 | 0.383 | 0.388 | 0.497 | 0.497 | **0.229** |
| `moss_cfg_up` (`8704×3072→16384`) | 4.577 | 1.657 | 1.627 | 1.853 | 1.542 | 1.536 | 1.783 | 1.862 | 1.846 | 1.856 | 1.782 | 1.793 | **1.039** |
| `moss_cfg_dn` (`8704×8192→3072`) | 2.309 | 1.140 | 1.145 | 1.090 | 0.984 | 0.961 | 1.014 | 1.009 | 1.016 | 1.025 | 1.076 | 1.081 | **0.585** |

---

### 4.2 NVIDIA RTX 3090 (Ampere, SM 8.6)

- **Environment** (`2026-12-30`, commit `4ec6a81`): `AI-45` (`AMD Ryzen 7 5700X`, `125 GiB` RAM, `4× RTX 3090 24 GiB`), `PyTorch 2.16.0+cu132` (`CUDA 13.2`), `Triton 3.9.0`, ComfyUI `b1236404b`, `fast_matmul: nvfp4=False, mxfp8=False`.
- **Takeaway**: native INT4 Tensor Cores make `convrot_w4a4` (`linear_dtype: int4`) the fastest format on **every major DiT layer** (`2.04×–2.99×` vs. BF16, nearly 2× faster than INT8); only tiny `cross_kv` / `adaln_m1` favor BF16. All FP8/MXFP8/NVFP4 formats lack hardware MMA and fall back to dequantization (`0.47×–0.96×`). `int8_tensorwise`, `w6a8_int8`, and `asym_w4a8_int8` cluster tightly at `1.35×–1.53×`, while `convrot_w4a4` with `linear_dtype: int8` runs at `1.51×–1.55×` on MOSS (`1.10×–1.20×` on Anima).
- **SM 8.6 PTQ compatibility (`15/15` passed)**: `triton_fp8_supported(cuda:0) == False` cleanly skips Triton `tl.float8e4nv` kernels and falls back to PyTorch for `float8_e4m3fn` (`ldlq`/`gptq`), `float8_e5m2` (`ldlq`), and `mxfp8` (`ldlq`) with zero compilation crashes; `asym_w4a8_int8` (uses binary-search Triton `w4a8_fit` on SM 8.6), `w6a8`/`w5a8`/`w3a8`, `nvfp4`, `int8_tensorwise`, and `convrot_w4a4` (`int4`/`int8`) all pass cleanly.

| Shape (`M × K → N`) | `bf16` | `fp8` | `fp8+ins` | `mxfp8` | `int8_rot` | `int8_pln` | `w6a8` | `w5a8` | `w4a8` | `w3a8` | `w4a4(i4)` | `w4a4(i8)` | `nvfp4` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `anima_1024_attn` (`4096×2048→2048`) | 0.333 | 0.446 | 0.472 | 0.785 | 0.220 | 0.266 | 0.221 | 0.225 | 0.254 | 0.280 | **0.175** | 0.357 | 0.437 |
| `anima_1024_cross_kv512` (`512×1024→2048`) | **0.042** | 0.279 | 0.271 | 0.521 | 0.121 | 0.114 | 0.132 | 0.131 | 0.135 | 0.135 | 0.124 | 0.152 | 0.350 |
| `anima_1024_cross_kv77` (`77×1024→2048`) | **0.037** | 0.276 | 0.268 | 0.525 | 0.122 | 0.116 | 0.112 | 0.112 | 0.113 | 0.113 | 0.123 | 0.153 | 0.357 |
| `anima_1024_mlp_up` (`4096×2048→8192`) | 1.415 | 1.500 | 1.517 | 2.016 | 0.844 | 0.933 | 0.900 | 0.859 | 0.874 | 0.887 | **0.484** | 0.907 | 1.600 |
| `anima_1024_mlp_dn` (`4096×8192→2048`) | 1.497 | 1.849 | 1.838 | 2.872 | 1.044 | 0.938 | 1.070 | 1.032 | 1.041 | 1.069 | **0.670** | 1.164 | 1.988 |
| `anima_adaln_m1` (`1×256→6144`) | **0.038** | 0.276 | 0.270 | 0.523 | 0.107 | 0.109 | 0.091 | 0.091 | 0.094 | 0.095 | 0.122 | 0.112 | 0.354 |
| `anima_1536_attn` (`9216×2048→2048`) | 0.843 | 1.066 | 1.047 | 1.551 | 0.589 | 0.605 | 0.611 | 0.619 | 0.584 | 0.619 | **0.345** | 0.773 | 1.130 |
| `anima_1536_mlp_up` (`9216×2048→8192`) | 3.213 | 3.387 | 3.419 | 3.974 | 2.417 | 2.204 | 2.290 | 2.302 | 2.319 | 2.321 | **1.209** | 2.208 | 3.460 |
| `anima_1536_mlp_dn` (`9216×8192→2048`) | 3.209 | 3.936 | 3.915 | 5.728 | 2.228 | 2.208 | 2.263 | 2.313 | 2.279 | 2.326 | **1.514** | 2.460 | 4.165 |
| `moss_b1_qkv` (`4352×3072→9216`) | 2.667 | 2.561 | 2.595 | 3.383 | 1.639 | 1.566 | 1.623 | 1.601 | 1.615 | 1.640 | **0.801** | 1.644 | 2.774 |
| `moss_b1_o` (`4352×3072→3072`) | 0.737 | 0.964 | 0.944 | 1.435 | 0.505 | 0.509 | 0.552 | 0.531 | 0.544 | 0.561 | **0.307** | 0.680 | 1.026 |
| `moss_b1_up` (`4352×3072→16384`) | 4.453 | 4.659 | 4.571 | 5.784 | 2.727 | 2.695 | 2.982 | 2.838 | 2.937 | 2.840 | **1.391** | 2.706 | 4.808 |
| `moss_b1_dn` (`4352×8192→3072`) | 2.155 | 2.462 | 2.467 | 3.729 | 1.665 | 1.639 | 1.677 | 1.629 | 1.677 | 1.675 | **0.849** | 1.586 | 2.665 |
| `moss_cfg_qkv` (`8704×3072→9216`) | 5.093 | 5.067 | 5.295 | 6.054 | 3.870 | 3.456 | 3.562 | 3.624 | 3.551 | 3.593 | **1.855** | 3.237 | 5.553 |
| `moss_cfg_o` (`8704×3072→3072`) | 1.700 | 1.886 | 1.922 | 2.581 | 1.244 | 1.098 | 1.171 | 1.152 | 1.177 | 1.161 | **0.693** | 1.397 | 2.000 |
| `moss_cfg_up` (`8704×3072→16384`) | 9.322 | 8.959 | 9.073 | 10.178 | 6.198 | 6.206 | 6.577 | 6.253 | 6.332 | 6.559 | **3.110** | 5.472 | 9.514 |
| `moss_cfg_dn` (`8704×8192→3072`) | 4.414 | 4.863 | 5.023 | 6.801 | 3.253 | 2.983 | 3.114 | 3.134 | 3.130 | 3.097 | **1.808** | 3.161 | 5.605 |

#### RTX 3090 End-to-End ComfyUI Speed (`anima-turbo-v1.0`, RTN, 8 steps, `cfg=1.0`)

| Model (RTN, `anima-turbo-v1.0`) | 1024 SDPA | 1024 CK | 1536 SDPA | 1536 CK | 8-sample Final SNR / PSNR / MS-SSIM |
|---|---:|---:|---:|---:|---|
| `bf16` (ref) | 1.96 s (`1.00×`) | 1.90 s (`1.00×`) | 5.06 s (`1.00×`) | 4.70 s (`1.00×`) | ref |
| `all_int8` (`280 int8`) | 1.60 s (`1.23×`) | 1.55 s (`1.22×`) | 4.23 s (`1.19×`) | 3.93 s (`1.19×`) | `15.68 dB` / `22.12` / `0.9103` |
| `plan quality` (`84 bf16, 196 int8`) | 1.64 s (`1.19×`) | 1.59 s (`1.19×`) | 4.38 s (`1.16×`) | 4.05 s (`1.16×`) | `15.59 dB` / `22.08` / `0.8945` |
| `plan speed` (`56 bf16, 26 int8, 198 w4a4`) | **1.32 s (`1.48×`)** | **1.27 s (`1.49×`)** | **3.69 s (`1.37×`)** | **3.29 s (`1.43×`)** | `4.64 dB` / `13.31` / `0.5145` |
| `all_w4a4` (`280 w4a4`, `linear_dtype: int4`) | **1.28 s (`1.53×`)** | **1.21 s (`1.57×`)** | **3.60 s (`1.41×`)** | **3.18 s (`1.48×`)** | `4.46 dB` / `13.16` / `0.5034` (`var_rat 0.67`) |
| `all_w4a4_i8` (`280 w4a4`, `linear_dtype: int8`) | 1.78 s (`1.10×`) | 1.71 s (`1.11×`) | 4.66 s (`1.09×`) | 4.27 s (`1.10×`) | `4.50 dB` / `12.93` / `0.5142` (`var_rat 0.86`) |

---

### 4.3 AMD Radeon AI PRO R9700 (RDNA4, ROCm 10.2)

- **Environment** (`2026-12-30`, commit `4ec6a81`): `AI-12` (`AMD Ryzen 7 5700X3D`, `121 GiB` RAM, `4× R9700 32 GiB`), `PyTorch 2.15.0+rocm10.2.0` (`HIP 7.17.26434`), `comfy_kitchen` `hip` backend, `fast_matmul: nvfp4=False, mxfp8=False`.
- **Takeaway**: ROCm 10.2 cut BF16 `mlp_dn` latency in half vs. ROCm 7.14 (`2.779 → 1.254 ms`), making `anima_1024` uniform `int8_convrot` (`121.2 ms`) slower than BF16 (`113.2 ms`) and raising the benefit of `main.py plan`'s free-speed BF16 promotion (`99.9 ms`, `1.13×`). Native HIP INT4 WMMA (`convrot_w4a4`) accelerates wide-N projections (`qkv`, `ffn_up`, up to `1.76×` on MOSS), while **`convrot_w4a4` with `linear_dtype: int8`** reaches `98%` of `int8_convrot` speed (`534.2 vs 523.7 ms`, `1.57×`) — **24% faster than `asym_w4a8_int8` (`663.9 ms`)** and **12–34% faster than `w4a4(i4)` on `K=8192` down-projections**.

| Shape (`M × K → N`) | `bf16` | `fp8` | `fp8+ins` | `mxfp8` | `int8_rot` | `int8_pln` | `w6a8` | `w5a8` | `w4a8` | `w3a8` | `w4a4(i4)` | `w4a4(i8)` | `nvfp4` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `anima_1024_attn` (`4096×2048→2048`) | 0.266 | 0.242 | **0.232** | 1.178 | 0.344 | 0.243 | 0.384 | 0.373 | 0.385 | 0.407 | 0.381 | 0.384 | 2.399 |
| `anima_1024_cross_kv512` (`512×1024→2048`) | **0.062** | 0.211 | 0.197 | 0.506 | 0.164 | 0.149 | 0.156 | 0.157 | 0.160 | 0.161 | 0.126 | 0.174 | 0.695 |
| `anima_1024_cross_kv77` (`77×1024→2048`) | **0.063** | 0.207 | 0.197 | 0.566 | 0.165 | 0.149 | 0.157 | 0.157 | 0.160 | 0.162 | 0.125 | 0.173 | 0.746 |
| `anima_1024_mlp_up` (`4096×2048→8192`) | 1.070 | 0.999 | 0.993 | 2.129 | 0.914 | 0.840 | 1.198 | 1.195 | 1.202 | 1.190 | **0.826** | 0.963 | 3.339 |
| `anima_1024_mlp_dn` (`4096×8192→2048`) | 1.254 | 1.030 | **1.020** | 4.827 | 1.022 | 1.024 | 1.187 | 1.183 | 1.176 | 1.175 | 1.369 | 1.066 | 12.036 |
| `anima_adaln_m1` (`1×256→6144`) | **0.064** | 0.203 | 0.191 | 0.562 | 0.150 | 0.135 | 0.146 | 0.145 | 0.149 | 0.149 | 0.123 | 0.156 | 0.732 |
| `anima_1536_attn` (`9216×2048→2048`) | 0.632 | **0.550** | 0.604 | 2.626 | 0.786 | 0.598 | 0.909 | 0.914 | 0.912 | 0.909 | 0.906 | 0.791 | 6.555 |
| `anima_1536_mlp_up` (`9216×2048→8192`) | 2.977 | 2.305 | 2.288 | 4.542 | 2.080 | 1.932 | 2.636 | 2.632 | 2.639 | 2.636 | **1.839** | 2.102 | 8.444 |
| `anima_1536_mlp_dn` (`9216×8192→2048`) | 2.794 | 2.295 | 2.256 | 10.464 | 2.180 | **2.160** | 2.552 | 2.542 | 2.551 | 2.535 | 2.966 | 2.215 | 27.219 |
| `moss_b1_qkv` (`4352×3072→9216`) | 2.531 | 1.806 | 1.785 | 3.646 | 1.524 | 1.484 | 2.001 | 1.986 | 1.993 | 1.994 | **1.293** | 1.573 | 6.178 |
| `moss_b1_o` (`4352×3072→3072`) | 0.790 | 0.619 | 0.613 | 2.098 | 0.571 | **0.563** | 0.732 | 0.716 | 0.733 | 0.736 | 0.674 | 0.605 | 4.695 |
| `moss_b1_up` (`4352×3072→16384`) | 4.555 | 3.177 | 3.173 | 5.460 | 2.649 | 2.631 | 3.470 | 3.459 | 3.470 | 3.461 | **2.036** | 2.758 | 8.029 |
| `moss_b1_dn` (`4352×8192→3072`) | 2.084 | 1.583 | 1.563 | 5.866 | 1.494 | **1.472** | 1.773 | 1.753 | 1.746 | 1.742 | 1.700 | 1.545 | 13.587 |
| `moss_cfg_qkv` (`8704×3072→9216`) | 5.123 | 3.623 | 3.603 | 7.173 | 3.025 | 2.975 | 3.931 | 3.927 | 3.940 | 3.935 | **2.586** | 3.077 | 12.721 |
| `moss_cfg_o` (`8704×3072→3072`) | 1.637 | 1.309 | 1.291 | 4.133 | 1.200 | **1.123** | 1.498 | 1.493 | 1.489 | 1.491 | 1.374 | 1.206 | 9.799 |
| `moss_cfg_up` (`8704×3072→16384`) | 9.212 | 6.441 | 6.419 | 10.959 | 5.336 | 5.287 | 6.937 | 6.922 | 6.945 | 6.927 | **4.106** | 5.479 | 16.296 |
| `moss_cfg_dn` (`8704×8192→3072`) | 4.067 | 3.164 | 3.125 | 11.252 | 2.908 | **2.875** | 3.429 | 3.419 | 3.433 | 3.407 | 3.305 | 2.957 | 26.985 |

---

### 4.4 Intel Arc B580 (Battlemage Xe2, Windows XPU)

- **Environment** (`2026-12-31`): `Intel(R) Arc(TM) B580 Graphics` (`device_id=0xE20B`, `11,946 MiB` VRAM, 20 Xe-cores / 160 EUs, Windows 11 over OCuLink PCIe 3.0 ×4, Intel driver `32.0.101.9261` / Level Zero `1.18.40674+3`).
- **Three stacks evaluated**:
  1. **Stock ComfyUI (`eager`)**: `torch 2.14.1+xpu`, `comfy-kitchen 0.2.45`, `comfy-aimdo 0.6.2` (inactive on XPU). `supports_int8_compute()` returns `False` on `is_intel_xpu()`, forcing all quantized ops into BF16 dequantization during inference, while direct `comfy_kitchen` calls hit `eager` (`weight.T.contiguous()` copy + unfused quant/dequant every forward, even though raw `torch._int_mm` on B580 is `1.40×` faster than BF16: `0.921 ms` vs `1.285 ms` on `4096×2048→8192`).
  2. **Stock ComfyUI + Windows Triton (`--enable-triton-backend`)**: VS 2022 BuildTools `vcvarsall.bat x64` + Level Zero SDK `1.28.2` + `SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=1` / `SYCL_UR_USE_LEVEL_ZERO_V2=1`. Triton `3.8.0` XPU kernels compile cleanly (`triton_quantize_rowwise` `0.330 ms`, `triton_quantize_and_rotate_rowwise` `0.421 ms` on `4096×2048`), accelerating `adaln`/`rope`/`fp8` quant, but upstream `comfy_kitchen 0.2.45` sets `min_compute_capability=(8, 0)` on `int8_linear` and `w4a8_int8_linear`, silently rejecting Triton on XPU. Even when called directly, Triton's CUDA-tuned GEMM (`3.71–3.82 ms` INT8, `3.98 ms` W4A8) stays slower than BF16 (`1.34 ms`).
  3. **`ComfyUI-Intel-Arc-XPU` v0.2.11 (`omni_xpu_kernel` native XPU backend)**: `torch 2.13.0+xpu`, `omni_xpu_kernel 0.2.0b4+torch213.bmg` (`kernel_profile=b580`, `policy_id=b580-v1`), `comfy-kitchen 0.2.41` + `comfy-kitchen-xpu-runtime 0.2.41`, `comfy-aimdo 0.6.0` + `comfy-aimdo-xpu-runtime 0.6.0`. Activates native SYCL/XMX `xpu` kernels (`int8_linear`, `w4a8_int8_linear`, `convrot_w4a4_linear`, `quantize_and_rotate_rowwise`, `fp8`, `adaln`, `rope`, optional `CUTE` FMHA) and Windows `DynamicVRAM`.

#### Per-layer pipelined latency (`ms`, median of `11 × 8`, `ComfyUI-Intel-Arc-XPU` v0.2.11)

`w5a8_int8` and `w3a8_int8` are absent in `comfy-kitchen 0.2.41` (`ValueError: bits must be 4 or 6`); `mxfp8` and `nvfp4` raise `ValueError: XPU does not support swizzle yet.`

| Shape (`M × K → N`) | `bf16` | `fp8` | `fp8+ins` | `int8_rot` | `int8_pln` | `w6a8` | `w4a8` | `w4a4(i4)` | `w4a4(i8)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `anima_1024_attn` (`4096×2048→2048`) | 0.357 | 0.367 | 0.369 | 0.382 | **0.295** | 1.929 | 1.740 | 2.042 | 1.162 |
| `anima_1024_cross_kv512` (`512×1024→2048`) | **0.129** | 0.655 | 0.604 | 0.308 | 0.226 | 1.117 | 1.025 | 0.841 | 0.421 |
| `anima_1024_cross_kv77` (`77×1024→2048`) | **0.131** | 0.631 | 0.596 | 0.300 | 0.235 | 1.117 | 0.952 | 0.819 | 0.434 |
| `anima_1024_mlp_up` (`4096×2048→8192`) | 1.283 | 2.775 | 2.764 | 0.879 | **0.784** | 5.406 | 4.903 | 4.932 | 4.146 |
| `anima_1024_mlp_dn` (`4096×8192→2048`) | 1.289 | 1.264 | 1.264 | 1.460 | **1.095** | 7.712 | 7.026 | 6.105 | 2.330 |
| `anima_adaln_m1` (`1×256→6144`) | **0.132** | 0.636 | 0.608 | 0.331 | 0.222 | 1.192 | 0.661 | 0.873 | 0.428 |
| `anima_1536_attn` (`9216×2048→2048`) | 0.749 | 1.840 | 1.804 | 0.809 | **0.602** | 3.066 | 2.852 | 4.569 | 2.412 |
| `anima_1536_mlp_up` (`9216×2048→8192`) | 2.874 | 6.706 | 6.845 | 2.021 | **1.832** | 7.335 | 6.612 | 10.567 | 8.621 |
| `anima_1536_mlp_dn` (`9216×8192→2048`) | 2.875 | 7.532 | 7.609 | 3.160 | **2.352** | 11.887 | 11.239 | 13.254 | 4.845 |
| `moss_b1_qkv` (`4352×3072→9216`) | 2.295 | 4.894 | 5.523 | 1.637 | **1.501** | 9.101 | 8.353 | 7.120 | 5.798 |
| `moss_b1_o` (`4352×3072→3072`) | 0.826 | 0.803 | 0.807 | 0.767 | **0.609** | 3.895 | 3.489 | 3.585 | 2.096 |
| `moss_b1_up` (`4352×3072→16384`) | 4.098 | 9.766 | 9.768 | **2.523** | 2.525 | 15.637 | 13.838 | 11.030 | 9.738 |
| `moss_b1_dn` (`4352×8192→3072`) | 2.019 | 1.988 | 2.264 | 1.920 | **1.554** | 10.075 | 9.226 | 7.462 | 3.441 |
| `moss_cfg_qkv` (`8704×3072→9216`) | 4.715 | 11.140 | 11.150 | 3.137 | **2.886** | 11.279 | 10.188 | 13.125 | 10.466 |
| `moss_cfg_o` (`8704×3072→3072`) | 1.550 | 3.582 | 3.929 | 1.399 | **1.110** | 5.394 | 4.982 | 6.794 | 3.836 |
| `moss_cfg_up` (`8704×3072→16384`) | 8.818 | 19.602 | 19.610 | 5.190 | **4.990** | 18.678 | 16.372 | 20.348 | 17.799 |
| `moss_cfg_dn` (`8704×8192→3072`) | 4.077 | 10.601 | 10.607 | 3.728 | **3.036** | 14.439 | 13.053 | 14.051 | 6.164 |

- **Stock `eager` (`batch=1`) vs. OmniXPU (`batch=8`)**: Stock `int8_convrot` was `609.1 ms` (`0.24×`) on `anima_1024`, `1264.7 ms` (`0.24×`) on `anima_1536`, `1144.2 ms` (`0.34×`) on `moss_b1`, and `2168.7 ms` (`0.36×`) on `moss_cfg`; OmniXPU accelerates `int8_convrot` by **`3.8×–4.2×`**.
- **Synthetic `4096×2048→8192` numeric parity vs. FP32 on OmniXPU (`finite=True` across all formats)**: `bf16` `55.60 dB`, `int8_convrot` `38.38 dB` (`cos=0.999927`), `int8_plain` `38.54 dB`, `w6a8_int8` `32.93 dB`, `fp8_e4m3` `28.45 dB`, `asym_w4a8_int8` `22.66 dB`, `convrot_w4a4 (mse, linear_dtype: int8)` `19.27 dB` (`cos=0.994072`), `convrot_w4a4 (mse, linear_dtype: int4)` `14.67 dB` (`cos=0.983057`, `-4.60 dB` INT4 activation penalty, while `linear_dtype: int8` is also `1.4×–2.3×` faster).

#### Intel Arc B580 End-to-End `anima-turbo-v1.2b` Inference (`1024×1024`, 8 steps, `euler/simple`, `cfg=1.0`)

| Stack / Configuration | BF16 steady (VRAM) | `int8_convrot` LDLQ steady (VRAM) | Speedup vs. BF16 | Speedup vs. Stock INT8 | Paired Latent vs. BF16 |
|---|---:|---:|---:|---:|---|
| Stock ComfyUI (`torch 2.14.1+xpu`, `eager`) | `2.45 s` / `3.26 it/s` (`4.27 GiB`) | `3.77 s` / `2.12 it/s` (`2.66 GiB`) | `0.65×` *(BF16 emul.)* | `1.00×` | — |
| Stock ComfyUI + `.bat` SYCL + `--enable-triton-backend` | `2.23 s` / `3.59 it/s` (`4.20 GiB`) | `3.55 s` / `2.25 it/s` (`2.52 GiB`) | `0.63×` *(BF16 emul.)* | `1.06×` | — |
| **OmniXPU v0.2.11 (`OMNI_ATTN_BACKEND=torch`, `DynamicVRAM=OFF`)** | `2.24 s` / `3.57 it/s` (`4.70 GiB`) | **`2.12 s` / `3.77 it/s` (`2.51 GiB`)** | **`1.06×`** | **`1.78×`** | `15.12–18.79 dB` / `cos 0.985–0.993` |
| **OmniXPU v0.2.11 (`OMNI_ATTN_BACKEND=torch`, `DynamicVRAM=ON`)** | `2.24 s` / `3.58 it/s` (`4.70 GiB`) | **`2.12 s` / `3.77 it/s` (`2.51 GiB`)** | **`1.06×`** | **`1.78×`** | `22.98 dB` / `cos 0.9975` |
| **OmniXPU v0.2.11 (`OMNI_ATTN_BACKEND=cute`, `DynamicVRAM=OFF`)** | `2.15 s` / `3.71 it/s` (`4.70 GiB`) | **`2.01 s` / `3.99 it/s` (`2.51 GiB`)** | **`1.07×`** | **`1.88×`** | `16.22–16.84 dB` / `cos 0.988–0.990` |
| **OmniXPU v0.2.11 (`OMNI_ATTN_BACKEND=cute`, `DynamicVRAM=ON`)** | `2.15 s` / `3.72 it/s` (`4.70 GiB`) | **`2.00 s` / `3.99 it/s` (`2.51 GiB`)** | **`1.08×`** | **`1.89×`** | `17.65 dB` / `cos 0.9914` |

#### Intel Arc B580 Operational Notes

- **Windows `DynamicVRAM` (`comfy-aimdo-xpu`) works over OCuLink PCIe 3.0 ×4**: with driver `32.0.101.9261` and ComfyUI's native boot order (`comfy_aimdo.control.init()` → `prestartup_script.py` → `init_devices`), DXCore/WDDM LUID matching and VBAR allocation succeed cleanly (`status='ok'`, zero steady-state latency penalty).
- **`OMNI_ATTN_BACKEND=cute` process-teardown caveat**: `CUTE` FMHA accelerates Anima self-attention (`seq=4096`) by ~`5–6%` (`2.12 → 2.00 s`; cross-attention `q=4096, kv=512` cleanly falls back to PyTorch SDPA) and finishes sampling normally, but hangs at Windows Python process exit (`ExitProcess`) on B580 regardless of `DynamicVRAM`. Use `OMNI_ATTN_BACKEND=torch` for short-lived CLI subprocesses (`compare` / scripted benchmarks); `cute` is mainly suitable inside a persistent ComfyUI server.
- **`ditquant` XPU scope**: `ComfyEnv` detects `torch.xpu`, so `main.py compare` runs ComfyUI sampling on `xpu:0`; `ditquant` core quantization/Hessian/memory code still checks `torch.cuda.is_available()` and currently runs on CPU on XPU-only hosts.

---

## 5. Multi-GPU Scaling (`--gpus`) & Cross-Vendor Hessian Portability

Controlled 1-GPU vs 2-GPU vs 4-GPU scaling benchmark (`2026-12-29`) on `AI-12` (`AMD Ryzen 7 5700X3D`, `121 GiB` RAM, `4× AMD Radeon AI PRO R9700 32 GiB`, `PyTorch 2.12.0+rocm7.14.0`). Model: `anima-turbo-v1.2b.safetensors` (`cfg=1.0`, `steps=8`, `euler/simple`).

### 5.1 Global Calibration (`--calibrate-only`, 32 prompts multi-res `[1024, 1536]` × `["1:1", "2:3", "3:2"]`)

| GPUs | Flag & split | Calibration wall | Speedup | Parent peak RAM | End-to-end w/ LDLQ solver (+42.0 s) | Hessian `max_rel` vs 1-GPU (280 layers) |
|---|---|---:|---:|---:|---:|---:|
| **1 GPU** | `--gpus 0` (`32p`) | 291.9 s | 1.00× | 4.9 GiB (VRAM 5.2 / 6.5 GiB) | 333.9 s (1.00×) | baseline |
| **2 GPUs** | `--gpus 2,3` (`16p × 2`) | **169.6 s** | **1.72×** | 14.7 GiB (sequential fold) | 211.6 s (1.58×) | `4.07e-4` (4p parity check) |
| **4 GPUs** | `--gpus all` (`8p × 4`) | **113.5 s** | **2.57×** | 14.6 GiB (sequential fold) | 155.5 s (2.15×) | `3.57e-4` (4p) / `4.10e-4` (16p) |

*Note: subsequent host-RAM streaming improvements (`a8b5673`, see [ptq-optimization-benchmarks.md](ptq-optimization-benchmarks.md)) further cut 2-GPU parent peak RAM on `MossYume_v02` from `23.32 GiB → 1.26 GiB`, and shared 1-shot CLIP pre-encoding (`E3`) removes `(N-1)` redundant CLIP loads across workers.*

### 5.2 `compare` — Model-Sharded & Sample-Sharded (`samples/dit-natural-64.json`, `1024×1024`, `--pixels final`)

| Mode | GPUs | Flag & sharding | Total wall | Worker sample+VAE | Speedup | Latent SNR (dB) | Pixel PSNR (dB) |
|---|---|---|---:|---:|---:|---|---|
| **Model-sharded** (4m × 16s = 64 imgs) | **1 GPU** | `--gpus 0` | 197.3 s | 159.8 s (sampling) | 1.00× | `18.1191 / 12.3882 / 19.2777` | `24.97 / 20.11 / 26.14` |
| | **2 GPUs** | `--gpus 2,3` (2 models/GPU) | **106.0 s** | 99.7 s (`64/64` PNG hit) | **1.86×** | `18.1191 / 12.3882 / 19.2777` | `24.95 / 20.10 / 26.13` |
| | **4 GPUs** | `--gpus all` (1 model/GPU) | **68.1 s** | 61.8 s (`64/64` PNG hit) | **2.90×** | `18.1191 / 12.3882 / 19.2777` | `24.95 / 20.10 / 26.13` |
| **Sample-sharded** (1m × 16s, ref cached) | **1 GPU** | `--gpus 0` (`16s`) | 57.3 s | 39.4 s (sampling) | 1.00× | `17.7462` | `24.82` |
| | **2 GPUs** | `--gpus 2,3` (`8s × 2`) | **36.1 s** | 31.8 s (`32/32` PNG hit) | **1.59×** | `17.7462` | `24.81` |
| | **4 GPUs** | `--gpus all` (`4s × 4`) | **27.7 s** | 23.4 s (`32/32` PNG hit) | **2.07×** | `17.7462` | `24.81` |

### 5.3 Cross-Vendor Hessian Bundle Portability (AMD ROCm → NVIDIA CUDA)

Copying a 16-prompt multi-res Hessian bundle collected on 4× AMD R9700 (`15e47432107d9786-e8976c6ad425-cum.safetensors`) to an NVIDIA CUDA host produced a **100% cache hit** (`12.4 s` end-to-end write) and matching quantization metrics: AMD R9700 (`mean_sqnr=39.71 dB`, `mean_w_err=0.23%`, `max_w_err=0.52%`) vs. NVIDIA CUDA (`mean_sqnr=39.72 dB`, `mean_w_err=0.23%`, `max_w_err=0.52%`, identical worst layer `blocks.4.mlp.layer2`).
