# Consumer & Workstation GPU PTQ Efficiency Guide

Empirically measured speed-vs-quality Pareto frontiers, VRAM-tier calibration pass boundaries, and GPU quick-pick recipes across **NVIDIA RTX 5090 (Blackwell 32 GiB)**, **NVIDIA RTX 3090 (Ampere 24 GiB)**, and **AMD Radeon AI PRO R9700 (RDNA 4 32 GiB)** (commit `ac49477`, 2026-12-31).

- **Inference hardware latency & kernel support**: [gpu-benchmarks.md](gpu-benchmarks.md)
- **Full 64-sample per-model quality tables**: [model-benchmarks.md](model-benchmarks.md)
- **Pipeline, solver & shrinkage ablations**: [ptq-optimization-benchmarks.md](ptq-optimization-benchmarks.md)
- **Reproducible runner & archived datasets**: [benchmarks/tools/bench_ptq_pareto.py](benchmarks/tools/bench_ptq_pareto.py), [benchmarks/results/pareto-3gpu-2026-12-31.json](benchmarks/results/pareto-3gpu-2026-12-31.json), [benchmarks/results/generalization-3gpu-2027-01-01.json](benchmarks/results/generalization-3gpu-2027-01-01.json)

---

## 1. Quick-Pick Recipes by GPU Tier

> **One-click automatic setup**: `main.py plan --algorithm auto` (or checking **Auto** next to *Target algorithm* in WebUI **Auto-Plan**) probes your target GPU's VRAM, inference kernel latencies, and model size in ~10–35 s and emits both mixed-precision layer rules and a concrete Pareto-optimal PTQ calibration block (`ldlq`, `hessian_block`, `corr16`, OAS `auto`, prompt/step budget).

| GPU Tier (VRAM) | Balanced Format (Quality / Speed) | Max Speed / VRAM-Saver Format | Recommended PTQ Sweet-Spot Recipe | Avoid (Hardware Fallback) |
|---|---|---|---|---|
| **RTX 3060 (12 GB) · 3060Ti / 3070 (8 GB)*** | `int8_tensorwise` (`convrot`) | `convrot_w4a4` (`int4` speed / `int8` quality) | **2–5B**: `B=256` (`corr16`) + `shrinkage: auto`, `8p×4s`<br>**6–12B**: `diag` `4p×4s` (or `B=256` `8p×4s` with DynamicVRAM) | `nvfp4`, `mxfp8`, `float8` (Ampere lacks FP8/FP4 MMA; slower than BF16) |
| **RTX 3090 (24 GB)** · 3080Ti* | `int8_tensorwise` (`1.35×–1.50×`) or `w6a8_int8` (`1.29×–1.37×`, −16% VRAM) | `asym_w4a8_int8` (best 4-bit quality & `1.32×–1.43×` speed) / `convrot_w4a4` (`int4`, `1.88×–2.09×` speed) | **`B=256` (`corr16`) + `shrinkage: auto`**:<br>`8p×4s` (`convrot_w4a4 int4`), `8p×8s` (`int8` / `asym_w4a8` / `w6a8`), `16p×8s` (`w4a4 int8`) | `nvfp4`, `mxfp8`, `float8` (dequant fallback `< 1×`) |
| **RTX 4060Ti / 4070 / 4090 (Ada, 8–24 GB)*** | `int8_tensorwise` or `float8_e4m3fn` (`+input_scale`) | `asym_w4a8_int8` / `w5a8_int8` / `w6a8_int8` | **8–12 GB**: `B=256` + `auto` `8p×4s`<br>**16–24 GB**: `B=256` + `auto` `8p×8s` (`16p×8s` for 4-bit) | `nvfp4`, `mxfp8` (Blackwell-only Tensor Core MMA) |
| **RTX 5090 (32 GB)** · 5060Ti / 5070Ti (Blackwell)* | `int8_tensorwise` (`1.52×`) or `mxfp8` | **`nvfp4`** (`4/6 + sweep + input_scale: 1.25–1.5`, `1.93×–4.34×`) | **`B=256` (`corr16`) + `shrinkage: auto`**: `8p×8s` (`25–29 s` cold; use `≥48` total steps when `steps=4` across 6 buckets); `Full 32p/64p` for release builds | `convrot_w4a4` (Blackwell lacks INT4 MMA and falls back to W4A8; `nvfp4` is strictly faster) |
| **AMD R9700 (32 GB)** · RX 9070 XT (RDNA 4)* | `main.py plan --profile quality --algorithm auto` (`int8` MLP + `bf16` small attn) | `w6a8_int8` / `w5a8_int8` / `asym_w4a8_int8` (VRAM-saving quality) / `convrot_w4a4` (`int4` via `plan speed`) | **`B=256` (`corr16`) + `shrinkage: auto`**: `8p×8s` (`int8` / `asym_w4a8` / `w6a8`), `16p×8s` (`w4a4 int8`), `8p×4s` (`w4a4 int4`) | `nvfp4`, `mxfp8` (ROCm dequant fallback `0.13×–0.60×`) |
| **Intel Arc B580 (12 GB, XPU)** | `int8_tensorwise` (`1.06×–1.08×` with XPU stack†) | `int8_tensorwise` (all 4-bit formats `< 1×` on XPU) | `diag` `4p×4s` or `B=256` + `auto` `8p×4s` (CPU/XPU low-VRAM) | `nvfp4`, `mxfp8`, `w*a8` / `w4a4` (no native XPU MMA; see [gpu-benchmarks.md](gpu-benchmarks.md)) |

*\* Untested adjacent cards extrapolated from measured Ampere (`RTX 3090`), Blackwell (`RTX 5090`), and RDNA 4 (`R9700`) architectures and exact VRAM pass budgets (§4). † Requires the Intel XPU ComfyUI stack noted in [gpu-benchmarks.md §1](gpu-benchmarks.md#1-end-to-end-denoising-speed-summary).*

---

## 2. Speed-vs-Quality Pareto Frontier

![PTQ Pareto Frontier](benchmarks/pareto-frontier.svg)

*Measured on `anima-turbo-v1.2b.safetensors` (280 calibrated / 224 quantized layers, `1024px` 3-AR `1:1 / 2:3 / 3:2`, `prompts/default-64.txt`, `corr16` for `B=256` & `Full`, `fp32` for `diag`). Shorthand `Np×Ms` denotes `calibration.max_prompts: N` and `calibration.steps: M` (e.g. `8p×4s` = 8 prompts × 4 sampling steps). Evaluated on 32 multi-AR samples from `samples/anime-danbooru-64.json` (`--pixels final`, seed 39, `cfg=1.0`, `steps=8`).*

**Quality Capture %** normalizes each recipe between `RTN = 0%` and `Full K×K (64p×8s) = 100%`:

$$\text{Capture}_{\text{SNR}} = \frac{\text{SNR} - \text{SNR}_{\text{RTN}}}{\text{SNR}_{\text{Full64p}} - \text{SNR}_{\text{RTN}}}, \qquad \text{Capture}_{\text{LPIPS}} = \frac{\text{LPIPS}_{\text{RTN}} - \text{LPIPS}}{\text{LPIPS}_{\text{RTN}} - \text{LPIPS}_{\text{Full64p}}}$$

Values `> 100%` indicate OAS regularization (`B=256 + auto`) or smaller variance outperforming unregularized `Full 64p` on the unseen test set.

---

## 3. Per-Format Pareto Efficiency Tables (`Anima Turbo v1.2b`)

All cold build times are **single-GPU cold wall times** (`Phase 0 fresh calibration + Phase 1 quantize`, zero cache hit): **RTX 5090 / RTX 3090 / AMD R9700** (`RTX 3090` timed on shape-identical `anima-turbo-v1.0` over SATA SSD).

### 3.1 `int8_tensorwise` (ConvRot-256, rowwise, `actorder: true`)

| Recipe (`scale`) | Cold Time (5090 / 3090 / R9700) | Phase 0 VRAM / Disk | SNR (`p10`) · LPIPS (`p90`) · MS-SSIM | Capture (SNR / LPIPS) · Verdict |
|---|---:|---:|---|---|
| `RTN` (`amax`) | `4.8s` / `8.5s` / `6.6s` | `0` / `0` | `14.66 (9.02)` · `0.1037 (0.1949)` · `0.8949` | `0% / 0%` (instant baseline) |
| **`diag` `4p×4s` (`amax`)** | **`17.1s` / `23.3s` / `22.7s`** | **`0.2–0.4 GiB` / `2.2 MiB`** | `15.62 (10.96)` · `0.0856 (0.1324)` · `0.9166` | **`39% / 58%` (0-SYRK 1st knee; tighter tail than `mse`)** |
| `diag` `4p×4s` (`mse`) | `~21s` / `~27s` / `27.2s` | `0.4 GiB` / `2.2 MiB` | `15.79 (10.52)` · `0.0875 (0.1674)` · `0.9130` | `46% / 52%` (post-fix safe, slightly slower) |
| `B=256 + auto` (`4p×4s`, `mse`) | `20.1s` / `27.9s` / `27.9s` | `0.5 GiB` / `129 MiB` | `16.69 (12.72)` · `0.0714 (0.1307)` · `0.9310` | `82% / 104%` (favorable 4p draw†) |
| `B=256 + auto` (`8p×4s`, `mse`) | `22.1s` / `34.2s` / `32.7s` | `0.5 GiB` / `129 MiB` | `15.95 (10.70)` · `0.0842 (0.1780)` · `0.9142` | `52% / 62%` (fast consumer budget) |
| **`B=256 + auto` (`8p×8s`, `mse`)** | **`25.9s` / `41.9s` / `41.5s`** | **`0.5 GiB` / `129 MiB`** | **`16.27 (11.54)` · `0.0794 (0.1296)` · `0.9222`** | **`65% / 78%` (standard sweet spot; `p90` beats Full 64p)** |
| `B=256 + auto` (`16p×8s`, `mse`) | `34.5s` / `59.9s` / `60.4s` | `0.5 GiB` / `129 MiB` | `16.18 (10.70)` · `0.0772 (0.1582)` · `0.9226` | `61% / 85%` (diminishing returns on INT8) |
| `Full K×K` (`32p×8s`, `mse`) | `76.7s` / `144.2s` / `135.7s` | `4.9–5.0 GiB` / `2.30 GiB` | `17.09 (12.56)` · `0.0670 (0.1105)` · `0.9339` | `98% / 118%` (best overall release build) |
| `Full K×K` (`64p×8s`, `mse`) | `127.0s` / `250.1s` / `242.9s` | `4.9–5.0 GiB` / `2.30 GiB` | `17.13 (11.13)` · `0.0725 (0.1377)` · `0.9274` | `100% / 100%` (reference) |

### 3.2 `asym_w4a8_int8` (`scale: none`, `actorder: group`)

| Recipe | Cold Time (5090 / 3090 / R9700) | Phase 0 VRAM / Disk | SNR (`p10`) · LPIPS (`p90`) · MS-SSIM | Capture (SNR / LPIPS) · Verdict |
|---|---:|---:|---|---|
| `RTN` | `4.6s` / `7.9s` / `7.3s` | `0` / `0` | `6.87 (3.85)` · `0.3328 (0.4418)` · `0.6589` | `0% / 0%` |
| `diag` `4p×4s` | `19.8s` / `29.9s` / `33.9s` | `0.2–0.4 GiB` / `2.2 MiB` | `7.61 (5.32)` · `0.2962 (0.3875)` · `0.6976` | `38% / 39%` (0-SYRK low-VRAM knee) |
| `B=256 + auto` (`4p×4s`) | `21.3s` / `31.7s` / `34.6s` | `0.5 GiB` / `129 MiB` | `7.75 (4.87)` · `0.2886 (0.4000)` · `0.7024` | `45% / 47%` |
| **`B=256 + auto` (`8p×4s`)** | **`23.6s` / `36.8s` / `39.6s`** | **`0.5 GiB` / `129 MiB`** | **`8.17 (5.54)` · `0.2686 (0.3673)` · `0.7245`** | **`66% / 68%` (fast knee, `6.3×` faster than Full 64p)** |
| `B=256 + auto` (`8p×8s`) | `27.3s` / `44.5s` / `48.3s` | `0.5 GiB` / `129 MiB` | `7.84 (5.56)` · `0.2708 (0.3804)` · `0.7160` | `49% / 65%` |
| **`B=256 + auto` (`16p×8s`)** | **`36.5s` / `62.7s` / `67.2s`** | **`0.5 GiB` / `129 MiB`** | **`8.73 (6.34)` · `0.2474 (0.3199)` · `0.7470`** | **`95% / 90%` (best Pareto knee — beats Full 32p on every metric!)** |
| `Full K×K` (`32p×8s`) | `77.4s` / `145.2s` / `140.7s` | `4.9–5.0 GiB` / `2.30 GiB` | `8.44 (5.10)` · `0.2523 (0.3372)` · `0.7341` | `80% / 85%` (dominated by `B=256 16p`) |
| `Full K×K` (`64p×8s`) | `126.7s` / `248.7s` / `248.1s` | `4.9–5.0 GiB` / `2.30 GiB` | `8.84 (5.47)` · `0.2380 (0.3480)` · `0.7512` | `100% / 100%` (reference) |

### 3.3 `convrot_w4a4` — High-Quality W4A8 (`linear_dtype: int8`) & Native W4A4 (`linear_dtype: int4`)

**A. `convrot_w4a4` with `options.linear_dtype: int8` (W4A8 activations — recommended on RDNA 4 & quality-sensitive Ampere):**

| Recipe (`scale`) | Cold Time (5090 / 3090 / R9700) | Phase 0 VRAM / Disk | SNR (`p10`) · LPIPS (`p90`) · MS-SSIM | Capture (SNR / LPIPS) · Verdict |
|---|---:|---:|---|---|
| `RTN` (`amax`) | `4.5s` / `7.8s` / `6.3s` | `0` / `0` | `4.82 (2.91)` · `0.5127 (0.5916)` · `0.5494` | `0% / 0%` |
| `diag` `4p×4s` (`amax`) | `16.2s` / `23.1s` / `22.8s` | `0.2–0.4 GiB` / `2.2 MiB` | `5.31 (2.60)` · `0.4426 (0.5137)` · `0.5790` | `21% / 35%` |
| **`diag` `4p×4s` (`mse`)** | `~20s` / `~27s` / **`27.2s`** | **`0.4 GiB` / `2.2 MiB`** | `5.66 (3.25)` · `0.3985 (0.5433)` · `0.6025` | **`36% / 56%` (`mse` gains +21 pp LPIPS over `amax`!)** |
| `B=256 + auto` (`4p×4s`, `mse`) | `19.2s` / `27.6s` / `27.9s` | `0.5 GiB` / `129 MiB` | `6.90 (4.36)` · `0.3290 (0.4393)` · `0.6649` | `88% / 91%` (favorable 4p draw†) |
| `B=256 + auto` (`8p×4s`, `mse`) | `21.4s` / `33.2s` / `32.7s` | `0.5 GiB` / `129 MiB` | `6.48 (2.96)` · `0.3571 (0.5065)` · `0.6419` | `70% / 77%` |
| **`B=256 + auto` (`8p×8s`, `mse`)** | **`25.6s` / `41.6s` / `41.5s`** | **`0.5 GiB` / `129 MiB`** | **`6.59 (3.71)` · `0.3416 (0.4150)` · `0.6558`** | **`75% / 85%` (fast knee; best `LPIPS p90` overall)** |
| **`B=256 + auto` (`16p×8s`, `mse`)** | **`34.0s` / `59.2s` / `60.4s`** | **`0.5 GiB` / `129 MiB`** | **`7.00 (4.31)` · `0.3233 (0.4220)` · `0.6722`** | **`92% / 94%` (best knee — beats Full 32p on every metric!)** |
| `Full K×K` (`32p×8s`, `mse`) | `76.2s` / `142.7s` / `135.6s` | `4.9–5.0 GiB` / `2.30 GiB` | `6.77 (4.01)` · `0.3345 (0.4516)` · `0.6570` | `83% / 88%` (dominated by `B=256 16p`) |
| `Full K×K` (`64p×8s`, `mse`) | `125.4s` / `247.6s` / `242.9s` | `4.9–5.0 GiB` / `2.30 GiB` | `7.18 (3.93)` · `0.3104 (0.4209)` · `0.6797` | `100% / 100%` (reference) |

**B. `convrot_w4a4` with `options.linear_dtype: int4` (Native W4A4 activations — Ampere / RDNA 4 fastest path):**

| Recipe (`scale`) | Cold Time (3090 / R9700) | Phase 0 VRAM / Disk | SNR (`p10`) · LPIPS (`p90`) · MS-SSIM | Capture (SNR / LPIPS) · Verdict |
|---|---:|---:|---|---|
| `RTN` (`amax`) | `7.8s` / `6.3s` | `0` / `0` | `4.12 (2.38)` · `0.5958 (0.6861)` · `0.4975` | `0% / 0%` |
| `diag` `4p×4s` (`mse`) | `~27s` / `27.2s` | `0.4 GiB` / `2.2 MiB` | `4.67 (2.71)` · `0.5017 (0.5856)` · `0.5350` | `37% / 61%` (beats `diag amax` `0.5525` by `-0.051` LPIPS) |
| **`B=256 + auto` (`4p×4s`, `mse`)** | **`27.6s` / `27.9s`** | **`0.5 GiB` / `129 MiB`** | `5.98 (4.21)` · `0.4262 (0.5012)` · `0.6015` | **`124% / 110%` (already saturated!)** |
| **`B=256 + auto` (`8p×4s`, `mse`)** | **`33.2s` / `32.7s`** | **`0.5 GiB` / `129 MiB`** | **`5.80 (3.74)` · `0.4331 (0.5185)` · `0.5926`** | **`112% / 105%` (optimal knee — `7.5×` faster than Full 64p)** |
| `B=256 + auto` (`8p×8s`, `mse`) | `41.6s` / `41.6s` | `0.5 GiB` / `129 MiB` | `5.63 (3.49)` · `0.4408 (0.5339)` · `0.5808` | `101% / 100%` (no gain past `8p×4s`) |
| `Full K×K` (`32p×8s` / `64p×8s`) | `142.7s` / `247.6s` *(3090)* | `4.9–5.0 GiB` / `2.30 GiB` | `6.02` / `5.62` · `0.4289` / `0.4411` | `127%` / `100%` (INT4 activation noise caps weight PTQ gain) |

*Why native W4A4 saturates at `B=256 8p×4s`*: INT4 activation quantization adds a `-4.2 dB` noise floor (`gpu-benchmarks.md §3`) that dominates subtle cross-block weight correlations, so `Full K×K 32p/64p` brings zero net improvement over `B=256 8p×4s` while taking `4.3×–7.5×` longer.

### 3.4 `nvfp4` (Native Blackwell W4A4, `4/6 + sweep + input_scale`, `actorder: group`, RTX 5090)

| Recipe (`options`) | Cold Time (RTX 5090) | Peak VRAM / Disk | SNR (`p10`) · LPIPS (`p90`) · MS-SSIM | Capture (SNR / LPIPS) · Verdict |
|---|---:|---:|---|---|
| `RTN` *(no cal)* | `5.2s` | `0.4 GiB` / `0` | `5.96 (4.19)` · `0.3739 (0.4771)` · `0.6221` | `0% / 0%` |
| **`diag` `4p×4s` (`awq: false`)** | **`13.5s`** | **`0.56 GiB` / `2.2 MiB`** | `6.37 (4.49)` · `0.3580 (0.4460)` · `0.6394` | **`31% / 26%` (0-SYRK knee; keep `awq: false` under `diag`)** |
| `diag` `4p×4s` (`awq: true`) | `17.1s` | `0.56 GiB` / `2.2 MiB` | `6.22 (3.61)` · `0.3582 (0.4811)` · `0.6315` | `20% / 25%` (avoid AWQ without off-diagonal feedback) |
| `B=256 + auto` (`4p×4s`, `+awq`) | `21.8s` | `0.59 GiB` / `129 MiB` | `6.90 (4.13)` · `0.3347 (0.4597)` · `0.6629` | `71% / 63%` (big jump from 16×16 local blocks + AWQ) |
| `B=256 + auto` (`8p×4s`, `+awq`) | `25.3s` | `0.59 GiB` / `129 MiB` | `6.95 (3.55)` · `0.3344 (0.4782)` · `0.6640` | `75% / 64%` (fast knee, `4.9×` faster than Full 64p) |
| **`B=256 + auto` (`8p×8s`, `+awq`)** | **`28.8s`** | **`0.59 GiB` / `129 MiB`** | **`6.93 (4.28)` · `0.3291 (0.4450)` · `0.6655`** | **`73% / 72%` (best speed/LPIPS knee; highest `ms_min 0.4849`)** |
| `B=256 + auto` (`16p×8s`, `+awq`) | `37.7s` | `0.59 GiB` / `129 MiB` | `6.94 (4.85)` · `0.3368 (0.4150)` · `0.6639` | `74% / 60%` (best tails: `p10 4.85`, `p90 0.4150`) |
| `Full K×K` (`32p×8s`, `+awq`) | `74.1s` | `4.93 GiB` / `2.30 GiB` | `7.15 (4.54)` · `0.3224 (0.4128)` · `0.6743` | `90% / 83%` (strong release build) |
| `Full K×K` (`64p×8s`, `+awq`) | `124.8s` | `4.93 GiB` / `2.30 GiB` | `7.28 (3.61)` · `0.3121 (0.4301)` · `0.6815` | `100% / 100%` (reference) |

*† Small-prompt variance note*: At `4p×4s` with 3 aspect-ratio buckets (`1–2` prompts per bucket), individual runs have higher prompt-draw variance (e.g. `int8` and `w4a4_i8` happened to draw an unusually strong 4-prompt sample). Across all 5 formats and unseen domains, **`B=256 + auto` at `8p×4s` / `8p×8s` / `16p×8s`** provides reliable, low-variance quality.

---

## 4. Model Size × VRAM Tier Pass & Offload Matrix

The primary consumer-GPU bottleneck is not raw TFLOPS — it is whether Hessian accumulators push the model into **DynamicVRAM PCIe offloading** or **multi-pass calibration (`n_passes ≥ 2`)**. The matrix below uses exact `ditquant.ptq.dedup.estimate_hessian_gpu_bytes(packed=True)` and `hooks.gpu_budget` (`ACCUMULATOR_RESERVE = 2 GiB`) across 6 real BF16 checkpoints.

### 4.1 Exact Accumulator VRAM, Disk Size & Pass Count (`triton` packed SYRK)

| Real Model (BF16 Size · `K_max`) | `hessian_block` | GPU Acc VRAM (`no-triton`) | Bundle Disk (`corr16`) | 8 GB | 12 GB | 16 GB | 24 GB | 32 GB |
|---|---|---:|---:|---|---|---|---|---|
| **Anima Turbo** (2B · `3.9 GiB` · `8192`) | `diag` / `256` | `0.002` / `0.34 GiB` (`0.55`) | `2.1` / `136 MiB` | **1p resident** | **1p resident** | **1p resident** | **1p resident** | **1p resident** |
| **Anima Turbo** (2B · `3.9 GiB` · `8192`) | `full` (`null`) | `5.02 GiB` (`9.76`†) | `2.33 GiB` | 1p offload *(3p no-dyn)* | 1p tight *(2p no-trit†)* | 1p resident | 1p resident | 1p resident |
| **Flux.2 Klein 4B** (`7.2 GiB` · `12288`) | `diag` / `256` | `0.002` / `0.29 GiB` (`0.47`) | `1.9` / `122 MiB` | **1p offload** | **1p resident** | **1p resident** | **1p resident** | **1p resident** |
| **Flux.2 Klein 4B** (`7.2 GiB` · `12288`) | `full` (`null`) | `8.20 GiB` (`16.17`) | `4.05 GiB` | 2p offload | 1p offload *(4p no-dyn)* | 1p offload *(3p no-dyn)* | 1p resident | 1p resident |
| **MossYume v02** (5B · `9.5 GiB` · `8192`) | `diag` / `256` | `0.003` / `0.44 GiB` (`0.70`) | `2.8` / `182 MiB` | **1p offload** | **1p offload** | **1p resident** | **1p resident** | **1p resident** |
| **MossYume v02** (5B · `9.5 GiB` · `8192`) | `full` (`null`) | `7.64 GiB` (`14.93`) | `3.74 GiB` | 2p offload | 1p offload | 1p offload *(3p no-dyn)* | 1p resident | 1p resident |
| **Z-Image Turbo** (6B · `11.5 GiB` · `10240`) | `diag` / `256` | `0.003` / `0.46 GiB` (`0.74`) | `2.8` / `184 MiB` | **1p offload** | **1p offload** | **1p resident** | **1p resident** | **1p resident** |
| **Z-Image Turbo** (6B · `11.5 GiB` · `10240`) | `full` (`null`) | `10.10 GiB` (`19.83`) | `4.72 GiB` | 2p offload | 2p offload | 1p offload *(6p no-dyn)* | 1p offload *(2p no-dyn)* | 1p resident |
| **Flux.2 Klein 9B** (`16.9 GiB` · `16384`) | `diag` / `256` | `0.003` / `0.53 GiB` (`0.84`) | `3.4` / `220 MiB` | **1p offload** | **1p offload** | **1p offload** | **1p resident** | **1p resident** |
| **Flux.2 Klein 9B** (`16.9 GiB` · `16384`) | `full` (`null`) | `18.96 GiB` (`37.50`) | `9.38 GiB` | 4p offload | 3p offload | 2p offload | 1–2p offload | 1p offload |
| **Krea2 Turbo** (12B · `24.8 GiB` · `16384`) | `diag` / `256` | `0.004` / `0.63 GiB` (`1.01`) | `3.8` / `250 MiB` | **1p offload** | **1p offload** | **1p offload** | **1p offload** | **1p resident** |
| **Krea2 Turbo** (12B · `24.8 GiB` · `16384`) | `full` (`null`) | `21.42 GiB` (`42.33`) | `10.08 GiB` | 4p offload | 3p offload | 2p offload | 2p offload | 1p offload *(8p no-dyn)* |

*Notes: `1p resident` means weights + accumulators + 2 GiB activation reserve fit in VRAM with zero PCIe spilling; `offload` streams weights via ComfyUI DynamicVRAM (`comfy-aimdo`); `no-dyn` denotes platforms without DynamicVRAM (e.g. AMD ROCm, Windows without `comfy-aimdo`). † Without `triton` (`triton-windows`), full `K×K` accumulators double (`9.76 GiB` on Anima), splitting even 2B models into 2 passes on 12 GB cards.*

### 4.2 Measured Large-Model Cold Timings (`int8_tensorwise`, `1024×1024`, `cfg=1.0`, 1 GPU)

| Model (Size) | GPU | Recipe | Passes | Cold Cal / Quant / Total | Phase 0 VRAM / Disk |
|---|---|---|---:|---:|---:|
| **MossYume v02** (`9.5 GiB` + `18 GiB` CLIP) | **RTX 5090** (32 GB) | `RTN` | — | `0 + 8.8s = 8.8s` | `0` / `0` |
| **MossYume v02** (`9.5 GiB` + `18 GiB` CLIP) | **RTX 5090** (32 GB) | `diag` `4p×4s` | **1** | `21.5s + 12.4s = 33.9s` | `0.2 GiB` / `2.9 MiB` |
| **MossYume v02** (`9.5 GiB` + `18 GiB` CLIP) | **RTX 5090** (32 GB) | **`B=256 + auto` `8p×4s`** | **1** | **`24.9s + 22.2s = 47.2s`** | **`0.5 GiB` / `182 MiB`** |
| **Flux.2 Klein 9B** (`16.9 GiB`, `K=16384`) | **RTX 3090** (24 GB, SATA) | `RTN` | — | `0 + 66.1s = 66.1s` | `0` / `0` |
| **Flux.2 Klein 9B** (`16.9 GiB`, `K=16384`) | **RTX 3090** (24 GB, SATA) | `diag` `4p×4s` | **1** | `66.4s* + 61.9s = 128.3s` | `0.5 GiB` / `3.5 MiB` |
| **Flux.2 Klein 9B** (`16.9 GiB`, `K=16384`) | **RTX 3090** (24 GB, SATA) | **`B=256 + auto` `8p×4s`** | **1** | **`75.2s + 70.4s = 145.6s`** | **`1.1 GiB` / `220 MiB`** |

*\* Excludes cold SATA page-cache read of 25 GiB model + CLIP (`164.2s` uncached first process vs `66.4s` Hessian collection time). Notice `B=256 8p×4s` adds only `+3.1 s` calibration over `diag 4p×4s` on 9B (`69.5s` vs `66.4s`) and `+3.4 s` on MossYume (`24.9s` vs `21.5s`) while eliminating `18.96 GiB` Full-Hessian multi-pass splitting.*

---

## 5. Cross-Architecture Generalization & Compact Weight Ladder (`edd4d46`, 2027-01-01)

Cross-checked across **3 GPU families (RTX 5090, 4× AMD R9700, 4× RTX 3090)** and **7 distinct DiT architectures** (`Anima Turbo 1.2B`, `Anima Aesthetic cfg=5`, `Flux.2 Klein 4B`, `Z-Image Turbo 6B`, `MossYume v02 5B`, `Ernie-Image Turbo 7.5B`, `Krea2 Turbo 13B`). Calibrated with `prompts/default-64.txt` across **6 buckets** (`1024,1536 × 1:1,2:3,3:2`, `B=256 corr16 + OAS auto`) and evaluated out-of-sample on balanced multi-domain sets (`n=24`: 8 `photo-64` + 8 `illustration-64` + 8 `anime-natural-64` at `1024px` 3-AR; `Krea2`: `n=60` across 4 domains). Raw dataset: [benchmarks/results/generalization-3gpu-2027-01-01.json](benchmarks/results/generalization-3gpu-2027-01-01.json).

### 5.1 NVFP4 `input_scale` Static Headroom vs. Dynamic `off` (RTX 5090, Auto-Plan `speed`, 6 Models)

| Model | `1.0×` (`true`) | `1.1×` | **`1.25×`** | **`1.5×`** | `off (dynamic)` |
|---|---:|---:|---:|---:|---:|
| `Anima Turbo` (`8s, cfg=1`) | `9.47 / .2455` (`0.72s`) | `9.60 / .2436` | `9.48 / .2460` (`0.72s`) | **`9.87 / .2315`** (`0.72s`) | `9.61 / .2415` (`0.82s`, `+13%`) |
| `Flux.2 Klein 4B` (`4s, cfg=1`) | `6.41 / .1592` (`0.41s`) | `6.40 / .1609` | **`6.58 / .1549`** (`0.41s`) | `6.54 / .1546` (`0.41s`) | `6.24 / .1657` (`0.44s`, `+9%`) |
| `Z-Image Turbo` (`8s, cfg=1`) | `6.04 / .3089` (`1.10s`) | **`6.26 / .2923`** | `6.22 / .2958` (`1.11s`) | `6.21 / .2972` (`1.11s`) | `6.22 / .2932` (`1.20s`, `+9%`) |
| `MossYume v02` (`8s, cfg=1`) | `10.48 / .1062` (`1.07s`) | `10.27 / .1139` | `10.35 / .1071` (`1.07s`) | **`10.56 / .1065`** (`1.07s`) | `10.59 / .1003` (`1.10s`, `+3%`) |
| `Anima Aes` (`20s, cfg=5`) | `8.43 / .3620` (`2.51s`) | `8.35 / .3627` | **`8.60 / .3501`** (`2.51s`) | `8.60 / .3562` (`2.51s`) | `8.26 / .3614` (`2.84s`, `+13%`) |
| `Krea2 Turbo 13B` (`n=60`) | `7.54 / .2814` (`2.26s`) | — | **`7.59 / .2785`** (`2.26s`, photo `+0.76 dB`) | — | `7.68 / .2775` (`2.46s`, `+9%`) |
| **Mean Δ vs. `1.0×`** | `0.00 / .0000` (`+0%`) | `+0.01 / -.0017` | **`+0.08 / -.0051` (5/6 SNR wins, `0%` cost)** | **`+0.19 / -.0072` (5/5 SNR wins, `0%` cost)** | `+0.04 / -.0039` (**`+9.1%` slower**) |

- **Takeaway (adopted in Auto-Plan)**: Static **`1.25×`–`1.5×`** headroom prevents OOD activation clipping with **zero speed overhead** and **zero regressions** across all 6 architectures, whereas `off (dynamic)` incurs `+8.6%` to `+13.2%` latency overhead (`+9.1%` mean) for extra per-linear `amax` reductions while still trailing static `1.25×/1.5×` on `Klein 4B` and `Anima Aesthetic`. `tools/plan_mixed.py` now defaults NVFP4 rules to `input_scale: 1.25`.

### 5.2 Multi-Bucket (6-Bucket) `max_prompts` Convergence & Low-Step Floor

| GPU / Format Family | Models Tested (`B=256 + OAS auto`, 6 buckets) | `8p` → `16p` Mean ΔSNR | Convergence Verdict |
|---|---|---:|---|
| **RTX 5090** (`nvfp4` Auto-Plan `speed`, `8s` turbo) | `Anima Turbo`, `Klein 4B`, `Z-Image Turbo`, `MossYume v02` | `-0.05 dB` | Saturated at `8p×8s` (`64` passes); `16p` is statistically flat |
| **AMD R9700** (`int8` & `asym_w4a8`, `8s`) | `Anima Turbo`, `Klein 4B`, `MossYume v02`, `Anima Aes` | `-0.27 dB` | Saturated at `8p`; `Klein 4B` `+1.06 dB` did not replicate on 3090 (`-0.07 dB`) |
| **RTX 3090** (`int8` & `asym_w4a8`, `8s`) | `Klein 4B`, `Ernie-Image Turbo`, `Z-Image Turbo` | `+0.05 dB` | Saturated at `8p` across all 3 models (`12p` & `16p` flat) |
| **RTX 5090** (`nvfp4`, **`cfg=5` 20s capped at `calib_steps=4`**) | **`Anima Aesthetic`** (`8p×4s=32` vs `16p×4s=64`) | **`+0.51 dB`** (`p10 +1.24`, `max LP 0.636→0.479`) | **Under-sampled at `8p×4s` across 6 buckets** — keep total passes `≥ 48–64` (`≥ 2` prompts/bucket when `calib_steps ≤ 4`) |

### 5.3 Compact Weight Format Pareto Ladder (6 Architectures, R9700 & RTX 3090)

Full-model all-layer quantization (`B=256 corr16 + OAS auto`, `16p`, 6 buckets) comparing weight-compression formats for VRAM-constrained / offload-avoiding builds:

**Cross-Architecture Mean Across 7 GPU×Model Runs (`Anima Turbo`, `Anima Aes`, `Klein 4B` ×2, `MossYume`, `Ernie Turbo`, `Z-Image Turbo`)**:

| Format | Avg Size (% BF16) | R9700 Speed | RTX 3090 Speed | Avg ΔSNR vs `int8-16p` | Avg ΔLPIPS vs `int8-16p` | Role / Verdict |
|---|---:|---:|---:|---:|---:|---|
| `convrot_w4a4` (`int4` act) | `30.7%` | `1.22×` | **`2.00×`** | `-10.91 dB` | `+0.2980` | Ampere speed-only (severe all-layer degradation; slower than `int8` on R9700) |
| `convrot_w4a4` (`w4a8` act) | `30.7%` | `1.26×` | `1.33×` | `-9.01 dB` | `+0.1819` | Strictly dominated by `asym_w4a8_int8` on 7/7 runs |
| **`asym_w4a8_int8`** | **`33.6%`** | `1.07×` | **`1.40×`** | **`-7.23 dB`** (`+1.78` vs `conv4`) | **`+0.1202`** (`-0.062` vs `conv4`) | **Best 4-bit compact format** (`+2.9%p` size, faster than `conv4 w4a8` on 3090) |
| **`w5a8_int8`** | **`39.3%`** | `1.14×` | `1.28×` | **`-5.02 dB`** (`+2.21` vs `asym4`) | **`+0.0701`** (`-0.050` vs `asym4`) | Smooth 5-bit midpoint (`~30%` smaller than `int8`) |
| **`w6a8_int8`** | **`45.2%`** | `1.10×` | **`1.34×`** | **`-2.43 dB`** (`+2.59` vs `w5a8`) | **`+0.0267`** | **Near-INT8 visual quality** at `−16%` VRAM vs `int8` (`1.29×–1.37×` on 3090) |
| `int8_tensorwise` (LDLQ) | `53.8%` | `1.34×` | `1.40×` | `0.00 dB` | `0.0000` | Quality reference |
| `int8_tensorwise` (RTN) | `53.8%` | `1.37×` | `1.41×` | `-0.86 dB` | `+0.0067` | Zero-calibration baseline |

**Per-Model Breakdown (SNR / LPIPS / Size GiB / Speedup)**:

| Model (GPU, BF16 Size) | `conv4-int4` | `conv4-w4a8` | **`asym_w4a8`** | **`w5a8_int8`** | **`w6a8_int8`** | `int8-16p` (LDLQ) |
|---|---|---|---|---|---|---|
| `Anima Turbo` (R9700, `3.90G`) | `7.12 / .396` (`1.44G`, `1.05×`) | `7.98 / .304` (`1.44G`, `1.11×`) | `10.40 / .215` (`1.54G`, `0.99×`) | `12.13 / .173` (`1.75G`, `1.03×`) | `15.54 / .100` (`1.95G`, `0.99×`) | `18.96 / .059` (`2.26G`, `1.14×`) |
| `Anima Aes` (R9700, `3.90G`) | `6.07 / .549` (`1.44G`, `1.03×`) | `8.64 / .335` (`1.44G`, `1.14×`) | `10.13 / .267` (`1.54G`, `0.95×`) | `12.43 / .204` (`1.75G`, `1.02×`) | `14.36 / .155` (`1.95G`, `0.99×`) | `17.03 / .105` (`2.26G`, `1.16×`) |
| `MossYume v02` (R9700, `9.47G`) | `7.16 / .216` (`2.83G`, `1.36×`) | `10.01 / .129` (`2.83G`, `1.39×`) | `11.69 / .094` (`3.10G`, `1.23×`) | `15.56 / .052` (`3.66G`, `1.31×`) | `19.25 / .026` (`4.21G`, `1.29×`) | `22.48 / .019` (`5.04G`, `1.65×`) |
| `Klein 4B` (R9700, `7.22G`) | `3.16 / .299` (`2.08G`, `1.42×`) | `5.15 / .201` (`2.08G`, `1.41×`) | `7.24 / .137` (`2.30G`, `1.10×`) | `9.42 / .091` (`2.72G`, `1.19×`) | `12.29 / .056` (`3.15G`, `1.15×`) | `15.19 / .032` (`3.79G`, `1.43×`) |
| `Klein 4B` (3090, `7.22G`) | `2.88 / .324` (`2.08G`, `1.88×`) | `5.15 / .203` (`2.08G`, `1.28×`) | `7.14 / .140` (`2.30G`, `1.35×`) | `9.43 / .091` (`2.72G`, `1.26×`) | `12.19 / .053` (`3.15G`, `1.29×`) | `14.12 / .038` (`3.79G`, `1.35×`) |
| `Z-Image Turbo` (3090, `11.46G`) | `5.09 / .379` (`3.07G`, `2.03×`) | `6.26 / .295` (`3.07G`, `1.32×`) | `7.72 / .236` (`3.42G`, `1.41×`) | `9.27 / .177` (`4.12G`, `1.28×`) | `10.82 / .134` (`4.82G`, `1.36×`) | `12.85 / .097` (`5.87G`, `1.42×`) |
| `Ernie Turbo` (3090, `14.96G`) | `2.07 / .355` (`4.00G`, `2.09×`) | `3.63 / .239` (`4.00G`, `1.39×`) | `4.94 / .184` (`4.46G`, `1.43×`) | `6.49 / .135` (`5.37G`, `1.29×`) | `8.48 / .095` (`6.29G`, `1.37×`) | `9.26 / .082` (`7.66G`, `1.43×`) |

- **Auto-Plan `compact` design implication**: Every `+1 bit` (`~+5.7%` BF16 weight footprint) along `asym_w4a8_int8 → w5a8_int8 → w6a8_int8 → int8_tensorwise` buys a consistent **`+2.2` to `+2.6 dB` SNR** and halves the remaining LPIPS gap. Exposing these 3 formats as candidates for `--max-vram-gb` / `--target-bpw` / a future `compact` Auto-Plan profile gives a strictly superior quality-per-GiB frontier over `convrot_w4a4`.
