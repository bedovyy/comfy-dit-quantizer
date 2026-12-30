# Model Quantization Benchmarks (RTN vs Global vs Sequential vs GPTAQ)

Structured, reproducible end-to-end quantization benchmarks measuring **RTN vs calibrated PTQ quality** and **cold end-to-end wall-clock cost** (calibration + quantization + file write) across algorithms, prompt counts, modes, and sampling-step budgets.

Each model section records its exact **test date, commit ID, hardware/software environment, model SHA-16, and prompt/eval hashes** so new models can be appended over time without invalidating earlier snapshots. For other benchmark categories, see [gpu-benchmarks.md](gpu-benchmarks.md) (per-GPU latency & multi-GPU scaling), [mixed-precision-benchmarks.md](mixed-precision-benchmarks.md) (keep-lists & `main.py plan`), [ptq-optimization-benchmarks.md](ptq-optimization-benchmarks.md) (PTQ speed/RAM/storage & solver ablations), and [benchmarks.md](benchmarks.md) (chronological log).

---

## General Takeaways (Architecture-Agnostic Guide)

Synthesized from 64-sample paired evaluations across 4-bit (`nvfp4`), 8-bit (`int8_tensorwise`), distilled (`cfg=1, steps=8`), and non-distilled (`cfg=5, steps=30`) DiT checkpoints:

| Scenario / Goal | Recommended Recipe | Why |
|---|---|---|
| **Default balanced (8-bit: `int8_tensorwise`, `mxfp8`)** | `algorithm: ldlq`, `mode: global`, `16–32` prompts, `actorder: true` | 8-bit mean quality saturates by 16p (`+2.28 dB`, `-25%` LPIPS over RTN); 32p tightens worst-case tails and win-rate (`53/64`), and cached Hessian bundles cut rebuilds by **4.7×**. |
| **Default balanced (4-bit: `nvfp4`)** | `algorithm: ldlq`, `mode: global`, `32` prompts, `actorder: group`, `options: {input_scale: true, awq: true}`\* | Clear speed/quality inflection point: captures **97% of 64p's SNR gain** (`+2.14 dB`, `-0.085` LPIPS, `62/64` DISTS wins over RTN) in 63% of 64p's cold time, with **3.1× faster** cached rebuilds. *(\*Keep `awq` opt-in for models with huge fused QKV/MLP layers like FLUX.2 Klein where `input_scale` alone can match mean metrics — see [benchmarks.md](benchmarks.md).)* |
| **Maximum tail stability (4-bit)** | `algorithm: ldlq`, `mode: global`, `64` prompts, `actorder: group` | Modest mean lift over 32p (`+0.06 dB`, `-0.006` LPIPS), but strongly improves worst-case outliers (`LPIPS max 0.617 → 0.452`, `SNR min 1.69 → 4.11 dB`). |
| **Non-turbo high-step models (`steps=20–50`, `cfg>1`)** | Keep native `cfg`, shorten calibration `steps` to **`8–15`** (fast: `4–8`) | `steps=4–8` captures **75–85%** of full 30-step gain in **3–4.4× less time**; `steps=15` captures **97%** in **1.8× less time**. Never drop `cfg` to `1.0` on a `cfg>1` model to save time — halving `steps` at native `cfg` costs the same wall-clock time and beats `cfg=1.0` by `+0.31 dB / -0.008 LPIPS`. |
| **Algorithm choice** | Prefer **`ldlq`** over **`gptq`**; **`actorder: group`** over `false` | On identical 32p bundles, `ldlq + actorder: group` is both **faster** (`29.7s` vs `36.3s` GPTQ / `35.3s` `actorder=false`) and **higher quality** across every metric. |
| **When to use `sequential` / `gptaq`** | Tight VRAM (`≤ 2.2 GiB` vs `4.9 GiB` Global on 2B) or very large models where multi-pass Global is impractical | At matched `per_block`, `gptaq` (`alpha=0.25`) edges out `seq ldlq`, **but** on 2B models `global ldlq 32p` still beats both `seq ldlq pb=16` and `seq gptaq pb=8` in quality while running faster and saving a reusable Hessian cache. |
| **Calibration prompt domain** | `prompts/default-64.txt` is a safe universal default | Matching domain prompts (e.g. `danbooru-64.txt` for anime tag models) yields a modest in-domain gain (`+0.15 dB / -0.007 LPIPS`) at the expense of out-of-domain natural prompts (`-1.07 dB`); `default-64.txt` generalizes well to both domains and preserves identical algorithm rankings. |

---

## Methodology

- **Cold total time**: Every `Global` run uses a fresh, empty `--hessian-dir` so `Cold Wall` measures the true first-run end-to-end wall-clock time (**CLI startup + calibration + Hessian/AWQ save + quantization + checkpoint write**). `Cal` is the Hessian (+ piggybacked AWQ) collection phase reported by CLI; `Quant` is the solve + pack + async write phase.
- **Cached reuse**: `Global` bundles are saved on disk once and reused across formats, algorithms, and options. Cached-reuse wall time is measured separately on the exact 32p bundle.
- **Peak memory**: Extracted directly from `--metrics-json` (`memory.peak.vram_alloc`, `vram_reserved`, `ram_peak`).
- **Evaluation**: `main.py compare` with `--pixels final` against the unquantized BF16 reference on **all 64 unseen prompts** (`8 categories × 8 rounds`). `vs RTN` columns report paired head-to-head prompt win-rates (`wins/64`) against the uncalibrated `RTN` baseline on the same prompts and seeds.

---

## 1. Anima Turbo v1.2b (`cfg=1.0`, `steps=8`)

### Environment & Metadata

| Field | Value |
|---|---|
| **Date / Commit** | `2026-12-27` · commit `955dd0e` |
| **Hardware** | NVIDIA GeForce RTX 5090 (32 GiB VRAM) · Intel Core i5-12600K · 62.6 GiB RAM |
| **Software** | Linux 7.0.0 · Python 3.12.3 · PyTorch `2.15.0+cu132` (CUDA 13.2) · Triton `3.9.0` · `comfy-kitchen 0.2.45` · `safetensors 0.8.0` · ComfyUI `v0.50.0-12-g42fcf290e` |
| **Model** | `anima-turbo-v1.2b.safetensors` (`15e47432107d9786`, 3.90 GiB BF16 · 28 blocks, 280 quantized layers, `adaln_modulation` protected by default denylist) |
| **CLIP / VAE** | `qwen_3_06b_base.safetensors` (`cd2a512003e2f9f3`, `qwen_image`) · `qwen_image_vae.safetensors` (`a70580f0213e6796`) |
| **Calibration** | `prompts/default-64.txt` (`b628ada0fe71d5d7`), `steps: 8`, `cfg: 1.0`, `1024×1024`, `max_ram_gb: 16` (+ `prompts/danbooru-64.txt` `51332c5ac65ec9ca` cross-check) |
| **Evaluation** | `samples/dit-natural-64.json` (`bf8db675338d91c3`, 64 samples) and `samples/anime-danbooru-64.json` (`8ed3303cd5c7424e`, 64 samples), `steps=8`, `cfg=1.0`, `1024×1024`, `--pixels final` |

### 1A. NVFP4 — RTN vs Global vs Sequential vs GPTAQ (`dit-natural-64`, N=64)

- **Checkpoint size**: `3.90 GiB → 1.54 GiB` (**2.53× smaller**).
- **Calibrated options**: `options: {input_scale: true, awq: true}`, `actorder: group` (unless noted). `RTN` is uncalibrated pure NVFP4 (4/6 + FP8 sweep).
- **Bundle reuse**: The 32p Hessian + AWQ cache (`4.28 GiB` on disk) drops subsequent builds from **`92.2s` → `29.7s`** (**3.1× faster**, `2.54 GiB` VRAM / `4.00 GiB` RAM).

| Variant | Cold Wall (Cal + Quant) | Peak VRAM (alloc / res) | Peak RAM | Final SNR (p10 / min) | PSNR | MS-SSIM (min) | LPIPS (max) | PatchLP | DISTS | vs RTN (SNR / LPIPS / DISTS) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `nvfp4-rtn` *(baseline)* | **6.9s** (0 + 4.7s) | 0.43 / 0.47 GiB | 1.39 GiB | 7.54 dB (4.77 / 1.04) | 16.12 | 0.7072 (0.4982) | 0.3391 (0.5728) | 0.5758 | 0.1721 | baseline |
| `nvfp4-rtn + input_scale + awq` (32p) | 53.3s | 0.67 / 1.75 GiB | 6.39 GiB | 8.12 dB (5.63 / 1.04) | 16.30 | 0.7274 (0.3893) | 0.3179 (0.6202) | 0.5705 | 0.1569 | 42/64 · 42/64 · 44/64 |
| `global ldlq 8p` | 54.1s (21.8 + 29.9s) | 4.92 / 7.22 GiB | 8.99 GiB | 9.11 dB (5.10 / 2.37) | 17.10 | 0.7612 (0.4969) | 0.2761 (0.5356) | 0.5305 | 0.1295 | 50/64 · 54/64 · 58/64 |
| `global ldlq 16p` | 65.6s (34.6 + 28.6s) | 4.92 / 7.28 GiB | 9.01 GiB | 9.18 dB (4.26 / 0.11) | 17.21 | 0.7591 (0.3334) | 0.2752 (0.6960) | 0.5211 | 0.1287 | 50/64 · 54/64 · 58/64 |
| **`global ldlq 32p`** | **92.2s** (61.6 + 28.3s) · *29.7s cached* | 4.92 / 7.19 GiB | 9.04 GiB | **9.68 dB** (5.58 / 1.69) | **17.58** | **0.7790** (0.4196) | **0.2539** (0.6174) | **0.5032** | **0.1222** | **51/64 · 57/64 · 62/64** |
| **`global ldlq 64p`** | **147.0s** (115.8 + 28.8s) | 4.92 / 7.25 GiB | 9.07 GiB | **9.74 dB** (5.66 / **4.11**) | **17.60** | **0.7847** (**0.5299**) | **0.2480** (**0.4516**) | **0.4917** | **0.1188** | **55/64 · 56/64 · 63/64** |
| `global gptq 32p` *(32p cache)* | *36.3s cached* (~98s cold) | 2.54 / 2.75 GiB | 4.15 GiB | 9.40 dB (6.02 / 0.72) | 17.35 | 0.7714 (0.3517) | 0.2645 (0.7330) | 0.5052 | 0.1275 | 49/64 · 52/64 · 59/64 |
| `global ldlq 32p (actorder=false)` *(32p cache)* | *35.3s cached* (~97s cold) | 2.29 / 2.44 GiB | 3.91 GiB | 9.45 dB (6.17 / 1.45) | 17.40 | 0.7704 (0.4175) | 0.2628 (0.6259) | 0.5003 | 0.1252 | 50/64 · 54/64 · 62/64 |
| `seq ldlq pb=4` *(auto-chain)* | 55.3s | **1.79 / 2.03 GiB** | 7.38 GiB | 8.94 dB (5.14 / 1.97) | 16.97 | 0.7521 (0.4505) | 0.2818 (0.6014) | 0.5234 | 0.1308 | 45/64 · 50/64 · 60/64 |
| `seq ldlq pb=8` *(auto-chain)* | 75.8s | **1.79 / 2.09 GiB** | 8.52 GiB | 9.12 dB (5.05 / 1.27) | 17.12 | 0.7623 (0.3994) | 0.2703 (0.6551) | 0.5196 | 0.1279 | 48/64 · 54/64 · 62/64 |
| `seq ldlq pb=16` *(auto-chain)* | 115.5s | **1.79 / 2.12 GiB** | 10.16 GiB | 9.53 dB (5.86 / 0.15) | 17.45 | 0.7727 (0.3405) | 0.2613 (0.7500) | 0.5106 | 0.1234 | 53/64 · 54/64 · 62/64 |
| `seq gptaq pb=4` (`α=0.25`, dual-chain) | 151.8s | 2.16 / 2.38 GiB | 8.82 GiB | 9.03 dB (5.19 / 2.75) | 17.00 | 0.7598 (0.5016) | 0.2777 (0.5389) | 0.5342 | 0.1309 | 46/64 · 50/64 · 63/64 |
| `seq gptaq pb=8` (`α=0.25`, dual-chain) | 250.7s | 2.16 / 2.41 GiB | 10.18 GiB | 9.20 dB (4.38 / 0.83) | 17.24 | 0.7594 (0.3734) | 0.2741 (0.7018) | 0.5247 | 0.1275 | 49/64 · 54/64 · 62/64 |
| `global ldlq 32p` *(cal: `danbooru-64`)* | 93.0s (62.2 + 28.4s) | 4.92 / 7.16 GiB | 9.05 GiB | 8.61 dB (4.34 / 2.40) | 16.80 | 0.7423 (0.4237) | 0.2947 (0.5430) | 0.5420 | 0.1387 | 44/64 · 49/64 · 56/64 |

*GPTAQ guard telemetry: `pb=4` accepted 221/221 (trust-capped 30/221 = 14%); `pb=8` accepted 221/221 (trust-capped 28/221 = 13%).*

### 1B. NVFP4 Domain Cross-Check (`anime-danbooru-64`, N=64)

Evaluating the exact same 14 checkpoints on `samples/anime-danbooru-64.json` (64 anime tag prompts) confirms two points:
1. **Algorithm and sample-count rankings are domain-invariant**: `Global LDLQ 64p ≥ 32p > ao=0 / GPTQ ≥ Seq LDLQ pb=16 > Global 16p ≥ Seq GPTAQ pb=8 ≥ Global 8p ≥ Seq pb=4 > RTN`.
2. **`default-64.txt` vs `danbooru-64.txt` trade-off**:

| Calibration Prompts (`global ldlq 32p`) | Eval: `dit-natural-64` (SNR / LPIPS / DISTS) | Eval: `anime-danbooru-64` (SNR / LPIPS / DISTS) |
|---|---|---|
| `prompts/default-64.txt` (natural language) | **9.68 dB / 0.2539 / 0.1222** | 7.61 dB / 0.3009 / 0.1170 (`58/64` DISTS vs RTN) |
| `prompts/danbooru-64.txt` (anime tags) | 8.61 dB / 0.2947 / 0.1387 (`-1.07 dB`) | **7.76 dB / 0.2937 / 0.1148** (`+0.15 dB`, `59/64` DISTS) |

Full 14-arm table on `samples/anime-danbooru-64.json` (N=64):

| Variant | Final SNR (p10 / min) | PSNR | MS-SSIM (min) | LPIPS (max) | PatchLP | DISTS | vs RTN (SNR / LPIPS / DISTS) |
|---|---:|---:|---:|---:|---:|---:|---|
| `nvfp4-rtn` *(baseline)* | 6.72 dB (4.30 / 1.47) | 14.53 | 0.6549 (0.3258) | 0.3434 (0.5809) | 0.6101 | 0.1525 | baseline |
| `nvfp4-rtn + input_scale + awq` (32p) | 6.53 dB (3.60 / 1.56) | 14.20 | 0.6408 (0.3393) | 0.3545 (0.6000) | 0.6252 | 0.1456 | 36/64 · 36/64 · 37/64 |
| `global ldlq 8p` | 7.28 dB (3.28 / 1.18) | 15.06 | 0.6797 (0.3570) | 0.3187 (0.6088) | 0.6023 | 0.1242 | 41/64 · 40/64 · 54/64 |
| `global ldlq 16p` | 7.40 dB (3.74 / 2.07) | 15.09 | 0.6837 (0.3549) | 0.3112 (0.5937) | 0.5875 | 0.1223 | 41/64 · 44/64 · 57/64 |
| **`global ldlq 32p`** *(cal: `default-64`)* | **7.61 dB** (3.70 / 1.87) | 15.20 | 0.6926 (0.3385) | 0.3009 (0.6070) | 0.5787 | 0.1170 | **49/64 · 48/64 · 58/64** |
| **`global ldlq 64p`** *(cal: `default-64`)* | **7.65 dB** (3.87 / 1.92) | 15.22 | 0.6937 (0.3652) | **0.2981** (0.5787) | **0.5729** | 0.1173 | 46/64 · 47/64 · 58/64 |
| `global gptq 32p` | 7.50 dB (4.31 / 1.88) | 15.25 | 0.6888 (0.3471) | 0.3077 (0.6027) | 0.5959 | 0.1242 | 47/64 · 48/64 · 54/64 |
| `global ldlq 32p (actorder=false)` | 7.59 dB (3.87 / 1.69) | 15.27 | 0.6931 (0.3384) | 0.3014 (0.6155) | 0.5792 | 0.1180 | 41/64 · 42/64 · 57/64 |
| `seq ldlq pb=4` | 7.27 dB (4.29 / 2.34) | 14.93 | 0.6784 (0.3949) | 0.3147 (0.5361) | 0.5849 | 0.1225 | 41/64 · 42/64 · 55/64 |
| `seq ldlq pb=8` | 7.32 dB (3.92 / 1.96) | 15.04 | 0.6805 (0.3615) | 0.3147 (0.6017) | 0.5925 | 0.1264 | 39/64 · 39/64 · 56/64 |
| `seq ldlq pb=16` | 7.42 dB (3.74 / 1.85) | 15.19 | 0.6819 (0.3577) | 0.3126 (0.5575) | 0.5870 | 0.1191 | 44/64 · 42/64 · 57/64 |
| `seq gptaq pb=4` (`α=0.25`) | 7.33 dB (4.15 / 1.83) | 15.06 | 0.6819 (0.3989) | 0.3118 (0.5572) | 0.5909 | 0.1174 | 39/64 · 38/64 · 59/64 |
| `seq gptaq pb=8` (`α=0.25`) | 7.40 dB (3.35 / 1.40) | 15.08 | 0.6780 (0.3510) | 0.3115 (0.5979) | 0.5824 | 0.1223 | 42/64 · 42/64 · 56/64 |
| **`global ldlq 32p`** *(cal: `danbooru-64`)* | **7.76 dB** (4.05 / 1.25) | **15.38** | **0.6988** (0.3439) | **0.2937** (0.6180) | 0.5801 | **0.1148** | 45/64 · 47/64 · **59/64** |

### 1C. INT8 ConvRot 256 — 8-Bit Control (`dit-natural-64`, N=64)

- **Checkpoint size**: `3.90 GiB → 2.26 GiB` (**1.73× smaller**).
- **Inference speed (steady, 8 steps)**: BF16 `0.988 s/img` → INT8 **`0.656 s/img`** (**1.51× faster**).
- **Bundle reuse**: Reusing the `2.30 GiB` 32p Hessian bundle drops build time from **`75.8s` → `16.2s`** (**4.7× faster**, `2.53 GiB` VRAM / `1.78 GiB` RAM).

| Variant (`int8_tensorwise`, `actorder=true`) | Cold Wall (Cal + Quant) | Peak VRAM (alloc / res) | Peak RAM | Final SNR (p10 / min) | PSNR | MS-SSIM (min) | LPIPS (max) | PatchLP | DISTS | vs RTN (SNR / LPIPS / DISTS) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `int8-rtn` *(baseline)* | **6.4s** (0 + 4.3s) | 0.33 / 0.38 GiB | 1.22 GiB | 18.00 dB (12.40 / 8.74) | 24.60 | 0.9403 (0.7760) | 0.0743 (0.2539) | 0.2365 | 0.0409 | baseline |
| `global ldlq 16p` | 52.5s (32.4 + 17.8s) | 4.92 / 7.03 GiB | 4.62 GiB | **20.28 dB** (**14.34** / 6.85) | **26.31** | **0.9556** (0.7235) | **0.0556** (0.3207) | 0.1908 | **0.0318** | 48/64 · 48/64 · 46/64 |
| **`global ldlq 32p`** | **75.8s** (58.8 + 14.6s) · *16.2s cached* | 4.92 / 7.09 GiB | 4.62 GiB | 20.24 dB (12.75 / 8.38) | 26.04 | 0.9528 (0.7823) | 0.0578 (0.2459) | **0.1880** | 0.0323 | **52/64 · 53/64 · 47/64** |
| `seq ldlq pb=4` *(auto-chain)* | 38.4s | **1.78 / 1.91 GiB** | 7.19 GiB | 19.05 dB (13.38 / 9.99) | 25.38 | 0.9515 (0.8390) | 0.0620 (0.1914) | 0.2160 | 0.0339 | 43/64 · 42/64 · 44/64 |
| `seq gptaq pb=4` (`α=0.25`, dual-chain) | 125.5s | 2.15 / 2.34 GiB | 8.46 GiB | 19.30 dB (12.50 / **11.08**) | 25.42 | 0.9522 (0.8262) | 0.0607 (**0.1803**) | 0.2046 | 0.0356 | 42/64 · 43/64 · 46/64 |

*GPTAQ guard telemetry: accepted 221/221 (trust-capped 82/221 = 37%).*

### 1D. NVFP4 `scale_sweep` & `four_over_six` Ablation (`dit-natural-64`, N=64)

Isolates the three valid NVFP4 block-scaling modes (`scale_sweep: false` legacy `448`, `scale_sweep: true + four_over_six: false` `448`, and `scale_sweep: true + four_over_six: true` `256` default) on both uncalibrated RTN and calibrated Global LDLQ 32p (`options: {input_scale: true, awq: true}`, `actorder: group`, sharing one 32p Hessian+AWQ bundle; `scale_sweep: false` falls back to `actorder: true` since on-the-fly `fit_group` requires `scale_sweep`). Measured on the same RTX 5090 environment after the NVFP4 `scale_sweep`/`four_over_six` gate update.

#### RTN (zero calibration, paired wins vs `legacy`)

| Variant | Wall | Weight SQNR | Final SNR (p10 / min) | PSNR | MS-SSIM (min) | LPIPS (max) | PatchLP | DISTS | vs Legacy (SNR / LPIPS / DISTS) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `scale_sweep: false` *(legacy 448)* | 6.4s | 20.47 dB | 6.74 dB (3.05 / 1.35) | 15.34 | 0.6737 (0.3952) | 0.3804 (0.5886) | 0.6140 | 0.1967 | baseline |
| `scale_sweep: true, four_over_six: false` *(448)* | 7.0s | **21.79 dB** | 7.52 dB (4.42 / 1.28) | 16.00 | 0.7007 (0.3761) | **0.3379** (**0.5659**) | 0.5812 | **0.1671** | 45/64 · 47/64 · **58/64** |
| **`scale_sweep: true, four_over_six: true`** *(256, default)* | **6.9s** | **21.79 dB** | **7.54 dB** (**4.77** / 1.04) | **16.12** | **0.7072** (**0.4982**) | 0.3391 (0.5728) | **0.5758** | 0.1721 | **46/64 · 49/64** · 54/64 |

#### Global LDLQ 32p (`input_scale + awq`, `actorder: group`, paired wins vs `legacy`)

| Variant | Build (Cal + Quant) | Weight SQNR | Final SNR (p10 / min) | PSNR | MS-SSIM (min) | LPIPS (max) | PatchLP | DISTS | vs Legacy (SNR / LPIPS / DISTS) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `scale_sweep: false` *(legacy 448)* | 82.6s (61.4 + 18.8s) | 16.64 dB | 9.27 dB (5.37 / **1.84**) | 17.13 | 0.7642 (**0.4288**) | 0.2711 (0.6284) | 0.5283 | 0.1284 | baseline |
| `scale_sweep: true, four_over_six: false` *(448)* | *36.5s cached* (~98s cold) | 18.44 dB | 9.55 dB (5.44 / 0.76) | 17.41 | 0.7700 (0.3770) | 0.2604 (0.6964) | 0.5069 | 0.1241 | 36/64 · 34/64 · 37/64 |
| **`scale_sweep: true, four_over_six: true`** *(256, default)* | *36.1s cached* (~98s cold) | **18.46 dB** | **9.68 dB** (**5.58** / 1.69) | **17.58** | **0.7788** (0.4193) | **0.2540** (**0.6175**) | **0.5032** | **0.1221** | **42/64 · 42/64 · 43/64** |

- **Takeaway**: On RTN, the 126-candidate `scale_sweep` accounts for the bulk of the gain (`+0.78 dB / -0.0425 LPIPS / 58/64 DISTS` for `+0.5s`), while `four_over_six` improves `p10` (`+0.35 dB`), `MS-SSIM min` (`+0.122`), and `PatchLP` at `0s` extra cost. Under calibrated PTQ (`LDLQ 32p`), `four_over_six`'s `256 → 448` (`1.75×`) top-end headroom becomes decisive: without it, `sweep (448)` clips post-feedback overshoots (`SNR min 0.76`, `LPIPS max 0.696`), whereas **`scale_sweep: true + four_over_six: true`** wins every mean and perceptual metric (`+0.41 dB` over legacy, `+0.13 dB / -0.0064 LPIPS` over `sweep 448`, `42–43/64` wins) at identical speed.

### 1E. Attention Backend Comparison — SDPA vs FlashAttention vs CK INT8 Attention (`dit-natural-64[:16]`, N=16)

Compares ComfyUI's stock default (`attention_pytorch` / PyTorch 2.15 SDPA) against `--attention flash` (`flash_attn 2.8.4`) and `--attention ck` (`comfy_kitchen.int8_attention` / `--use-ck-attention`) across BF16, INT8 ConvRot (LDLQ 64p), and NVFP4 (LDLQ 64p + AWQ + `input_scale` + `actorder: group`) on `anima-turbo-v1.2b` (8 steps, `cfg=1.0`, `1024×1024`, RTX 5090).

#### Inference speed (median of 5 after 2 warmups, 8 steps, 1024 px)

| Model | SDPA (`pytorch`, default) | Flash (`flash_attn 2.8.4`) | CK INT8 (`comfy_kitchen`) |
|---|---:|---:|---:|
| `bf16` | 0.982s (8.15 it/s) | 0.981s (1.00×) | **0.888s (1.11×)** |
| `int8` (`int8_tensorwise`) | **0.648s (12.35 it/s)** | **0.648s (1.00×)** | 0.681s (0.95×) |
| `nvfp4` (`4/6 + sweep + awq + inscale`) | 0.746s (10.73 it/s) | **0.742s (1.01×)** | 0.779s (0.96×) |

#### Fidelity & attention drift (N=16, `--pixels final`)

| Comparison | Final SNR (min) | PSNR | MS-SSIM | LPIPS | PatchLP | DISTS |
|---|---:|---:|---:|---:|---:|---:|
| `bf16 (flash)` vs `bf16 (sdpa)` *(attention drift only)* | 25.43 dB (9.85) | 30.48 | 0.9742 | 0.0335 | 0.1434 | 0.0164 |
| `bf16 (ck)` vs `bf16 (sdpa)` *(attention drift only)* | 19.20 dB (6.25) | 26.03 | 0.9385 | 0.0738 | 0.2147 | 0.0344 |
| `int8 (sdpa)` vs `bf16 (sdpa)` | **20.66 dB** (**10.33**) | **27.03** | **0.9597** | **0.0498** | **0.1800** | **0.0259** |
| `int8 (flash)` vs `bf16 (flash)` / vs `bf16 (sdpa)` | 20.13 / 19.83 dB | 26.77 / 26.54 | 0.9522 / 0.9527 | 0.0590 / 0.0570 | 0.1961 / 0.2068 | 0.0300 / 0.0290 |
| `int8 (ck)` vs `bf16 (ck)` / vs `bf16 (sdpa)` | 19.34 / 17.88 dB | 25.85 / 24.78 | 0.9486 / 0.9438 | 0.0630 / 0.0676 | 0.1872 / 0.2203 | 0.0311 / 0.0378 |
| `nvfp4 (sdpa)` vs `bf16 (sdpa)` | 9.66 dB (6.35) | 17.75 | 0.7955 | 0.2302 | 0.4889 | 0.1092 |
| `nvfp4 (flash)` vs `bf16 (flash)` / vs `bf16 (sdpa)` | 9.72 / 9.71 dB | 17.81 / 17.81 | 0.7999 / 0.7977 | 0.2281 / 0.2318 | 0.4804 / 0.4777 | 0.1089 / 0.1098 |
| `nvfp4 (ck)` vs `bf16 (ck)` / vs `bf16 (sdpa)` | 9.65 / 9.69 dB (`min 2.86`) | 17.69 / 17.84 | 0.7726 / 0.7793 | 0.2510 / 0.2448 | 0.4715 / 0.4783 | 0.1153 / 0.1145 |

- **Why SDPA stays default**: PyTorch 2.15 CUDA SDPA matches `flash_attn 2.8.4` in speed across all three tested architectures (`0.99×–1.01×` on Anima 3.9 GiB, Moss Image 9.7 GiB, and Krea2 Turbo 25 GiB, plus `19.47s` vs `19.22s` on 8p×8s Anima calibration), avoids ComfyUI `attention_flash` masked-attention warning spam, and preserves bit-level cache/Hessian parity (`flash` drifts BF16 by `14.2–25.4 dB` and moves calibration Hessians by up to `0.81%`).

#### Cross-architecture spot check — Krea2 Turbo & Moss Image (`dit-natural-64[:8]`, N=8, 1024 px)

Measured via `main.py compare --attention {sdpa,flash,ck} --max-samples 8 --pixels final` (steady median of 7 samples after warmup 1):

| Model (size · steps / CFG) | Format | SDPA (default) | Flash (`2.8.4`) | CK INT8 (`comfy_kitchen`) | `CK` vs `BF16 SDPA` (SNR / LPIPS / DISTS) |
|---|---|---:|---:|---:|---|
| **Krea2 Turbo** (25 GiB · 8s / 1.0) | BF16 | 5.49s | 5.54s (0.99×) | 5.33s (1.03×) | 11.31 dB (min 1.03) / 0.1829 / 0.0545 |
| | INT8 ConvRot | 2.82s | 2.83s (1.00×) | **2.60s (1.09×)** | 11.33 dB / 0.1486 / 0.0490 *(SDPA: 10.95 / 0.1624)* |
| | NVFP4 LDLQ | 2.18s | 2.17s (1.00×) | **1.93s (1.13×)** | 6.19 dB / 0.2821 / 0.0856 *(SDPA: 6.08 / 0.2917)* |
| **Moss Image** (9.7 GiB · 30s / 5.0) | BF16 | 18.93s | 18.89s (1.00×) | **17.77s (1.07×)** | 15.31 dB (min 10.83) / 0.0300 / 0.0184 |
| | INT8 LDLQ | 9.09s | 9.02s (1.01×) | **8.00s (1.14×)** | 12.87 dB / 0.0462 / 0.0262 *(SDPA: 13.81 / 0.0422)* |
| | NVFP4 LDLQ+IS | 7.55s | 7.48s (1.01×) | **6.45s (1.17×)** | 5.71 dB / 0.1744 / 0.0851 *(SDPA: 5.62 / 0.1743)* |

- **CK INT8 Attention trade-off**: On small models like Anima 1.2B (3.9 GiB) at 1024 px, per-call Q/K/V quantization overhead makes quantized INT8/NVFP4 4–5% slower (`0.95–0.96×`), while BF16 speeds up `1.11×` at `19.20 dB / LPIPS 0.0738` drift. On larger DiTs where linear quantization shrinks GEMM time so attention dominates, CK INT8 delivers clear speedups — **1.09–1.13× on Krea2 Turbo** and **1.14–1.17× on Moss Image** (saving `1.10 s/img` on Moss NVFP4 with essentially zero extra LPIPS/DISTS loss over SDPA: `0.1744` vs `0.1743`). Distilled 8-step models (Krea2 Turbo) show higher worst-case tail variance under CK (`BF16 ck vs sdpa` min SNR `1.03 dB`), whereas 30-step CFG models (Moss Image) stay tightly aligned (`BF16 ck vs sdpa` LPIPS `0.0300`, min SNR `10.83 dB`).

### 1F. INT8 Preset Refinement — `cross_attn.{k,v}` BF16, Multi-Resolution/AR, and `scale: mse` vs `amax` (64 Pooled Samples)

Evaluated `2026-12-28` (commit `18a664c`, RTX 5090, `prompts/default-64.txt`, `cfg=1.0`, `steps=8`) to tune `configs/anima-int8.yaml` across two resolutions (`1024×1024`, `1536×1536`) and two domains (`samples/dit-natural-64.json[:16]`, `samples/anime-danbooru-64.json[:16]` → **64 pooled paired samples** per candidate):

- **`cross_attn.{k,v}_proj` BF16 inference speed** (authentic 2-checkpoint interleaved AB/BA in ComfyUI, 56 layers = `+112 MiB` / `6.7%` of quantized block weights):
  - `cfg=1.0, 8s` (`1024px`): BF16 **`0.630s`** vs INT8 `0.640s` (`-9.1 ms`, **`-1.4%` faster**; Python `QuantizedTensor` launch overhead shows at short `B=1` kernels).
  - `cfg=1.0, 8s` (`1536px`): INT8 `1.762s` vs BF16 `1.764s` (`+2.0 ms`, `+0.11%`).
  - `cfg=5.0, 30s` (`1024px` / `1536px`, `B=2`, `M=1024`): INT8 `4.372s` / `13.310s` vs BF16 `4.383s` / `13.329s` (`+10.6 ms` / `+18.8 ms`, `+0.14–0.24%` — GPU-bound so CPU dispatch hides behind queue).
  - Bottom line: keeping `cross_attn.{k,v}_proj` in BF16 has **essentially zero speed cost** across all regimes while keeping text-embedding projections lossless and eliminating text-domain calibration drift.

#### Pooled 64-Sample Quality (`16 nat-1024 + 16 dan-1024 + 16 nat-1536 + 16 dan-1536`)

| Variant (`default-64`, `global ldlq`) | Quant Layers | Weight SQNR (min) | Final SNR (p10 / min) | PSNR | MS-SSIM | LPIPS (med / max / `>0.10`) | PatchLP | DISTS (`p90`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `old-best` *(32p, `1024`, `amax`, `ao=1`)* | 280 | 39.33 dB (37.46) | 19.17 (11.89 / 7.4) | 25.50 | 0.9434 | 0.0626 (0.0450 / 0.369 / 11) | 0.2205 | 0.0297 (0.0487) |
| `mix64-amax-ao1-kv` *(64p mix, `amax`, `ao=1`, `kv` BF16)* | 224 | 39.48 dB (37.56) | 18.99 (11.93 / 7.8) | 25.61 | 0.9441 | 0.0640 (0.0496 / 0.346 / 10) | 0.2268 | 0.0303 (0.0539) |
| **`mix64-mse-ao1-kv`** *(64p mix, `mse`, `ao=1`, `kv` BF16 — **adopted**)* | **224** | **39.53 dB (37.61)** | 19.17 (12.34 / **8.7**) | 25.57 | **0.9510** | **0.0556** (0.0382 / **0.223** / **9**) | **0.2084** | **0.0286** (**0.0460**) |
| `mix64-amax-ao1-b0kv` *(+ `blocks.0` BF16)* | 216 | 39.46 dB (37.56) | 19.44 (12.18 / 8.0) | 25.79 | 0.9446 | 0.0616 (0.0406 / 0.313 / 11) | 0.2097 | 0.0294 (0.0535) |
| `mix64-mse-ao1-b0kv` *(+ `blocks.0` BF16)* | 216 | 39.51 dB (37.61) | 18.45 (**12.56** / 8.5) | 25.17 | 0.9462 | 0.0624 (0.0470 / 0.306 / 11) | 0.2398 | 0.0308 (0.0520) |
| `mix64-mse-ao0-b0kv` *(`ao=0`, + `blocks.0` BF16)* | 216 | 39.42 dB (37.08) | **19.58** (12.37 / 6.8) | **26.11** | 0.9466 | 0.0613 (**0.0370** / 0.432 / 12) | **0.2078** | 0.0289 (0.0571) |

- **Adopted into `configs/anima-int8.yaml`** (`mix64-mse-ao1-kv`):
  1. **`scale: mse` over `amax`**: beats paired `mix64-amax-ao1-kv` **`36/64`** across SNR (`+0.18 dB`), LPIPS (`-0.0084`, `-13.1%`), and DISTS (`-0.0017`), with higher weight SQNR (`39.53` vs `39.48 dB`) and far tighter worst-case tail (`LPIPS max 0.223` vs `0.346`).
  2. **`actorder: true` over `false`**: improves worst-layer weight SQNR by `+0.53 dB` (`37.61` vs `37.08 dB`) and prevents high-resolution outliers (`1536px` Danbooru `LPIPS max 0.178` vs `0.432`).
  3. **`cross_attn.{k,v}_proj` BF16 + 64p `[1024, 1536]` × `["1:1", "2:3", "3:2"]`** (with `blocks.0` kept quantized): beats previous `configs/anima-int8.yaml` (`old-best`) across LPIPS (`-11.2%`, `0.0626 → 0.0556`), LPIPS max (`-39.6%`, `0.369 → 0.223`), MS-SSIM (`+0.0076`), PatchLP (`-5.5%`), DISTS (`-3.7%`), and `SNR min` (`+1.3 dB`).

---

## 2. Anima Aesthetic v1.1 — Short-Step & CFG Calibration Study (`cfg=5.0`, `steps=30`)

Tests whether a standard non-distilled CFG model (`cfg=5.0`, `steps=30`) can be calibrated with fewer steps (or `cfg=1.0`) without paying the full 30-step × 2-CFG-pass cost.

### Environment & Metadata

| Field | Value |
|---|---|
| **Date / Commit** | `2026-12-27` · commit `955dd0e` |
| **Hardware / Software** | Same RTX 5090 / PyTorch `2.15.0+cu132` / ComfyUI `v0.50.0-12-g42fcf290e` environment as Section 1 |
| **Model** | `anima-aesthetic-v1.1.safetensors` (`3c1868387a3a1ff5`, 3.90 GiB BF16 · 28 blocks, 280 quantized layers) |
| **Calibration** | `prompts/default-64.txt` (`b628ada0fe71d5d7`), `nvfp4` (`options: {input_scale: true, awq: true}`), `Global LDLQ 32p`, `actorder: group`, `1024×1024`, `max_ram_gb: 16` |
| **Evaluation** | `samples/dit-natural-64.json` (`bf8db675338d91c3`, 64 samples), **native `steps=30`, `cfg=5.0`**, `1024×1024`, `--pixels final` |

### Results (NVFP4, N=64, Evaluated at Native `steps=30, cfg=5.0`)

- **Inference speed (steady, 30 steps, CFG 5.0)**: BF16 `7.004 s/img` → NVFP4 **`3.82 s/img`** (**1.83× faster**).

| Variant (`Global LDLQ 32p`, `actorder=group`) | Cold Wall (Cal + Quant) | Speedup vs `steps=30` | Peak VRAM (alloc / res) | Peak RAM | Final SNR (p10 / min) | PSNR | MS-SSIM (min) | LPIPS (max) | PatchLP | DISTS | vs RTN (SNR / LPIPS / DISTS) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `nvfp4-rtn` *(baseline)* | **7.6s** (0 + 5.4s) | — | 0.43 / 0.47 GiB | 1.39 GiB | 6.63 dB (3.66 / 2.50) | 15.09 | 0.6053 (0.2383) | 0.4432 (0.7500) | 0.6913 | 0.2277 | baseline |
| **`steps=4, cfg=5.0`** | **92.8s** (59.3 + 31.1s) | **4.4× faster** | 5.12 / 7.56 GiB | 8.84 GiB | 8.38 dB (4.83 / 2.74) | 16.32 | 0.6714 (0.2703) | 0.3773 (0.7484) | 0.6180 | 0.1973 | **57/64 · 56/64** · 57/64 |
| **`steps=8, cfg=5.0`** | **140.4s** (108.2 + 29.8s) | **2.9× faster** | 5.12 / 7.66 GiB | 9.01 GiB | 8.28 dB (5.14 / 2.41) | 16.30 | 0.6686 (0.2487) | 0.3771 (0.7511) | 0.6177 | 0.1935 | 51/64 · 53/64 · **61/64** |
| **`steps=15, cfg=5.0`** | **225.4s** (194.0 + 29.0s) | **1.8× faster** | 5.12 / 7.69 GiB | 9.35 GiB | **8.62 dB** (**5.53** / **2.91**) | 16.57 | 0.6810 (0.2729) | 0.3680 (0.7930) | 0.5964 | 0.1975 | 55/64 · 54/64 · 57/64 |
| `steps=30, cfg=5.0` *(native)* | 409.8s (378.5 + 28.9s) | 1.0× | 5.12 / 7.75 GiB | 9.40 GiB | **8.69 dB** (5.16 / 2.25) | **16.64** | **0.6824** (**0.4111**) | **0.3549** (**0.6036**) | **0.5819** | **0.1849** | 51/64 · 54/64 · **61/64** |
| `steps=8, cfg=1.0` *(CFG dropped)* | 94.5s (62.5 + 29.6s) | 4.3× faster | 4.92 / 7.53 GiB | 9.04 GiB | 8.07 dB (5.61 / 2.32) | 16.14 | 0.6684 (0.4082) | 0.3852 (0.6054) | 0.6070 | 0.2008 | 54/64 · 53/64 · 55/64 |

### Key Takeaways from Section 2

1. **Short-step calibration works**: On a 30-step CFG=5 model, `steps=4` (`92.8s`) already delivers **85% of the full 30-step SNR gain** (`+1.75` vs `+2.06 dB`) and **75% of the LPIPS gain** (`-0.0659` vs `-0.0883`) at **4.4× lower wall-clock time**; `steps=15` (`225.4s`) reaches **97% of native 30-step SNR** (`8.62` vs `8.69 dB`) in nearly half the time. Full `steps=30` (`409.8s`) still earns the best final perceptual tail (`LPIPS max 0.604`, `MS-SSIM min 0.411`, `DISTS 0.1849`), making `8–15` steps the practical default and `30` steps an overnight/final-release option.
2. **Keep native CFG instead of dropping to `cfg=1.0`**: `steps=4, cfg=5.0` (`92.8s`) and `steps=8, cfg=1.0` (`94.5s`) execute the exact same number of model forward passes (8 NFE/prompt), yet keeping `cfg=5.0` outperforms `cfg=1.0` across SNR (`+0.31 dB`), PSNR (`+0.18`), LPIPS (`-0.0079`), and DISTS (`-0.0035`) because the Hessian captures both conditional and unconditional activation distributions.

---

## 3. MossTard v1 (`MOSSImage`, `cfg=5.0`, `steps=30`) — INT8 ConvRot Calibration & Multi-Resolution Study

High-fidelity `int8_tensorwise` (ConvRot 256) calibration study on a 42-block fused-QKV DiT (`MOSSImage`, 9.62 GiB BF16) with `layers.0` kept in BF16 (164/168 block linears quantized) and custom-node `moss_engrams.weight` (`[5002, 4, 4096]` BF16) + all 13 `engram.*` / `mosstard.*` / `vocab_json` source `__metadata__` keys preserved intact. Evaluated against an unfused all-block RTN INT8 ConvRot 256 baseline (`MossTard_v1_int8_convrot`, 252 quantized layers).

### Environment & Metadata

| Field | Value |
|---|---|
| **Date / Commit** | `2026-12-28` · commit `7c0e916` *(+ metadata preservation, `ditquant_config` embedding, `resolve_block_module` `ModuleDict` chaining fix, SHA cache-hit fix, and sequential timing isolation)* |
| **Hardware / Software** | Same RTX 5090 (32 GiB VRAM) / PyTorch `2.15.0+cu132` / Triton `3.9.0` / `comfy-kitchen 0.2.45` / ComfyUI `v0.50.0` environment as Section 1 |
| **Model** | `MossTard_v1_bf16.safetensors` (`afbbe43dd205ec99`, 9.62 GiB BF16 · 42 blocks `layers.0..41` × 4 fused linears `qkv`/`o`/`ffn_up_gate`/`ffn_down` = 168 layers; `layers.0` kept BF16 → 164 quantized) |
| **Baseline** | `MossTard_v1_int8_convrot.safetensors` (`df403688cbb260be`, 5.19 GiB · unfused RTN `int8_tensorwise` ConvRot 256 across all 42 blocks, 252 quantized layers) |
| **CLIP / VAE** | `qwen3.5_9b_bf16.safetensors` (`moss_image`) · `flux2-vae.safetensors` (`db0842e1`) |
| **Calibration** | `user/prompts/noob2prompt-64.txt` (`54633c68b7f3045a`) & `prompts/default-64.txt` (`b628ada0fe71d5d7`), `steps: 16`, `cfg: 5.0`, `euler/simple`, `resolution: [1024, 1536]` (`32×1024 + 32×1536`) vs `1024`-only control, `max_prompts: 64` (global) / `per_block: 4` (sequential) |
| **Evaluation** | `user/samples/noob2prompt-128.json` (`79d41d3cfe9fd120`, 0 prompt overlap with calibration), native **`steps=30`, `cfg=5.0`, `euler/simple`**, `--pixels final`: 16p & 32p screening @ `1024×1024`, 8p spot check @ `1536×1536`, and **128p final verification @ `1024×1024`** |

- **Checkpoint size**: `9.62 GiB → 5.30 GiB` (**1.82× smaller**, including untouched `moss_engrams.weight` and 195 KB `vocab_json`).
- **Inference speed (steady, 30 steps, CFG 5.0)**:
  - `1024×1024`: BF16 `20.39 s/img` → INT8 **`10.10 s/img`** (**2.02× faster**; keeping `layers.0` in BF16 adds `<0.01 s/img` vs all-block INT8 `10.095 s/img`).
  - `1536×1536`: BF16 `52.43 s/img` → INT8 **`29.56 s/img`** (**1.77× faster**).
- **Bundle reuse**: Reusing a `3.7 GiB` 64p Hessian bundle cuts build time from **~27 min → `24.1–24.9s`** (**~67× faster**, `1.8 GiB` VRAM / `2.1 GiB` RAM).

### 3A. Solver Knob Probe (9-Way Offline Hessian `compare-weights`, 1024px `noob2-64` Bundle)

All 9 variants share one cached 64p × 16s `cfg=5.0` 1024px Hessian bundle (`afbbe43dd205ec99-a95369dfc8ab.safetensors`, 164 quantized layers):

| Solver Variant | Mean SQNR (min) | Mean `w_err` | Max NMSE | Verdict |
|---|---:|---:|---:|---|
| **`ldlq` + `scale: mse` + `actorder: true` + `convrot: 256` (`damp=0.01`)** | **39.21 dB** (37.82) | **0.004077** | **0.000036** | **Best solver** |
| `ldlq` + `scale: mse` + `actorder: true` + `refit_channel: ls` | 39.21 dB (37.82) | 0.004076 | 0.000036 | Virtually identical to `mse` alone |
| `ldlq` + `scale: amax` + `actorder: true` + `convrot: 256` | 39.12 dB (37.80) | 0.004127 | 0.000037 | Solid baseline; kept for E2E `amax` vs `mse` test |
| `gptq` + `scale: amax` + `actorder: true` + `convrot: 256` | 39.12 dB (37.80) | 0.004127 | 0.000037 | Identical to `ldlq` |
| `ldlq` + `scale: amax` + `actorder: true` + `refit_channel: ls` / `energy` | 39.12 dB (37.80) | 0.004126 | 0.000037 | Negligible delta (`-0.000001`) |
| `ldlq` + `scale: amax` + `actorder: false` + `convrot: 256` | 39.10 dB (**37.95**) | 0.004158 | 0.000038 | Slightly worse `w_err` than `actorder: true` |
| `ldlq` + `scale: amax` + `actorder: true` + `damp: 0.005` | 39.01 dB (37.21) | 0.004156 | 0.000040 | Worse tail SQNR (`-0.59 dB`) |
| `ldlq` + `scale: amax` + `actorder: true` + `convrot: false` | 37.94 dB (34.69) | 0.004734 | 0.000073 | **Eliminated** (`-1.18 dB`, `2×` max NMSE) |

### 3B. Stage 1 Screening (`noob2prompt-128`, 16p & 32p @ 1024×1024 + 8p @ 1536×1536)

#### Build Cost & 16-Sample Initial Screening @ `1024×1024` (`output/results/moss-int8-screen-16-1024.json`)

| Candidate (`layers.0` BF16, `convrot: 256`, `actorder: true`) | Build Wall (Cal + Quant) | Peak VRAM / RAM | 16p SNR (p10 / min) | PSNR | MS-SSIM | LPIPS (med / max) | DISTS | PatchLP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `MossTard_v1_int8_convrot` *(RTN baseline)* | — | — | 11.93 (8.73 / 5.23) | 23.24 | 0.9281 | 0.0604 (0.0497 / 0.1670) | 0.0259 | 0.1999 |
| `g64-noob-mix-amax` (`global 64p`, `noob2`, `[1024,1536]`, `amax`) | 27m 47s (27m 25s + 22s) | 7.9 / 6.7 GiB | 13.10 (10.27 / 8.08) | 24.68 | 0.9504 | 0.0434 (0.0448 / **0.0825**) | **0.0197** | 0.1595 |
| `g64-noob-mix-mse` (`global 64p`, `noob2`, `[1024,1536]`, `mse`) | *24.1s cached* (~27.8m cold) | 1.8 / 2.1 GiB | 12.59 (7.77 / 6.60) | 23.94 | 0.9341 | 0.0542 (0.0367 / 0.1475) | 0.0239 | 0.2027 |
| `g64-def-mix-amax` (`global 64p`, `default`, `[1024,1536]`, `amax`) | 26m 41s (26m 18s + 23s) | 7.9 / 6.2 GiB | 11.99 (8.52 / 6.05) | 23.70 | 0.9339 | 0.0542 (0.0443 / 0.1368) | 0.0248 | 0.2038 |
| `g64-def-mix-mse` (`global 64p`, `default`, `[1024,1536]`, `mse`) | *24.6s cached* (~26.7m cold) | 2.6 / 2.1 GiB | 13.21 (10.20 / 6.35) | 24.68 | 0.9444 | 0.0486 (**0.0353** / 0.1260) | 0.0210 | **0.1549** |
| `seq4-noob-mix-ldlq` (`seq pb=4`, `noob2`, `[1024,1536]`, `mse`, auto-chain) | **6m 20s** | **3.8** / 19.8 GiB | 12.69 (9.52 / **8.09**) | 24.31 | 0.9431 | 0.0496 (0.0444 / 0.1157) | 0.0218 | 0.1898 |
| `seq4-noob-mix-gptaq` (`seq pb=4`, `noob2`, `[1024,1536]`, `α=0.25`, dual-chain) | 21m 36s | 4.7 / 25.0 GiB | 12.54 (9.41 / 6.29) | 24.22 | 0.9402 | 0.0521 (0.0397 / 0.1931) | 0.0220 | 0.1658 |
| `g64-noob-1024-mse` (`global 64p`, `noob2`, `1024`-only, `mse`) | *24.9s cached* (~16m cold) | 1.8 / 2.1 GiB | **13.47** (**10.57** / 6.96) | **25.09** | **0.9520** | **0.0426** (0.0376 / 0.1061) | 0.0204 | 0.1554 |

*Note: `seq4-noob-mix-gptaq` auto-detected all 41 blocks (dual-stream FP+Q) and all 4 stages per block via `StageProbe` with 163/163 layers accepted (32/163 = 20% trust-capped).*

#### Expanded 32-Sample Screening @ `1024×1024` (`output/results/moss-int8-screen-32-1024.json`)

| Candidate | 32p SNR (p10 / min) | PSNR | MS-SSIM | LPIPS (med / max) | DISTS (med) | PatchLP | vs Baseline (SNR / LPIPS / DISTS) |
|---|---:|---:|---:|---:|---:|---:|---|
| `MossTard_v1_int8_convrot` *(baseline)* | 11.54 (8.33 / 2.22) | 23.39 | 0.9188 | 0.0689 (0.0554 / 0.3176) | 0.0300 (0.0283) | 0.2324 | baseline |
| **`g64-noob-mix-mse`** | 13.06 (9.19 / **6.60**) | 25.03 | 0.9427 | 0.0485 (0.0385 / 0.1475) | 0.0228 (**0.0192**) | 0.1860 | **27/32** · 25/32 · **28/32** |
| **`g64-noob-1024-mse`** | **13.30** (8.97 / 6.23) | **25.22** | **0.9460** | **0.0471** (0.0431 / **0.1392**) | **0.0219** (0.0198) | 0.1749 | 26/32 · **27/32** · **28/32** |
| `g64-def-mix-mse` | 13.16 (**9.30** / 1.89) | 25.03 | 0.9352 | 0.0567 (**0.0370** / 0.3648) | 0.0237 (0.0201) | **0.1740** | 23/32 · 22/32 · 24/32 |
| `g64-noob-mix-amax` | 12.86 (8.10 / 3.16) | 25.02 | 0.9389 | 0.0534 (0.0448 / 0.2656) | 0.0231 (0.0200) | 0.1970 | 22/32 · 24/32 · 26/32 |
| `seq4-noob-mix-ldlq` | 12.56 (7.73 / 2.84) | 24.50 | 0.9307 | 0.0590 (0.0448 / 0.2859) | 0.0255 (0.0217) | 0.2132 | 22/32 · 23/32 · 22/32 |

#### High-Resolution 8-Sample Spot Check @ `1536×1536` (`output/results/moss-int8-screen-8-1536.json`)

| Candidate | 8p SNR (p10 / min) | PSNR | MS-SSIM | LPIPS (max) | DISTS | PatchLP | vs Baseline (SNR / LPIPS / DISTS) |
|---|---:|---:|---:|---:|---:|---:|---|
| `MossTard_v1_int8_convrot` *(baseline)* | 10.66 (6.52 / 4.21) | 23.26 | 0.9021 | 0.0803 (0.2128) | 0.0305 | 0.2280 | baseline |
| `g64-noob-mix-mse` | 11.65 (6.32 / 5.22) | **24.40** | 0.9138 | 0.0679 (0.1849) | 0.0257 | 0.2119 | 4/8 · 5/8 · 5/8 |
| `g64-def-mix-mse` | 11.53 (7.59 / 6.09) | 24.39 | 0.9199 | 0.0647 (0.1385) | 0.0271 | **0.1818** | 4/8 · 4/8 · 4/8 |
| `g64-noob-1024-mse` | 11.64 (**7.92** / 5.16) | 24.09 | 0.9256 | 0.0605 (0.1788) | 0.0247 | 0.2028 | **6/8 · 6/8 · 6/8** |
| `seq4-noob-mix-ldlq` | **11.74** (6.70 / **6.44**) | 24.29 | **0.9268** | **0.0602** (**0.1298**) | **0.0242** | 0.1844 | 3/8 · 5/8 · 4/8 |
| `g64-noob-mix-amax` | 11.21 (6.22 / 5.57) | 23.65 | 0.9192 | 0.0672 (0.1579) | 0.0285 | 0.2089 | 4/8 · 4/8 · 4/8 |

### 3C. Stage 2 Final Verification — Full 128 Samples @ `1024×1024` (`output/results/moss-int8-final-128-1024.json`)

| Candidate (SHA-16) | Final SNR (p10 / min) | Latent Cos / MSE | PSNR | MS-SSIM | LPIPS (med / **p90** / `>0.10` / `>0.15`) | DISTS (med / **p90**) | PatchLP | vs Baseline (SNR / LPIPS / DISTS / MS-SSIM) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `MossTard_v1_int8_convrot` (`df403688cbb260be`, baseline) | 12.05 (6.96 / 2.22) | 0.9516 / 0.0959 | 24.65 | 0.9217 | 0.0679 (0.0484 / 0.1447 / 24 / 12) | 0.0291 (0.0233 / 0.0495) | 0.2188 | baseline |
| **🥇 `g64-noob-mix-mse`** (`12bdb05c8e6686f5`, `[1024,1536]`, `noob2-64`) | 13.60 (**8.37** / 1.65) | **0.9652** / **0.0694** | 26.33 | **0.9404** | **0.0511** (0.0367 / **0.0904** / **12** / **6**) | **0.0224** (0.0190 / **0.0386**) | 0.1843 | **94/128 · 96/128 · 102/128 · 98/128** |
| **🥈 `g64-noob-1024-mse`** (`6232c189aeb8d4d1`, `1024`, `noob2-64`) | **13.70** (7.36 / **4.13**) | 0.9638 / 0.0727 | **26.51** | 0.9392 | 0.0525 (**0.0348** / 0.1218 / 19 / 9) | **0.0224** (**0.0183** / 0.0406) | **0.1819** | 93/128 · 95/128 · 96/128 · 92/128 |
| `g64-def-mix-mse` (`b84236618469a2a2`, `[1024,1536]`, `default-64`) | 13.39 (7.83 / 1.89) | 0.9604 / 0.0789 | 26.14 | 0.9352 | 0.0567 (0.0376 / 0.1109 / 15 / 9) | 0.0243 (0.0200 / 0.0408) | 0.1881 | 86/128 · 87/128 · 87/128 · 89/128 |

*Direct 128-sample head-to-head: `g64-noob-mix-mse` vs `g64-def-mix-mse` = `66/128` SNR (`+0.21 dB`), `67/128` LPIPS (`-0.0055`), `76/128` DISTS (`-0.0019`); `g64-noob-1024-mse` vs `g64-def-mix-mse` = `73/128` across SNR (`+0.31 dB`), LPIPS (`-0.0041`), and DISTS (`-0.0019`); `g64-noob-mix-mse` vs `g64-noob-1024-mse` = virtual tie on medians (`64/128` LPIPS), with `[1024, 1536]` cutting `p90` LPIPS by `-26%` (`0.1218 → 0.0904`) and high-drift images (`LPIPS > 0.10`) from `19 → 12`.*

### Key Takeaways from Section 3

1. **Calibrated INT8 decisively outperforms RTN INT8 ConvRot**: On 128 unseen prompts, **`g64-noob-mix-mse`** improves over unfused RTN `int8_tensorwise` ConvRot 256 by **`+1.55 dB` SNR (`+1.41 dB` p10), `-24.7%` LPIPS (`0.0679 → 0.0511`), `-37.5%` p90 LPIPS (`0.1447 → 0.0904`), `-23.0%` DISTS (`0.0291 → 0.0224`)**, cutting `LPIPS > 0.10` drift cases in half (`24/128 → 12/128`) and winning **`102/128` (80%)** on DISTS at identical `10.10 s/img` (`2.02×` faster than BF16).
2. **`scale: mse` + `actorder: true` + `convrot: 256` wins end-to-end at 8-bit**: Both offline Hessian `w_err` (`0.004077` vs `0.004127`) and 32-sample inference (`LPIPS 0.0485` vs `0.0534`, `SNR min 6.60` vs `3.16 dB`, `18/32` head-to-head) confirmed `scale: mse` over `scale: amax`.
3. **Mixed `[1024, 1536]` calibration tightens tail stability even at 1024px evaluation**: Because 1536×1536 supplies `2.25×` more spatial tokens per prompt (`9,216` vs `4,096`), both mixed-resolution models (`g64-noob-mix-mse`: `p90 LPIPS 0.0904`, `p10 SNR 8.37 dB`; `g64-def-mix-mse`: `p90 LPIPS 0.1109`, `p10 SNR 7.83 dB`) achieved tighter worst-decile tails than the `1024`-only control (`p90 LPIPS 0.1218`, `p10 SNR 7.36 dB`), while `g64-noob-mix-mse` also won overall mean LPIPS, MS-SSIM, Latent Cos, MSE, and baseline win rate.
4. **In-domain (`noob2-64`) vs general (`default-64`)**: On a specialized anime/illustration checkpoint evaluated on `noob2prompt-128`, `noob2-64` beat `default-64` cleanly (`-0.0055` LPIPS, `-0.0019` DISTS, `76/128` DISTS wins) and triggered far fewer FP16 Cholesky fallbacks (`2` vs `14`), while `default-64` remained a strong domain-agnostic fallback (`+1.34 dB`, `87/128` wins over baseline).
5. **Global 64p beats Sequential at 8-bit (even at matched wall-clock time)**: At 8-bit (~`39.2 dB` per-layer SQNR, `cos 0.99992`), cumulative block-to-block activation drift is negligible (even dual-stream `seq gptaq pb=4` did not outperform `seq ldlq pb=4`), so 64-prompt diversity (`Global`) outweighs sequential drift tracking on 4 chained trajectories (`Seq pb=4`: `6m 20s` cold vs `Global 64p`: `27m 47s` cold / `24s` cached). Scaling `seq ldlq` up to `pb=16` to match `Global 64p`'s ~25–28 min budget is also not expected to beat `Global 64p` at 8-bit: auto-chaining still exposes all 41 blocks to only 16 prompts (`8×1024 + 8×1536`, 4× narrower prompt diversity for tails), requires ~38–40 GiB host RAM with no reusable Hessian cache, and already trailed `Global 32p/64p` even at 4-bit NVFP4 in Section 1A where upstream drift is far larger. Reserve `sequential` for tight-VRAM setups or extreme low-bit (3–4 bit) regimes with large upstream drift.

---

## 4. External Baseline Comparison (Third-Party INT8 Checkpoints, Historical)

Measured on 16 prompts (`30 steps`, `cfg=5.0`, `euler`, `1024×1024`, pre-optimization `≤ 13063fc`; full write-up in [history/12-third-party-comparison.md](history/12-third-party-comparison.md)). All checkpoints are per-row `int8_tensorwise` + ConvRot 256.

- **Anima Aesthetic 1.1**: our LDLQ (`amax`: `38.20 dB`, `percentile`: `37.89 dB`) tied third-party LDLQ (`37.80 dB`, `+0.16 dB`, `8/16`) and beat third-party GPTAQ (`35.97 dB`, `+1.82 dB`, `12/16`).
- **Anima Base 1.0**: our GPTQ + `act_order: true` (`amax`: `39.24 dB`) statistically tied third-party GPTQ (`39.46 dB`, `−0.75 dB`, `p=0.455`), confirming that per-row scale (`+7.2 dB` over scalar `29.43 dB`) and `act_order` (`+0.73 dB` at INT8) account for the gap rather than calibration volume (`1.49M` vs `32k` tokens) or 30-step vs 8-step schedule (`−0.19 dB`).

---

## Template for Future Model Additions

Copy this block when benchmarking additional architectures (e.g. FLUX.2, Z-Image, Krea2, Moss):

```markdown
## N. <Model Name> (`cfg=<C>`, `steps=<S>`)

| Field | Value |
|---|---|
| **Date / Commit** | `YYYY-MM-DD` · commit `<short-sha>` |
| **Hardware / Software** | `<GPU>`, `<CPU>`, `<RAM>`, PyTorch / Triton / `comfy-kitchen` / ComfyUI versions |
| **Model** | `<filename>` (`<sha256_16>`, `<size>` GiB · `<blocks>` / `<layers>`) |
| **Calibration / Eval** | `<prompts>` (`<sha16>`), `<eval spec>` (`<sha16>`, N=64, `--pixels final`) |
```
