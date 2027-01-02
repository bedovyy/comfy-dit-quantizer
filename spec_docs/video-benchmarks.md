# Video & Audio-Video PTQ Benchmarks (`MiniMax H3` 20B)

Empirically measured calibration efficiency sweeps (`frames × steps × prompts × resolution × 1D diag vs B=256`), NVFP4 mixed-precision architecture ablations, and release comparisons for **MiniMax H3 (`minimax_h3_fl2va_pruned_bf16.safetensors`, 20.11B params, 37.46 GiB)** across **4× AMD Radeon AI PRO R9700 (32 GB)** and **NVIDIA RTX 5090 (Blackwell 32 GB)** (`feat/video-calibration`, 2027-01-02).

- **Image PTQ Pareto & 3-GPU guide**: [ptq-efficiency-guide.md](ptq-efficiency-guide.md)
- **Preset configs derived from this study**: [../configs/minimax-h3-int8.yaml](../configs/minimax-h3-int8.yaml) (Tier 1 HQ `19.53 GiB`), [../configs/minimax-h3-w6a8.yaml](../configs/minimax-h3-w6a8.yaml) (Tier 2 Compact HQ `15.45 GiB`), [../configs/minimax-h3-nvfp4.yaml](../configs/minimax-h3-nvfp4.yaml) (Tier 3 Fast Low-VRAM `11.67 GiB`)
- **Prompts & evaluation sets**: `prompts/minimax-h3-default-32.txt`, `samples/minimax-h3-default-32.json` (disjoint, 8 categories round-robin, rich audio/dialogue/violin/foley & signage/subtitle typography)

![Video & Audio-Video PTQ Pareto Frontier](benchmarks/video-pareto-frontier.svg)

---

## 1. Architecture, Alignment & Runtime Bottlenecks

| Property | Measured Value / Behavior | PTQ & Runtime Implication |
|---|---|---|
| **Quantizable linear layers** | 200 across 50 `DiTBlock`s (`blocks.0..49`):<br>`mlp.fc1` (`28672×5376`, **38.3%**), `attn.qkv_proj` (`21504×5376`, **28.7%**), `mlp.fc2` (`5376×14336`, **19.2%**, fused `swiglu`), `attn.out_proj` (`5376×7168`, **9.6%**) | Non-quantized `token_refiner` (3.8%), `adaln_proj` (0.2%), `condition_proj` (0.1%), FP32 `final_layer.{video,audio}_out` stay in original precision (`scope: ["blocks."]`). |
| **Native spatial alignment** | **32 px** (`VAE 16×` × `DiT patch 2×2`) | Use `resolution_multiple: 32` (`640px 16:9 → 864×480`, `2:3 → 512×768`). Flux.1/Wan2.1/Anima = `16px`; MiniMax H3/Flux.2/Wan2.2/LTX = `32px`; SDXL = `64px`. |
| **Activation dynamic range** | `fc1`: median amax `11.4` (max `208`)<br>`qkv_proj`: median `32.0` (max `117`)<br>`out_proj`: median `158` (max `644`)<br>**`fc2` (`SwiGLU` output)**: median **`8,064`**, max **`311,296`** (`16p/8p` cross-prompt swing **`2.30×`**, `H_diag` grows `3,900×` from `b00–09` to `b40–49`) | Static scalar `input_scale: 1.25` clips or underflows across steps/prompts (**`-0.54 dB`** on NVFP4). Long video sequences (`S ≈ 15k` tokens at 480p 120f) amortize dynamic `amax` reduction to only **`+1.4%`** (`+0.73 s`), making **dynamic `input_scale` (`false`)** strictly superior. |
| **Schedule (`sigma_shift_video = 12.0`)** | Under `simple` scheduler: `4s` stops at `σ = 0.800`; `8s` reaches `0.632`; `12s` reaches `0.522`; `20s` reaches `0.391` | `4s` skips mid/low-noise fine detail and audio harmonics (`-0.93 dB` on NVFP4). `8s` hits **`99.56%`** of 20-step `B=256` correlation cosine. |
| **Amdahl bound at 480p 120f (RTX 5090)** | `BF16 109.19s` (`~39s` attn/RoPE/norm + `70s` GEMM) → `INT8 62.45s` (`1.75×`) → `All-NVFP4 53.53s` (`2.04×`, `14.3%` faster than INT8) | Non-GEMM attention overhead (`~39s`) caps max NVFP4-vs-INT8 speedup at `~14%`; NVFP4-Mixed must quantize `~45–65%` of GEMM params (`14–16 GiB`, fitting 16 GB VRAM) to deliver meaningful speed + VRAM savings. |
| **Multi-GPU ROCm calibration (4× R9700)** | `DITQUANT_DISABLE_PINNED_MEMORY=1 DITQUANT_ASYNC_OFFLOAD=2` | Keeps 4-GPU parent RAM at **1.2 GiB** while offloading 37.5 GiB BF16 + 51.5 GiB BF16 CLIP (`qwen3vl_32b_minimax_h3_bf16.safetensors`, SHA256 `600d567f…10607d`). All 9 `B=256 corr16` bundles (402 MiB each) completed in **24m 47s** total (`113–298 s` each). |

---

## 2. Calibration Efficiency Sweep (`frames × steps × prompts × res × 1D diag vs B=256`)

All 9 `B=256 corr16` bundles were collected on 4× AMD R9700 (`prompts/minimax-h3-default-32.txt`, `2:3,16:9` × `32px`, `cfg=1.0`, `euler/simple`, `seed=39`, `qwen3vl_32b_minimax_h3_bf16.safetensors`) and evaluated cross-vendor at **480p-ish (`512×768` & `864×480`), `120f`, `20 steps`, `cfg=1.0`**, 4 samples (`anime-00`, `portrait-01`, `action-02`, `wildlife-03`), 16 lossless PNG frames + audio VAE (`--pixels final`). `1D diag` bundles were projected losslessly from the exact FP32 `H_diag` tensors.

### 2.1 Hessian Subspace Convergence (12 Representative Layers across Early / Mid / Late × 4 Roles)

| Bundle | 4× R9700 Wall Time | `cos_diag` vs `20s` | `cos_B256` vs `20s` | `cos_B256` vs `73f` | `input_amax` ratio (`min/med/max` vs `20s`) |
|---|---:|---:|---:|---:|---|
| `r640 · 5f · 8p×8s` | `138s` | `0.9395` | `0.8626` | `0.8273` | `0.14 / 0.93 / 1.47` *(1 temporal token!)* |
| `r640 · 22f · 8p×8s` | `137s` | `0.9939` | `0.9796` | `0.9638` | `0.57 / 0.97 / 1.20` |
| `r640 · 39f · 8p×4s` | `113s` | `0.9943` | `0.9813` | `0.9750` | `0.56 / 0.98 / 1.30` |
| **`r640 · 39f · 8p×8s`** | **`149s`** | **`0.9987`** | **`0.9956`** | **`0.9836`** | **`0.65 / 0.99 / 1.26`** *(at prompt noise floor!)* |
| `r640 · 39f · 8p×12s` | `184s` | `0.9996` | `0.9987` | `0.9827` | `0.68 / 1.00 / 1.18` |
| `r640 · 39f · 8p×20s` | `256s` | `1.0000` | `1.0000` | `0.9818` | `1.00 / 1.00 / 1.00` |
| `r640 · 73f · 8p×8s` | `198s` | `0.9942` | `0.9818` | `1.0000` | `0.70 / 1.00 / 1.68` |
| **`r640 · 39f · 16p×8s`** | **`298s`** (`+149s` cum.) | `0.9875` | `0.9827` | `0.9733` | `0.75 / 1.00 / 2.18` |
| `r1024 · 39f · 8p×8s` | `255s` | `0.9871` | `0.9521` | `0.9648` | `0.75 / 1.00 / 1.60` |

### 2.2 INT8 ConvRot-256 Calibration Sweep (4× AMD R9700, 18 Models, 480p-ish 120f 4s)

| Recipe (`int8_tensorwise`, `convrot: 256`, 200 layers) | `SNR (p10/min)` | `PSNR` | `MS-SSIM` | `LPIPS (max)` | `DISTS` | `Patch LP` | `tPSNR` | `AudSNR` | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `int8_convrot` *(RTN amax ref)* | `7.70 (6.30/6.14)` | `17.93` | `0.6441` | `0.2715 (.3512)` | `0.1006` | `0.6788` | `21.17` | `3.15` | Baseline |
| `RTN (scale: mse)` *(0 cal)* | `9.74 (6.62/6.56)` | `19.95` | `0.7279` | `0.2152 (.3423)` | `0.0838` | `0.5916` | `22.45` | `5.28` | `mse` alone adds `+2.04 dB` |
| `B=256 · 5f · 8p×8s` (`mse, ao=T`) | `9.72 (6.47/6.23)` | `19.73` | `0.7236` | `0.2086 (.3024)` | `0.0806` | `0.5844` | `21.95` | `4.08` | **0 gain over `RTN mse`** (1 temporal tok) |
| `B=256 · 22f · 8p×8s` (`mse, ao=T`) | `9.33 (7.07/6.74)` | `19.55` | `0.7073` | `0.2168 (.3385)` | `0.0845` | `0.6198` | `21.83` | `7.91` | Still under-calibrated (`< 39f`) |
| `B=256 · 39f · 8p×4s` (`mse, ao=T`) | `11.51 (7.02/6.77)` | `21.35` | `0.7653` | `0.1767 (.2654)` | `0.0698` | `0.5976` | `23.01` | `7.01` | High variance (`±2.33 dB` SE, `min 6.77`) |
| `B=256 · 39f · 8p×8s` (`mse, ao=T`) | `10.32 (7.80/7.75)` | `20.15` | `0.7594` | `0.1886 (.2989)` | `0.0783` | `0.5780` | `22.11` | `6.74` | Stable 4/4 win (`+2.62 dB*`) |
| **`B=256 · 39f · 8p×8s` (`mse, ao=F`)** | **`11.44 (9.18/9.17)`** | **`21.25`** | **`0.8094`** | **`0.1523 (.2379)`** | `0.0708` | `0.5785` | `22.40` | `7.49` | Strongest `8p` (`+3.74 dB*`); note `16p ao=T` won on 5090 (`12.23` vs `9.97`) |
| `B=256 · 39f · 8p×12s` (`mse, ao=T`) | `10.34 (7.19/6.41)` | `20.49` | `0.7501` | `0.1903 (.3523)` | `0.0780` | `0.6095` | `21.93` | `4.66` | Flat vs `8s`, worse tail (`min 6.41`) |
| `B=256 · 39f · 8p×20s` (`mse, ao=T`) | `9.09 (5.93/5.25)` | `18.87` | `0.6897` | `0.2357 (.3488)` | `0.0878` | `0.5922` | `21.83` | `6.01` | `+72%` slower, worse than `8s` |
| `B=256 · 73f · 8p×8s` (`mse, ao=T`) | `8.97 (7.07/6.54)` | `19.33` | `0.7110` | `0.2165 (.2769)` | `0.0828` | `0.6106` | `21.40` | `7.69` | `+33%` slower, no gain past `39f` |
| **`B=256 · 39f · 16p×8s` (`mse, ao=T`)** | `10.49 (7.34/7.06)` | `20.53` | `0.7534` | `0.1948 (.2916)` | `0.0771` | **`0.5465`** | **`22.60`** | `6.76` | Best `Patch LP`; on RTX 5090 hit **`12.23 dB / LPIPS 0.1238 / Aud 11.51`** |
| `B=256 · r1024 · 39f · 8p×8s` | `10.89 (8.30/7.79)` | `21.02` | `0.7844` | `0.1662 (.2930)` | `0.0691` | `0.5495` | `22.48` | **`8.47`** | Strong on INT8 (but `+71%` slower & hurts NVFP4) |
| `1D diag · 5f · 8p×8s` (`mse`) | `8.59 (6.98/6.93)` | `18.46` | `0.6791` | `0.2398 (.3351)` | `0.0924` | `0.6376` | `21.20` | `6.78` | Fails on `5f` (`< RTN mse`) |
| `1D diag · 39f · 8p×4s` (`mse`) | `10.07 (7.71/7.42)` | `20.40` | `0.7595` | `0.1833 (.2396)` | `0.0743` | `0.5892` | `22.37` | `5.20` | Solid 0-SYRK 4-step floor (4/4 wins) |
| `1D diag · 39f · 8p×8s` (`mse`) | `9.65 (7.98/7.63)` | `19.63` | `0.7390` | `0.1987 (.3129)` | `0.0822` | `0.5507` | `21.56` | `6.11` | Trailed `amax` by `-1.10 dB` |
| **`1D diag · 39f · 8p×8s` (`amax`)** | **`10.75 (8.82/8.55)`** | **`20.90`** | **`0.7844`** | **`0.1644 (.2162)`** | `0.0713` | `0.5929` | `22.52` | `6.33` | **Best 0-SYRK 1D diag** (tightest `lpips_max 0.2162` of all 18 models!) |
| `1D diag · 73f · 8p×8s` (`mse`) | `9.51 (7.48/7.18)` | `19.51` | `0.7169` | `0.2079 (.3263)` | `0.0830` | `0.5972` | `21.77` | `8.55` | Saturated vs `39f` |

### 2.3 All-NVFP4 Calibration Sweep (RTX 5090, 12 Models, Dynamic `input_scale`, 480p-ish 120f 4s)

| Recipe (`nvfp4`, `actorder: group`, dynamic `input_scale`, `53.5 s/img`, `11.67 GiB`) | Build `mean_w_err` | `SNR (p10/min)` | `PSNR` | `MS-SSIM` | `LPIPS (max)` | `DISTS` | `AudSNR` | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `nvfp4-rtn` *(0 cal)* | — | `4.39 (3.20/2.72)` | `14.22` | `0.4591` | `0.4394 (.5612)` | `0.1505` | `0.30` | Baseline |
| `B=256 · 5f · 8p×8s` | `4.65%` | `4.78 (3.14/2.53)` | `14.60` | `0.4536` | `0.4304 (.5669)` | `0.1478` | `0.28` | Under-calibrated (1 temporal token) |
| `B=256 · 22f · 8p×8s` | `4.76%` | `5.03 (2.93/2.09)` | `14.97` | `0.4679` | `0.4229 (.5935)` | `0.1472` | `0.42` | Halfway (`-0.62 dB` below `39f`) |
| **`B=256 · 39f · 8p×8s`** | `4.77%` | **`5.65 (3.70/2.69)`** | `15.34` | `0.5086` | **`0.3752 (.5377)`** | **`0.1338`** | `1.03` | **Exact efficiency knee (`+1.26 dB*`, `4/4` px wins)** |
| `B=256 · 73f · 8p×8s` | `4.79%` | `5.59 (4.60/4.60)` | `15.60` | **`0.5094`** | `0.3819 (.4613)` | `0.1446` | `0.18` | Mean saturated (`+33%` cal time) |
| `B=256 · 39f · 8p×4s` | `4.74%` | `4.72 (3.84/3.35)` | `14.52` | `0.4710` | `0.4185 (.4936)` | `0.1472` | `0.63` | Under-sampled (`σ≥0.80` only; `-0.93 dB`) |
| `B=256 · 39f · 8p×12s` / `20s` | `4.80% / 4.81%` | `3.98 / 5.23` | `14.00 / 15.18` | `0.407 / 0.491` | `0.477 / 0.410` | `0.163 / 0.142` | `0.08 / 0.39` | No gain past `8s` |
| **`B=256 · 39f · 16p×8s`** | `4.85%` | **`5.62 (3.93/3.43)`** | **`15.63`** | `0.5024` | `0.3922 (.5169)` | `0.1355` | **`1.29`** | **Best release bundle (`4/4` all wins, `#1 PSNR/AudSNR`)** |
| `B=256 · r1024 · 39f · 8p×8s` | `4.76%` | `4.88 (4.14/4.02)` | `14.89` | `0.4652` | `0.4103 (.4564)` | `0.1469` | `0.03` | Resolution mismatch vs 480p eval (`-0.77 dB`) |
| **`1D diag · 39f · 8p×4s` / `8s`** | **`7.20%`** | **`3.99 / 3.93`** | `14.21 / 14.16` | `0.434 / 0.435` | `0.451 / 0.450` | `0.165 / 0.157` | `0.15 / -0.41` | **Regresses `-0.45 dB*` BELOW RTN!** (`0/4` wins) |

**Key takeaway**: Across all three curves (`INT8 B=256`, `INT8 1D diag`, `NVFP4 B=256`), **`39f × 8s @ 640px`** is the unmistakable Pareto knee. Unrotated NVFP4 must never use `1D diag` (`L = I` leaves zero LDLQ feedback while `D_jj` scale fitting sacrifices 15 channels to fit 1 `fc2` outlier); `B=256` takes only `~0.6 GiB` accumulator VRAM even on 20B H3.

---

## 3. NVFP4-Mixed Architecture Ablation & `SwiGLU(fc1)` Discovery (RTX 5090, 480p-ish 120f 4s)

### 3.1 Options (`input_scale`, `awq`) & Mixed Strategy Ablations

| Model | NVFP4 / INT8 | Size | `s/img` (`×BF16`) | `SNR (p10/min)` | `PSNR` | `MS-SSIM` | `LPIPS (max)` | `Patch LP` | `AudSNR` | Takeaway |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `orig` (BF16) | `0 / 0` | `37.46G` | `109.19s (1.00×)` | REF | — | — | — | — | — | — |
| `int8_convrot` (RTN amax) | `0 / 200` | `19.53G` | `62.45s (1.75×)` | `7.50 (5.72/5.30)` | `17.43` | `0.6231` | `0.2854 (.3639)` | `0.6512` | `4.65` | RTN INT8 baseline |
| **`i8_ldlq_16p8s` (`ao=T`)** | **`0 / 200`** | **`19.53G`** | **`62.87s (1.74×)`** | **`12.23 (10.46/10.25)`** | **`22.39`** | **`0.8399`** | **`0.1238 (.1832)`** | **`0.4236`** | **`11.51`** | **`+4.72 dB* / -57% LPIPS` vs RTN!** |
| `i8_ldlq_16p8s_noao` (`ao=F`) | `0 / 200` | `19.53G` | `62.59s (1.74×)` | `9.97 (8.22/7.65)` | `20.29` | `0.7495` | `0.1884 (.3001)` | `0.5121` | `5.45` | `ao=T` wins `+2.26 dB` at `16p` |
| `i8_hq_bf16_top22` (+22 BF16) | `0 / 178` | `20.64G` | `65.65s (1.66×)` | `10.99 (7.80/7.09)` | `21.10` | `0.7639` | `0.1745 (.3275)` | `0.5143` | `6.67` | Dominated by all-INT8 LDLQ |
| `nvfp4-rtn` | `200 / 0` | `11.67G` | `53.61s (2.04×)` | `4.39 (3.20/2.72)` | `14.22` | `0.4591` | `0.4394 (.5612)` | `0.7759` | `0.30` | RTN NVFP4 baseline |
| `nv1_all_dyn` (All-NVFP4 LDLQ) | `200 / 0` | `11.67G` | `53.53s (2.04×)` | `5.65 (3.70/2.69)` | `15.34` | `0.5086` | `0.3752 (.5377)` | `0.7525` | `1.03` | `+1.26 dB*` at identical speed/size |
| `nv2_all_s125` (static `1.25×`) | `200 / 0` | `11.67G` | `52.80s (2.07×)` | `5.11 (3.10/2.31)` | `14.92` | `0.4714` | `0.4108 (.5725)` | `0.7594` | `0.92` | Static `1.25×` loses `-0.54 dB` for `1.4%` speed |
| `nv_awq_all_dyn` (`awq: true`) | `200 / 0` | `11.67G` | `53.75s (2.03×)` | `5.34 (3.40/2.53)` | `15.36` | `0.4780` | `0.3969 (.5580)` | `0.7092` | `-0.30` | AWQ hurts fused QKV/SwiGLU (`-0.31 dB`) |
| `nv4_autoplan025_dyn` | `107 / 93` | `15.07G` | `57.60s (1.90×)` | `5.93 (4.52/3.96)` | `15.62` | `0.5276` | `0.3583 (.4493)` | `0.7094` | `0.53` | Fixed Auto-Plan (+`_nvfp4_act_err`) |
| `nv_mix_hq_fc1_qkv` | `60 / 140` | `16.07G` | `59.00s (1.85×)` | `6.15 (4.96/4.90)` | `16.20` | `0.5218` | `0.3443 (.3741)` | `0.6814` | `1.41` | Still put 40 `fc1` in NVFP4 |
| **`nv_mix_qkv_fc2_all`** | **`100 / 100`** | **`15.60G`** | **`58.17s (1.88×)`** | **`6.34 (5.10/4.83)`** | **`16.36`** | **`0.5525`** | **`0.3303 (.3844)`** | `0.7236` | `1.01` | **#1 NVFP4-Mixed!** (`fc1+out_proj` INT8; fits 16 GB VRAM) |

### 3.2 Role & Depth Isolation Probe — Why `mlp.fc1` Must Stay in INT8

| Isolated NVFP4 Subset (rest = INT8 LDLQ `16p×8s`) | NVFP4 Layers | Size | `s/img` | `SNR (p10/min)` | `PSNR` | `MS-SSIM` | `LPIPS (max)` | `Patch LP` | `AudSNR` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`nv_only_fc2`** (only `mlp.fc2`) | `50` (`19.2%`) | `17.96G` | `60.87s` | **`7.36 (5.36/4.43)`** | **`17.33`** | **`0.6127`** | **`0.2901 (.4138)`** | **`0.6439`** | `1.79` |
| **`nv_only_qkv`** (only `attn.qkv_proj`) | `50` (`28.7%`) | `17.17G` | `60.02s` | **`6.69 (4.73/4.42)`** | **`16.41`** | **`0.5554`** | **`0.3205 (.4659)`** | **`0.6601`** | **`2.75`** |
| **`nv_only_fc1`** (only `mlp.fc1`) | `50` (`38.3%`) | `16.39G` | `59.20s` | **`4.84 (4.58/4.54)`** | `14.43` | `0.4590` | `0.4037 (.4430)` | `0.7178` | `2.33` |
| `nv_late_half` (`blocks.25..49` all 4 roles) | `100` (`50%`) | `15.60G` | `58.26s` | `4.86 (3.81/3.41)` | `14.88` | `0.4705` | `0.4123 (.5057)` | `0.7842` | `1.44` |

**Root cause**: `mlp.fc1` outputs `(gate, up)` directly into `SwiGLU(gate, up) = silu(gate) * up`, whose quadratic product amplifies activations up to `311,296`. Quantizing `mlp.fc1` to 4-bit W4A4 injects quadratic noise that collapses video SNR all the way from `12.23 dB → 4.84 dB` by itself. Protecting **`mlp.fc1` + `attn.out_proj`** in INT8 while putting **`attn.qkv_proj` + `mlp.fc2`** (`100/200` layers, `~48%` params) in NVFP4 gives the highest-quality NVFP4-Mixed checkpoint (`15.60 GiB`, `58.17 s/img`, `SNR 6.34 dB`, `LPIPS 0.3303`) — however, as Section 4 below demonstrates, `w6a8_int8` LDLQ (`15.45 GiB`) beats `NVFP4-Mixed` by **+4.0 dB SNR** at slightly smaller size while also accelerating Ampere and RDNA4 GPUs, leaving pure **All-NVFP4 (`11.67 GiB`, `2.05×`)** as the cleaner Tier-3 speed/VRAM point.

---

## 4. Donor-Patch & `w6a8_int8` Ablations (RTX 5090, 480p-ish 120f, 4 Samples)

To verify whether selectively promoting low-cost layers (`attn.out_proj` or early `blocks.0..2`) or switching the 15–16 GiB bracket to `w6a8_int8` (`group_size=16`, `ConvRot-256`) improves the Pareto frontier, we ran controlled 4-sample ablations (`anime-00`, `portrait-01`, `action-02`, `wildlife-03`, `ref = 109.19 s/img`) against ComfyUI's official `minimax_h3_fl2va_pruned_w6a8.safetensors` (`14.89 GiB`, `group_size=32`, `token_refiner` INT8, `final_layer.video_out` W6A8):

| Model / Variant | Size | `s/img` (`×BF16`) | `SNR (p10/min)` | `PSNR` | `MS-SSIM (min)` | `LPIPS (max)` | `DISTS` | `Patch LP` | `tPSNR` | `AudSNR` | `AudSTFT` | Takeaway |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `int8_convrot` *(Comfy official)* | `19.53G` | `62.45s (1.75×)` | `7.50 (5.72/5.30)` | `17.43` | `0.6231 (.5734)` | `0.2854 (.3639)` | `0.1024` | `0.6512` | `20.94` | `4.65` | `0.4237` | Official INT8 RTN |
| **`int8-ldlq-b256-16p-mse`** | `19.53G` | `62.66s (1.74×)` | **`12.23 (10.46/10.25)`** | **`22.39`** | **`0.8399 (.7376)`** | **`0.1238 (.1832)`** | **`0.0623`** | **`0.4236`** | **`23.84`** | **`11.51`** | **`0.2704`** | **Tier-1 winner** |
| `i8-bf16-outproj` *(50 `out_proj` BF16)* | `21.32G` | `67.21s (1.62×)` | `9.95 (7.19/6.85)` | `20.01` | `0.7460 (.6609)` | `0.1994 (.2950)` | `0.0779` | `0.4990` | `22.23` | `7.69` | `0.3702` | Slower, larger, & worse than All-INT8 LDLQ |
| `minimax_h3_..._w6a8` *(Comfy official, `g=32`)* | `14.89G` | `63.63s (1.72×)` | `5.97 (5.40/5.32)` | `15.89` | `0.5559 (.4415)` | `0.3350 (.3981)` | `0.1217` | `0.6866` | `20.55` | `2.93` | `0.5653` | Official W6A8 RTN baseline |
| `w6a8-all-ldlq` (`blocks.` `g=16`) | `16.17G` | `63.85s (1.71×)` | `9.91 (7.96/7.91)` | `20.02` | `0.7347 (.6160)` | `0.1933 (.2904)` | `0.0746` | `0.5928` | `22.05` | `3.34` | `0.5032` | `+3.94 dB` over official W6A8 |
| `w6a8-i8-outproj` (`out_proj` INT8) | `16.50G` | `63.81s (1.71×)` | `9.47 (7.62/6.94)` | `19.77` | `0.7203 (.5562)` | `0.1999 (.2707)` | `0.0803` | `0.6429` | `21.42` | `2.87` | `0.5679` | No benefit over All-W6A8 |
| `w6a8-refit-ls` (`refit_channel: ls`) | `16.17G` | `63.56s (1.72×)` | `9.89 (8.25/8.11)` | `20.29` | `0.7477 (.6183)` | `0.1850 (.2229)` | `0.0751` | `0.5776` | `21.80` | `3.45` | `0.5150` | Tighter tails, slightly >16 GiB |
| **`w6a8-tokref-i8`** (`token_refiner` INT8 `mse` RTN) | **`15.45G`** | `63.83s (1.71×)` | **`10.32 (7.35/6.81)`** | **`20.52`** | **`0.7500 (.5280)`** | **`0.1854 (.2785)`** | **`0.0737`** | **`0.5610`** | **`22.60`** | **`3.93`** | **`0.4960`** | **Tier-2 winner (`-0.72 GiB`, fits 16 GB, wins 7/8 means)** |
| `w6a8-refit-ls-tokref-i8` *(combined)* | `15.45G` | `63.51s (1.72×)` | `10.12 (7.01/6.79)` | `20.43` | `0.7325 (.5337)` | `0.1940 (.2997)` | `0.0752` | `0.6001` | `22.36` | `3.52` | `0.5059` | Regressed vs `tokref-i8` alone |
| `nvfp4mixed-ldlq` (`qkv+fc2` NVFP4) | `15.60G` | `58.14s (1.88×)` | `6.34 (5.10/4.83)` | `16.36` | `0.5525 (.3633)` | `0.3303 (.3844)` | `0.1200` | `0.7236` | `20.70` | `1.01` | `0.6724` | `-3.98 dB` behind `w6a8-tokref-i8` at similar size |
| `nvfp4-i8-outproj` (`out_proj` INT8) | `12.45G` | `54.81s (1.99×)` | `5.00 (4.60/4.44)` | `14.89` | `0.5058 (.3703)` | `0.3928 (.4256)` | `0.1388` | `0.7260` | `20.39` | `1.59` | `0.6624` | Dominated by All-NVFP4 LDLQ (`5.62 dB`) |
| `nvfp4-b012i8` (`blocks.0..2` INT8) | `12.14G` | `54.26s (2.01×)` | `5.43 (4.07/3.68)` | `15.33` | `0.4974 (.2881)` | `0.4023 (.4963)` | `0.1419` | `0.7664` | `20.48` | `1.00` | `0.6974` | No gain over All-NVFP4 LDLQ (`5.62 dB`) |
| **`nvfp4-ldlq-b256-16p`** (All-NVFP4 dyn) | **`11.67G`** | **`53.78s (2.03×)`** | **`5.62 (3.93/3.43)`** | **`15.63`** | **`0.5024 (.2771)`** | **`0.3922 (.5169)`** | **`0.1355`** | **`0.7622`** | `20.62` | **`1.29`** | **`0.6826`** | **Tier-3 winner (`11.67 GiB`, max speed)** |
| `nvfp4-rtn` *(baseline)* | `11.67G` | `53.61s (2.04×)` | `4.39 (3.20/2.72)` | `14.22` | `0.4591 (.2157)` | `0.4394 (.5612)` | `0.1505` | `0.7759` | `20.64` | `0.30` | `0.7414` | RTN NVFP4 baseline |

**Key findings**:
- **`w6a8_int8` LDLQ (`15.45 GiB`) dominates `NVFP4-Mixed` (`15.60 GiB`)**: at slightly smaller disk/VRAM size (comfortably fitting 16 GB VRAM), `w6a8-tokref-i8` achieves **`+3.98 dB` higher SNR** and **`-44%` lower LPIPS**, while running at INT8-class speed on every GPU vendor (Blackwell, Ampere, RDNA4).
- **Partial donor upcasts (`out_proj` or `blocks.0..2`) do not help**: in MiniMax H3's uniform 50-block DiT, quantizing `mlp.fc1` in NVFP4 dominates total error regardless of promoting `out_proj` or `blocks.0..2`; conversely, quantizing `token_refiner.` to INT8 `mse` RTN saves **`0.72 GiB`** with zero Hessian cost and *improves* `w6a8` means across 7/8 metrics.

---

## 5. Cross-Vendor 8-Model × 8-Sample Benchmark (`RTX 5090` vs `4× AMD R9700` RDNA4)

Round 1 of `samples/minimax-h3-default-32.json` (`8` categories, `480p-ish 32px 120f`, `20 steps`, `cfg=1.0`, `16` lossless PNG frames + audio VAE) evaluated identically on **NVIDIA RTX 5090 (Blackwell 32 GB)** and **4× AMD Radeon AI PRO R9700 (RDNA4 32 GB, ROCm `gfx1201`)** *(note: `w6a8-ldlq` in this 8-sample cross-vendor sweep was the pre-`tokref-i8` `16.17 GiB` build)*:

| Model | Size | RTX 5090 `s/img` (`×BF16`) | R9700 `s/img` (`×BF16`) | 5090 `SNR / LPIPS / Aud` | R9700 `SNR / LPIPS / Aud` | Cross-Vendor Behavior |
|---|---:|---:|---:|---|---|---|
| `orig` (BF16) | `37.46G` | `109.45s (1.00×)` | `286.33s (1.00×)` | REF | REF | PCIe offloaded on 32 GB |
| **`int8-ldlq-b256-16p-mse`** | **`19.53G`** | **`62.20s (1.76×)`** | **`218.89s (1.31×)`** | **`13.30 / .1021 / +9.99`** | **`11.67 / .1497 / +7.31`** | **#1 quality on both GPUs** (`188–219s` R9700 4-slot thermal range) |
| `int8_convrot` *(Comfy official)* | `19.53G` | `62.55s (1.75×)` | `188.82s (1.52×)` | `10.87 / .1867 / +7.58` | `9.94 / .2124 / +5.80` | Identical INT8 kernel; trails LDLQ on both vendors |
| **`w6a8-ldlq-b256-16p`** | **`16.17G`** | **`63.61s (1.72×)`** | **`224.34s (1.28×)`** | **`10.77 / .1736 / +4.75`** | **`9.99 / .1957 / +5.80`** | **Matches/beats official INT8 RTN at `-3.4 GiB`**; only `~2.5%` slower than INT8 on RDNA4 |
| `minimax_h3_..._w6a8` *(official)* | `14.89G` | `63.27s (1.73×)` | `220.91s (1.30×)` | `7.79 / .2672 / +3.85` | `9.06 / .2229 / +4.16` | Trails `w6a8-ldlq` on both vendors (`6/8` on R9700, `7/8` on 5090) |
| `nvfp4mixed-ldlq-b256-16p-mse` | `15.60G` | `57.68s (1.90×)` | `219.94s (1.30×)` | `6.49 / .3415 / +0.72` | `6.99 / .3119 / +0.38` | `W4A16` fallback on RDNA4; dominated by `w6a8-ldlq` |
| **`nvfp4-ldlq-b256-16p`** | **`11.67G`** | **`53.36s (2.05×)`** | `283.70s (1.01×)` | **`5.56 / .3841 / +0.21`** | **`6.21 / .3454 / +0.47`** | **Fastest on Blackwell (`2.05×`)**; on RDNA4, `W4A16` fallback runs at BF16 speed (with `+0.65 dB` higher SNR due to 16-bit activations) |
| `nvfp4-rtn` | `11.67G` | `53.66s (2.04×)` | `262.75s (1.09×)` | `4.70 / .4184 / -1.76` | `4.39 / .4356 / +0.05` | Beaten `7/8*` by `nvfp4-ldlq` on RDNA4 |

- **Quality ranking is 100% vendor-invariant** between NVIDIA Blackwell and AMD RDNA4 (`int8-ldlq` > `w6a8-ldlq` ≈ `int8_convrot` > `official w6a8` > `nvfp4mixed` > `nvfp4-ldlq` > `nvfp4-rtn`).
- **On RDNA4 / non-Blackwell GPUs**, `w6a8_int8` (`15.45 GiB`) is clearly the recommended compact format: native INT8 activation MMA keeps throughput within `~2.5%` of INT8 (`1.28–1.30×` vs BF16), whereas NVFP4 has no native FP4 tensor core and falls back to BF16 W4A16 (`1.01–1.09×`).

---

## 6. Final 16-Sample (2 Full 8-Category Rounds) 3-Tier Release Benchmark (RTX 5090)

Evaluated on **16 samples** (Rounds 1–2 of `samples/minimax-h3-default-32.json`, whose built-in spec default is `1344×768` / `96f` 4s), overridden via CLI to `--resolution 640 --aspect-ratios 2:3,16:9 --resolution-multiple 32 --frames 120 --steps 20 --cfg 1.0` (`512×768` / `864×480`, 5s), `qwen3vl_32b_minimax_h3_bf16.safetensors`, 16 lossless PNG frames + audio VAE (`user/results/20270102-minimax-h3-final-6m-16s.json`):

| Model | Preset / Source | Size | `s/img` (`×BF16`) | `SNR (p10/min)` | `PSNR` | `MS-SSIM (min)` | `LPIPS (max)` | `DISTS` | `Patch LP` | `tPSNR` | `AudSNR` | `AudSTFT` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `orig` (BF16) | Reference | `37.46 GiB` | `109.27s (1.00×)` | REF | — | — | — | — | — | — | — | — |
| `int8_convrot` *(official)* | ComfyUI Official INT8 RTN | `19.53 GiB` | `62.38s (1.75×)` | `11.23 (6.37/5.30)` | `21.24` | `0.7795 (.5588)` | `0.1837 (.3639)` | `0.0760` | `0.5496` | `25.78` | `+8.46` | `0.3182` |
| **`int8-ldlq-b256-16p-mse`** *(Tier 1)* | `configs/minimax-h3-int8.yaml` | **`19.53 GiB`** | **`62.23s (1.76×)`** | **`12.69 (9.25/8.07)`** | **`22.77`** | **`0.8504 (.7374)`** | **`0.1286 (.2540)`** | **`0.0628`** | **`0.4273`** | **`27.17`** | **`+10.32`** | **`0.2805`** |
| `minimax_h3_..._w6a8` *(official)* | ComfyUI Official W6A8 RTN (`g=32`) | `14.89 GiB` | `63.26s (1.73×)` | `8.72 (5.88/5.32)` | `18.84` | `0.7000 (.4415)` | `0.2453 (.3981)` | `0.0964` | `0.5649` | `25.03` | `+4.62` | `0.4832` |
| **`w6a8-ldlq-b256-16p`** *(Tier 2)* | `configs/minimax-h3-w6a8.yaml` (`g=16` + `tokref` INT8) | **`15.45 GiB`** | **`63.27s (1.73×)`** | **`10.49 (7.22/5.24)`** | **`20.45`** | **`0.7706 (.5280)`** | **`0.1903 (.4249)`** | **`0.0808`** | **`0.5257`** | **`25.77`** | **`+5.97`** | **`0.4267`** |
| **`nvfp4-ldlq-b256-16p`** *(Tier 3)* | `configs/minimax-h3-nvfp4.yaml` (All-NVFP4 dyn) | **`11.67 GiB`** | **`53.36s (2.05×)`** | **`5.93 (3.64/3.15)`** | **`16.16`** | **`0.5660 (.2771)`** | **`0.3750 (.5169)`** | **`0.1363`** | **`0.7296`** | `24.23` | **`+0.62`** | **`0.7050`** |
| `nvfp4-rtn` *(ref)* | RTN `amax` (200 NVFP4) | `11.67 GiB` | `53.47s (2.04×)` | `4.74 (2.50/1.17)` | `14.92` | `0.5200 (.2157)` | `0.4280 (.5838)` | `0.1520` | `0.7485` | `24.68` | `-0.61` | `0.7806` |

**Paired 16-sample head-to-head gains** (`* |t|≥2`, `** |t|≥3`):
- **Tier 1 (`int8-ldlq`) vs. ComfyUI Official `int8_convrot`**: **13/16 LPIPS (`-30.0%*`)**, **13/16 Patch LP (`-22.3%**`)**, **12/16 MS-SSIM (`+0.0708*`)**, **13/16 SNR (`+1.46 dB`, `p10 +2.88 dB`, `min +2.78 dB`)**, **12/16 PSNR (`+1.53 dB`)**, **11/16 Audio SNR (`+1.87 dB`)** at identical `19.53 GiB` size and `62.23 s/img` (`1.76×`) speed.
- **Tier 2 (`w6a8-ldlq`, `15.45 GiB`) vs. ComfyUI Official `w6a8` (`14.89 GiB`)**: **14/16 MS-SSIM (`+0.0706*`)**, **14/16 LPIPS (`-22.4%*`)**, **13/16 SNR (`+1.78±0.73 dB*`)**, **13/16 PSNR (`+1.61 dB*`)**, **12/16 DISTS (`-16.2%*`)**, **11/16 Audio SNR (`+1.35±0.55 dB*`)**, **13/16 Audio STFT (`-11.7%*`)** at identical `63.27 s/img` (`1.73×`) speed. Compared with ComfyUI Official `int8_convrot` (`19.53 GiB`), Tier 2 is **`-4.08 GiB` smaller** (fits 16 GB VRAM) while beating it on **Patch LP (`10/16`, `0.5257` vs `0.5496`)** and **`snr_p10` (`7.22` vs `6.37 dB`)** with identical `tPSNR` (`25.77` vs `25.78`).
- **Tier 3 (`nvfp4-ldlq`, `11.67 GiB`) vs. `nvfp4-rtn`**: **12/16 SNR (`+1.19±0.36 dB**`, `min +1.98 dB`)**, **12/16 PSNR (`+1.23±0.38 dB**`)**, **12/16 LPIPS (`-12.4%*`)**, **11/16 DISTS (`-10.3%**`)**, **10/16 Audio SNR (`+1.23 dB`)** at identical `11.67 GiB` (`-69%` vs BF16) and **`53.36 s/img` (`2.05×` vs BF16)**.

