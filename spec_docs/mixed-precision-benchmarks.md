# Mixed-Precision, Layer Selection & Auto-Plan Benchmarks

Consolidated empirical measurements for layer-sensitivity ranking, BF16 keep-lists (`adaln_modulation`), mixed-precision upcasting (`convrot_w4a4` / `nvfp4` → `int8` → `bf16`), and the `main.py plan` (`tools/plan_mixed.py`) 1-Backward Fisher + target-GPU auto-planner.

For raw per-GPU format latencies, see [gpu-benchmarks.md](gpu-benchmarks.md). For full narrative provenance of early pre-optimization studies, see [history/06-mixed-plan.md](history/06-mixed-plan.md), [history/13-mixed-speed-gate.md](history/13-mixed-speed-gate.md), and [history/14-keep-list.md](history/14-keep-list.md).

---

## 1. Keep-List & `adaln_modulation` Exemption

Measured on `anima-turbo-v1.2b` (`8 steps`, `cfg=1.0`, `1024×1024`, RTX 5090, 64 unseen prompts from `calib-nl.txt`, `int8_tensorwise` LDLQ; full study in [history/14-keep-list.md](history/14-keep-list.md)):

| Model | BF16 kept | File | Time/img | Final SNR (N=64) | Paired vs `all-int8` (`wins/64`) |
|---|---:|---:|---:|---:|---|
| `bf16` (ref) | all | 4.18 GB | 0.94 s | ref | — |
| `all-int8` (no keeps) | 0 | 2.25 GB | 0.58 s | 12.33 dB | baseline |
| Hand list (`blocks.0,27`, `blocks.1..3.mlp`, `adaln`) | 0.75 GiB | 2.65 GB | 0.63 s | 15.84 dB | `+3.51 dB` (`55/64`, `t=8.24`) |
| Layer-local `h_rel` ranked (equal bytes) | 0.75 GiB | 2.65 GB | 0.66 s | 12.78 dB | `+0.45 dB` (`37/64`, `t=1.64`) |
| Layer-local `h_rel` ranked (half bytes) | 0.38 GiB | 2.45 GB | 0.62 s | 12.52 dB | — |
| **`adaln_modulation` only (shipped default)** | **0.25 GiB** | **2.42 GB** | **0.58 s** | **16.72 dB** | **`+4.40 dB` (`57/64`, `t=8.00`)** |

- **Takeaway**: Layer-local relative error (`||ΔW X|| / ||W X||`) misses `adaln_modulation` because its output norm is small while its scale modulates the entire block. Protecting `adaln_modulation` alone recovers `+4.40 dB` at zero speed cost and beats the larger hand-curated keep-list by `+0.88 dB` (`t=-1.74`).

---

## 2. Early Mixed-Precision Speed Gate on Blackwell (`convrot_w4a4` vs `int8`)

Measured on `anima-base-v1.0` (`30 steps`, `cfg=5.0`, `1024×1024`, RTX 5090 400 W; full study in [history/13-mixed-speed-gate.md](history/13-mixed-speed-gate.md)):

| Model | Mean bits | Median time | vs BF16 | vs INT8 | it/s |
|---|---:|---:|---:|---:|---:|
| `bf16` | 16.00 | 7.17 s | 1.00× | 0.65× | 4.18 |
| **`int8_tensorwise`** | 8.02 | **4.68 s** | **1.53×** | **1.00×** | **6.40** |
| Mixed quarter (7 blocks `w4a4`) | 6.95 | 4.87 s | 1.47× | 0.96× | 6.16 |
| Mixed half (13 blocks `w4a4`) | 6.03 | 4.97 s | 1.44× | 0.94× | 6.04 |
| Pure `convrot_w4a4` | 4.01 | 5.05 s | 1.42× | 0.93× | 5.94 |

- **Takeaway**: On Blackwell, `convrot_w4a4` lacks native INT4 Tensor Cores and runs on the INT8 path with extra rotation/unpack overhead — it only buys file size, not speed. Genuine 4-bit speedups require hardware-native 4-bit MMA (`nvfp4` on Blackwell; `convrot_w4a4` on Ampere and wide-N RDNA 4 layers — see [gpu-benchmarks.md](gpu-benchmarks.md)).

---

## 3. Phase-1 Sensitivity (Local H-MSE) vs. MossTard LOO & `w4a4 → int8 → bf16` Upcast

### 3.1 Local H-MSE vs. Ground-Truth E2E Leave-One-Out (`MossTard v1`, `n=123` layers, `nvfp4` vs `int8_convrot`)

| Scorer | Spearman vs. LOO MSE (all 123) | Top-20 overlap | Top-30 role mix | Top-30 edge blocks (`0..2, 37..41`) |
|---|---:|---:|---|---:|
| Phase-1 `h_rel_gain` (`Δ[tr(ΔHΔᵀ)/tr(WHWᵀ)]`) | `+0.022` | `1/20` | `o: 25, up_gate: 5` | `7/30` |
| Phase-1 `h_rel / Δbits` | `-0.438` | `1/20` | `o: 30` | `5/30` |
| Phase-1 `h_abs_gain` (`Δ tr(ΔHΔᵀ)`) | `-0.232` | `4/20` | `qkv: 17, o: 13` | `10/30` |
| **Phase-2 1-Backward Fisher (`fish_H` / `fish_rtn`)** | **`+0.391` / `+0.432`** (`loo/ms +0.727` / `+0.692`) | **`9/20`** | U-curve + `up_gate` | **`16/30` / `15/30`** |
| **Ground-Truth E2E LOO** | `1.000` | `20/20` | `up_gate: 23, qkv: 4, o: 3` | `12/30` |

### 3.2 End-to-End `convrot_w4a4 → int8 → bf16` Upcast (`anima-turbo-v1.2b`, LDLQ `mse`, 32 prompts `dit-natural-64`, `1024px`)

| Variant (280 block linears) | File | Quant bpw | Final SNR | `snr_p10` | PSNR | MS-SSIM | LPIPS↓ | DISTS↓ | R9700 1024 | R9700 1536 | 5090 1024 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bf16` (reference) | 3.90 GiB | 16.00 | ref | ref | ref | ref | ref | ref | 2.64 s (`1.00×`) | 7.68 s (`1.00×`) | 0.97 s (`1.00×`) |
| `w4a4-pure` (`280 w4a4`) | 1.44 GiB | 4.06 | 9.69 dB | 4.75 | 17.29 | 0.7698 | 0.2549 | 0.1095 | 2.33 s (`1.13×`) | 7.20 s (`1.07×`) | 0.73 s (`1.33×`) |
| `w4a4-r9700-speed6bpw` (`28 mlp2=int8, 56 cross_kv=bf16, 196 w4a4`) | 1.82 GiB | 5.91 | 10.45 dB | 5.32 | 17.84 | 0.7908 | 0.2311 | 0.1011 | 2.25 s (`1.17×`) | 6.99 s (`1.10×`) | 0.68 s (`1.43×`) |
| `w4a4-p1-habs-6bpw` (`134 int8, 146 w4a4`) | 1.85 GiB | 6.00 | 11.71 dB | 5.75 | 19.07 | 0.8353 | 0.1847 | 0.0817 | 2.35 s (`1.13×`) | 7.14 s (`1.08×`) | 0.70 s (`1.38×`) |
| `w4a4-p1-hrel-6bpw` (`221 int8, 59 w4a4`) | 1.84 GiB | 5.99 | **11.76 dB** | **7.19** | **19.13** | **0.8358** | **0.1833** | 0.0844 | 2.30 s (`1.15×`) | 7.02 s (`1.09×`) | 0.67 s (`1.45×`) |
| `w4a4-r9700-freespeed` (`224 bf16, 28 mlp2=int8, 28 mlp1=w4a4`) | 2.80 GiB | 10.67 | 13.32 dB | 8.44 | 20.34 | 0.8685 | 0.1471 | 0.0704 | **2.16 s (`1.23×`)** | 6.95 s (`1.11×`) | 0.76 s (`1.27×`) |
| `int8-ldlq-ref` (`224 int8, 56 cross_kv=bf16`) | 2.37 GiB | 8.54 | 20.13 dB | 15.37 | 25.80 | 0.9559 | 0.0547 | 0.0308 | 2.26 s (`1.17×`) | **6.89 s (`1.12×`)** | **0.63 s (`1.55×`)** |
| `w4a4-p1-hrel-9bpw` (`209 int8, 71 bf16, 0 w4a4`) | 2.46 GiB | 8.99 | **20.41 dB** | 14.89 | **26.00** | **0.9570** | **0.0533** | **0.0295** | 2.25 s (`1.18×`) | 6.91 s (`1.11×`) | 0.64 s (`1.52×`) |

- **Takeaways**:
  1. `convrot_w4a4` with native INT4 activations drops ~6 dB vs. NVFP4; even keeping 252/280 layers in BF16/INT8 and leaving 28 `mlp.layer1` in `w4a4` still drops SNR `20.13 → 13.32 dB`.
  2. Target-GPU `Δms` profiling transfers directly to E2E wall time: `w4a4-r9700-freespeed` was fastest on R9700 (`2.16 s`, `1.23×`) while slower on RTX 5090 (`0.76 s` vs `0.63 s`).
  3. In the `int8 → bf16` regime (`8.5 → 9.0 bpw`), promoting 71 small layers (`+0.09 GiB`) improves every aggregate and worst-case pixel metric at identical speed.

---

## 4. Phase-2 Auto-Planner (`main.py plan`): 1-Backward Fisher + Target-GPU Latency

`tools/plan_mixed.py` combines 1-Backward Hutchinson output sensitivity (`ω_l = E[(∂L/∂y_l)²]`, zero weight `.grad` VRAM, automatic block checkpointing fallback, DynamicVRAM backward cast guard) with pipelined wall-clock per-shape microbenchmarking at the user's exact workload.

### 4.1 Planning Cost & Workload-Adaptive Allocations (`--max-slowdown 0.05` unless noted)

| Target GPU | Model & Workload (`--resolution`, `--algorithm`) | Total Plan Time | Backward VRAM | `quality` (`int8 + bf16`) | `speed` (`4bit + int8 + bf16`) |
|---|---|---:|---:|---|---|
| **RTX 5090** | MossTard v1 (`1024,1536`, `cfg=5`, `steps=16`, `ldlq`) | 36.1 s *(12.3 s CLIP)* | 10.05 GiB | `157 int8, 11 bf16` (`2.46×` BF16, `8.29 bpw`) | `152 nvfp4, 16 int8` (`3.85×` BF16, `4.80 bpw`) |
| **RTX 5090** | Anima v1.2b (`1024`, `ldlq`) | **9.3 s** | 5.93 GiB | `66 bf16, 214 int8` (`0.96×` int8 GEMM) | `56 bf16, 179 int8, 45 nvfp4` (`0.76×` int8 GEMM) |
| **RTX 5090** | Anima v1.2b (`1536`, `ldlq`) | **18.7 s** | 5.93 GiB | `67 bf16, 213 int8` (`1.00×` int8 GEMM) | `56 bf16, 14 int8, 210 nvfp4` (`0.59×` int8 GEMM) |
| **RTX 5090** | Anima v1.2b (`1024,1536` 3-AR, `rtn`) | **11.0 s** | 5.93 GiB | `75 bf16, 205 int8` | `56 bf16, 211 int8, 13 nvfp4` |
| **RTX 3090** | Anima v1.0 (`1024` / `1536`, `rtn`) | 27.2 s / 26.8 s | 6.15 GiB | `84 bf16, 196 int8` (`1.42×`) / `107 bf16, 173 int8` (`1.35×`) | `56 bf16, 26 int8, 198 w4a4` (`1.96×`) / `57 bf16, 20 int8, 203 w4a4` (`1.92×`) |
| **AMD R9700** | Anima v1.2b (`1024`, `ldlq`) | **17.1 s** | 6.30 GiB | `231 bf16, 49 int8` (`0.84×` int8 GEMM) | `228 bf16, 52 int8` (`+5%` upgrades all 28 `w4a4` mlp1 → `int8`) |
| **AMD R9700** | Anima v1.2b (`1024`, `rtn`, `--max-slowdown 0.0`) | **16.1 s** | 6.30 GiB | — | `224 bf16, 28 int8, 28 convrot_w4a4` (`0.76×` int8 GEMM) |
| **AMD R9700** | Anima v1.2b (`1536`, `ldlq`) | **18.5 s** | 6.30 GiB | `231 bf16, 49 int8` (`0.88×` int8 GEMM) | `228 bf16, 52 int8` (`0.86×` int8 GEMM) |

### 4.2 End-to-End Quality & Speed Verification (`anima-turbo-v1.2b`, 16 samples `anime-danbooru-64`, `1024px`, 8 steps, `cfg=1.0`)

#### NVIDIA RTX 5090 (Blackwell, `nvfp4_fast_matmul=True`)

| Model | Algorithm | Allocation (280 block layers) | Final SNR | `snr_min` | PSNR | MS-SSIM | LPIPS↓ | SDPA 1024 | CK-attn 1024 | SDPA 1536 | CK-attn 1536 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bf16` (ref) | — | `280 bf16` | ref | ref | ref | ref | ref | 0.97 s (`1.00×`) | 0.87 s (`1.00×`) | 2.41 s (`1.00×`) | 1.97 s (`1.00×`) |
| `anima-int8` (hand-tuned) | LDLQ | `56 bf16, 224 int8` | 17.72 dB | 8.70 | 24.14 | 0.9409 | 0.0605 | **0.63 s (`1.54×`)** | **0.65 s (`1.35×`)** | 1.71 s (`1.40×`) | 1.27 s (`1.55×`) |
| **`plan --profile quality`** | **LDLQ** | `66–77 bf16, 203–214 int8` | **18.19 dB** | **12.20** | **24.56** | **0.9460** | **0.0576** | 0.64 s (`1.52×`) | **0.65 s (`1.34×`)** | 1.75 s (`1.37×`) | 1.30 s (`1.52×`) |
| **`plan --profile speed` (1024)** | **LDLQ** | `56 bf16, 179 int8, 45 nvfp4` | **10.15 dB** | **4.25** | **17.41** | **0.7827** | **0.2118** | **0.65 s (`1.51×`)** | 0.68 s (`1.29×`) | — | 1.15 s (`1.71×`) |
| **`plan --profile speed` (1536)** | **LDLQ** | `56 bf16, 14 int8, 210 nvfp4` | — | — | — | — | — | — | 0.71 s (`1.22×`) | — | **1.03 s (`1.91×`)** |
| **`plan --profile speed` (1024+1536)** | **LDLQ** | `56 bf16, 37 int8, 187 nvfp4` | 8.60 dB | 4.31 | 16.06 | 0.7271 | 0.2700 | 0.68 s (`1.42×`) | — | **1.49 s (`1.62×`)** | — |
| `all-nvfp4-ldlq` (uniform) | LDLQ | `280 nvfp4` | 8.19 dB | 2.59 | 15.60 | 0.7073 | 0.2857 | 0.73 s (`1.33×`) | 0.75 s (`1.16×`) | 1.45 s (`1.66×`) | 1.02 s (`1.94×`) |
| `all-int8-rtn` (uniform) | RTN | `280 int8` | 15.74 dB | 11.27 | 22.27 | 0.9206 | 0.0825 | 0.67 s (`1.45×`) | 0.68 s (`1.27×`) | 1.71 s (`1.41×`) | 1.27 s (`1.56×`) |
| **`plan --profile quality`** | **RTN** | `75 bf16, 205 int8` | **17.21 dB** | 9.46 | **23.68** | **0.9345** | **0.0685** | **0.64 s (`1.52×`)** | 0.65 s (`1.34×`) | 1.75 s (`1.37×`) | 1.30 s (`1.52×`) |
| **`plan --profile speed`** | **RTN** | `56 bf16, 211 int8, 13 nvfp4` | 11.35 dB | 3.69 | 18.56 | 0.8292 | 0.1780 | 0.66 s (`1.47×`) | — | **1.69 s (`1.43×`)** | — |

#### AMD Radeon AI PRO R9700 (`ai-12`, ROCm 7.14, `nvfp4_fast_matmul=False`, pure RTN)

| Model | Allocation (280 block layers) | Final SNR | `snr_min` | PSNR | SDPA 1024 | CK-attn 1024 | SDPA 1536 | CK-attn 1536 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `bf16` (ref) | `280 bf16` | ref | ref | ref | 2.66 s (`1.00×`) | 2.15 s (`1.00×`) | 7.69 s (`1.00×`) | 5.14 s (`1.00×`) |
| `all-int8` (uniform RTN) | `280 int8` | 16.57 dB | 10.10 | 22.85 | 2.25 s (`1.18×`) | 1.76 s (`1.22×`) | **6.88 s (`1.12×`)** | **4.33 s (`1.19×`)** |
| `all-w4a4` (uniform RTN) | `280 convrot_w4a4` | 5.08 dB | 2.09 | 13.46 | 2.36 s (`1.13×`) | 1.86 s (`1.16×`) | 7.21 s (`1.07×`) | 4.69 s (`1.10×`) |
| **`plan --profile speed --max-slowdown 0.0`** | `224 bf16, 28 int8, 28 w4a4` | 7.95 dB | 5.12 | 15.49 | **2.16 s (`1.23×`)** | **1.67 s (`1.29×`)** | 6.92 s (`1.11×`) | 4.37 s (`1.18×`) |
| **`plan --profile quality --max-slowdown 0.05`** | `231–233 bf16, 47–49 int8` | **18.40 dB** | **11.58** | **24.86** | **2.24 s (`1.19×`)** | **1.74 s (`1.23×`)** | 7.10 s (`1.08×`) | 4.51 s (`1.14×`) |

- **Key conclusions**:
  - Auto-planned `quality` beats both hand-tuned `anima-int8` (`+0.47 dB` SNR / `+3.50 dB` `snr_min` on RTX 5090 at matched speed) and uniform `all-int8-rtn` (`+1.47 dB` on RTX 5090, `+1.84 dB` / `+2.00 dB PSNR` on R9700 while slightly faster than `all-int8`).
  - Pipelined wall-clock profiling adapts automatically to resolution & GPU architecture: RTX 5090 keeps 1024px small attention in `int8` and switches to `nvfp4` at 1536px (`1.91×` with `--attention ck`), while R9700 promotes all 224 small attention layers to lossless BF16 for free and reaches `1.29×` (`1.67 s`) on 1024px CK-attn.
