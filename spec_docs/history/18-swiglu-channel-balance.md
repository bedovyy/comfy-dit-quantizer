# Experiment Study: Offline SwiGLU Channel Balancing & `fc2 = mxfp8` Hybrid (`feat/swiglu-channel-balance`)

- **Branch**: `feat/swiglu-channel-balance` (parked experimental branch, **not merged** into `feat/video-calibration` / `main`)
- **Date**: 2027-01-03
- **Target model**: MiniMax H3 (`minimax_h3_fl2va_pruned_bf16.safetensors`, 20.11B, 50 uniform DiT blocks, fused SwiGLU `mlp.fc1 [28672, 5376]` / `mlp.fc2 [5376, 14336]`)
- **Evaluation harness**: RTX 5090 (Blackwell 32 GB), `samples/minimax-h3-default-32.json` first 16 samples, `640@2:3,16:9%32` (`480p-ish`), `120f`, `20 steps`, `cfg=1.0`, `euler/simple`, `16` lossless PNG keyframes + Video/Audio VAE.
- **Outcome**: Both interventions failed to beat existing 3-tier LDLQ `B=256` OAS baselines (`int8-ldlq-b256-16p-mse`, `nvfp4-ldlq-b256-16p`). Kept on this branch as a tested reference implementation and diagnostic baseline for future models where static SwiGLU channel outliers may dominate.

---

## 1. Motivation & Design

MiniMax H3's `mlp.fc2` receives SwiGLU outputs (`silu(gate) * up`) with heavy static channel variance (`max(sqrt(H_diag)) / median` reaches `20×–57×` across blocks) and per-token spikes up to `311,296`. Under pure ComfyUI (`comfy_kitchen`) checkpoints without custom kernels, we tested two zero-custom-kernel hypotheses:

1. **Experiment A (`fc2 = mxfp8` hybrid)**: Keep `qkv_proj`/`out_proj`/`fc1` in `int8_tensorwise` (`ConvRot-256`) and assign `mlp.fc2` (50 layers, 19.2% of params) to Blackwell `mxfp8` (per-token, per-32-channel `E8M0` scales) to eliminate per-tensor INT8 activation underflow on `fc2`.
2. **Experiment B & C (Offline SwiGLU Static-Dynamic Channel Balancing, `ditquant/ptq/channel_balance.py`)**: Absorb positive per-channel balance scales $s \in \mathbb{R}_{>0}^F$ offline into adjacent SwiGLU weights with **zero runtime sidecars and zero inference overhead**:
   $$W_{\text{up}}' = \text{diag}(s)^{-1} W_{\text{up}}, \quad b_{\text{up}}' = b_{\text{up}} / s, \quad W_{\text{down}}' = W_{\text{down}}\,\text{diag}(s), \quad H_{\text{down}}' = \text{diag}(s)^{-1} H_{\text{down}}\,\text{diag}(s)^{-1}$$
   using `mode: rms`, `alpha: 0.5`:
   $$s_j \propto \frac{a_j^{0.5}}{w_{\text{rms}, j}^{0.5}}, \quad a_j = \sqrt{H_{\text{diag}, j}}, \quad w_{\text{rms}, j} = \sqrt{\frac{1}{N}\sum_i W_{\text{down}, ij}^2}$$
   which minimizes combined L2 weight+activation distortion under orthogonal rotation (`ConvRot-256`) and reuses `H_diag` from the existing `B=256` Hessian bundle with zero extra calibration passes.

---

## 2. Pre-Experiment Single-Layer Analysis (MiniMax H3 `mlp.fc2`, RTN Proxy)

Single-layer RTN analysis on the cached `16p×8s` `B=256` Hessian showed strong local gains for `SQ_rms_0.50` over `SQ_amax`, `act_only`, and baseline:

| Layer (`mlp.fc2`) | Raw `a_max/med` | INT8+ConvRot `w_err` (Base → CB) | INT8+ConvRot `act_err` proxy (Base → CB) | Unrotated `g=16` `max/med` (Base → CB) | NVFP4 W4A4 RTN proxy (Base → CB) |
| --- | ---: | :---: | :---: | :---: | :---: |
| `blocks.0` | `37.4×` | `0.799% → 0.676%` (`-15%`) | `2.555% → 1.928%` (`-25%`) | `27.0× → 6.0×` | `11.26% → 10.40%` (`-8%`) |
| `blocks.5` | `34.1×` | `0.836% → 0.614%` (`-27%`) | `2.055% → 1.132%` (`-45%`) | `38.4× → 7.3×` | `11.25% → 9.34%` (`-17%`) |
| `blocks.10` | `57.1×` | `0.772% → 0.563%` (`-27%`) | `2.116% → 1.126%` (`-47%`) | `64.7× → 9.7×` | `10.63% → 8.94%` (`-16%`) |
| `blocks.49` | `27.7×` | `0.740% → 0.542%` (`-27%`) | `2.943% → 1.843%` (`-37%`) | `24.1× → 8.0×` | `10.41% → 8.61%` (`-17%`) |

---

## 3. End-to-End 16-Sample Benchmarks (RTX 5090 · 480p-ish 120f)

### 3.1 INT8 Track: `fc2 = mxfp8` Hybrid & SwiGLU Channel Balancing (`int8-cb05`)

Result files: `20270103-minimax-h3-int8-fc2mxfp8-16s.json`, `20270103-minimax-h3-int8-cb05-16s.json` (`orig` BF16 steady `109.27 s/img`).

| Model | `w_sqnr / w_err` | `s/img` | SNR dB ↑ | p10 / min ↑ | PSNR ↑ | MS-SSIM ↑ | LPIPS ↓ (max) | DISTS ↓ | Patch LP ↓ | tPSNR ↑ | AudSNR ↑ |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `int8_convrot` *(Comfy official RTN)* | — | `62.38s` | `11.23` | `6.37 / 5.30` | `21.24` | `0.7795` | `0.1837` (`0.3639`) | `0.0760` | `0.5496` | `25.78` | `+8.46` |
| **`int8-ldlq-b256-16p-mse`** *(Tier-1)* | `38.69 dB / 0.50%` | `62.23s` | **`12.69`** | `9.25` / **`8.07`** | **`22.77`** | **`0.8504`** | **`0.1286`** (`0.2540`) | `0.0628` | **`0.4273`** | **`27.17`** | **`+10.32`** |
| `int8-cb05-ldlq-b256-16p-mse` *(SwiGLU CB)* | `38.92 dB / 0.50%` | **`61.93s`** | `12.42` | **`9.32`** / `7.60` | `22.62` | `0.8389` | `0.1359` (`0.2812`) | **`0.0619`** | `0.4632` | `26.80` | `+9.57` |
| `int8-fc2mxfp8-ldlq-b256-16p` *(MXFP8 hybrid)* | `36.64 dB / 0.92%` | `63.94s` | `11.42` | `7.05 / 5.82` | `21.67` | `0.7945` | `0.1795` (`0.5025`) | `0.0747` | `0.5352` | `26.14` | `+8.69` |

- **Paired `int8-cb05` vs `int8-ldlq-16p`**: SNR `8/16` (`-0.27 ± 0.43 dB`), LPIPS `8/16` (`+0.0073 ± 0.0085`), DISTS `9/16` (`-0.0009 ± 0.0032`) — **statistical tie** at identical speed.
- **`fc2 = mxfp8` clear regression**: `-1.27 dB` SNR, `+0.0509` LPIPS, `lpips_max 0.5025`, and `+1.7s/img` slower (`swiglu` fusion lost). E4M3's 3-bit mantissa raised `fc2` weight `w_err` from `~0.5%` to `1.8%–2.8%`, outweighing the micro-block activation dynamic range gain.

### 3.2 NVFP4 Track: SwiGLU Channel Balancing (`nvfp4-cb05`)

Result file: `20270103-minimax-h3-nvfp4-cb05-16s.json` (run at `92f8e97`, `min_scale_floor=1.0` for NVFP4 `up_layer`).

| Model | `w_sqnr / w_err` | `s/img` | SNR dB ↑ | p10 / min ↑ | PSNR ↑ | MS-SSIM ↑ (min) | LPIPS ↓ (max) | DISTS ↓ | Patch LP ↓ | tPSNR ↑ | AudSNR ↑ |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nvfp4-rtn` *(baseline)* | — | `53.47s` | `4.74` | `2.50 / 1.17` | `14.92` | `0.5200` (`0.2157`) | `0.4280` (`0.5838`) | `0.1520` | `0.7485` | `24.68` | `-0.61` |
| **`nvfp4-ldlq-b256-16p`** *(Tier-3)* | — | `53.37s` | **`5.93`** | `3.64` / **`3.15`** | **`16.16`** | **`0.5660`** (`0.2771`) | **`0.3750`** (`0.5169`) | **`0.1363`** | **`0.7296`** | `24.23` | **`+0.62`** |
| `nvfp4-cb05-ldlq-b256-16p` *(SwiGLU CB)* | `20.21 dB / 4.85%` | **`53.03s`** | `5.63` | **`3.97`** / `3.09` | `15.87` | `0.5446` (**`0.3250`**) | `0.3932` (`0.5970`) | `0.1423` | `0.7351` | `24.30` | `+0.17` |

- **Paired `nvfp4-cb05` vs `nvfp4-ldlq-16p`**: SNR `7/16` (`-0.30 ± 0.51 dB`), LPIPS `9/16` (`+0.0183 ± 0.0254`) — **statistical tie** (slightly tighter `snr_p10` and `ms_min`, slightly lower means).

---

## 4. 50-Block Post-Mortem Audit & Root Causes

A full 50-block audit comparing the saved `nvfp4-ldlq-b256-16p` and `nvfp4-cb05-ldlq-b256-16p` checkpoints explains why strong single-layer RTN proxy gains did not translate into end-to-end LDLQ wins:

1. **On INT8 (`ConvRot-256`)**: `ConvRot-256` already collapses `57×` static channel variance down to `~1.8×` inside every 256-wide block. The remaining INT8 gap vs. BF16 is dominated by **per-token (spatio-temporal + audio) variance across ~15,000 tokens** (which scalar per-tensor INT8 activation scaling cannot remove) and 50-block sequential drift.
2. **On NVFP4 (actual LDLQ vs. RTN)**:
   - Full 50-block saved LDLQ `H`-weighted error: `fc1` `4.986% → 4.987%` (`+0.001%`), **`fc2` `5.852% → 5.858%` (`+0.006%`, CB wins 18/50)**.
   - While RTN `fc2` improved by `-10%–19%`, `ditquant`'s **NVFP4 Local-Hessian `16×16` 126-candidate scale sweep + OTF `D_jj` `fit_group` LDLQ** already concentrated 4-bit weight precision on hot channels within each 16-channel block.
   - `fc2` `weight_scale_2` grew `med 1.76×` / `max 16.0×` (`blocks.13`), yet `FP8 E4M3` zero/subnormal (`< 2^-6`) fraction remained **`0.0000%` across all 50 blocks**.
   - Single-sided `min_scale_floor = 1.0` clamped `47–53%` of quiet channels to `1.0`, but real NVFP4 W4A4 checks showed `CUR_fl1.0` already captured **90–99%** of bidirectional `PERCH`/`BLK16` gains (`0.02–0.12%`p difference) because quiet channels carry minimal L2 energy.
   - Meanwhile, 150/200 layers (`81%` of parameters: `qkv_proj`, `out_proj`, `fc1`) are untouched by `fc1↔fc2` balancing and dominate total 4-bit quantization noise.

### Post-Review Refinements Committed (`ac0698d`)
Before parking this branch, two code-review issues were fixed and verified (`9/9` unit tests in `tests/test_channel_balance.py`):
- Fixed `_up_policy_scale_guard` sub-8-bit registered policy names (`w6a8_int8`, `w5a8_int8`, `asym_w4a8_int8`, `w3a8_int8`, `convrot_w4a4`, `mxfp8`, etc.).
- Replaced scalar `min_scale_floor = 1.0` on NVFP4 `up_layer` with the exact per-channel bound `s_min[j] = clamp(max_k |W_up[j,k]| / max(|W_fc1|), 1/max_scale, 1.0)` (guarantees `0%` `fc1` `global_scale` inflation while preserving full bidirectional balancing on quiet channels).

### When to Revisit This Branch
- Unrotated **W8A8 / W4A8** or **RTN** workflows (no `ConvRot-256` and no Local-Hessian `g=16` LDLQ sweep).
- Future DiT architectures where `mlp.fc2` static channel outliers exceed `100×` and dominate total block quantization error over `qkv_proj` / `fc1`.
