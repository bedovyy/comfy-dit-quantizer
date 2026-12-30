# Benchmarks

> **Looking for current end-to-end RTN vs Global / Sequential / GPTAQ trade-off tables?**
> See **[model-benchmarks.md](model-benchmarks.md)** for the structured, commit-tagged 64-sample benchmark suite (cold calibration + quantization wall-clock timings, prompt-count scaling, `per_block` scaling, and short-step CFG studies).
> This file retains historical pre-optimization baselines and low-level engineering ablations (optimization passes, FITQ comparison, MXFP8/AWQ-Lite/4-over-6 studies, and Auto-Chain validation).

Every number here is meant to be reproducible: the commit that produced it, the
prompt files (with hashes), the eval spec, the config, the command line, the
raw metric JSON and the per-block stage log are in this repository
(`benchmarks/data/`, `benchmarks/results/`, `benchmarks/configs/`). The model
checkpoints and ComfyUI are not — they live on the test machine.

These numbers measure fidelity to the FP model's own output (latent SNR and
pixel PSNR/SSIM/MS-SSIM/LPIPS/DISTS against the unquantized model on the same
samples), not aesthetic quality or text alignment. The pre-2026-12-22 tables
below report single-run means with no confidence intervals or paired tests; the
2026-12-22 section adds tail stability (`snr_p10`, `snr_min`, `var_ratio`,
`lpips_max`, `dists_max`, `ms_min`) and paired head-to-head prompt win-rates.

> **GPTAQ rows are pre-stage-H-fix.** The GPTAQ numbers below (both α sweeps)
> were produced by the earlier implementation that reused one block-entry `H`
> for every stage. The current code measures `H = X_qᵀX_q` per dependency stage
> on the quantized-side input, together with `dXXT` in the same pass. Those
> numbers are not directly comparable with the current implementation: the α
> optimum and the quality ranking have to be re-measured after the fix. The
> GPTQ and LDLQ rows (including the global comparison) are not affected.

## Data

Prompt sets and evaluation specs live in
[`benchmarks/data/`](benchmarks/data/); [`benchmarks/data/MANIFEST.md`](benchmarks/data/MANIFEST.md)
lists each file, its prompt count and its sha256.

| file | prompts | role |
|---|---|---|
| `default-64.txt` | 64 | shipped default set (natural language, 8 categories) |
| `calib-photo-64.txt` | 64 | photographic/realistic set, same structure |
| `calib-illustration-64.txt` | 64 | illustration/design set, same structure |
| `anima-eval32.json` | 32 samples | Anima evaluation spec (clip, vae, samples) |
| `z-image-eval16.json` | 16 samples | z_image eval subset (8 tag + 8 nl), steps 8, cfg 1.0, 1024 px |
| `flux2-eval16.json` | 16 samples | flux2-klein eval subset (8 tag + 8 nl), steps 4, cfg 1.0, 1024 px |

## Native sampling settings

Verified against the official model cards (2026-12-15). All three are distilled,
so the sampler runs single-pass (cfg 1.0 in our `inputs.sample`, the no-CFG
equivalent).

| model | steps | guidance | resolution | source |
|---|---|---|---|---|
| Z-Image-Turbo (Tongyi-MAI) | 8 NFE (`num_inference_steps=9` in diffusers) | 0.0, CFG-free (diffusers scale; in ComfyUI this is cfg 1.0 — ComfyUI rejects 0 and its workflow lists 1.0) | 1024×1024 | huggingface.co/Tongyi-MAI/Z-Image-Turbo |
| FLUX.2 [klein] 4B (BFL) | 4 | 1.0, guidance-distilled | 1024×1024 | huggingface.co/black-forest-labs/FLUX.2-klein-4B |
| Anima-Turbo (CircleStone) | 8–12 | 1.0 | 512²–1536² (1024 used) | huggingface.co/circlestone-labs/Anima |

## How a row is produced

```
git checkout <commit>
python main.py quantize --dump-resolved-config <config> <model> <out>   # what actually ran
python main.py quantize <config> <model> <out>                          # build
python main.py compare <fp model> <out> --input <eval json> --pixels final --json <metrics json>
```

Record for each row: commit id, config path, model file (name + sha256_16 from
the checkpoint metadata), calibration prompts file + sha256, eval spec + sha256,
and the metric json. The checkpoint's `__metadata__["ditquant"]` records mode,
per_block, damp, block, carry, trust and alpha, so a row can be checked against
the file it came from.

## Results

> **Pre-optimization historical sections (2026-12-15 ~ 2026-12-20, commits `76dde57` / `eab2705` / `b7a1290` / `≤ 13063fc`).**
> All build, calibration and eval timings as well as VRAM/RAM costs in the three
> sections below were measured **before** optimization passes `499d7fd` →
> `c2942f2` → `40eef68` + `malloc_graph`/VBAR fixes: `cudaMallocAsync`, packed
> Triton SYRK + shared-input dedup, flip-Cholesky + fused Triton PTQ block
> kernels, DynamicVRAM, cold streaming I/O, and GPU single-decode `compare_latents`).
> For current post-optimization speed, memory, FP32 safety and multi-metric
> RTN-vs-calibrated comparisons, see
> [Optimization Passes `499d7fd`–`40eef68` A/B & Real-Model Validation (2026-12-22)](#optimization-passes-499d7fd40eef68-ab--real-model-rtn-vs-calibrated-validation-2026-12-22).

### z_image_turbo, int8_tensorwise, GPTAQ sequential, α sweep (2026-12-15)

Configs `benchmarks/configs/z-image-gptaq-a*.yaml` (commit `76dde57`), built
with the code at `eab2705` (model `z_image_turbo_bf16.safetensors` sha256_16
`8ce44ec6b396ccc3`).
Calibration: sequential, per_block 1, damp 0.01, block 128, carry, trust on,
8 steps, 1024 px, clip qwen_3_4b (lumina2). The prompt file has 64 prompts, but
per_block 1 means each block's Hessian is built from one prompt per pass — a
one-prompt H, not a 64-prompt H — and the α=0 arm is sequential GPTQ with that
block-entry H (the pre-fix GPTAQ H — see the note at the top), not global GPTQ.
Stages: 5 per block, all `via order` (the probe; no architecture yaml matched)
— see `benchmarks/results/stages-z-image-default-64-a1.txt`.
Evaluation: 16 samples (8 tag + 8 natural-language) from the 32×2 native spec,
steps 8, cfg 1.0, 1024 px; `--pixels final` (vae `ae.safetensors`).
Raw metric JSON: `benchmarks/results/z-image-*.json`.

Each cell is **latent SNR / pixel PSNR** in dB (mean over the 16 final latents).

| calib set | α=0 (plain GPTQ) | α=0.25 | α=0.5 | α=1.0 |
|---|---|---|---|---|
| default-64 | **15.46** / **25.33** | 15.17 / 24.95 | 14.87 / 24.59 | 14.22 / 23.96 |
| calib-photo-64 | **15.07** / **24.75** | 14.83 / 24.54 | 14.50 / 24.10 | 14.26 / 23.90 |
| calib-illustration-64 | **15.39** / **25.14** | 13.94 / 23.48 | 14.24 / 23.76 | 13.58 / 23.18 |

Guard: 180 layers in scope, 30 skipped (stage 0 has no delta), 150 evaluated;
**accepted 150/150 (100%)** for every α>0 arm, 0 rejected; trust cap hit on
131–150 of 180 layers (73–83%). Weight SQNR `mean_sqnr` drops from 39.00 dB
(α=0) to 37.20 dB (α=1.0).

### flux-2-klein-4b, int8_tensorwise, GPTAQ sequential, α sweep (2026-12-15, at 1024 px)

Configs `benchmarks/configs/flux2-klein-gptaq-a*.yaml` (commit `76dde57`),
built with the code at `b7a1290` (model `flux-2-klein-4b.safetensors`
sha256_16 `ec3d4e733a771f61`).
Calibration: sequential, per_block 1, damp 0.01, block 128, carry, trust on,
4 steps, 1024 px, clip qwen_3_4b (flux2), vae `flux2-vae.safetensors` (same
one-prompt-per-block H and sequential-GPTQ α=0 baseline as z_image).
Stages: 25 groups (5 double_blocks × 8 layers in 8 stages, 20 single_blocks ×
2 layers in 2 stages), all `via order` — see
`benchmarks/results/stages-flux2-klein-default-64-a1.txt`.
Evaluation: 16 samples, steps 4, cfg 1.0, 1024 px, `--pixels final`.
Raw metric JSON: `benchmarks/results/flux2-*.json`.

An earlier run of this sweep was measured at 2048 px: `empty_latent` built
`[1, 4, h // 8, w // 8]` and called `fix_empty_latent_channels` without the
downscale ratio, so flux2's 16× latent format turned a 1024 request into a
128×128 latent. Fixed in `b7a1290` (`fix_empty_latent_channels(model, x, 8)`);
z_image and Anima use 8× formats and were unaffected. The 2048 px numbers are
not comparable and were dropped.

Each cell is **latent SNR / pixel PSNR** in dB (mean over the 16 final latents).

| calib set | α=0 (plain GPTQ) | α=0.25 | α=0.5 | α=1.0 |
|---|---|---|---|---|
| default-64 | 12.95 / 25.13 | **13.78** / 25.50 | 13.43 / **25.53** | 13.08 / 25.43 |
| calib-photo-64 | **13.89** / **26.27** | 13.69 / 25.97 | 12.48 / 24.89 | 13.11 / 24.95 |
| calib-illustration-64 | **14.25** / **26.33** | 13.97 / 26.02 | 13.67 / 26.18 | 13.18 / 25.35 |

Pixel SSIM / LPIPS (α = 0, 0.25, 0.5, 1.0): default-64 0.9482/0.0372,
0.9531/0.0340, 0.9556/0.0312, 0.9490/0.0377; photo-64 0.9606/0.0300,
0.9543/0.0330, 0.9450/0.0387, 0.9501/0.0352; illustration-64 0.9556/0.0302,
0.9521/0.0339, 0.9604/0.0275, 0.9545/0.0315. They do not all follow the latent
SNR order: default-64's best SSIM/LPIPS is α=0.5, not α=0.25.

Guard: 80 layers, 26 skipped, 54 evaluated; accepted 54/54 (100%), 0 rejected;
trust cap hit on 25–52 of 80 layers (31–65%). Weight SQNR 38.38 dB (α=0) →
36.55 dB (α=1.0).

### Global vs sequential GPTQ (2026-12-16)

GPTQ in `mode: global` (one Hessian pass over the whole selection, from the
full-precision model) against the sequential GPTQ arm (`α=0`, block-entry H)
on the same 16-sample eval at 1024 px, `--pixels final`.

Calibration prompts are the prefixes the sequential arms actually drew with
per_block 1 (`calib-default-30.txt` / `calib-default-25.txt`), so the prompt
pool matches; the Hessian source is still different (global: one pass over all
layers; sequential: block-entry H after the earlier blocks are quantized).
Configs `benchmarks/configs/*-gptq-global.yaml`, `groups:
4` / `3` because the Hessians (18.3 GB / 16.2 GB) do not fit one GPU pass next
to the model and clip. Raw JSONs:
`benchmarks/results/*-gptq-global-{eval,build}.json`.

| model | sequential GPTQ (α=0) | global GPTQ |
|---|---|---|
| z_image (default-64) | **15.46 / 25.33** | 15.11 / 24.97 |
| flux2-klein (default-64) | 12.95 / 25.13 | **13.68 / 26.26** |

Each cell is latent SNR / pixel PSNR in dB (16 final latents). Weight SQNR:
z_image 39.00 (sequential) vs 39.11 (global) dB; flux2 38.38 vs 38.83 dB.
The direction is not the same for the two models: z_image keeps sequential
ahead by 0.35 dB, flux2 global is ahead by 0.73 dB. One run each, 16 samples,
no confidence interval. Calibration cost: z_image 3417 s (4 passes × 30
prompts; the per-step Hessian accumulation dominates), flux2 783 s (3 passes ×
25 prompts).

### What the sweep says

1. z_image: α=0 has the highest latent SNR and pixel PSNR on all three
   calibration sets (default-64 falls monotonically 15.46 → 14.22 dB).
   flux2: the best α depends on the calibration set — default-64 prefers α>0
   (α=0.25 +0.83 dB latent SNR; α=0.5 and 1.0 also above α=0), photo-64 and
   illustration-64 prefer α=0. α=1.0 is worse than α=0 on photo-64 and
   illustration-64 and slightly better on default-64.
2. The surrogate guard accepted 100% of eligible layers in every arm — the
   block-entry objective said "better" while end-to-end SNR got worse. The
   H-at-block-entry / one-prompt / trust-capped surrogate does not predict
   output quality on these models (it did on Anima int8 sequential).
3. Weight SQNR falls with α as expected (GPTAQ trades weight error for output
   error); in these arms the output error did not improve.
4. Differences between the calibration sets are calibration-set sensitivity,
   not run-to-run noise: no arm was repeated, so noise is not measured. The
   flux2 α=0 vs α=0.25 gap (0.83 dB on default) is of the same order as the
   calibration-set spread at α=0 (12.95–14.25 dB), and neither has a
   confidence interval.
5. Scope: this validates the GPTAQ sequential path with the order probe on two
   models at one resolution (1024 px), one block size (128), one damp (0.01),
   per_block 1 and 16 eval samples. It does not establish a default α, a
   general α optimum, or statistical significance; α stays at the paper-based
   default (1.0) and is a per-model, per-calibration knob. The
   global-vs-sequential table above adds one global GPTQ arm per model under
   the same eval (one run each).

Rows are reproducible with the archived runner scripts in
`benchmarks/tools/` (`build_sweep.sh`, `eval_zimage.sh`, `eval_flux2.sh`,
`flux2_sweep1024.sh`, `eval_flux2_1024.sh`, `collect_eval.py`; absolute paths
are those of the test machine). They are kept as documentation evidence, not
as user-facing tools. Raw metric JSONs and the per-block stage logs are under
`benchmarks/results/`.

### Cheap calibration: global at steps 4, cumulative 8/16/32 prompts (2026-12-20, superseded)

> **Superseded by [model-benchmarks.md](model-benchmarks.md).** That pre-optimization (commit `≤ 13063fc`) Anima Turbo 8p/16p/32p scaling table predated ConvRot INT8, NVFP4 4/6 + `input_scale` + AWQ-Lite, `actorder: group`, Auto-Chain sequential, and the optimization passes (`499d7fd`–`40eef68`). See [model-benchmarks.md](model-benchmarks.md#1-anima-turbo-v12b-cfg10-steps8) for current 64-sample cold timings and quality tables, and [model-benchmarks.md](model-benchmarks.md#2-anima-aesthetic-v11--short-step--cfg-calibration-study-cfg50-steps30) for current short-step calibration results.

Engineering provenance note from that run: `hessian.pack/unpack` intermittently raised
`IndexError: index … out of bounds` on the 8192² layers (torch 2.15): indexing
with a (8192, 8192) bool mask occasionally produced garbage indices. The mask
was replaced with a flat int64 `tril_indices` index (256 MB cached per k,
`maxsize=4`); note that torch 2.15 later hit the same intermittent CPU index
corruption on `tril_indices(8192)` during the `13063fc` A/B run below, which
commit `c2942f2`'s GPU `tiles_to_tril_1d` / `unpack_tril_1d_gpu` path eliminates on CUDA.

### Optimization Passes `499d7fd`–`40eef68` A/B & Real-Model RTN vs Calibrated Validation (2026-12-22)

Measured on RTX 5090 (32 GB VRAM, 62 GiB host RAM, NVMe `/ai/ditquant/verify_opt/`,
torch 2.15.0+cu132, triton 3.9.0) with cold Linux page cache (`POSIX_FADV_DONTNEED`
before each run) comparing pre-optimization baseline `13063fc` against optimization passes `499d7fd`–`40eef68`
(`40eef68` + `malloc_graph` hook pause & DynamicVRAM multi-pass VBAR fix). Every
quantized model below (except `nanosaur`, which is FP32-test only and not a built-in
ComfyUI architecture) passed `tools/check_comfy_load.py`.

#### 1. Speed, VRAM, Host RAM, and Page Cache (Before `13063fc` vs After)

| benchmark | before (`13063fc`) | after (`499d7fd`–`40eef68`) | improvement |
|---|---|---|---|
| **anima-turbo** (3.90 GiB, 280 L, `max_K=8192`) global cal 16p×4s (`fp32`) | CRASH (`IndexError` in CPU `_lower_index(8192)` at 38.4s, RAM 13.49 GiB) | **29.15 s** (cal 21.7s), VRAM **4.9 / 6.2 GiB**, RAM **6.86 GiB**, 111/280 deduped | crash eliminated (GPU `tiles_to_tril_1d`), **-49% RAM** |
| **anima-turbo** global cal 16p×4s (`fp16`) | — | **27.89 s** (cal 20.9s), VRAM **4.9 / 6.2 GiB**, RAM **4.63 GiB**, 111/280 deduped | **-66% RAM** vs before |
| **anima-turbo** LDLQ quantize (reusing `fp32` bundle, cold cache) | 120.02 s, VRAM 10.6 / 10.7 GiB, RAM 13.57 GiB, Page Cache 3,988.5 MiB | **14.19 s**, VRAM **1.5 / 1.6 GiB**, RAM **2.04 GiB**, Page Cache **0.0 MiB** | **8.46× faster**, **7.05× less VRAM**, **6.67× less RAM**, **-100% cache** (`mean_sqnr` 38.56 dB identical) |
| **anima-turbo** `compare_latents --pixels final` (8 samples × 8 steps, 1024px) | 109.32 s, RAM 4.47 GiB | **29.11 s**, RAM **4.07 GiB** | **3.76× faster** |
| **krea2-turbo** (24.76 GiB, 240 L, `max_K=16384`) RTN `int8_tensorwise` (cold cache) | 36.62 s, VRAM 1.5 / 2.0 GiB, RAM **37.26 GiB** (OOMs 32 GB), Page Cache **23.59 GiB** | **33.92 s**, VRAM **1.5 / 1.6 GiB**, RAM **1.70 GiB**, Page Cache **0.0 MiB** | **21.88× less RAM (-95.4%)**, **-100% Page Cache**, bit-identical `mean_sqnr` 40.04 dB |
| **krea2-turbo** global cal 8p×1s (`-g 4`, `fp16` bundle) | `backend:native` + unfixed pass 2–4 CPU fallback: 312 s (cal 279.8s), VRAM 7.2 / 9.1 GiB, RAM 32.2 GiB | default `cudaMallocAsync` + `pause_malloc_graph` + VBAR accounting: **92.46 s** (cal 57.6s), VRAM **6.9 / 6.9 GiB**, RAM **21.34 GiB** | **3.37× wall / 4.86× cal faster**, **-10.8 GiB RAM**, all 4 passes on GPU |
| **krea2-turbo** global cal 8p×4s (`-g 4`, `fp16` bundle) | aborted under `cudaMallocAsync` (`cuMemFreeAsync`) without `pause_malloc_graph` | **182.99 s** (cal 148.2s), VRAM **6.9 / 6.9 GiB**, RAM **25.14 GiB** | fits 16 GB VRAM / 32 GB RAM |
| **krea2-turbo** LDLQ quantize (24.76 GiB → 13.29 GiB, `fp16` bundle, cold cache) | — | **91.21 s** (write 89.0s), VRAM **9.1 / 9.2 GiB**, RAM **2.31 GiB**, Page Cache **0.0 MiB** | fits 16 GB VRAM / 32 GB RAM (`mean_w_err=0.24%`) |
| **flux-2-klein-4b** (7.22 GiB, 80 L, 25 blocks, `max_K=12288`) RTN / Seq GPTQ (`per_block=1`, 4s, DynamicVRAM) | — | RTN: **11.83 s**, VRAM 0.7 / 0.8 GiB, RAM **1.72 GiB**, Cache **0.0 MiB**<br>Seq GPTQ: **63.37 s** (write 61.0s), VRAM **3.9 / 4.1 GiB**, RAM **10.80 GiB**, Cache **0.0 MiB** | fits 16 GB VRAM / 32 GB RAM (`mean_w_err=0.25%`) |

VRAM cells list `allocated / reserved` GiB.

#### 2. FP32 Checkpoint Precision Preservation (`nanosaur_diffusion_model.safetensors`, 4.63 GiB pure FP32, 131 layers, `max_K=6144`)

| mode | wall / write (s) | VRAM (alloc/res) | RAM | Page Cache | `mean_sqnr` | `min_sqnr` | `min_cos` | worst `rel_max` | warning |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `--compute-dtype auto` (default) | 8.51 / 6.3 | 0.2 / 0.2 GiB | 1.35 GiB | 0.0 MiB | **41.58 dB** | **40.91 dB** | **0.999959** | **0.0015** | none |
| `--compute-dtype bf16` | 7.37 / 5.2 | 0.2 / 0.2 GiB | 1.37 GiB | 0.0 MiB | 40.52 dB (-1.06 dB) | 40.01 dB | 0.999950 | 0.0051 (3.4× worse) | emitted for 131 FP32 layers |

#### 3. RTN vs Calibrated Quality Evaluation (`int8_tensorwise`, 16 samples, 1024 px, `--pixels final`)

`tools/compare_latents.py` now reports tail stability (`snr_p10`, `snr_min`, `var_ratio`,
`lpips_max`, `dists_max`, `ms_min`) and paired head-to-head prompt win-rates against RTN
in addition to mean SNR/PSNR/SSIM/MS-SSIM/LPIPS/DISTS.

**Anima-Turbo v1.2b** (`anima-eval32.json[:16]`, 8 steps, cfg 1.0; global 16p×4s `fp32` bundle):

| model | SNR (mean / p10 / min) | cos | var_rat | PSNR | SSIM | MS-SSIM (mean / min) | LPIPS (mean / max) | DISTS (mean / max) | paired vs RTN (SNR / LPIPS / DISTS / MS-SSIM) |
|---|---|---:|---:|---:|---:|---|---|---|---|
| `anima_rtn` | 15.01 / 9.71 / 8.19 | 0.9750 | 0.9958 | 20.92 | 0.8733 | 0.8935 / 0.7495 | 0.1028 / 0.2308 | 0.0429 / 0.0773 | baseline |
| `anima_ldlq_before` (`13063fc`) | **15.94** / 10.34 / 8.86 | 0.9792 | 0.9981 | 21.90 | 0.8862 | 0.9076 / 0.7511 | **0.0891** / 0.2415 | 0.0376 / 0.0763 | 10/16 (+0.93 dB) / 11/16 / 11/16 / 11/16 |
| `anima_ldlq_after` (`499d7fd`–`40eef68`) | 15.00 / **11.70** / **9.30** | **0.9802** | **0.9994** | 21.33 | **0.8879** | **0.9086** / 0.7366 | 0.0907 / 0.2281 | 0.0407 / 0.0792 | 10/16 (-0.02 dB) / 10/16 / 8/16 / 10/16 |
| `anima_gptq` (`499d7fd`–`40eef68`) | 15.82 / 9.81 / **9.30** | 0.9784 | 0.9978 | **21.96** | 0.8858 | 0.9047 / **0.7521** | 0.0929 / **0.2178** | **0.0370** / **0.0699** | **12/16** (+0.80 dB) / 11/16 / **12/16** / **12/16** |

`anima_ldlq_before` and `anima_ldlq_after` tie 8/16 head-to-head on per-prompt SNR and
match to 0.0001 dB weight SQNR (38.5592 vs 38.5591 dB) and 0.0001% `mean_w_err` (0.2352%
vs 0.2353%): one single high-SNR prompt (`danbooru-03`, 26.91 vs 16.41 dB) shifted
arithmetic mean SNR while `anima_ldlq_after` improved worst-case `snr_p10` (+1.36 dB),
`snr_min` (+0.44 dB), `cos`, `var_ratio`, `SSIM`, `MS-SSIM`, and `lpips_max`.

**FLUX.2 [klein] 4B** (`flux2-eval16.json`, 4 steps, cfg 1.0; `configs/flux2-klein-base.yaml` sequential GPTQ `per_block=1`, 4 steps, DynamicVRAM):

| model | SNR (mean / p10 / min) | cos | var_rat | PSNR | SSIM | MS-SSIM (mean / min) | LPIPS (mean / max) | DISTS (mean / max) | paired vs RTN (SNR / LPIPS / DISTS / MS-SSIM) |
|---|---|---:|---:|---:|---:|---|---|---|---|
| `flux2_rtn` | 12.52 / 7.35 / 3.26 | 0.9549 | 0.9913 | 25.12 | 0.9461 | 0.9548 / 0.7703 | 0.0418 / 0.1784 | 0.0213 / 0.0737 | baseline |
| `flux2_seq_gptq` | **15.25** / **12.81** / **11.23** | **0.9827** | **0.9988** | **27.36** | **0.9674** | **0.9792** / **0.9500** | **0.0218** / **0.0595** | **0.0137** / **0.0232** | **14/16** (+2.73 dB) / **14/16** (-0.0200) / **12/16** / **14/16** |

Sequential GPTQ eliminates RTN's worst-prompt collapse (`snr_min` 3.26 → **11.23 dB**,
`lpips_max` 0.1784 → **0.0595**, `ms_min` 0.7703 → **0.9500**).

**Krea2-Turbo** (`krea2_eval16.json` = 8 tag + 8 natural-language from `flux2-eval16.json`, 4 steps, cfg 1.0; global 8 natural-language prompts × 4 steps, `-g 4`, `fp16` bundle; both INT8 builds run inference at 1.4 s/img vs 2.8 s/img BF16 = **2.0× faster**):

| model | subset | SNR (mean / p10 / min) | cos | var_rat | PSNR | SSIM | MS-SSIM (mean / min) | LPIPS (mean / max) | DISTS (mean / max) | paired vs RTN |
|---|---|---|---:|---:|---:|---:|---|---|---|---|
| `krea2_rtn_after` | all 16 | **10.58** / 7.10 / **6.04** | **0.9459** | 1.0088 | **17.39** | 0.8046 | **0.8126** / **0.6817** | **0.1737** / **0.2727** | **0.0617** / **0.0880** | baseline |
| `krea2_ldlq_after` (8 NL prompts) | all 16 | 10.50 / **7.20** / 5.35 | 0.9449 | **1.0045** | 17.19 | **0.8060** | 0.8082 / 0.6563 | 0.1796 / 0.3279 | 0.0638 / 0.1090 | SNR 9/16 (-0.08 dB), LPIPS **11/16**, DISTS 8/16, MS-SSIM 9/16 |
| `krea2_rtn_after` | `nl-` (8) | 10.46 | — | — | — | — | — | 0.1640 | — | baseline (in-domain NL) |
| `krea2_ldlq_after` (8 NL prompts) | `nl-` (8) | **11.81** (+1.35 dB) | — | — | — | — | — | **0.1423** (-0.0217) | — | SNR **7/8**, LPIPS **7/8** |
| `krea2_rtn_after` | `tag-` (8) | **10.70** | — | — | — | — | — | **0.1834** | — | baseline (out-of-domain tags) |
| `krea2_ldlq_after` (8 NL prompts) | `tag-` (8) | 9.19 (-1.51 dB) | — | — | — | — | — | 0.2169 (+0.0335) | — | SNR 2/8, LPIPS 4/8 |

On Krea2 (`max_K=16384`), 8 natural-language calibration prompts decisively beat RTN on
in-domain natural-language prompts (**+1.35 dB SNR**, **7/8** wins on SNR & LPIPS), while
under-covering out-of-domain danbooru tag prompts (`-1.51 dB`). Wide `K=16384` models
benefit from ≥16–32 diverse calibration prompts matching the target prompt distribution.

### FP32 Rotation/Return, Deterministic Triton PTQ & Shared-Input Cholesky Caching vs ComfyUI-FITQ (2026-12-22)

Head-to-head comparison against `ComfyUI-FITQ` (`int8_convrot` + reverse-Cholesky LDLQ/GPTQ)
on `anima-turbo-v1.2b.safetensors` (3.90 GiB BF16, 280 quantizable layers, RTX 5090, 62 GiB RAM,
cold page cache) uncovered two precision/concurrency issues in `comfy-dit-quantizer`:
(1) `rotate_weight()` rotated BF16 weights in BF16 (7-bit mantissa) and `LDLQ`/`GPTQ`/`GPTAQ`
cast outputs back to BF16 before final INT8 packing (flipping up to 5.2% of codes on `K=8192`
layers); (2) `_ptq_block_kernel` updated `[BLOCK_N, BLOCK_COLS]` in global memory across 4 warps
without a barrier before the next column load (non-deterministic race).

Fixing both (FP32 rotation & return preserving `orig_dtype`; in-register `w_tile` in
`ptq_block.py`) alongside `comfy_force_forward=True` hooks, on-disk `aliases` bundle dedup,
1-entry quantization-pass shared-input Cholesky caching, and IEEE FP32 Freivalds $O(K^2)$ Cholesky
residual verification simultaneously **improved quality and reduced time, VRAM, RAM, and disk**:

#### Speed, VRAM, Host RAM, and Bundle Size (Anima-Turbo, `int8_tensorwise` ConvRot 256)

| build | total (cal / quant) | `nvidia-smi` peak VRAM | PyTorch VRAM (alloc/res) | host RAM | Hessian disk |
|---|---:|---:|---:|---:|---:|
| `ComfyUI-FITQ` default (2p, 768×1024, cfg 4.0) | 127.9 s (74.1 / 47.7) | cal 5.95 / q 2.04 GiB | cal ~5.2 / q 1.2 GiB | 9.45 GiB | 9.3 GB |
| `ComfyUI-FITQ` matched-16 (16p×4s, 1024px, cfg 1.0) | 334.0 s (283.3 / 50.7) | cal ~6.0 / q 2.04 GiB | q 1.19 / 1.27 GiB | cal 9.42 / q 5.51 GiB | 9.3 GB |
| `ditquant` default before (32p×4s, FP32 H) | 51.0 s (36.0 / ~12.7) | cal ~11.0 / q 3.18 GiB | 4.9 / 6.2 GiB | 6.90 GiB | 5.2 GB |
| **`ditquant` default after** (32p×4s, FP32 H) | **47.1 s** (34.7 / **10.0**) | cal 10.93 / q **2.46 GiB** | 4.9 / 6.3 GiB | 6.85 GiB | **4.6 GB** |
| **`ditquant` default after** (32p×4s, **default FP16 H**) | 50.6 s (33.6 / 14.6) | cal 10.93 / q **2.46 GiB** | 4.9 / 6.3 GiB | **4.58 GiB** | **2.3 GB** |
| `ditquant` matched-16 LDLQ before (`499d7fd`) | 45.7 s (30.7 / 14.9) | q 3.18 GiB | q 2.3 / 2.3 GiB | q 2.04 GiB | 5.2 GB |
| **`ditquant` matched-16 LDLQ after** (`499d7fd`) | **51.9 s** (39.4 / **12.45**) | q **2.46 GiB** (-22.6%) | q **1.5 / 1.6 GiB** | q **1.95 GiB** | **4.6 GB** |
| **`ditquant` matched-16 GPTQ after** (`499d7fd`) | **52.9 s** (39.4 / **13.44**) | q **2.46 GiB** (-24.1%) | q **1.5 / 1.6 GiB** | q **2.02 GiB** | **4.6 GB** |

#### Quality: T1 Weight NMSE (280 layers) & T2 32-Sample Eval (`anima-eval32.json`, `--pixels final`)

| model | T1 NMSE↓ (median / max) | Final SNR↑ | `snr_min`↑ | PSNR↑ | MS-SSIM↑ (`min`) | LPIPS↓ (`max`) | DISTS↓ (`max`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ditquant_rtn` | 3.619e-05 (3.35e-05 / 1.31e-04) | 14.85 | 7.80 | 20.72 | 0.8881 (0.6989) | 0.1080 (0.2797) | 0.0460 (0.1036) |
| `fitq_default` (2p) | 1.864e-05 (1.75e-05 / 5.51e-05) | 16.77 | 7.45 | 22.32 | 0.9116 (0.7042) | 0.0869 (0.2820) | 0.0375 (0.0958) |
| `fitq_matched16` (16p) | 5.552e-06 (4.62e-06 / 2.55e-05) | 16.64 | 8.60 | 22.35 | **0.9200 (0.7546)** | **0.0799 (0.2111)** | **0.0364** (0.0919) |
| `ditquant_default` (before, 32p FP32 H) | 7.296e-06 (6.51e-06 / 2.85e-05) | *(16.33)* | *(8.59)* | *(22.16)* | *(0.9144)* | *(0.0849)* | *(0.0374)* |
| **`ditquant_default_p0p1`** (32p FP32 H) | **6.195e-06 (-15.1%)** | **16.65** | 8.13 | 22.26 | 0.9114 (0.7127) | 0.0871 (0.2385) | 0.0381 (**0.0799**) |
| **`ditquant_default_fp16h_p0p1`** (32p FP16 H) | **6.441e-06** | **16.63** | 8.09 | **22.36** | 0.9103 (**0.7543**) | 0.0880 (0.2457) | 0.0393 (**0.0755**) |
| `ditquant_ldlq_m16` (before, 16p FP32 H) | 6.663e-06 (5.79e-06 / 2.79e-05) | *(16.30)* | *(8.25)* | *(21.94)* | *(0.9150)* | *(0.0857)* | *(0.0375)* |
| **`ditquant_ldlq_m16_p0p1`** (16p FP32 H) | **5.543e-06 (-16.8%, 4.61e-06 / 2.53e-05)** | **16.79** | **8.79** | **22.40** | 0.9141 (0.7320) | 0.0841 (0.2217) | 0.0384 (0.0911) |
| **`ditquant_gptq_m16_p0p1`** (16p FP32 H) | **5.545e-06 (-17.1%, 4.60e-06 / 2.55e-05)** | 15.74 | 8.76 | 21.63 | 0.8998 (0.7096) | 0.0994 (0.3078) | 0.0421 (0.1041) |

Post-fix `ditquant_ldlq_m16_p0p1` beats `fitq_matched16` across all T1 NMSE stats (mean/median/max)
and ties statistically on 32-sample T2 quality (SNR 17/32 +0.15 dB, PSNR 16/32 +0.05 dB, MS-SSIM
17/32) while running **4.1× faster during quantization** (12.45 s vs 50.7 s) and **6.4× faster end-to-end**.
Default FP16 bundles (`2.3 GB`, `4.58 GiB` host RAM) match FP32 bundles within 0.02 dB final SNR.

### P2-a (W4A8 On-the-Fly FP8 `s_rel`) & P2-b-1 (Target-Shifted GPTAQ) Validation (2026-12-22)

Measured on `anima-turbo-v1.2b.safetensors` (RTX 5090, 280 quantizable layers, reusing the 16p×4s
FP32 Hessian bundle `h_dq_m16_p0p1` for W4A8/W6A8; `anima-eval32.json`, 32 samples, `--pixels final`):

1. **P2-a (`w3a8~w6a8` on-the-fly FP8 E4M3 `s_rel` ±1 ULP + 1.02× `s_channel` headroom + `F8_E4M3` storage fix)**:
   Fixed PTQ storing `weight_s_rel` as `float32` instead of `float8_e4m3fn` (restoring ComfyUI's fast
   W4A8 decode GEMV at `0.7 s/img` and exact RTN file size `1.541 GiB` / `1.951 GiB`), and added
   per-16-group on-the-fly scale refitting inside the panel-blocked `128`-col GPTQ/LDLQ/GPTAQ loops.
2. **P2-b-1 (Target-Shifted Asymmetric PTQ in `gptaq.py`)**:
   Replaced `P = α triu(C L, 1) Lᵀ` + `Cols1` with the exact normal-equation shift
   `W* = W + α W C H⁻¹` reusing GPTQ's single `U` factor (`-256 MiB` at `K=8192`, zero `[K,K]`
   shift buffer when `N < K`, per-row L2 cap `min(0.35 ‖wᵢ‖₂, 0.5 · grid_step · √K)`), unlocking
   `actorder=True` and achieving **140/140 (100%)** guard acceptance on sequential Anima.

| model | build time / peak VRAM (`nvidia-smi`) | size (`s_rel`) | T1 NMSE↓ | Final SNR↑ (`p10`) | PSNR↑ | MS-SSIM↑ | LPIPS↓ (`max`) | DISTS↓ |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `anima_w4a8_rtn` | 7.4 s / 1.11 GiB | 1.54 GiB (`F8_E4M3`) | 2.161e-03 | 7.72 (4.37) | 14.57 | 0.6769 | 0.3061 (0.4881) | 0.1136 |
| `anima_w4a8_ldlq_frozen` (ablation) | 14.2 s / 3.85 GiB | 1.54 GiB (`F8_E4M3`) | 4.151e-04 | 9.04 (6.17) | 15.76 | 0.7357 | 0.2468 (0.4834) | 0.0891 |
| **`anima_w4a8_ldlq_p2a`** | 52.6 s / **2.68 GiB** | 1.54 GiB (`F8_E4M3`) | **3.508e-04 (-15.5%)** | **9.58 (6.78)** | **16.16** | **0.7530** | **0.2320** (0.5586) | **0.0870** |
| `anima_w4a8_gptq_p2a` | 52.3 s / 2.68 GiB | 1.54 GiB (`F8_E4M3`) | 3.472e-04 | 8.60 (5.28) | 15.40 | 0.7169 | 0.2654 (0.4561) | 0.0931 |
| `anima_w6a8_rtn` | 7.7 s / 1.20 GiB | 1.95 GiB (`F8_E4M3`) | 1.734e-04 | 11.42 (6.97) | 17.92 | 0.8111 | 0.1823 (0.4100) | 0.0688 |
| **`anima_w6a8_ldlq_p2a`** | 47.7 s / **2.86 GiB** | 1.95 GiB (`F8_E4M3`) | **3.017e-05 (5.75×↓)** | **13.73 (9.03)** | **19.81** | **0.8633** | **0.1325** (0.3778) | **0.0531** |
| `anima_int8_seq_gptaq_p2b1` (`per_block=1`, 4s) | 142.9 s / 7.40 GiB (PyTorch 2.5 GiB) | 2.26 GiB | 2.891e-05 | 14.54 (7.95) | 20.49 | 0.8715 | 0.1228 (0.3126) | 0.0509 |
| **`anima_int8_seq_gptaq_ao_p2b1`** (`actorder=true`) | 142.4 s / 7.65 GiB (PyTorch 2.8 GiB) | 2.26 GiB | 2.899e-05 | **14.74 (9.89)** | **20.53** | **0.8885** | **0.1082 (0.2341)** | **0.0473** |

Paired 32-sample head-to-head results:
- `anima_w4a8_ldlq_p2a` vs frozen ablation: **+0.55 dB SNR (20/32)**, **-0.0147 LPIPS (19/32)**, **-15.5% T1 NMSE**, **-1.17 GiB peak VRAM**; vs RTN: **+1.87 dB SNR (24/32)**, **-0.0741 LPIPS (25/32)**, **-0.0266 DISTS (27/32)**.
- `anima_w4a8_ldlq_p2a` vs `anima_w4a8_gptq_p2a`: **+0.98 dB SNR (22/32)**, **-0.0334 LPIPS (22/32)** (LDLQ unit-lower feedback avoids 4-bit push saturation).
- `anima_w6a8_ldlq_p2a` vs `anima_w6a8_rtn`: **+2.31 dB SNR (27/32)**, **-0.0498 LPIPS (28/32)**, **-0.0157 DISTS (27/32)**.
- `anima_int8_seq_gptaq_ao_p2b1` (`actorder=true`) vs `actorder=false`: **+0.20 dB SNR (19/32)**, `snr_p10` **7.95 → 9.89 dB**, `snr_min` **6.46 → 8.17 dB**, `lpips_max` **0.3126 → 0.2341**.

### ModelOpt-Derived PTQ Improvements (Stage 1–3) A/B Validation (2026-12-22)

Measured on `anima-turbo-v1.2b.safetensors` (RTX 5090, 280 quantizable layers, reusing the 16p×4s
FP32 Hessian bundle `h_dq_m16_p0p1` so calibration time is 0 s; `anima-eval32.json`, 32 samples,
`--pixels final`). All 13 newly built checkpoints passed `tools/check_comfy_load.py` on stock ComfyUI.

1. **Stage 1 — NVFP4 Four-Over-Six (`E4M3_MAX_46 = 256.0`) + 126-candidate FP8 Triton sweep + OTF `D_jj`**:
   `nvfp4_sweep.py` sweeps all 126 positive FP8 E4M3 block scales (MSE for RTN, Local-Hessian `H_b` in
   `freeze()`, exact diagonal `D_jj = L_jj²` / `1/U_jj²` on-the-fly in `fit_group()`), packed via
   `NVFP4._pack()` into stock `TensorCoreNVFP4Layout` with zero ComfyUI changes.
2. **Stage 1 + Stage 3 — ConvRot W4A4 + Hessian/Diagonal `D_jj`-weighted `scale: mse` (25 ratios `0.40..1.00`)**:
   Unlocks `scale: mse` / `percentile` on `convrot_w4a4`; under LDLQ/GPTQ, `pipeline.py` derives exact
   1-D `D_jj` directly from the Cholesky factor (zero extra `[K, K]` VRAM). Also adds partial-unseen
   (0-token dormant branch) auto-preservation (`meta["unseen"]`) during calibration.
3. **Stage 2 — W3A8–W6A8 Triton-fused `D_jj`-weighted `fit_group` (`w4a8_fit.py`) + `refit_channel` modes**:
   Replaces PyTorch per-group `fit_group` with a single fused Triton kernel (~10× kernel speedup,
   **2.5–2.8× faster end-to-end**) and adds `refit_channel: ls | energy | unit_gain` (`false` kept default).

| config (`anima-turbo-1.2b`, 280 layers, 16p×4s FP32 H) | build time | peak VRAM / RSS | size | T1 NMSE↓ | Final SNR↑ (`p10` / `min`) | `var_rat` | PSNR↑ | MS-SSIM↑ | LPIPS↓ (`max`) | DISTS↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `int8_tensorwise (rowwise, convrot) / ldlq / amax` *(INT8 ref)* | 12.4 s | 2.46 / 1.95 GiB | 2.26 GiB | 5.543e-06 | 16.79 (10.75 / 8.79) | 0.9969 | 22.40 | 0.9141 | 0.0841 (0.2217) | 0.0384 |
| `nvfp4 (legacy: 4/6=off, sweep=off) / rtn / amax` | 6.2 s | 1.05 / 1.25 GiB | 1.54 GiB | 3.526e-03 | 6.85 (4.21 / 2.98) | 0.9432 | 13.98 | 0.6422 | 0.3578 (0.5570) | 0.1728 |
| **`nvfp4 (4/6 + 126-sweep) / rtn / amax`** | 6.7 s | 1.14 / 1.44 GiB | 1.54 GiB | **2.619e-03 (-25.7%)** | **7.06** (3.71 / 2.27) | **0.9679** | **14.19** | **0.6500** | **0.3392** (0.5505) | **0.1462** |
| `nvfp4 (legacy: 4/6=off, sweep=off) / ldlq / amax` | 12.6 s | 2.21 / 2.03 GiB | 1.54 GiB | 7.739e-04 | 7.58 (4.53 / 3.45) | 0.9395 | 14.50 | 0.6719 | 0.3161 (0.5125) | 0.1310 |
| **`nvfp4 (4/6 + H-sweep + OTF D_jj) / ldlq / amax`** | 20.8 s | 2.24 / 2.04 GiB | 1.54 GiB | **5.143e-04 (-33.5%)** | **8.18 (4.82 / 3.76)** | 0.9306 | **15.09** | **0.6949** | **0.2985 (0.4514)** | **0.1226** |
| `convrot_w4a4 / rtn / amax` | 6.3 s | 1.02 / 1.26 GiB | 1.44 GiB | 9.247e-03 | 5.76 (3.28 / 1.99) | 0.8147 | 13.13 | 0.5697 | 0.4590 (0.6586) | 0.3138 |
| **`convrot_w4a4 / rtn / mse (L2)`** | 7.2 s | 1.17 / 1.55 GiB | 1.44 GiB | **5.228e-03 (-43.5%)** | **5.97** (2.59 / 2.02) | **0.9039** | 13.13 | **0.5921** | **0.4001 (0.5838)** | **0.1906** |
| `convrot_w4a4 / ldlq / amax` | 12.8 s | 2.43 / 1.98 GiB | 1.44 GiB | 1.477e-03 | 7.09 (3.87 / 1.89) | 0.9625 | 14.26 | 0.6468 | 0.3382 (0.5591) | 0.1282 |
| **`convrot_w4a4 / ldlq / mse (D_jj)`** | **13.9 s** | **2.43 / 2.04 GiB** | **1.44 GiB** | **7.899e-04 (-46.5%)** | **8.17 (4.30 / 0.92)** | **0.9864** | **15.01** | **0.6934** | **0.2879** (0.6130) | **0.1053** |
| `convrot_w4a4 / ldlq / mse (D_jj) + refit=energy` | 15.4 s | 2.43 / 2.10 GiB | 1.44 GiB | 7.885e-04 | 8.14 (4.23 / 0.91) | 0.9863 | 14.97 | 0.6917 | 0.2889 (0.6138) | 0.1057 |
| `asym_w4a8_int8 / rtn / amax` *(reused)* | 7.4 s | 1.11 / 1.39 GiB | 1.54 GiB | 2.161e-03 | 7.72 (4.37 / 3.73) | 0.9635 | 14.57 | 0.6769 | 0.3061 (0.4881) | 0.1136 |
| `asym_w4a8_int8 (PyTorch OTF) / ldlq / amax` *(reused)* | 52.6 s | 2.68 / 2.10 GiB | 1.54 GiB | 3.508e-04 | 9.58 (6.78 / 2.45) | 0.9858 | 16.16 | 0.7530 | 0.2320 (0.5586) | 0.0870 |
| **`asym_w4a8_int8 (Triton OTF D_jj) / ldlq / amax`** | **18.5 s (2.84×)** | 2.86 / 2.12 GiB | 1.54 GiB | 3.509e-04 | 9.26 (5.19 / **3.76**) | **0.9934** | 16.03 | 0.7458 | 0.2404 (**0.4383**) | 0.0876 |
| `asym_w4a8_int8 (Triton OTF D_jj) / ldlq / amax + refit=energy` | 19.1 s | 2.89 / 2.15 GiB | 1.54 GiB | 3.502e-04 | 9.14 (5.30 / 2.86) | 0.9903 | 15.91 | 0.7377 | 0.2469 (0.4816) | 0.0897 |
| `asym_w4a8_int8 (Triton OTF D_jj) / ldlq / amax + refit=unit_gain` | 19.9 s | 2.89 / 2.11 GiB | 1.54 GiB | 3.505e-04 | 9.25 (5.19 / **3.98**) | 0.9916 | 16.03 | 0.7434 | 0.2427 (0.4446) | **0.0872** |
| `w6a8_int8 / rtn / amax` *(reused)* | 7.7 s | 1.20 / 1.48 GiB | 1.95 GiB | 1.734e-04 | 11.42 (6.97 / 4.97) | 0.9929 | 17.92 | 0.8111 | 0.1823 (0.4100) | 0.0688 |
| `w6a8_int8 (PyTorch OTF) / ldlq / amax` *(reused)* | 47.7 s | 2.86 / 2.12 GiB | 1.95 GiB | 3.017e-05 | 13.73 (9.03 / 4.19) | 0.9965 | 19.81 | 0.8633 | 0.1325 (0.3778) | 0.0531 |
| **`w6a8_int8 (Triton OTF D_jj) / ldlq / amax`** | **18.9 s (2.52×)** | 3.14 / 2.12 GiB | 1.95 GiB | **3.017e-05** | **13.78 (9.04** / 4.15) | 0.9953 | 19.80 | **0.8690** | **0.1275 (0.3709)** | **0.0521** |

Paired 32-sample head-to-head highlights:
- `nvfp4 (4/6 + sweep) / rtn` vs `nvfp4 (legacy) / rtn`: **-25.7% T1 NMSE**, **+0.22 dB SNR (18/32)**, **-0.0186 LPIPS (19/32)**, **-0.0265 DISTS (31/32)**.
- `nvfp4 (4/6 + H/OTF D_jj) / ldlq` vs `nvfp4 (legacy) / ldlq`: **-33.5% T1 NMSE**, **+0.59 dB SNR (18/32)**, **-0.0176 LPIPS (`lpips_max` 0.5125 → 0.4514)**, **+0.0230 MS-SSIM (19/32)**, **-0.0084 DISTS (21/32)**; vs `nvfp4 / rtn`: **+1.11 dB SNR (24/32)**, **-0.0407 LPIPS (23/32)**, **-0.0236 DISTS (29/32)**.
- `convrot_w4a4 / rtn / mse` vs `amax`: **-43.5% T1 NMSE**, **`var_ratio` 0.8147 → 0.9039**, **-0.0589 LPIPS (30/32)**, **-0.1232 DISTS (32/32)**.
- `convrot_w4a4 / ldlq / mse (D_jj)` vs `amax`: **-46.5% T1 NMSE**, **+1.09 dB SNR (21/32)**, **-0.0503 LPIPS (24/32)**, **-0.0228 DISTS (25/32)**, **+0.0466 MS-SSIM (23/32)** at `+1.1 s` and `+0.00 GiB` VRAM.
- `convrot_w4a4 / ldlq / mse` vs `nvfp4 (4/6 + sweep) / ldlq`: ties mean SNR (`8.17 vs 8.18 dB`, W4A4 wins 20/32), wins LPIPS (`0.2879 vs 0.2985`, 20/32), wins DISTS (`0.1053 vs 0.1226`, 24/32), smaller file (`1.44 vs 1.54 GiB`), faster build (`13.9 vs 20.8 s`).
- `asym_w4a8_int8` / `w6a8_int8` Triton OTF `D_jj` vs PyTorch OTF: **2.84× / 2.52× faster build** (`52.6 → 18.5 s`, `47.7 → 18.9 s`), matching T1 NMSE; `w6a8` improves all T2 metrics (`LPIPS 0.1325 → 0.1275`), while `w4a8` raises worst-case `snr_min` (`2.45 → 3.76 dB`), cuts `lpips_max` (`0.5586 → 0.4383`), and lifts `var_ratio` (`0.9858 → 0.9934`).
- `refit_channel: energy` / `unit_gain`: neutral on already well-scaled 4-bit models (`var_ratio >= 0.986`); `false` stays default.

#### End-to-End Inference Speed & NVFP4 Kernel Profiling (`anima-turbo-1.2b`, RTX 5090, 8 steps, median of 3, warmup 1)

1. **`tools/time_inference.py` (`1024×1024, cfg=1.0`, `cudaMallocAsync` default vs `native` allocator)**:

| config (`anima-turbo-1.2b`) | file size | `cudaMallocAsync` (s / speedup) | `native` allocator (s / speedup) | `Self CUDA` GPU time (`torch.profiler`) |
|---|---:|---:|---:|---:|
| `bf16` original | 3.90 GiB | 0.98 s (1.00×) | 0.98 s (1.00×) | 911.0 ms (GEMM 608.6 ms) |
| `int8_tensorwise (rowwise, convrot) / ldlq / amax` | 2.26 GiB | **0.64 s (1.52×)** | **0.61 s (1.61×)** | 521.2 ms (`int8_linear` 222.2 ms) |
| `w6a8_int8 (Triton D_jj) / ldlq / amax` | 1.95 GiB | **0.68 s (1.43×)** | — | — |
| `asym_w4a8_int8 (Triton D_jj) / ldlq / amax` | 1.54 GiB | **0.69 s (1.42×)** | — | — |
| `convrot_w4a4 / ldlq / mse` | 1.44 GiB | **0.73 s (1.35×)** | — | — |
| `nvfp4 (4/6 + sweep) / ldlq / amax` *(no `input_scale`)* | 1.54 GiB | 1.02 s (0.96×) | 0.80 s (1.21×) | **453.7 ms** (FP4 GEMM **98.1 ms**, `dequantize=0`) |

2. **Workload scaling (`native` allocator, `anima-turbo-1.2b`, 8 steps)**:

| config (`anima-turbo-1.2b`) | `1024×1024, cfg=1 (B=1)` | `1024×1024, cfg=5 (B=2)` | `1536×1536, cfg=1` |
|---|---:|---:|---:|
| `bf16` original | 0.964 s (1.00×) | 1.830 s (1.00×) | 2.415 s (1.00×) |
| `int8_tensorwise (rowwise, convrot) / ldlq / amax` | **0.607 s (1.59×)** | 1.160 s (1.58×) | 1.717 s (1.41×) |
| `nvfp4 (4/6 + sweep) / ldlq / amax` *(dynamic `amax`)* | 0.793 s (1.22×) | **1.019 s (1.80×)** | **1.547 s (1.56×)** |
| `nvfp4 (4/6 + sweep) / ldlq / amax` *(static `input_scale` probe)* | 0.755 s (1.28×) | **0.916 s (2.00×)** | **1.430 s (1.69×)** |

Profiler findings on NVFP4:
- All 2,240 linear calls (`280 layers × 8 steps`) execute native Blackwell CUDA kernels (`comfy_kitchen.backends.cuda.quantize_nvfp4` + `scaled_mm_nvfp4`, `cutlass3x_sm120_bstensorop_s16864gemm`, **0 `dequantize_nvfp4` calls**), achieving the lowest GPU time (**453.7 ms** vs INT8 521.2 ms and BF16 911.0 ms; FP4 GEMM alone is **98.1 ms**, 6.2× faster than BF16).
- At `1024 px, cfg=1 (B=1)` on a 1.2B model, wall time is CPU-dispatch bound because ComfyUI's `QUANT_ALGOS["nvfp4"]` uses `quantize_input=True` (2 Python→nanobind→DLPack roundtrips + ~6–7 short-lived tensor allocations per layer, amplifying `cudaMallocAsync` overhead by `+0.22 s` and dynamic `abs+amax` overhead by `+0.04–0.12 s`). Once GPU compute exceeds CPU dispatch (`cfg=5` / `1536 px` / larger models), NVFP4 overtakes `int8_tensorwise` (**1.80×** dynamic, **1.93×–1.97×** with calibrated `input_scale`).

#### NVFP4 Calibrated `input_scale` A/B Validation (`anima-turbo-1.2b`, RTX 5090, 2026-12-22)

Activation `max/min amax` spread across the 16p×4s calibration pass (64 forward calls, 280 layers)
is **median 1.48× / p90 2.65× / max 7.74×** — easily absorbed by NVFP4's dynamic per-16 FP8 E4M3
activation block scales (4 exponent bits, `16,384×` normal range). All checkpoints passed
`tools/check_comfy_load.py` with 280 loaded `input_scale` tensors (`float32`, shape `[1]`).

1. **Inference speed (`anima-turbo-1.2b`, 8 steps, median of 3, warmup 1)**:

| allocator | config (`anima-turbo-1.2b`) | `1024×1024, cfg=1 (B=1)` | `1024×1024, cfg=5 (B=2)` | `1536×1536, cfg=1` |
|---|---|---:|---:|---:|
| `cudaMallocAsync` *(ComfyUI default)* | `bf16` original | 0.970 s (1.00×) | 1.837 s (1.00×) | 2.419 s (1.00×) |
| `cudaMallocAsync` | `int8_tensorwise (rowwise, convrot) / ldlq / amax` | **0.653 s (1.49×)** | 1.165 s (1.58×) | 1.720 s (1.41×) |
| `cudaMallocAsync` | `nvfp4 (4/6 + sweep) / ldlq / amax` *(dynamic)* | 1.006 s (0.96×) | 1.031 s (1.78×) | 1.548 s (1.56×) |
| `cudaMallocAsync` | **`nvfp4 (4/6 + sweep) / ldlq / amax + input_scale=max`** | **0.890 s (1.09×, -11.5%)** | **0.952 s (1.93×, -7.7%)** | **1.468 s (1.65×, -5.2%)** |
| `native` *(`--disable-cuda-malloc`)* | `bf16` original | 0.980 s (1.00×) | 1.856 s (1.00×) | 2.444 s (1.00×) |
| `native` | `int8_tensorwise (rowwise, convrot) / ldlq / amax` | **0.611 s (1.60×)** | 1.175 s (1.58×) | 1.732 s (1.41×) |
| `native` | `nvfp4 (4/6 + sweep) / ldlq / amax` *(dynamic)* | 0.809 s (1.21×) | 1.024 s (1.81×) | 1.555 s (1.57×) |
| `native` | **`nvfp4 (4/6 + sweep) / ldlq / amax + input_scale=max`** | **0.758 s (1.29×, -6.3%)** | **0.944 s (1.97×, -7.8%)** | **1.467 s (1.67×, -5.7%)** |

2. **32-sample T2 quality (`anima-eval32.json`, `--pixels final`, single paired run)**:

| config (`anima-turbo-1.2b`, `nvfp4 4/6 + sweep / ldlq / amax`) | Final SNR↑ (`p10` / `min`) | cos↑ | `var_rat` | PSNR↑ | MS-SSIM↑ | LPIPS↓ (`max`) | DISTS↓ (`max`) | paired vs dynamic (32 samples) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `input_scale: false` *(dynamic `amax`)* | 7.78 (4.34 / 1.53) | 0.8905 | 0.9364 | 14.70 | 0.6747 | 0.3141 (0.5882) | 0.1261 (0.1904) | baseline |
| **`input_scale: true` (`max / 2688`)** | **7.88** (4.40 / **2.40**) | **0.8945** | 0.9332 | **14.79** | **0.6806** | **0.3053 (0.5471)** | **0.1258** (0.1858) | SNR 17/32 (`+0.10`), LPIPS 17/32 (`-0.0088`), DISTS 18/32, MS-SSIM 17/32 |
| **`input_scale: 1.25` (`1.25·max / 2688`)** | **7.87** (4.51 / 1.72) | **0.8945** | **0.9380** | **14.80** | **0.6806** | 0.3076 (0.5896) | 0.1276 (**0.1666**) | **SNR 22/32 (`+0.09`), LPIPS 19/32 (`-0.0065`), MS-SSIM 21/32** |
| `input_scale: mean` (`mean / 2688`) | 7.83 (**4.69** / 2.12) | **0.8959** | 0.9348 | 14.76 | **0.6836** | 0.3096 (0.5725) | 0.1277 (**0.1603**) | SNR 17/32 (`+0.05`), LPIPS 17/32 (`-0.0045`) |

#### NVFP4 AWQ-Lite (`pre_quant_scale`) + `input_scale` A/B (`anima-turbo-1.2b` & `flux-2-klein-4b`, RTX 5090, 2026-12-23)

Evaluates ModelOpt AWQ-Lite (`rules[].options.awq: true`) combined with Stage 1 NVFP4 (`4/6 + 126-sweep`) and static `input_scale` (`max / 2688`) across two distinct architectures:
- **`anima-turbo-1.2b`** (280 layers, separate `q/k/v` projections, 32-sample `anima-eval32.json`): channel `amax` max/median = `med 4.5× / p90 15.9× / max 126.6×`; AWQ-Lite smoothed 265/280 layers (`mean_alpha = 0.374`, W4A4 output MSE `-13.6%`). 0-Hessian AWQ+RTN build = `12.8 s` collect + `6.2 s` quantize (**19.0 s total**).
- **`flux-2-klein-4b`** (80 layers including fused `img_attn.qkv` `[9216, 3072]` and `linear1` `[27648, 3072]`, 16-sample eval, 4 steps): channel `amax` max/median = `med 14.2× / p90 34.6× / max 136.6×`; AWQ-Lite smoothed 80/80 layers (`mean_alpha = 0.361`, W4A4 output MSE `-8.6%`). Includes head-to-head comparison against the official `flux-2-klein-4b-nvfp4` checkpoint (2.3 GiB vs BF16 7.3 GiB). All fused-QKV checkpoints passed `tools/check_comfy_load.py` on stock ComfyUI.

1. **`anima-turbo-1.2b` — 32-sample T2 quality (`--pixels final`, single paired run)**:

| config (`anima-turbo-1.2b`, `nvfp4`) | Final SNR↑ (`p10` / `min`) | cos↑ | `var_rat` | PSNR↑ | MS-SSIM↑ (`min`) | LPIPS↓ (`max`) | DISTS↓ (`max`) | paired vs RTN (32 samples) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `nvfp4 (4/6 + sweep) / rtn / amax` *(dynamic)* | 7.06 (3.71 / 2.27) | 0.8807 | 0.9679 | 14.19 | 0.6500 (0.3808) | 0.3392 (0.5505) | 0.1462 (0.1858) | baseline |
| `nvfp4 (AWQ + 4/6 + sweep) / rtn / amax + input_scale` | 7.60 (4.34 / 2.22) | 0.8890 | 0.9650 | 14.62 | 0.6731 (0.3525) | 0.3157 (0.5417) | 0.1295 (0.2198) | SNR 19/32 (`+0.53`), LPIPS 18/32 (`-0.0235`), DISTS 27/32 |
| `nvfp4 (4/6 + H/OTF D_jj) / ldlq / amax` *(dynamic)* | 7.78 (4.34 / 1.53) | 0.8905 | 0.9364 | 14.70 | 0.6747 (0.3392) | 0.3141 (0.5882) | 0.1261 (0.1904) | SNR 21/32 (`+0.72`), LPIPS 20/32 (`-0.0251`), DISTS 26/32 |
| `nvfp4 (4/6 + H/OTF D_jj) / ldlq / amax + input_scale` | 7.88 (4.40 / 2.40) | 0.8945 | 0.9332 | 14.79 | 0.6806 (0.3338) | 0.3053 (0.5471) | 0.1258 (0.1858) | SNR 19/32 (`+0.81`), LPIPS 21/32 (`-0.0339`), DISTS 27/32 |
| **`nvfp4 (AWQ + 4/6 + H/OTF D_jj) / ldlq / amax + input_scale`** | **8.42 (5.75 / 2.90)** | **0.9129** | **0.9684** | **15.28** | **0.7076 (0.4299)** | **0.2829 (0.4903)** | **0.1139 (0.1735)** | **SNR 25/32 (`+1.35`), LPIPS 25/32 (`-0.0563`), DISTS 31/32** |

- Against `nvfp4 (4/6) / ldlq + input_scale`, adding AWQ-Lite (`H' = diag(pqs) H diag(pqs)`) adds **+0.54 dB SNR (20/32)**, **+1.35 dB `snr_p10`**, **-0.0224 LPIPS (20/32)**, and **-0.0119 DISTS (25/32)**, lifting `var_ratio` from `0.9332 → 0.9684` and surpassing `convrot_w4a4 / ldlq / mse` (`8.17 dB / 0.2879 LPIPS`).
- Inference overhead of `pre_quant_scale` on Anima (`cudaMallocAsync` / `native`, 8 steps): `ldlq + inscale` `0.896 / 0.764 s` (`1024 cfg=1`), `0.954 / 0.948 s` (`1024 cfg=5`), `1.473 / 1.472 s` (`1536 cfg=1`) vs `AWQ + ldlq + inscale` (`pqs=265`): `0.933 / 0.795 s` (`+4.1%`), `1.061 / 1.052 s` (`+11.2%`), `1.588 / 1.584 s` (`+7.8%`).

2. **`flux-2-klein-4b` (80 fused layers) — 16-sample T2 quality vs official NVFP4 (`--pixels final`)**:

| config (`flux-2-klein-4b`, `nvfp4`, 2.3 GiB) | T1 NMSE↓ | Final SNR↑ (`p10` / `min`) | cos↑ | `var_rat` | PSNR↑ | MS-SSIM↑ (`min`) | LPIPS↓ (`max`) | DISTS↓ (`max`) | paired vs official (16 samples) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `flux-2-klein-4b-nvfp4` *(official, in=80)* | 4.578e-03 | 3.70 (2.10 / 0.65) | 0.7790 | 1.0236 | 16.35 | 0.7873 (0.6395) | 0.1815 (0.3842) | 0.0834 (0.1369) | official baseline |
| `nvfp4 (legacy) / rtn / amax` | 4.578e-03 | 4.03 (1.85 / 0.67) | 0.7916 | 1.0205 | 16.76 | 0.7974 (0.6221) | 0.1710 (0.4030) | 0.0789 (0.1430) | SNR 12/16 (`+0.33`), LPIPS 11/16 |
| **`nvfp4 (4/6 + sweep) / rtn / amax + input_scale`** *(36.6 s, 2.2 GiB)* | **3.385e-03** | **4.73 (2.15** / 1.40) | **0.8158** | **1.0049** | **17.52** | **0.8124 (0.6458)** | **0.1556** (0.3334) | **0.0694** (0.1222) | **SNR 13/16 (`+1.04`), LPIPS 12/16 (`-0.0259`), DISTS 15/16** |
| `nvfp4 (AWQ + 4/6 + sweep) / rtn / amax + input_scale` | — | 4.63 (1.93 / **1.84**) | 0.8077 | 0.9774 | 17.06 | 0.8002 (0.6138) | 0.1681 (0.3313) | 0.0732 (0.1439) | SNR 10/16 (`+0.93`), LPIPS 11/16, DISTS 11/16 |
| `nvfp4 (4/6 + H/OTF D_jj) / ldlq / amax` *(dynamic)* | 7.337e-04 | 4.59 (1.97 / 1.44) | 0.8058 | 1.0155 | 16.59 | 0.7908 (0.6267) | 0.1831 (0.3935) | 0.0769 (0.1370) | SNR 9/16 (`+0.89`), LPIPS 7/16 |
| `nvfp4 (4/6 + H/OTF D_jj) / ldlq / amax + input_scale` | — | 4.56 (1.37 / 0.41) | 0.8004 | 1.0128 | 16.77 | 0.7947 (0.5781) | 0.1770 (0.3997) | 0.0740 (0.1233) | SNR 11/16 (`+0.87`), LPIPS 10/16 |
| `nvfp4 (AWQ + 4/6 + H/OTF D_jj) / ldlq / amax + input_scale` | — | 4.20 (2.02 / **1.85**) | 0.8004 | 1.0315 | 17.05 | 0.7961 (0.6297) | 0.1711 (**0.3024**) | 0.0723 (**0.1150**) | SNR 11/16 (`+0.50`), LPIPS 11/16, DISTS 12/16 (best worst-case tails) |

3. **`flux-2-klein-4b` inference speed (RTX 5090, 4 steps, median of 3, `cudaMallocAsync` ≈ `native`)**:

| config (`flux-2-klein-4b`) | file size | `1024×1024, cfg=1 (B=1)` | `1024×1024, cfg=5 (B=2)` | `1536×1536, cfg=1` |
|---|---:|---:|---:|---:|
| `bf16` original | 7.3 GiB | 0.868 s (1.00×) | 1.698 s (1.00×) | 2.129 s (1.00×) |
| `flux-2-klein-4b-fp8` *(official)* | 3.8 GiB | 0.512 s (1.70×) | 1.009 s (1.68×) | 1.357 s (1.57×) |
| `flux-2-klein-4b-nvfp4` *(official, in=80)* | 2.3 GiB | **0.395 s (2.20×)** | **0.785 s (2.16×)** | **1.120 s (1.90×)** |
| `nvfp4 (4/6 + sweep) / ldlq` *(dynamic, in=0)* | 2.3 GiB | 0.413 s (2.10×) | 0.824 s (2.06×) | 1.166 s (1.83×) |
| **`nvfp4 (4/6 + sweep) / ldlq + input_scale` *(in=80)*** | 2.3 GiB | **0.395 s (2.20×)** | **0.783 s (2.17×)** | **1.122 s (1.90×)** |
| `nvfp4 (AWQ + 4/6 + sweep) / ldlq + input_scale` *(in=80, pqs=80)* | 2.3 GiB | 0.420 s (2.07×) | 0.828 s (2.05×) | 1.171 s (1.82×) |

Takeaways on Klein 4B & AWQ-Lite:
- **Fused QKV / `linear1` compatibility**: All 80 fused layers work out-of-the-box with 4/6, `input_scale`, and AWQ-Lite (`pre_quant_scale`) on stock ComfyUI — our `nvfp4 (4/6 + sweep) / rtn + input_scale` matches the official NVFP4's **2.20×** speed while cutting T1 NMSE by **-26.1%** and beating the official checkpoint by **+1.04 dB SNR (13/16), -0.0259 LPIPS (12/16), -0.0140 DISTS (15/16)** in 36.6 s with 0 Hessian VRAM!
- **Why AWQ-Lite is opt-in (`options.awq: false` default)**: On Anima 1.2B (separate projections, strong input-channel variance), AWQ-Lite is a decisive win (`+0.54 dB / -0.0224 LPIPS` over LDLQ+inscale, `+0.53 dB` over RTN), whereas on Klein 4B (fused 27648-row `linear1` / 9216-row `qkv` sharing one `pre_quant_scale` across 3–4 sub-projections with only 4 steps), 4/6 + `input_scale` RTN already wins on mean metrics while AWQ-Lite mainly stabilizes worst-case tails (`lpips_max` `0.3997 → 0.3024`, `snr_min` `0.41 → 1.85 dB`) at `+6%` latency. Keeping `options.awq` opt-in lets each model preset pick the right trade-off.

---

## MXFP8 Optimization Study (Anima 1.2B & Flux 2 Klein 4B, RTX 5090)

Systematic evaluation of MXFP8 (`float8_e4m3fn` + per-32 `float8_e8m0fnu` block scales) optimization techniques against stock ComfyUI `TensorCoreMXFP8Layout` and NVIDIA ModelOpt. All runs quantized **`blocks.0` included** (no first-block exemption) to isolate pure algorithmic differences.

### Format-level micro-benchmark (Anima, 15 layers / 2,031,616 blocks)

| Method | Weight SNR | Delta | Stock ComfyUI | Notes |
|---|---:|---:|---|---|
| MXFP8 RCEIL (baseline / ModelOpt) | 31.4166 dB | — | ✅ | Subnormal fraction = `0.0086%` |
| 2-way E8M0 (`2^k` vs `2^{k-1}`) | 31.4166 dB | `+0.000000 dB` | ✅ | Floor wins on only `14 / 2,031,616` (`0.0007%`) blocks — E4M3's 15 normal binades keep identical mantissa rounding points under `2^-1` scaling |
| Block-32 Hadamard RHT | 31.5055 dB | `+0.089 dB` | ❌ | Needs runtime activation rotation kernel |
| Two-Level Global FP32 Scale (MOSS) | 31.8484 dB | `+0.432 dB` | ❌ | Needs `weight_scale_2` epilogue (`TensorCoreMXFP8Layout` / `scaled_mm_mxfp8` unsupported) |
| E8M0 `+1` headroom during LDLQ | — | `+0.000 dB` | ✅ | Identical H-SNR on both Anima (`40.639 dB`) and Klein 4B (`40.924 dB`) |

### End-to-End Model Comparison (16 prompts, 1024×1024, `blocks.0` quantized)

#### Anima Turbo v1.2b (`blocks.0..27` = 280 layers, `adaln_modulation` kept, 8 steps, `samples/anime-danbooru-64.json[:16]`)
- **Inference speed (steady)**: BF16 `1.00 s/img (8.00 it/s)` → MXFP8 **`0.77 s/img (10.41 it/s)`** (**1.30× faster**).

| Variant | Build | Peak VRAM | Final SNR | SNR min | PSNR | MS-SSIM | MS min | LPIPS | LPIPS max | PatchLP | vs RTN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `mxfp8-rtn` | 4.3s | 0.3 GiB | 10.79 dB | 3.29 dB | 18.12 | 0.8119 | 0.5013 | 0.1875 | 0.4356 | 0.4714 | baseline |
| `mxfp8-glob-ldlq` (`ao=0`, 32p) | 46.1s | 4.9 GiB | 12.89 dB | 4.45 dB | 19.92 | 0.8604 | 0.5418 | 0.1430 | 0.3735 | 0.3950 | 14/16 (`+2.10 dB`) |
| **`mxfp8-glob-ldlq` (`ao=1`, 32p)** | **13.2s\*** | **2.3 GiB** | **13.05 dB** | **8.32 dB** | **19.90** | **0.8731** | **0.7888** | **0.1315** | **0.2746** | **0.3798** | **12/16 (`+2.26 dB`)** |
| `mxfp8-glob-ldlq` (`ao=1`, `damp=0.10`) | 10.6s\* | 2.3 GiB | 13.59 dB | 6.20 dB | 20.56 | 0.8769 | 0.6799 | 0.1239 | 0.2620 | 0.3775 | 15/16 (`+2.80 dB`) |
| `mxfp8-glob-ldlq` (`ao=1`, `+cd1`) | 73.9s\* | 2.3 GiB | 13.19 dB | 4.48 dB | 20.12 | 0.8618 | 0.5449 | 0.1369 | 0.3666 | 0.3928 | 13/16 (`+2.40 dB`) |
| `mxfp8-seq-ldlq` (`pb=1`, `aq=off`) | 35.7s | 2.3 GiB | 12.31 dB | 2.94 dB | 19.47 | 0.8430 | 0.4523 | 0.1582 | 0.4734 | 0.4047 | 11/16 (`+1.52 dB`) |
| `mxfp8-seq-ldlq` (`pb=1`, `aq=on`) | 35.6s | 1.5 GiB | 12.16 dB | 2.95 dB | 19.25 | 0.8473 | 0.4559 | 0.1559 | 0.4666 | 0.4451 | 11/16 (`+1.37 dB`) |
| `mxfp8-seq-gptaq` (`pb=1`, 12× `grid_step`, `aq=off`) | 142.0s | 2.5 GiB | 10.67 dB | 3.25 dB | 17.88 | 0.8063 | 0.4697 | 0.1950 | 0.4505 | 0.4761 | 8/16 (`-0.12 dB`) |
| `mxfp8-seq-gptaq` (`pb=1`, 12× `grid_step`, `aq=on`) | 150.9s | 1.8 GiB | 9.72 dB | 2.55 dB | 16.90 | 0.7832 | 0.4099 | 0.2145 | 0.5090 | 0.5108 | 7/16 (`-1.07 dB`) |

*\*Reusing cached 32-prompt Hessian bundle (first run with calibration: 46s).*

#### Flux 2 Klein 4B (`double_blocks.0..4` + `single_blocks.0..19` = 80 layers, 4 steps, `samples/dit-natural-64.json[:16]`)
- **Inference speed (steady)**: BF16 `0.87 s/img (4.57 it/s)` → MXFP8 **`0.53 s/img (7.53 it/s)`** (**1.65× faster**).

| Variant | Build | Peak VRAM | Final SNR | SNR min | PSNR | MS-SSIM | MS min | LPIPS | LPIPS max | PatchLP | vs RTN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `mxfp8-rtn` | 9.6s | 1.0 GiB | 10.71 dB | 5.05 dB | 23.24 | 0.9170 | 0.7698 | 0.0765 | 0.1534 | 0.2258 | baseline |
| `mxfp8-glob-ldlq` (`ao=0`, 32p) | 91.0s | 8.6 GiB | 11.58 dB | 7.56 dB | 24.29 | 0.9334 | 0.8656 | 0.0638 | 0.1092 | 0.2140 | 12/16 (`+0.87 dB`) |
| **`mxfp8-glob-ldlq` (`ao=1`, 32p)** | **33.6s\*** | **5.1 GiB** | **11.60 dB** | **7.96 dB** | **24.06** | **0.9349** | **0.8827** | **0.0640** | **0.1080** | **0.2060** | **12/16 SNR, 14/16 MS-SSIM (`+0.89 dB`)** |
| `mxfp8-glob-ldlq` (`ao=1`, `damp=0.10`) | 32.6s\* | 3.5 GiB | 11.20 dB | 7.49 dB | 23.66 | 0.9235 | 0.8671 | 0.0727 | 0.1203 | 0.2240 | 9/16 (`+0.49 dB`) |
| `mxfp8-seq-ldlq` (`pb=1`, `aq=off`) | 61.2s | 3.5 GiB | 10.32 dB | 5.60 dB | 22.99 | 0.9120 | 0.8025 | 0.0816 | 0.1390 | 0.2400 | 4/16 (`-0.39 dB`) |
| `mxfp8-seq-ldlq` (`pb=1`, `aq=on`) | 58.5s | 3.5 GiB | 10.61 dB | 6.44 dB | 22.97 | 0.9185 | 0.8360 | 0.0769 | 0.1307 | 0.2264 | 8/16 (`-0.11 dB`) |
| `mxfp8-seq-gptaq` (`pb=1`, 12× `grid_step`, `aq=off`) | 151.0s | 4.0 GiB | 9.41 dB | 5.21 dB | 21.74 | 0.8943 | 0.7737 | 0.0969 | 0.1575 | 0.2775 | 4/16 (`-1.30 dB`) |
| `mxfp8-seq-gptaq` (`pb=1`, 12× `grid_step`, `aq=on`) | 156.9s | 4.0 GiB | 7.40 dB | 4.83 dB | 19.95 | 0.8406 | 0.7474 | 0.1433 | 0.1987 | 0.3413 | 0/16 (`-3.31 dB`) |

*\*Reusing cached 32-prompt Hessian bundle (first run with calibration: 91s).*

### Takeaways & Decisions
- **Adopted**:
  1. Direct FP32-safe packing (`MXFP8._pack()`) preserving exact frozen E8M0 exponents with zero BF16/FP16 round-trip and clean 32-row padding.
  2. `metrics.weighted()` negative-roundoff clamp (`max(0.0, num)`) preventing `ValueError: math domain error` when FP16 Hessian nullspace eigenvalues go slightly negative under high-accuracy `ldlq + actorder`.
  3. **`configs/all-mxfp8-ldlq.yaml`** (`global` `ldlq` + `actorder: true`, `damp: 0.01`): consistent #1 across both models — especially lifting worst-case tails (`snr_min` `+5.03 dB` on Anima, `+2.91 dB` on Klein 4B; `ms_min` `0.501 → 0.789` / `0.770 → 0.883`).
- **Rejected (reverted / not shipped)**:
  1. `act_quant` in sequential GPTAQ: uncorrelated activation quantization noise $\epsilon$ makes `dXXT ≈ -εᵀε` negative-definite, compounding Wiener weight shrinkage across blocks (`var_rat 0.955` on Anima, `0/16` wins on Klein 4B). In sequential LDLQ, `per_block=1` still trails 32-prompt `global` LDLQ by ~`0.9–1.0 dB` on both models regardless of `act_quant`. Follow-up A/B on **Anima NVFP4 (W4A4)** (`blocks.0..27`, `per_block=4`, 16 samples, 1024px) also confirmed `act_quant=on` hurts W4A4 LDLQ under both `actorder=false` (`7.84 → 7.56 dB`, LPIPS `0.2971 → 0.3093`, build `90.2s` / `92.3s`) and `actorder=true` (`8.34 → 7.70 dB`, LPIPS `0.2734 → 0.3005`, build `78.2s` / `82.1s`), because injecting isotropic 4-bit activation quantization noise $\Sigma_\epsilon$ into $H_q = X_q^\top X_q$ corrupts the clean activation subspace and diverges late-block calibration trajectories. By contrast, `actorder=true` (without `act_quant`) improved NVFP4 in both `global 32p` (`8.07 → 8.39 dB`, LPIPS `0.2868 → 0.2814`) and `seq pb=4` (`7.84 → 8.34 dB`, LPIPS `0.2971 → 0.2734`, MS-SSIM `0.7033 → 0.7207`, PatchLP `0.5601 → 0.5379`).
  2. Loosening `MXFP8.grid_step()` by 12×: allowed `per_block=1` GPTAQ shifts to overfit calibration prompts (`mean_sqnr -2 dB`, test SNR worse than RTN on both models). Reverted to `scale.mean()`.
  3. `damp=0.10` (helped Anima but hurt Klein 4B → kept default `0.01`), Coordinate Descent (overfit calibration `H`, worse LPIPS & tail at 7× build time), 2-way E8M0 (`+0.000000 dB`), and E8M0 `+1` headroom (`+0.000 dB`).

---

## 2026-12-24 — Auto-Chained Block-to-Block Sequential Propagation (Dual-Stream GPTAQ + Single-Stream GPTQ/LDLQ)

Replaced per-stage/per-block full-model passes with runtime-probed `BlockChainProbe` / `ChainEdge` propagation (`ditquant/ptq/hooks.py`, `ditquant/sequential.py`):
- **Single-block streaming dual-forward (`b157ab0`)**: captures only block-entry `(args, kwargs)` (no internal `NativeCapture` host RAM for `4D` MLP inputs), streams on-GPU `X_ref` via `comfy_force_forward` weight override (zero VBAR/pin thrash), merges Stage 0 into Pass 0, and enables CoD dedup + `state_cache` Cholesky sharing for GPTAQ.
- **Auto-chained block propagation**: propagates `q_cap` (GPTQ/LDLQ) or `fp_cap + q_cap` (GPTAQ) in-place across contiguous transformer block chains while sharing read-only conditioning tensors (`rope`, `crossattn`, `mod`, `pe`, `mask`, step `sigmas`) by reference, breaking and re-syncing automatically at non-chained boundaries (e.g. Flux `double_blocks → torch.cat → single_blocks`).

### Anima Turbo v1.2b — NVFP4 (280 layers, `adaln_modulation` kept, `steps=4`, `cfg=1.0`, `actorder=false`, RTX 5090, 16-sample eval on `samples/anime-danbooru-64.json[:16]`)

| Variant | Build | VRAM (res) | Peak RAM | Final SNR | SNR p10 / min | Traj SNR | PSNR | MS-SSIM | MS min | LPIPS | DISTS | Guard / Chain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `gptq-nochain` (`pb=4`) | 88.6 s | 1.91 GiB | 6.08 GiB | 7.98 dB | 4.77 / 3.55 | 25.16 dB | 15.41 | 0.6857 | 0.4519 | 0.3083 | 0.1497 | 28 full passes |
| `gptq-chain` (`pb=4`) | **41.8 s** | **1.47 GiB** | 6.63 GiB | 7.85 dB | 4.56 / 3.50 | 25.31 dB | 15.28 | 0.6841 | 0.4563 | 0.3120 | 0.1366 | 1×28 single-stream |
| `gptq-chain` (`pb=16`) | 71.7 s | 1.47 GiB | 8.50 GiB | 7.85 dB | 3.61 / 3.22 | 25.14 dB | 15.36 | 0.6729 | 0.3588 | 0.3151 | 0.1330 | 1×28 single-stream |
| `gptaq-fullmodel` (`pb=4`, α=0.5)* | 421.6 s | 2.00 GiB | 8.56 GiB | (7.44*) | — | — | (15.33*) | (0.6932*) | — | (0.3109*) | (0.1451*) | 140/140 (cap 42%), 168 full passes |
| `gptaq-replay` (`pb=4`, α=0.5, `b157ab0`)* | 135.2 s | 1.91 GiB | 7.55 GiB | (7.81*) | — | — | (15.45*) | (0.7051*) | — | (0.3043*) | (0.1466*) | 139/140 (cap 21%), 28 full passes |
| `gptaq-chain` (`pb=4`, α=0.25) | 99.1 s | 1.91 GiB | 7.45 GiB | 7.92 dB | 4.54 / 2.49 | 25.21 dB | 15.48 | 0.6835 | 0.4000 | 0.3063 | 0.1374 | 221/221 (cap 13%), 1×28 dual-stream |
| **`gptaq-chain` (`pb=4`, α=0.50)** | **98.6 s** | **1.91 GiB** | **7.49 GiB** | **7.99 dB** | **5.88 / 5.03** | **25.46 dB** | **15.55** | **0.7092** | **0.5532** | **0.2892** | **0.1325** | 221/221 (cap 20%), 1×28 dual-stream |
| `gptaq-chain` (`pb=4`, α=1.00) | 98.0 s | 1.91 GiB | 7.49 GiB | 7.60 dB | 4.72 / 2.84 | 24.91 dB | 14.97 | 0.6872 | 0.3519 | 0.3088 | 0.1310 | 221/221 (cap 30%), 1×28 dual-stream |
| **`gptaq-chain` (`pb=16`, α=0.25)** | 246.7 s | 2.22 GiB | 10.09 GiB | **8.20 dB** | 4.97 / 3.60 | **25.77 dB** | **15.77** | **0.7034** | 0.4453 | **0.2894** | **0.1248** | 220/221 (cap 14%), 1×28 dual-stream |

*\*8-sample A/B comparison on `samples/anime-danbooru-64.json[:8]` (where `gptq-seq` scored 8.23 dB / LPIPS 0.2929).*

### Flux 2 Klein 4B — NVFP4 (80 layers = 5 `double_blocks` + 20 `single_blocks`, `per_block=4`, `steps=4`, `cfg=1.0`, `actorder=false`, 8-sample eval on `samples/dit-natural-64.json[:8]`)

Auto-detected two contiguous chains with zero architecture YAML: `[1..5]` (`double_blocks`, two-stream `(img, txt)`) → clean break at `torch.cat` → `[6..25]` (`single_blocks`).

| Variant | Build | VRAM (res) | Peak RAM | Final SNR | SNR min | Traj SNR | PSNR | MS-SSIM | MS min | LPIPS | PatchLP | DISTS | Guard / Chain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `klein-gptq-nochain` | 138.8 s | 3.06 GiB | 10.87 GiB | 4.47 dB | 1.74 | 23.01 dB | 16.75 | 0.6999 | 0.5597 | 0.2393 | 0.4633 | 0.0777 | 25 full passes |
| **`klein-gptq-chain`** | **65.4 s** | 3.19 GiB | 12.22 GiB | **4.75 dB** | 1.59 | **23.29 dB** | **17.34** | **0.7266** | 0.5430 | **0.2287** | 0.4369 | **0.0724** | 5 + 20 single-stream |
| **`klein-gptaq-chain` (α=0.50)** | **120.2 s** | 3.88 GiB | 13.51 GiB | **4.65 dB** | **1.82** | 23.18 dB | 17.15 | **0.7177** | **0.5702** | 0.2388 | **0.4299** | 0.0755 | 77/77 (cap 4%), 5 + 20 dual-stream |

---

## 2026-12-29 — Multi-GPU Scaling & Cross-Vendor Hessian Parity (4× AMD Radeon AI PRO R9700)

Controlled 1-GPU vs 2-GPU vs 4-GPU scaling benchmark for `--gpus` parallel workers (`ditquant/gpu_env.py`, `ditquant/ptq/_cal_worker.py`, `tools/_compare_multigpu.py`). Every 2-GPU run uses the non-zero subset `--gpus 2,3` to simultaneously verify GPU pinning without touching GPUs 0/1.

- **Environment**: `AI-12` (`AMD Ryzen 7 5700X3D`, `121 GiB` RAM, **`4× AMD Radeon AI PRO R9700 32 GiB`**), `PyTorch 2.12.0+rocm7.14.0` (`HIP 7.14.60850`), ComfyUI `f0c5e28f8`.
- **Model & sampling**: `anima-turbo-v1.2b.safetensors` (1.2B DiT, 280 calibrated layers), `cfg=1.0`, `steps=8`, `euler/simple`, CLIP `qwen_3_06b_base` (`qwen_image`), VAE `qwen_image_vae`. Pixel metrics on `AI-12` use the pure-PyTorch `px_psnr` / `px_cos` path (`torchmetrics` not installed).

### 1. Global Calibration (`--calibrate-only`, 32 prompts multi-res `[1024, 1536]` × `["1:1", "2:3", "3:2"]`, `prompts/default-64.txt`)

| GPUs | Flag & split | Calibration wall | Speedup | Parent peak RAM | End-to-end w/ LDLQ solver (+42.0 s) | Hessian `max_rel` vs 1-GPU (280 layers) |
|---|---|---:|---:|---:|---:|---:|
| **1 GPU** | `--gpus 0` (`32p`) | 291.9 s | 1.00× | 4.9 GiB (VRAM 5.2 / 6.5 GiB) | 333.9 s (1.00×) | baseline |
| **2 GPUs** | `--gpus 2,3` (`16p × 2`) | **169.6 s** | **1.72×** | 14.7 GiB (sequential fold) | 211.6 s (1.58×) | `4.07e-4` (4p parity check) |
| **4 GPUs** | `--gpus all` (`8p × 4`) | **113.5 s** | **2.57×** | 14.6 GiB (sequential fold) | 155.5 s (2.15×) | `3.57e-4` (4p) / `4.10e-4` (16p) |

- **Cached quantize step** (single-GPU LDLQ solver + streaming write on GPU 0 from the saved bundle): **`42.0 s`** wall (`39.2 s` solver+IO, `VRAM 2.6 GiB alloc / 3.7 GiB res`). Subsequent format/algorithm sweeps reuse the bundle and take `~42 s` regardless of GPU count.
- **Peak parent RAM is constant with GPU count** (`14.7 GiB` on 2 GPUs, `14.6 GiB` on 4 GPUs ≈ 2× one FP32 bundle): temporary FP32 worker shards live under `hessian_dir` (never `/tmp` tmpfs) and fold sequentially via `cumulative.merge`, unlinking each shard immediately after folding.
- **Scaling ceiling**: each worker pays ~15–20 s fixed ComfyUI + CLIP + model load plus ~10–15 s for the final FP32 fold/write. At 64 prompts or heavier models (`cfg=5`, `steps=15–30`, 12B+ DiT), fixed startup amortizes further toward `~3.2–3.7×` on 4 GPUs.
- **Parity**: `max_rel ≈ 3.6–4.1e-4` across all 280 layers matches the FP16 bundle storage quantization floor (each shard accumulates and merges in FP32 before the final FP16 cast).

### 2. `compare` — Model-Sharded & Sample-Sharded (`samples/dit-natural-64.json`, `1024×1024`, `--pixels final`)

- **Model-sharded**: 4 checkpoints (`orig` BF16, `rtn-int8`, `rtn-fp8`, `ldlq-int8`) × 16 samples = **64 fresh images** into an empty `--cache-dir` (`--images cache`).
- **Sample-sharded**: 1 new checkpoint (`rtn-int8-mse`) × **16 fresh samples** with `orig` already cached (`16/16` latents + PNGs).

| Mode | GPUs | Flag & sharding | Total wall | Worker sample+VAE | Speedup | Latent SNR (dB) | Pixel PSNR (dB) |
|---|---|---|---:|---:|---:|---|---|
| **Model-sharded** (4m × 16s = 64 imgs) | **1 GPU** | `--gpus 0` | 197.3 s | 159.8 s (sampling) | 1.00× | `18.1191 / 12.3882 / 19.2777` | `24.97 / 20.11 / 26.14` |
| | **2 GPUs** | `--gpus 2,3` (2 models/GPU) | **106.0 s** | 99.7 s (`64/64` PNG hit) | **1.86×** | `18.1191 / 12.3882 / 19.2777` | `24.95 / 20.10 / 26.13` |
| | **4 GPUs** | `--gpus all` (1 model/GPU) | **68.1 s** | 61.8 s (`64/64` PNG hit) | **2.90×** | `18.1191 / 12.3882 / 19.2777` | `24.95 / 20.10 / 26.13` |
| **Sample-sharded** (1m × 16s, ref cached) | **1 GPU** | `--gpus 0` (`16s`) | 57.3 s | 39.4 s (sampling) | 1.00× | `17.7462` | `24.82` |
| | **2 GPUs** | `--gpus 2,3` (`8s × 2`) | **36.1 s** | 31.8 s (`32/32` PNG hit) | **1.59×** | `17.7462` | `24.81` |
| | **4 GPUs** | `--gpus all` (`4s × 4`) | **27.7 s** | 23.4 s (`32/32` PNG hit) | **2.07×** | `17.7462` | `24.81` |

- **Exact latent parity**: Latent SNR matches to **4 decimal places (`0.0000 dB` delta)** across 1, 2, and 4 GPUs on both model-sharded and sample-sharded paths.
- **Tiny PSNR difference (`0.01–0.02 dB`)**: 2-GPU and 4-GPU match each other identically (`24.95 / 20.10 / 26.13` and `24.81`), and sit `0.01–0.02 dB` below a cold 1-GPU run purely because workers decode and save 8-bit PNGs to `--cache-dir` so the parent skips VAE load and scores from cached PNGs (matching a cached 1-GPU re-run), whereas a cold 1-GPU run scores in-memory float VAE output before 8-bit PNG quantization.
- **Sample-sharded scaling**: at 16 fast turbo images across 4 GPUs, each worker runs only 4 images (~11 s compute vs ~12 s process/model startup); larger eval sets (64 samples) or 30-step CFG models amortize startup much further.

### 3. Cross-Vendor Hessian Bundle Portability (AMD ROCm → NVIDIA CUDA)

The 16-prompt multi-res Hessian bundle (`15e47432107d9786-e8976c6ad425-cum.safetensors`) collected on `AI-12` (4× AMD R9700) was copied to an NVIDIA CUDA host and fed to `main.py quantize --hessian-dir` with the identical config (`anima-turbo-v1.2b`, `int8_tensorwise`, `ldlq`, `scale: mse`, `actorder: true`):

- **Cache compatibility**: **100% cache hit** (0 warnings, `12.4 s` end-to-end quantized write on NVIDIA) — bundles store only hardware-neutral CPU `.safetensors` tensors + JSON manifest.
- **Quantization parity**: AMD R9700 (`mean_sqnr=39.71 dB`, `mean_w_err=0.23%`, `max_w_err=0.52%`) vs NVIDIA CUDA (`mean_sqnr=39.72 dB`, `mean_w_err=0.23%`, `max_w_err=0.52%`), with the exact same worst layer (`blocks.4.mlp.layer2`: `sqnr=37.67 dB`, `rel_fro=0.01308`, `w_err=0.00224`).

---

## 2026-12-29 — Per-Layer Format Microbenchmarks (Blackwell vs. RDNA4) & Phase-1 Auto-Upcast Study

Commit: `740ffc1`. Cross-architecture per-layer ComfyUI `MixedPrecisionOps.Linear` microbenchmark across all 12 `ditquant` formats (identical layouts, ConvRot rotations, and `comfy_kitchen` backend dispatch as live ComfyUI inference; median of 35 CUDA/HIP events after 8 warmups), paired with a Phase-1 sensitivity-guided mixed-precision upcast (`convrot_w4a4 → int8_tensorwise → bf16` and `nvfp4 → int8_tensorwise`) evaluation.

- **RTX 5090 (Blackwell, `cap=(12, 0)`)**: `PyTorch 2.15.0+cu132` (`CUDA 13.2`), `comfy_kitchen` `cuda` backend enabled (`triton` off, matching ComfyUI default), `fast_matmul: nvfp4=True, mxfp8=True`.
- **AMD Radeon AI PRO R9700 (RDNA4, `cap=(12, 0)`, `AI-12`)**: `PyTorch 2.12.0+rocm7.14.0` (`HIP 7.14.60850`), `comfy_kitchen` `hip` backend enabled (`triton` off), `fast_matmul: nvfp4=False, mxfp8=False`.
- **Follow-up (2026-12-30)**: RTX 3090 (Ampere, `cap=(8, 6)`) plus pipelined re-measurements (`--iters 11 --batch 8`, eliminating single-sync queue-drain bubbles) and `convrot_w4a4` (`linear_dtype: int4` vs `int8`) 3-GPU parity are recorded in the [2026-12-30 section](#2026-12-30--3-architecture-pipelined-format-microbenchmarks-blackwell-vs-ampere-vs-rdna4-w4a4w4a8-parity--rtx-3090-validation) below.

### 1. Per-Layer Latency Across All Formats (`ms`, median of 35)

#### A. AMD Radeon AI PRO R9700 (`AI-12`, RDNA4 / ROCm 7.14 / `hip` backend)

| Shape (`M × K → N`) | `bf16` | `fp8_e4m3` | `fp8+ins` | `mxfp8` | `int8_convrot` | `int8_plain` | `w6a8` | `w5a8` | `w4a8` | `w3a8` | `convrot_w4a4` | `nvfp4` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `anima_1024_attn` (`4096×2048→2048`) | **0.293** | 0.374 | 0.363 | 1.440 | 0.466 | 0.336 | 0.491 | 0.493 | 0.500 | 0.496 | 0.482 | 2.603 |
| `anima_1024_cross_kv512` (`512×1024→2048`) | **0.075** | 0.231 | 0.214 | 0.524 | 0.190 | 0.161 | 0.194 | 0.217 | 0.217 | 0.216 | 0.156 | 0.700 |
| `anima_1024_cross_kv77` (`77×1024→2048`) | **0.068** | 0.224 | 0.211 | 0.566 | 0.179 | 0.161 | 0.193 | 0.197 | 0.202 | 0.201 | 0.141 | 0.748 |
| `anima_1024_mlp_up` (`4096×2048→8192`) | 1.139 | 0.967 | 0.989 | 2.379 | 0.970 | **0.861** | 1.221 | 1.211 | 1.218 | 1.238 | 0.874 | 3.522 |
| `anima_1024_mlp_dn` (`4096×8192→2048`) | 2.779 | 1.082 | 1.068 | 6.584 | **1.042** | 1.086 | 1.248 | 1.244 | 1.266 | 1.260 | 1.422 | 13.812 |
| `anima_adaln_m1` (`1×256→6144`) | **0.060** | 0.198 | 0.188 | 0.563 | 0.149 | 0.135 | 0.176 | 0.177 | 0.153 | 0.177 | 0.139 | 0.744 |
| `anima_1536_attn` (`9216×2048→2048`) | 0.596 | **0.580** | 0.584 | 2.672 | 0.829 | 0.646 | 0.961 | 0.953 | 0.959 | 0.974 | 0.973 | 6.669 |
| `anima_1536_mlp_up` (`9216×2048→8192`) | 3.091 | 2.259 | 2.259 | 4.623 | 2.075 | 1.865 | 2.653 | 2.630 | 2.615 | 2.642 | **1.848** | 8.529 |
| `anima_1536_mlp_dn` (`9216×8192→2048`) | 5.692 | 2.359 | 2.295 | 14.197 | **2.168** | 2.201 | 2.641 | 2.637 | 2.624 | 2.630 | 3.194 | 31.992 |
| `moss_b1_qkv` (`4352×3072→9216`) | 2.523 | 1.668 | 1.676 | 3.564 | 1.442 | 1.431 | 1.948 | 1.952 | 1.917 | 1.925 | **1.345** | 6.148 |
| `moss_b1_o` (`4352×3072→3072`) | 0.842 | 0.676 | 0.647 | 2.223 | **0.608** | 0.614 | 0.755 | 0.754 | 0.762 | 0.782 | 0.745 | 4.860 |
| `moss_b1_up` (`4352×3072→16384`) | 4.616 | 3.184 | 3.211 | 5.401 | 2.619 | 2.589 | 3.508 | 3.497 | 3.546 | 3.501 | **1.994** | 7.965 |
| `moss_b1_dn` (`4352×8192→3072`) | 2.300 | 1.571 | 1.569 | 6.082 | **1.453** | 1.463 | 1.805 | 1.792 | 1.801 | 1.807 | 1.754 | 13.854 |
| `moss_cfg_qkv` (`8704×3072→9216`) | 5.060 | 3.661 | 3.637 | 7.002 | 3.047 | 3.015 | 4.013 | 4.015 | 3.989 | 3.984 | **2.609** | 12.571 |
| `moss_cfg_o` (`8704×3072→3072`) | 1.721 | 1.245 | 1.233 | 4.296 | **1.158** | 1.170 | 1.451 | 1.417 | 1.425 | 1.432 | 1.438 | 10.028 |
| `moss_cfg_up` (`8704×3072→16384`) | 9.359 | 6.575 | 6.554 | 10.651 | 5.429 | 5.358 | 7.077 | 7.077 | 7.079 | 7.110 | **4.111** | 16.108 |
| `moss_cfg_dn` (`8704×8192→3072`) | 4.697 | 3.186 | 3.194 | 12.208 | 2.889 | **2.859** | 3.547 | 3.541 | 3.511 | 3.503 | 3.477 | 28.524 |

#### B. NVIDIA RTX 5090 (Blackwell / CUDA 13.2 / `cuda` backend)

| Shape (`M × K → N`) | `bf16` | `fp8_e4m3` | `fp8+ins` | `mxfp8` | `int8_convrot` | `int8_plain` | `w6a8` | `w5a8` | `w4a8` | `w3a8` | `convrot_w4a4` | `nvfp4` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `anima_1024_attn` (`4096×2048→2048`) | 0.190 | 0.145 | 0.140 | 0.145 | 0.125 | 0.117 | 0.141 | 0.143 | 0.142 | 0.142 | 0.158 | **0.111** |
| `anima_1024_cross_kv512` (`512×1024→2048`) | **0.029** | 0.090 | 0.085 | 0.118 | 0.079 | 0.076 | 0.092 | 0.092 | 0.095 | 0.094 | 0.103 | 0.096 |
| `anima_1024_cross_kv77` (`77×1024→2048`) | **0.023** | 0.095 | 0.090 | 0.121 | 0.086 | 0.076 | 0.079 | 0.078 | 0.080 | 0.079 | 0.104 | 0.105 |
| `anima_1024_mlp_up` (`4096×2048→8192`) | 0.677 | 0.328 | 0.324 | 0.318 | 0.288 | 0.284 | 0.322 | 0.322 | 0.322 | 0.323 | 0.306 | **0.190** |
| `anima_1024_mlp_dn` (`4096×8192→2048`) | 0.728 | 0.366 | 0.363 | 0.346 | 0.343 | 0.333 | 0.367 | 0.364 | 0.367 | 0.369 | 0.387 | **0.238** |
| `anima_adaln_m1` (`1×256→6144`) | **0.021** | 0.094 | 0.089 | 0.124 | 0.077 | 0.073 | 0.067 | 0.067 | 0.068 | 0.068 | 0.079 | 0.104 |
| `anima_1536_attn` (`9216×2048→2048`) | 0.373 | 0.215 | 0.212 | 0.218 | 0.263 | 0.257 | 0.280 | 0.287 | 0.284 | 0.282 | 0.319 | **0.138** |
| `anima_1536_mlp_up` (`9216×2048→8192`) | 1.395 | 0.589 | 0.585 | 0.658 | 0.585 | 0.577 | 0.594 | 0.592 | 0.595 | 0.594 | 0.572 | **0.374** |
| `anima_1536_mlp_dn` (`9216×8192→2048`) | 1.519 | 0.784 | 0.813 | 0.753 | 0.727 | 0.693 | 0.743 | 0.745 | 0.742 | 0.744 | 0.888 | **0.450** |
| `moss_b1_qkv` (`4352×3072→9216`) | 1.257 | 0.516 | 0.504 | 0.525 | 0.467 | 0.462 | 0.542 | 0.541 | 0.539 | 0.538 | 0.512 | **0.292** |
| `moss_b1_o` (`4352×3072→3072`) | 0.395 | 0.226 | 0.222 | 0.225 | 0.200 | 0.189 | 0.221 | 0.222 | 0.221 | 0.222 | 0.245 | **0.141** |
| `moss_b1_up` (`4352×3072→16384`) | 2.036 | 0.786 | 0.780 | 0.916 | 0.763 | 0.757 | 0.878 | 0.873 | 0.874 | 0.874 | 0.842 | **0.491** |
| `moss_b1_dn` (`4352×8192→3072`) | 1.074 | 0.506 | 0.503 | 0.473 | 0.463 | 0.451 | 0.494 | 0.493 | 0.493 | 0.493 | 0.541 | **0.293** |
| `moss_cfg_qkv` (`8704×3072→9216`) | 2.270 | 0.894 | 0.896 | 1.025 | 0.907 | 0.906 | 0.975 | 0.961 | 0.974 | 0.979 | 1.004 | **0.591** |
| `moss_cfg_o` (`8704×3072→3072`) | 0.810 | 0.371 | 0.369 | 0.392 | 0.387 | 0.376 | 0.399 | 0.400 | 0.400 | 0.397 | 0.484 | **0.243** |
| `moss_cfg_up` (`8704×3072→16384`) | 4.430 | 1.609 | 1.625 | 1.858 | 1.548 | 1.545 | 1.602 | 1.602 | 1.604 | 1.600 | 1.556 | **0.979** |
| `moss_cfg_dn` (`8704×8192→3072`) | 2.151 | 1.145 | 1.064 | 1.041 | 0.934 | 0.892 | 0.952 | 0.943 | 0.952 | 0.955 | 1.043 | **0.586** |

#### C. Weighted DiT Linear Step Totals (`ms/step`, speedup vs. BF16)

| Model workload | GPU | `bf16` | `fp8+ins` | `mxfp8` | `int8_convrot` | `int8_plain` | `w4a8` | `convrot_w4a4` | `nvfp4` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `anima_1024_28blk` | **R9700** | 163.2 (`1.00×`) | 130.5 (`1.25×`) | 522.2 (`0.31×`) | 145.2 (`1.12×`) | **120.0 (`1.36×`)** | 165.7 (`0.98×`) | 154.0 (`1.06×`) | 961.9 (`0.17×`) |
| `anima_1536_28blk` | **R9700** | 350.3 (`1.00×`) | 237.7 (`1.47×`) | 1005.2 (`0.35×`) | 268.7 (`1.30×`) | **231.4 (`1.51×`)** | 320.0 (`1.09×`) | 313.4 (`1.12×`) | 2294.1 (`0.15×`) |
| `moss_b1_42blk` | **R9700** | 431.8 (`1.00×`) | 298.3 (`1.45×`) | 725.3 (`0.59×`) | 257.2 (`1.68×`) | 256.1 (`1.69×`) | 337.1 (`1.28×`) | **245.2 (`1.76×`)** | 1378.8 (`0.31×`) |
| `moss_cfg_42blk` | **R9700** | 875.1 (`1.00×`) | 614.0 (`1.43×`) | 1434.6 (`0.61×`) | 526.0 (`1.66×`) | 520.9 (`1.68×`) | 672.1 (`1.30×`) | **488.6 (`1.79×`)** | 2823.7 (`0.31×`) |
| `anima_1024_28blk` | **RTX 5090** | 72.8 (`1.00×`) | 47.5 (`1.53×`) | 49.6 (`1.47×`) | 43.0 (`1.69×`) | 41.2 (`1.77×`) | 48.6 (`1.50×`) | 51.7 (`1.41×`) | **36.0 (`2.02×`)** |
| `anima_1536_28blk` | **RTX 5090** | 145.9 (`1.00×`) | 79.5 (`1.83×`) | 82.7 (`1.76×`) | 85.4 (`1.71×`) | 83.0 (`1.76×`) | 90.4 (`1.61×`) | 100.2 (`1.46×`) | **51.5 (`2.83×`)** |
| `moss_b1_42blk` | **RTX 5090** | 200.0 (`1.00×`) | 84.4 (`2.37×`) | 89.9 (`2.23×`) | 79.5 (`2.52×`) | 78.1 (`2.56×`) | 89.4 (`2.24×`) | 89.9 (`2.23×`) | **51.1 (`3.91×`)** |
| `moss_cfg_42blk` | **RTX 5090** | 405.8 (`1.00×`) | 166.1 (`2.44×`) | 181.3 (`2.24×`) | 158.6 (`2.56×`) | 156.2 (`2.60×`) | 165.1 (`2.46×`) | 171.6 (`2.36×`) | **100.8 (`4.03×`)** |

**Key hardware takeaways:**
- **RDNA4 (`R9700`) has native HIP INT4 WMMA (`convrot_w4a4_linear`)**, making `convrot_w4a4` genuinely faster than `int8_convrot` on **wide-N / moderate-K** layers (`moss_cfg_up` `4.11 vs 5.43 ms`, `1.32×`; `moss_cfg_qkv` `2.61 vs 3.05 ms`, `1.17×`; `anima_mlp_up` `0.87 vs 0.97 ms`, `1.11×`).
- Conversely, on **large-K / narrow-N** layers (`mlp_dn` / `moss_dn`, `K=8192`) activation rotation+INT4 quant overhead exceeds GEMM savings, so `int8_convrot` is **1.20×–1.47× faster** than `convrot_w4a4` on R9700; and on small/square layers (`anima_attn`, `cross_kv`, `adaln`), **BF16 beats both `int8` and `w4a4`**.
- **Hardware-guided free-speed mixing (`Δms ≤ 0`) on R9700** beats *every* uniform format in GEMM latency:
  - **MossTard CFG**: `qkv` + `ffn_up_gate` (`w4a4`) + `o` + `ffn_down` (`int8_convrot`) → **`452.2 ms` (`1.94×` vs BF16)** at `5.23 bpw` (faster than pure `w4a4` `488.6 ms` and pure `int8` `526.0 ms`, while protecting the two most sensitive roles!).
  - **Anima 1024**: `attn` + `cross_kv` (`bf16`) + `mlp.layer2` (`int8`) + `mlp.layer1` (`w4a4`) → **`107.1 ms` (`1.52×` vs BF16)** (faster than pure `w4a4` `154.0 ms`, pure `int8` `145.2 ms`, and pure `bf16` `163.2 ms`).
- **`nvfp4` and `mxfp8` have no native HIP GEMM on RDNA4** (`fast_matmul=False` → eager dequantize fallback: `0.15×–0.31×` / `0.31×–0.61×`). On **Blackwell (`RTX 5090`)**, the opposite holds: `nvfp4` reaches `2.02×–4.03×`, whereas `convrot_w4a4` lacks native INT4 Tensor Cores and runs slower than `int8_convrot` (`1.41×–2.36×` vs `1.69×–2.56×`).

### 2. Phase-1 Sensitivity (Local H-MSE) vs. MossTard Ground-Truth E2E LOO (`n=123` layers)

Using the cached 64-prompt multi-res Hessian (`afbbe43dd205ec99-4ef81cc6b152-cum.safetensors`, scored in `33.5 s`), Phase-1 local H-weighted error (`nvfp4` vs `int8_convrot`) was compared against the ground-truth leave-one-out denoising MSE (`moss_nvfp4_loo.json`):

| Phase-1 Scorer | Spearman vs. LOO MSE (all 123) | Top-20 overlap | Top-30 role mix | Top-30 edge blocks (`0..2, 37..41`) | Within `ffn_up_gate` ρ | Within `qkv` ρ | Within `o` ρ |
|---|---:|---:|---|---:|---:|---:|---:|
| `h_rel_gain` (`Δ[tr(ΔHΔᵀ)/tr(WHWᵀ)]`) | `+0.022` | `1/20` | `o: 25, up_gate: 5` | `7/30` | `-0.226` (early `1..6` only) | `-0.307` | `-0.232` |
| `h_rel / Δbits` (FITQ-style) | `-0.438` | `1/20` | `o: 30` | `5/30` | `-0.226` | `-0.307` | `-0.232` |
| `h_abs_gain` (`Δ tr(ΔHΔᵀ)`) | `-0.232` | `4/20` | `qkv: 17, o: 13` | `10/30` | `+0.178` (late `36..41` only) | `-0.052` | `-0.025` |
| **Ground-Truth E2E LOO** | `1.000` | `20/20` | `up_gate: 23, qkv: 4, o: 3` | `12/30` | U-curve (`41,40,2,39,1,37`) | `41,32,2,40,25,24` | `41,40,10,39,17,24` |

- **Diagnosis**: `h_rel` divides by `tr(W H Wᵀ)` (which grows with depth) → systematically over-ranks early/small layers (`proj.o`, blocks `1..6`) and misses late U-curve blocks (`37..41`). `h_abs` retains activation magnitude → captures late blocks (`36..41`) but misses early blocks (`1..2`). Neither sees downstream Jacobian amplification (`∂L/∂y_l`), confirming that **1-Backward Fisher / output sensitivity** (Phase 2) is needed for cross-role / U-curve auto-allocation.

### 3. End-to-End `convrot_w4a4 → int8 → bf16` Upcast Test (Anima Turbo v1.2b)

All 7 variants quantized with LDLQ + `scale: mse` + `actorder: true` from the cached 64-prompt multi-res Hessian (`15e47432107d9786-27ec9d7c09cc.safetensors`, `adaln_modulation` kept BF16). Quality evaluated on **32 prompts** (`samples/dit-natural-64.json`, `1024×1024`, `8 steps`, `cfg=1.0`, `--pixels final`); inference timed via `main.py time-inference` (median of 3 after 1 warmup, PyTorch SDPA).

| Variant (280 block linears) | File | Quant bpw | Final SNR | `snr_p10` | PSNR | MS-SSIM | LPIPS↓ | DISTS↓ | R9700 1024 | R9700 1536 | 5090 1024 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bf16` (reference) | 3.90 GiB | 16.00 | ref | ref | ref | ref | ref | ref | 2.64 s (`1.00×`) | 7.68 s (`1.00×`) | 0.97 s (`1.00×`) |
| `w4a4-pure` (`280 w4a4`) | 1.44 GiB | 4.06 | 9.69 dB | 4.75 | 17.29 | 0.7698 | 0.2549 | 0.1095 | 2.33 s (`1.13×`) | 7.20 s (`1.07×`) | 0.73 s (`1.33×`) |
| `w4a4-r9700-speed6bpw` (`28 mlp2=int8, 56 cross_kv=bf16, 196 w4a4`) | 1.82 GiB | 5.91 | 10.45 dB | 5.32 | 17.84 | 0.7908 | 0.2311 | 0.1011 | 2.25 s (`1.17×`) | 6.99 s (`1.10×`) | 0.68 s (`1.43×`) |
| `w4a4-p1-habs-6bpw` (Phase-1 `h_abs`: `134 int8, 146 w4a4`) | 1.85 GiB | 6.00 | 11.71 dB | 5.75 | 19.07 | 0.8353 | 0.1847 | 0.0817 | 2.35 s (`1.13×`) | 7.14 s (`1.08×`) | 0.70 s (`1.38×`) |
| `w4a4-p1-hrel-6bpw` (Phase-1 `h_rel`: `221 int8, 59 w4a4`) | 1.84 GiB | 5.99 | **11.76 dB** | **7.19** | **19.13** | **0.8358** | **0.1833** | 0.0844 | 2.30 s (`1.15×`) | 7.02 s (`1.09×`) | 0.67 s (`1.45×`) |
| `w4a4-r9700-freespeed` (R9700 `Δms≤0`: `224 bf16, 28 mlp2=int8, 28 mlp1=w4a4`) | 2.80 GiB | 10.67 | 13.32 dB | 8.44 | 20.34 | 0.8685 | 0.1471 | 0.0704 | **2.16 s (`1.23×`)** | 6.95 s (`1.11×`) | 0.76 s (`1.27×`) |
| `int8-ldlq-ref` (`224 int8, 56 cross_kv=bf16`) | 2.37 GiB | 8.54 | 20.13 dB | 15.37 | 25.80 | 0.9559 | 0.0547 | 0.0308 | 2.26 s (`1.17×`) | **6.89 s (`1.12×`)** | **0.63 s (`1.55×`)** |
| `w4a4-p1-hrel-9bpw` (Phase-1 `h_rel`: `209 int8, 71 bf16, 0 w4a4`) | 2.46 GiB | 8.99 | **20.41 dB** | 14.89 | **26.00** | **0.9570** | **0.0533** | **0.0295** | 2.25 s (`1.18×`) | 6.91 s (`1.11×`) | 0.64 s (`1.52×`) |

**Key findings from the `w4a4 → int8 → bf16` upcast test:**
1. **`convrot_w4a4` is NOT a drop-in quality replacement for `nvfp4`**: uniform signed INT4 (`[-8, 7]`) with per-row scales and INT4 activations loses ~6 dB vs. block-16 FP8-scaled NVFP4 (`9.69 dB / LPIPS 0.2549` vs. NVFP4's `~15.8 dB / LPIPS ~0.09`). Even keeping 252/280 layers in BF16/INT8 and leaving only the 28 `mlp.layer1` layers in `convrot_w4a4` (`w4a4-r9700-freespeed`) still drops SNR from `20.13 → 13.32 dB` (`LPIPS 0.0547 → 0.1471`).
2. **At equal `6.0 bpw`, Phase-1 `h_rel/Δbits` beats the speed-only heuristic by `+1.31 dB` SNR (`11.76 vs 10.45 dB`, `snr_p10 +1.87 dB`, `LPIPS -0.0478`)** because upgrading 221 small attention layers removes 4-bit noise from 79% of layers within the same byte budget.
3. **Target-GPU `Δms` profiling works accurately end-to-end**: `w4a4-r9700-freespeed` achieved the **fastest real E2E time on R9700 1024×1024 (`2.16 s`, `1.23×`)**, beating pure `w4a4` (`2.33 s`), `int8-ldlq` (`2.26 s`), and `bf16` (`2.64 s`) — while on RTX 5090 the exact same checkpoint ran *slower* (`0.76 s` vs `0.63 s` for `int8-ldlq`), confirming that latency-aware upcasting must benchmark shapes on the target GPU.
4. **In the `int8 → bf16` regime (`8.5 → 9.0 bpw`)**, Phase-1 `h_rel` added just `+0.09 GiB` (`71 bf16 + 209 int8`) and improved every aggregate and worst-case pixel metric over `int8-ldlq-ref` (`20.41 vs 20.13 dB`, `PSNR 26.00 vs 25.80`, `LPIPS max 0.1925 vs 0.2233`, `MS-SSIM min 0.8071 vs 0.7777`) at identical speed (`2.25 s` on R9700, `0.64 s` on RTX 5090).

### 4. Phase-2 Auto-Planner (`main.py plan`): 1-Backward Fisher + Target-GPU Latency Validation

`tools/plan_mixed.py` (`main.py plan`) combines **1-Backward Hutchinson output sensitivity** (`ω_l = E[(∂L/∂y_l)²]`, zero weight `.grad` VRAM, automatic block-level activation checkpointing fallback on OOM, pure-PyTorch `comfy_kitchen.backends.eager` swap for non-differentiable fused `rms_rope*`/`rms_adaln` ops during backward) with **pipelined wall-clock per-shape `MixedPrecisionOps.Linear` microbenchmarking** at the user's exact `--resolution` / `--aspect-ratios` / `--cfg` / `--steps` / `--prompts` workload.

#### A. MossTard v1 (5B DiT, 168 layers) — Fisher vs. Ground-Truth E2E LOO (`n=123`) & Plan Runtime

- **1-Backward Fisher correlation vs. `moss_nvfp4_loo.json`**:
  - With cached Hessian `H_l` (`fish_H`): Spearman `+0.391`, `loo/ms +0.727`, top-20 overlap **`9/20`** (vs. Phase-1 `h_rel` `+0.022`, `1/20`), top-30 edge blocks `16/30`.
  - RTN-only without Hessian (`fish_rtn`): Spearman **`+0.432`**, `loo/ms +0.692`, top-20 overlap **`9/20`**, top-30 edge blocks `15/30`.
- **`main.py plan --profile both --resolution 1024,1536 --cfg 5.0 --steps 16 --max-slowdown 0.05` on RTX 5090**:
  - Runtime: **`36.1 s`** total (including `12.3 s` Qwen 3.5 9B CLIP load + `2.35 s` 8-probe backward with automatic block checkpointing at **`10.05 GiB`** peak VRAM on a 9.7 GiB BF16 model, `168/168` layers).
  - Emits validated `quality` (`157 int8 + 11 bf16`, `2.46×` vs BF16, `8.29 bpw`, `~5.35 GiB`) and `speed` (`152 nvfp4 + 16 int8`, `3.85×` vs BF16, `4.80 bpw`, `~3.42 GiB`, auto-collapsing `layers.41.` + `layers.36..40` tail blocks).

#### B. Anima Turbo v1.2b — End-to-End Verification on RTX 5090 (Blackwell) & `ai-12` AMD R9700 (ROCm 7.14)

**`main.py plan` execution cost & workload-adaptive allocations (`--max-slowdown 0.05` unless noted):**

| Target GPU | Workload (`--resolution`, `--algorithm`) | Total Time | Backward VRAM | `quality` (`int8 + bf16`) | `speed` (`4bit + int8 + bf16`) |
|---|---|---:|---:|---|---|
| **RTX 5090** | `1024`, `ldlq` | **9.3 s** | 5.93 GiB | `66 bf16, 214 int8` (`0.96×` int8 GEMM) | `56 bf16, 179 int8, 45 nvfp4` (`0.76×` int8 GEMM) |
| **RTX 5090** | `1536`, `ldlq` | **18.7 s** | 5.93 GiB | `67 bf16, 213 int8` (`1.00×` int8 GEMM) | `56 bf16, 14 int8, 210 nvfp4` (`0.59×` int8 GEMM) |
| **RTX 5090** | `1024,1536` (`1:1,2:3,3:2`), `rtn` | **11.0 s** | 5.93 GiB | `75 bf16, 205 int8` | `56 bf16, 211 int8, 13 nvfp4` (dynamic `nvfp4` slower on small attn) |
| **AMD R9700** | `1024`, `ldlq` | **17.1 s** | 6.30 GiB | `231 bf16, 49 int8` (`0.84×` int8 GEMM) | `228 bf16, 52 int8` (`+5%` upgrades all 28 `w4a4` mlp1 → `int8`) |
| **AMD R9700** | `1024`, `rtn` (`--max-slowdown 0.0`, `HIP_VISIBLE_DEVICES=2`) | **16.1 s** | 6.30 GiB | — | `224 bf16, 28 int8, 28 convrot_w4a4` (`0.76×` int8 GEMM, peak speed) |
| **AMD R9700** | `1536`, `ldlq` | **18.5 s** | 6.30 GiB | `231 bf16, 49 int8` (`0.88×` int8 GEMM) | `228 bf16, 52 int8` (`0.86×` int8 GEMM) |

**Measured 16-sample Quality (`samples/anime-danbooru-64.json`, 1024×1024, 8 steps, `cfg=1.0`, `--pixels final`) & E2E ComfyUI Speed (`time-inference`, median of 3, SDPA & `--attention ck`):**

*RTX 5090 (Blackwell, `nvfp4_fast_matmul=True`):*

| Model | Algorithm | Allocation (280 block layers) | Final SNR | `snr_min` | PSNR | MS-SSIM | LPIPS↓ | SDPA 1024 | CK-attn 1024 | SDPA 1536 | CK-attn 1536 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bf16` (ref) | — | `280 bf16` | ref | ref | ref | ref | ref | 0.97 s (`1.00×`) | 0.87 s (`1.00×`) | 2.41 s (`1.00×`) | 1.97 s (`1.00×`) |
| `anima-int8` (hand-tuned best) | LDLQ | `56 bf16, 224 int8` | 17.72 dB | 8.70 | 24.14 | 0.9409 | 0.0605 | **0.63 s (`1.54×`)** | **0.65 s (`1.35×`)** | 1.71 s (`1.40×`) | 1.27 s (`1.55×`) |
| **`plan --profile quality`** | **LDLQ** | `66–77 bf16, 203–214 int8` | **18.19 dB** | **12.20** | **24.56** | **0.9460** | **0.0576** | 0.64 s (`1.52×`) | **0.65 s (`1.34×`)** | 1.75 s (`1.37×`) | 1.30 s (`1.52×`) |
| **`plan --profile speed` (1024 wall)** | **LDLQ** | `56 bf16, 179 int8, 45 nvfp4` | **10.15 dB** | **4.25** | **17.41** | **0.7827** | **0.2118** | **0.65 s (`1.51×`)** | 0.68 s (`1.29×`) | — | 1.15 s (`1.71×`) |
| **`plan --profile speed` (1536 wall)** | **LDLQ** | `56 bf16, 14 int8, 210 nvfp4` | — | — | — | — | — | — | 0.71 s (`1.22×`) | — | **1.03 s (`1.91×`)** |
| **`plan --profile speed` (1024+1536)** | **LDLQ** | `56 bf16, 37 int8, 187 nvfp4` | 8.60 dB | 4.31 | 16.06 | 0.7271 | 0.2700 | 0.68 s (`1.42×`) | — | **1.49 s (`1.62×`)** | — |
| `all-nvfp4-ldlq` (uniform) | LDLQ | `280 nvfp4` | 8.19 dB | 2.59 | 15.60 | 0.7073 | 0.2857 | 0.73 s (`1.33×`) | 0.75 s (`1.16×`) | 1.45 s (`1.66×`) | 1.02 s (`1.94×`) |
| `all-int8-rtn` (uniform) | RTN | `280 int8` | 15.74 dB | 11.27 | 22.27 | 0.9206 | 0.0825 | 0.67 s (`1.45×`) | 0.68 s (`1.27×`) | 1.71 s (`1.41×`) | 1.27 s (`1.56×`) |
| **`plan --profile quality`** | **RTN** | `75 bf16, 205 int8` | **17.21 dB** | 9.46 | **23.68** | **0.9345** | **0.0685** | **0.64 s (`1.52×`)** | 0.65 s (`1.34×`) | 1.75 s (`1.37×`) | 1.30 s (`1.52×`) |
| **`plan --profile speed`** | **RTN** | `56 bf16, 211 int8, 13 nvfp4` | 11.35 dB | 3.69 | 18.56 | 0.8292 | 0.1780 | 0.66 s (`1.47×`) | — | **1.69 s (`1.43×`)** | — |

*AMD Radeon AI PRO R9700 (`ai-12`, ROCm 7.14, `nvfp4_fast_matmul=False`, pure RTN):*

| Model | Allocation (280 block layers) | Final SNR | `snr_min` | PSNR | SDPA 1024 | CK-attn 1024 | SDPA 1536 | CK-attn 1536 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `bf16` (ref) | `280 bf16` | ref | ref | ref | 2.66 s (`1.00×`) | 2.15 s (`1.00×`) | 7.69 s (`1.00×`) | 5.14 s (`1.00×`) |
| `all-int8` (uniform RTN) | `280 int8` | 16.57 dB | 10.10 | 22.85 | 2.25 s (`1.18×`) | 1.76 s (`1.22×`) | **6.88 s (`1.12×`)** | **4.33 s (`1.19×`)** |
| `all-w4a4` (uniform RTN) | `280 convrot_w4a4` | 5.08 dB | 2.09 | 13.46 | 2.36 s (`1.13×`) | 1.86 s (`1.16×`) | 7.21 s (`1.07×`) | 4.69 s (`1.10×`) |
| **`plan --profile speed --max-slowdown 0.0`** | `224 bf16, 28 int8, 28 w4a4` | 7.95 dB | 5.12 | 15.49 | **2.16 s (`1.23×`)** | **1.67 s (`1.29×`)** | 6.92 s (`1.11×`) | 4.37 s (`1.18×`) |
| **`plan --profile quality --max-slowdown 0.05`** | `231–233 bf16, 47–49 int8` | **18.40 dB** | **11.58** | **24.86** | **2.24 s (`1.19×`)** | **1.74 s (`1.23×`)** | 7.10 s (`1.08×`) | 4.51 s (`1.14×`) |

**Key findings from `main.py plan` validation:**
- **Pipelined wall-clock benchmarking** (`5` back-to-back batches per unique `(M, N, K)` shape) captures both GPU compute and Python/CUDA dispatch overhead: on RTX 5090 at `1024px`, it detects that `int8_tensorwise` (`0.087 ms`) beats `nvfp4` (`0.094 ms`) on `4096×2048→2048` attention layers (lifting `plan --profile speed` from `8.19 → 10.15 dB` SNR while cutting 1024px time `0.73 → 0.65 s`), whereas at `1536px` `nvfp4` (`0.104 ms`) beats `int8` (`0.188 ms`) by `1.8×` and reaches `1.49 s` (`1.62×` SDPA) / **`1.03 s` (`1.91×` `--attention ck`)**.
- **`--attention ck` amplifies GEMM speedups identically across both GPUs**: shrinking quadratic attention overhead (`-0.49 s` / `-2.55 s` on R9700, `-0.44 s` @ 1536px on RTX 5090) keeps the exact same optimal format ranking while raising E2E speedups to **`1.91×`** on RTX 5090 1536px (`1.03 s`, within `0.01 s` of `all-nvfp4`), **`1.29×`** on R9700 1024px (`1.67 s` for `plan speed`, `1.74 s` for `plan quality` — both faster than `all-int8` `1.76 s`), and **`1.18×`** on R9700 1536px (`4.37 s`).
- **Auto-planned `quality` beats hand-tuned & uniform INT8 on both GPUs**: `+0.47 dB` SNR / `+3.50 dB` `snr_min` over hand-tuned `anima-int8` on RTX 5090 (`0.64 vs 0.63 s` SDPA, tied `0.65 s` CK-attn); `+1.47 dB` (RTX 5090) and `+1.84 dB` / `+2.00 dB PSNR` (R9700, `2.24 vs 2.25 s` SDPA and `1.74 vs 1.76 s` CK-attn) over uniform `all-int8-rtn` with zero calibration.
- **Cross-vendor hardware safety**: R9700 automatically sets `nvfp4_fast_matmul=False`, promotes all 224 attention layers to lossless BF16 for free (`0.76×–0.84×` of all-INT8 GEMM), and cleanly uses `convrot_w4a4` on `mlp.layer1` when `--max-slowdown 0.0` (achieving `2.16 s` SDPA / `1.67 s` CK-attn, fastest of all tested formats on R9700 1024px) while protecting `mlp.layer1` in INT8 under `--max-slowdown 0.05`.

---

## 2026-12-30 — 3-Architecture Pipelined Format Microbenchmarks (Blackwell vs. Ampere vs. RDNA4), W4A4/W4A8 Parity & RTX 3090 Validation

Supersedes the single-sync `bench_formats.py` latency tables above with **pipelined batched measurements** (`tools/bench_formats.py --iters 11 --batch 8`, median of 11 batches of 8 back-to-back calls inside each CUDA/HIP event pair), adds `convrot_w4a4_i8` (`options.linear_dtype: int8`), and completes the RTX 3090 (Ampere, SM 8.6) hardware, PTQ, and E2E validation.

- **Why pipelined (`--batch 8`)**: single-call `torch.cuda.synchronize()` (`--batch 1`) drains the GPU queue after every iteration and injects `+0.5–0.7 ms` of host-launch bubbles into multi-kernel quantized linears on slower hosts (e.g., on RTX 3090 `anima_1536_attn` `int8_convrot` appeared to be `1.188 ms` single-sync vs. `0.589 ms` pipelined; on RTX 5090 `anima_1024_mlp_dn` `nvfp4` dropped `0.358 → 0.201 ms`).
- **Environments** (all run with the identical updated `tools/bench_formats.py` on `4ec6a81`):
  - **NVIDIA RTX 3090 (`AI-45`, Ampere `cap=(8, 6)`)**: `AMD Ryzen 7 5700X`, `125 GiB` RAM, `4× RTX 3090 24 GiB`, `PyTorch 2.16.0+cu132` (`CUDA 13.2`), `Triton 3.9.0`, ComfyUI `b1236404b`, `fast_matmul: nvfp4=False, mxfp8=False`.
  - **NVIDIA RTX 5090 (Blackwell `cap=(12, 0)`)**: `PyTorch 2.15.0+cu132` (`CUDA 13.2`), `fast_matmul: nvfp4=True, mxfp8=True`.
  - **AMD Radeon AI PRO R9700 (`AI-12`, RDNA4 `cap=(12, 0)`)**: `4× R9700 32 GiB`, `PyTorch 2.15.0+rocm10.2.0` (`HIP 7.17.26434`), `fast_matmul: nvfp4=False, mxfp8=False`.

### 1. Per-Layer Pipelined Latency Across All 13 Formats (`ms`, median of `11 × 8`)

#### A. NVIDIA RTX 3090 (`AI-45`, Ampere / CUDA 13.2 / `cuda` backend)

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

#### B. NVIDIA RTX 5090 (Blackwell / CUDA 13.2 / `cuda` backend)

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

#### C. AMD Radeon AI PRO R9700 (`AI-12`, RDNA4 / ROCm 10.2 / `hip` backend)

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

#### D. 3-GPU Weighted DiT Linear Step Totals (`ms/step`, speedup vs. BF16)

| Model workload | GPU | `bf16` | `fp8+ins` | `mxfp8` | `int8_rot` | `int8_pln` | `w6a8` | `w4a8` | `w4a4(i4)` | `w4a4(i8)` | `nvfp4` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `anima_1024_28blk` | **RTX 3090** | 139.8 (`1.00×`) | 188.4 (`0.74×`) | 297.9 (`0.47×`) | 96.7 (`1.45×`) | 103.5 (`1.35×`) | 99.7 (`1.40×`) | 103.8 (`1.35×`) | **68.7 (`2.04×`)** | 126.5 (`1.10×`) | 193.5 (`0.72×`) |
| `anima_1024_28blk` | **RTX 5090** | 70.3 (`1.00×`) | 37.9 (`1.86×`) | 40.5 (`1.74×`) | 34.5 (`2.04×`) | 32.6 (`2.16×`) | 36.8 (`1.91×`) | 39.8 (`1.77×`) | 41.2 (`1.71×`) | 41.2 (`1.71×`) | **28.6 (`2.46×`)** |
| `anima_1024_28blk` | **AMD R9700** | 113.2 (`1.00×`) | 106.3 (`1.06×`) | 421.0 (`0.27×`) | 121.2 (`0.93×`) | **101.3 (`1.12×`)** | 140.1 (`0.81×`) | 140.3 (`0.81×`) | 132.4 (`0.85×`) | 131.1 (`0.86×`) | 872.4 (`0.13×`) |
| `anima_1536_28blk` | **RTX 3090** | 323.8 (`1.00×`) | 396.5 (`0.82×`) | 561.4 (`0.58×`) | 235.8 (`1.37×`) | 231.5 (`1.40×`) | 237.6 (`1.36×`) | 234.3 (`1.38×`) | **141.1 (`2.29×`)** | 269.2 (`1.20×`) | 422.9 (`0.77×`) |
| `anima_1536_28blk` | **RTX 5090** | 151.9 (`1.00×`) | 76.1 (`2.00×`) | 78.2 (`1.94×`) | 75.6 (`2.01×`) | 72.6 (`2.09×`) | 77.6 (`1.96×`) | 77.4 (`1.96×`) | 95.0 (`1.60×`) | 94.7 (`1.60×`) | **44.5 (`3.41×`)** |
| `anima_1536_28blk` | **AMD R9700** | 271.2 (`1.00×`) | 239.7 (`1.13×`) | 889.6 (`0.30×`) | 260.6 (`1.04×`) | **223.4 (`1.21×`)** | 306.8 (`0.88×`) | 307.5 (`0.88×`) | 293.8 (`0.92×`) | 263.5 (`1.03×`) | 2138.8 (`0.13×`) |
| `moss_b1_42blk` | **RTX 3090** | 420.5 (`1.00×`) | 444.2 (`0.95×`) | 602.0 (`0.70×`) | 274.5 (`1.53×`) | 269.2 (`1.56×`) | 287.0 (`1.47×`) | 284.5 (`1.48×`) | **140.6 (`2.99×`)** | 277.9 (`1.51×`) | 473.4 (`0.89×`) |
| `moss_b1_42blk` | **RTX 5090** | 221.0 (`1.00×`) | 84.9 (`2.60×`) | 90.4 (`2.44×`) | 81.0 (`2.73×`) | 77.4 (`2.86×`) | 87.3 (`2.53×`) | 91.0 (`2.43×`) | 95.3 (`2.32×`) | 95.7 (`2.31×`) | **50.9 (`4.34×`)** |
| `moss_b1_42blk` | **AMD R9700** | 418.3 (`1.00×`) | 299.6 (`1.40×`) | 717.0 (`0.58×`) | 262.0 (`1.60×`) | 258.3 (`1.62×`) | 335.0 (`1.25×`) | 333.6 (`1.25×`) | **239.5 (`1.75×`)** | 272.2 (`1.54×`) | 1364.5 (`0.31×`) |
| `moss_cfg_42blk` | **RTX 3090** | 862.2 (`1.00×`) | 895.1 (`0.96×`) | 1075.8 (`0.80×`) | 611.8 (`1.41×`) | 577.2 (`1.49×`) | 605.8 (`1.42×`) | 596.0 (`1.45×`) | **313.6 (`2.75×`)** | 557.2 (`1.55×`) | 952.2 (`0.91×`) |
| `moss_cfg_42blk` | **RTX 5090** | 432.3 (`1.00×`) | 174.0 (`2.48×`) | 187.5 (`2.31×`) | 162.8 (`2.66×`) | 161.1 (`2.68×`) | 178.1 (`2.43×`) | 180.8 (`2.39×`) | 185.1 (`2.34×`) | 186.0 (`2.33×`) | **103.7 (`4.17×`)** |
| `moss_cfg_42blk` | **AMD R9700** | 841.6 (`1.00×`) | 606.4 (`1.39×`) | 1407.7 (`0.60×`) | 523.7 (`1.61×`) | 514.9 (`1.63×`) | 663.4 (`1.27×`) | 663.9 (`1.27×`) | **477.6 (`1.76×`)** | 534.2 (`1.57×`) | 2763.6 (`0.30×`) |

**Key 3-architecture takeaways:**
- **RTX 3090 (Ampere, SM 8.6)**: native INT4 Tensor Cores make `convrot_w4a4` (`linear_dtype: int4`) the fastest format on **every major DiT layer** (`2.04×–2.99×` vs. BF16, nearly 2× faster than INT8); only tiny `cross_kv` / `adaln_m1` favor BF16. All FP8/MXFP8/NVFP4 formats lack hardware MMA and fall back to dequantization (`0.47×–0.96×`). `int8_tensorwise`, `w6a8_int8`, and `asym_w4a8_int8` cluster tightly at `1.35×–1.53×`, while `convrot_w4a4` with `linear_dtype: int8` runs at `1.51×–1.55×` on MOSS (`1.10×–1.20×` on Anima).
- **AMD R9700 (RDNA4, ROCm 10.2)**: ROCm 10.2 cut BF16 `mlp_dn` latency in half vs. ROCm 7.14 (`2.779 → 1.254 ms`), making `anima_1024` uniform `int8_convrot` (`121.2 ms`) slower than BF16 (`113.2 ms`) and further raising the benefit of `main.py plan`'s free-speed BF16 promotion (`99.9 ms`, `1.13×`). On MOSS and large-K layers (`mlp_dn`, `moss_dn`), **`convrot_w4a4` with `linear_dtype: int8`** reaches `98%` of `int8_convrot` speed (`534.2 vs 523.7 ms`, `1.57×`) — **24% faster than `asym_w4a8_int8` (`663.9 ms`)** and **12–34% faster than `w4a4(i4)` on `K=8192` down-projections**.
- **RTX 5090 (Blackwell, SM 12.0)**: `nvfp4` reaches `2.46×–4.34×`, `int8_convrot` reaches `2.01×–2.73×`, and `convrot_w4a4` runs identically under `linear_dtype: int4` and `int8` (`41.2 vs 41.2 ms`, `185.1 vs 186.0 ms`) because Blackwell always uses the W4A8 INT8 fallback path.

### 2. 3-GPU `blocks.10` Fidelity Parity (`convrot_w4a4` `int4` vs `int8` via `comfy_quant`)

Evaluated on the **bit-identical** three `blocks.10` layers of `anima-turbo-v1.2b.safetensors` (`self_attn.q_proj` `4096×2048→2048`, `mlp.layer1` `4096×2048→8192`, `mlp.layer2` `4096×8192→2048`; captured step-1 1024×1024 BF16 activations, RTN quantization) across all 3 GPUs against FP32 `F.linear`:

| Format (RTN) | `bpw` | W SQNR | **RTX 5090** OutSNR / Cos / RelRMSE (`GPU µs`) | **RTX 3090** OutSNR / Cos / RelRMSE (`GPU µs`) | **AMD R9700** OutSNR / Cos / RelRMSE (`GPU µs`) |
|---|---:|---:|---|---|---|
| `bf16` *(ref)* | 16.00 | ∞ | `55.68 dB` / `0.999999` / `0.16%` (`1578 µs`) | `55.68 dB` / `0.999999` / `0.16%` (`3151 µs`) | `55.68 dB` / `0.999999` / `0.16%` (`2810 µs`) |
| `int8_tensorwise` *(row+convrot)* | 8.01 | `40.50 dB`† | `41.42 dB` / `0.999964` / `0.85%` (`654 µs`) | `41.42 dB` / `0.999964` / `0.85%` (`1971 µs`) | `42.23 dB` / `0.999970` / `0.78%` (`2180 µs`) |
| `int8_tensorwise` *(row, plain)* | 8.01 | `38.89 dB`† | `31.72 dB` / `0.999503` / `2.87%` (`628 µs`) | `31.72 dB` / `0.999503` / `2.87%` (`1907 µs`) | `31.82 dB` / `0.999506` / `2.85%` (`2010 µs`) |
| `w6a8_int8` | 6.51 | `33.63 dB` | `36.91 dB` / `0.999898` / `1.43%` (`705 µs`) | `36.91 dB` / `0.999898` / `1.43%` (`2011 µs`) | `37.04 dB` / `0.999901` / `1.41%` (`2719 µs`) |
| `mxfp8` | 8.25 | `31.47 dB` | `33.20 dB` / `0.999758` / `2.20%` (`706 µs`) | `33.20 dB` / `0.999758` / `2.20%` (`5582 µs`) | `33.20 dB` / `0.999758` / `2.20%` (`8681 µs`) |
| `float8_e4m3fn` (`scale: amax`) | 8.00 | `31.52 dB` | `33.18 dB` / `0.999756` / `2.20%` (`721 µs`) | `33.18 dB` / `0.999756` / `2.20%` (`3778 µs`) | `33.18 dB` / `0.999756` / `2.20%` (`2293 µs`) |
| `w5a8_int8` | 5.51 | `27.85 dB` | `31.72 dB` / `0.999663` / `2.60%` (`704 µs`) | `31.72 dB` / `0.999663` / `2.60%` (`2087 µs`) | `31.76 dB` / `0.999666` / `2.58%` (`2924 µs`) |
| `asym_w4a8_int8` | 4.51 | `22.72 dB` | `26.71 dB` / `0.998934` / `4.63%` (`705 µs`) | `26.71 dB` / `0.998934` / `4.63%` (`2102 µs`) | `26.72 dB` / `0.998937` / `4.62%` (`2798 µs`) |
| `nvfp4` *(4/6 + sweep + `input_scale`)* | 4.50 | `21.79 dB` | `22.70 dB` / `0.997298` / `7.35%` (`519 µs`) | `22.69 dB` / `0.997296` / `7.35%` (`3973 µs`) | `22.69 dB` / `0.997296` / `7.35%` (`18207 µs`) |
| **`convrot_w4a4`** *(`mse`, `linear_dtype: int8`)* | 4.01 | `19.28 dB` | **`22.60 dB`** / `0.997133` / `7.50%` (`741 µs`) | **`22.60 dB`** / `0.997133` / `7.50%` (`2358 µs`) | **`22.61 dB`** / `0.997136` / `7.50%` (`2507 µs`) |
| **`convrot_w4a4`** *(`mse`, `linear_dtype: int4`)* | 4.01 | `19.28 dB` | `22.60 dB` *(W4A8 fallback)* (`741 µs`) | **`18.40 dB`** / `0.992572` / `12.10%` (`1173 µs`) | **`18.40 dB`** / `0.992582` / `12.09%` (`2603 µs`) |
| `convrot_w4a4` *(`amax`, `linear_dtype: int8`)* | 4.01 | `16.20 dB` | `20.34 dB` / `0.995319` / `9.66%` (`736 µs`) | `20.34 dB` / `0.995319` / `9.66%` (`2292 µs`) | `20.37 dB` / `0.995357` / `9.63%` (`2428 µs`) |
| `convrot_w4a4` *(`amax`, `linear_dtype: int4`)* | 4.01 | `16.20 dB` | `20.34 dB` *(W4A8 fallback)* (`738 µs`) | `17.33 dB` / `0.990717` / `13.65%` (`1267 µs`) | `17.34 dB` / `0.990762` / `13.64%` (`2584 µs`) |
| `w3a8_int8` | 3.51 | `16.53 dB` | `20.54 dB` / `0.995644` / `9.40%` (`737 µs`) | `20.54 dB` / `0.995644` / `9.40%` (`2139 µs`) | `20.55 dB` / `0.995647` / `9.40%` (`2883 µs`) |

† On AMD R9700 HIP, `quantize_int8_convrot_weight` uses BF16-rounded intermediate rotated rows (`41.07 dB` / `39.27 dB` W SQNR vs. CUDA `40.50 dB` / `38.89 dB`).

- **Parity confirmed**: passing `linear_dtype: "int8"` via `comfy_quant` reproduces Blackwell's W4A8 accuracy **bit-for-bit on RTX 3090** (`22.60 vs 22.60 dB` `mse`, `20.34 vs 20.34 dB` `amax`) and **within `0.01–0.03 dB` on AMD R9700** (`22.61 dB` `mse`, `20.37 dB` `amax`).
- **True W4A4 cost**: native INT4 activations (`linear_dtype: "int4"`) match identically between RTX 3090 and AMD R9700 (`18.40 dB` `mse`, `17.33–17.34 dB` `amax`), costing **`-4.20 dB`** (`scale: mse`, Rel RMSE `7.50% → 12.10%`) / **`-3.01 dB`** (`scale: amax`, `9.66% → 13.65%`) vs. W4A8.

### 3. RTX 3090 (SM 8.6) PTQ Compatibility, `main.py plan`, & Anima E2E Validation

- **SM 8.6 PTQ matrix (`15/15` passed)**: `triton_fp8_supported(cuda:0) == False` cleanly skips Triton `tl.float8e4nv` kernels and falls back to PyTorch for `float8_e4m3fn` (`ldlq`/`gptq`), `float8_e5m2` (`ldlq`), and `mxfp8` (`ldlq`) with zero compilation crashes; `asym_w4a8_int8` (`ldlq`/`gptq`), `w6a8`/`w5a8`/`w3a8`, `nvfp4` (`ldlq`/`rtn`), `int8_tensorwise`, and `convrot_w4a4` (`int4`/`int8`) all pass cleanly.
- **`main.py plan` (`anima-turbo-v1.0.safetensors`, `--profile both --max-slowdown 0.05`, RTN)**:
  - `1024px`: `27.2 s` (`6.15 GiB` VRAM) → `quality`: `84 bf16, 196 int8` (`1.42×` GEMM); `speed`: `56 bf16, 26 int8, 198 convrot_w4a4` (`1.96×` GEMM, auto-detects `convrot_w4a4_int4_act=True` and scores 4-bit activation error).
  - `1536px`: `26.8 s` (`6.15 GiB` VRAM) → `quality`: `107 bf16, 173 int8` (`1.35×` GEMM); `speed`: `57 bf16, 20 int8, 203 convrot_w4a4` (`1.92×` GEMM).
- **E2E ComfyUI Speed (`time-inference`, median of 3, 8 steps, `cfg=1.0`) & 8-sample `compare --gpus 2,3` (`anima-turbo-v1.0`, RTN)**:

| Model (RTN, `anima-turbo-v1.0`) | 1024 SDPA | 1024 CK | 1536 SDPA | 1536 CK | 8-sample Final SNR / PSNR / MS-SSIM |
|---|---:|---:|---:|---:|---|
| `bf16` (ref) | 1.96 s (`1.00×`) | 1.90 s (`1.00×`) | 5.06 s (`1.00×`) | 4.70 s (`1.00×`) | ref |
| `all_int8` (`280 int8`) | 1.60 s (`1.23×`) | 1.55 s (`1.22×`) | 4.23 s (`1.19×`) | 3.93 s (`1.19×`) | `15.68 dB` / `22.12` / `0.9103` |
| `plan quality` (`84 bf16, 196 int8`) | 1.64 s (`1.19×`) | 1.59 s (`1.19×`) | 4.38 s (`1.16×`) | 4.05 s (`1.16×`) | `15.59 dB` / `22.08` / `0.8945` |
| `plan speed` (`56 bf16, 26 int8, 198 w4a4`) | **1.32 s (`1.48×`)** | **1.27 s (`1.49×`)** | **3.69 s (`1.37×`)** | **3.29 s (`1.43×`)** | `4.64 dB` / `13.31` / `0.5145` |
| `all_w4a4` (`280 w4a4`, `linear_dtype: int4`) | **1.28 s (`1.53×`)** | **1.21 s (`1.57×`)** | **3.60 s (`1.41×`)** | **3.18 s (`1.48×`)** | `4.46 dB` / `13.16` / `0.5034` (`var_rat 0.67`) |
| `all_w4a4_i8` (`280 w4a4`, `linear_dtype: int8`) | 1.78 s (`1.10×`) | 1.71 s (`1.11×`) | 4.66 s (`1.09×`) | 4.27 s (`1.10×`) | `4.50 dB` / `12.93` / `0.5142` (`var_rat 0.86`) |


