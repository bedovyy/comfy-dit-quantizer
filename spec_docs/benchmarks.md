# Benchmarks

Every number here is meant to be reproducible: the commit that produced it, the
prompt files (with hashes), the eval spec, the config, the command line, the
raw metric JSON and the per-block stage log are in this repository
(`benchmarks/data/`, `benchmarks/results/`, `benchmarks/configs/`). The model
checkpoints and ComfyUI are not — they live on the test machine.

These numbers measure fidelity to the FP model's own output (latent SNR and
pixel PSNR/SSIM/LPIPS against the unquantized model on the same 16 samples),
not aesthetic quality or text alignment. 16 samples, one run per arm: no
confidence intervals, no repeat runs, no paired test.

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
ditquant --dump-resolved-config <config> <model> <out>   # what actually ran
ditquant <config> <model> <out>                            # build
tools/compare_latents.py <fp model> <out> --input <eval json> --pixels final --json <metrics json>
```

Record for each row: commit id, config path, model file (name + sha256_16 from
the checkpoint metadata), calibration prompts file + sha256, eval spec + sha256,
and the metric json. The checkpoint's `__metadata__["ditquant"]` records mode,
per_block, damp, block, carry, trust and alpha, so a row can be checked against
the file it came from.

## Results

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

### Cheap calibration: global at steps 4, cumulative 8/16/32 prompts (2026-12-20)

Model `anima-turbo-v1.2b.safetensors` (sha256_16 `15e47432107d9786`); eval
`anima-eval32.json` (32 samples, 8 steps, cfg 1.0, 1024 px, `--pixels final`).
Calibration: `mode: global`, `cfg: 1.0`, `steps: 4` (half the native 8),
1024 px, clip `qwen_3_06b_base.safetensors` (`qwen_image`), prompts = the first
8 / 16 / 32 of the shipped 64-prompt default set, cumulative `fp32` bundle in
`--hessian-dir` (8 → 16 → 32 samples only the new prompts: 8 prompts x 4 steps
≈ 25–40 s per extension including the bundle rewrite; 32 prompts ≈ 1.5–2.5 min
in total). Selection: catch-all `int8_tensorwise` (280 layers) or
`nvfp4`; damp 0.01, block 128, carry on, trust on, alpha 1.0, `actorder` off
unless marked. Also measured: a steps=8 (native) control on the first 8/16
prompts, and a sequential `per_block: 1`, steps=4 pair.
Raw metric JSONs: `benchmarks/results/cheap-*.json`; builds, logs and the
per-layer metric JSONs are in `/ai/ditquant/cheap/` on the test machine.

int8_tensorwise, global, steps=4 — latent SNR / px_psnr / ssim / lpips:

| arm | 8 prompts | 16 prompts | 32 prompts |
|---|---|---|---|
| RTN | 14.71 / 20.62 / 0.8716 / 0.1083 | (same) | (same) |
| GPTQ | 15.87 / 21.65 / 0.8835 / 0.0979 | 16.12 / 21.99 / 0.8909 / 0.0911 | 16.41 / 22.04 / 0.8929 / 0.0882 |
| LDLQ | 15.75 / 21.64 / 0.8835 / 0.0974 | 15.55 / 21.42 / 0.8821 / 0.0982 | 16.44 / 22.08 / 0.8977 / 0.0816 |
| LDLQ + actorder | 15.34 / 21.14 / 0.8784 / 0.1009 | 15.54 / 21.42 / 0.8766 / 0.1053 | 16.43 / 22.14 / 0.8927 / 0.0877 |

Steps=8 control (native steps), same eval, int8_tensorwise:

| arm | 8 prompts | 16 prompts |
|---|---|---|
| GPTQ | 15.80 / 21.43 / 0.8828 / 0.0977 | 16.67 / 22.30 / 0.8936 / 0.0860 |
| LDLQ | 16.99 / 22.55 / 0.8971 / 0.0813 | 15.89 / 21.73 / 0.8848 / 0.0946 |

Sequential, `per_block: 1`, steps=4, int8_tensorwise (28 block passes x 1
prompt x 4 steps ≈ the NFE of 28 prompts):

| arm | SNR / px_psnr / ssim / lpips |
|---|---|
| GPTQ | 15.81 / 21.72 / 0.8849 / 0.0954 |
| LDLQ | 15.93 / 21.73 / 0.8767 / 0.1011 |

nvfp4, global steps=4 (after the frozen-block-scale fix):

| arm | SNR / px_psnr / ssim / lpips |
|---|---|
| RTN | 6.85 / 13.98 / 0.6654 / 0.3578 |
| LDLQ, 16p | 7.32 / 14.36 / 0.6820 / 0.3347 |
| LDLQ, 32p | 8.25 / 15.15 / 0.7100 / 0.2935 |
| LDLQ + actorder, 32p | 7.88 / 14.82 / 0.7007 / 0.3069 |

Build cost (wall seconds on the 5090, one run each; a few ran next to an eval,
so they are upper bounds):

| build | seconds | what it did |
|---|---|---|
| int8 RTN / nvfp4 RTN | 7 / 8 | quantize only |
| int8 global 8p (steps 4) | 133 | calibrate 8 prompts + quantize |
| int8 global 16p (steps 4) | 141 | extend cumulative 8 → 16 + quantize |
| int8 global 32p (steps 4) | 172 | extend cumulative 16 → 32 + quantize |
| int8 global, cumulative reuse (16p/32p, any algorithm) | 93–135 | quantize only |
| int8 global 8p (steps 8) | 166 | calibrate 8 prompts at 8 steps + quantize |
| int8 global 16p (steps 8, extend) | 197 | extend cumulative 8 → 16 at 8 steps + quantize |
| int8 sequential `per_block: 1`, steps 4 | 122 (GPTQ) / 104 (LDLQ) | 28 block passes |
| nvfp4 LDLQ 32p / 16p | 274 / 314 | quantize only / 16p exact bundle; ran next to an eval |
| eval (32 samples x 8 steps + pixels) | ~12 min for 4 models, ~33 min for 11 | sampling ~0.7 s/sample; pixel decode dominates |

What it says:

1. **Cheap global wins at every size.** Even 8 prompts at steps 4 is +1.0–1.2 dB
   over RTN (15.75–15.87 vs 14.71); 32 prompts is +1.7 dB (16.41–16.44),
   matching the 64-prompt, 8-step global arm (16.17, `04-ptq.md`) and above
   the sequential 8-step baseline (15.46). Cost: 32 prompts x 4 steps ≈ 1.5–2.5 min
   of sampling plus one quantize pass (~2 min); the cumulative bundle is then reused by
   every algorithm, format and option without sampling again.
2. **LDLQ `actorder` does not help end to end.** 8 prompts 15.34 vs 15.75 dB
   (worse), 16 and 32 prompts within 0.02 dB. The permutation direction bug is
   fixed, the option stays off, and the old 16.15 vs 16.57 row is invalid (it
   was measured reversed).
3. **nvfp4's fixed block scales carry to images.** LDLQ beats RTN by +1.4 dB
   (8.25 vs 6.85) at 32 prompts; the matrix H-rel improvement (8.93% vs 9.51%,
   `08`) shows up end to end. It still trails int8 by ~8 dB.
4. **Sequential `per_block: 1` at steps 4 is below the cheap global arms**
   (15.81 / 15.93 vs 16.12–16.44 at 16–32 prompts) at similar NFE, and every
   build pays its own sampling pass. The cheap recipe is `mode: global`,
   `steps: 4`, 16–32 prompts with a cumulative fp32 bundle.
5. **Steps 8 vs steps 4 is within noise** (16p: 16.67 / 15.89 vs 16.12 / 15.55;
   8p: 15.80 / 16.99 vs 15.87 / 15.75) on one 32-sample run per arm; steps 4
   halves the calibration cost.
6. Caveats: one run per arm, 32 eval samples, no confidence interval. Arm-to-arm
   spread is about ±0.5 dB; only the RTN gap (~+1 dB) is larger than that.

During these runs `hessian.pack/unpack` intermittently raised
`IndexError: index … out of bounds` on the 8192² layers (torch 2.15): indexing
with a (8192, 8192) bool mask occasionally produced garbage indices. The mask
was replaced with a flat int64 `tril_indices` index (256 MB cached per k,
`maxsize=4`); `tests/test_hessian.py` passes and a 280-layer bundle unpacks
cleanly.
