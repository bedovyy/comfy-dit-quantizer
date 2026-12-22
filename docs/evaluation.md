# Reading quality metrics

Mean latent SNR alone is a noisy way to judge a quantized diffusion checkpoint:
one high-SNR prompt (e.g. 27 dB vs 16 dB, both visually near-identical) or one
chaotic trajectory flip can swing a 16-sample arithmetic mean by a full dB.
`tools/compare_latents.py --pixels final` and `quantize.py --metrics summary`
report several complementary metrics so you can separate real visual gains from
single-prompt noise.

## Running an evaluation

Always pass **RTN as the first quantized checkpoint** right after the reference
model: `compare_latents.py` uses that first quantized entry as the baseline for
its `paired head-to-head` table.

```bash
python tools/compare_latents.py \
    orig.safetensors rtn.safetensors ldlq.safetensors gptq.safetensors \
    --comfyui "$COMFYUI_PATH" \
    --input eval16.json \
    --pixels final \
    --json eval16_res.json
```

Use `--pixels final` (not `none`) whenever a VAE is available: latent numbers
alone can disagree with decoded image quality, and the final denoising step is
what decides the image (the trajectory mean mixes in early 60+ dB steps and is
only kept for comparison with older logs).

## Reading order (what to check first)

1. **Perceptual pixel metrics (`lpips`, `dists`, `ms_ssim`)** — closest to human
   visual judgment.
   - `lpips` (↓) measures deep perceptual distance (AlexNet features).
   - `dists` (↓) is sensitive to texture and fine-structure drift (blurring,
     painterly softening, ringing).
   - `ms_ssim` (↑) measures multi-scale structural fidelity.
2. **Tail / worst-case stability (`snr_p10`, `snr_min`, `lpips_max`, `dists_max`, `ms_min`)**
   — catches prompts where a checkpoint collapses even though its mean looks fine.
   - Example (`flux-2-klein-4b`, 16 samples): `flux2_rtn` averaged `12.52 dB` SNR,
     but its worst sample dropped to `snr_min = 3.26 dB` (`lpips_max = 0.1784`,
     `ms_min = 0.7703`). Sequential GPTQ rescued that tail to `snr_min = 11.23 dB`
     (`lpips_max = 0.0595`, `ms_min = 0.9500`).
3. **Paired head-to-head vs RTN (`wins/n`, mean delta)** — counts how many
   identical prompts a candidate beat RTN on (`snr`, `lpips`, `dists`, `ms_ssim`).
   - If a candidate wins only 8/16 prompts despite a higher mean SNR, the mean is
     being carried by one or two outliers rather than a consistent improvement.
   - Conversely, a consistent 12–14/16 win rate across `lpips`, `dists`, and
     `ms_ssim` is strong evidence even when mean SNR moves modestly.
4. **Latent fidelity & variance preservation (`snr_db`, `cos`, `var_ratio`)** —
   secondary check in latent space.
   - `var_ratio` (`var(quant) / var(orig)`) should stay close to **1.00**
     (`0.99–1.01`). Drift below `0.98` indicates contrast/saturation loss; drift
     above `1.02` indicates oversharpening or noise amplification.
5. **Build-time weight metrics (`quantize.py --metrics summary`)** — fast sanity
   check, **not** a substitute for rendered evaluation.
   - Look at `mean_w_err` / `max_w_err` (`‖(W − Ŵ)X‖ / ‖WX‖`, shown for
     calibrated runs): this is the actual Hessian-weighted objective GPTQ/LDLQ
     minimize.
   - **Do not compare RTN vs GPTQ/LDLQ by unweighted `mean_sqnr`:** RTN almost
     always has *higher* unweighted `mean_sqnr` (~40.5 dB vs ~38.5 dB) because
     GPTQ/LDLQ deliberately trade unweighted weight error on low-energy input
     directions to cut activation-weighted output error (`w_err`).

## Metric reference

| stage | metric | better | practical guide (int8 vs FP ref, 1024 px) | what it catches |
|---|---|---:|---|---|
| Pixel (perceptual) | `lpips` | lower (↓) | `< 0.05` nearly identical · `0.05–0.12` minor shifts · `> 0.20` clearly different | Overall perceptual difference |
| Pixel (perceptual) | `dists` | lower (↓) | `< 0.02` nearly identical · `0.02–0.05` subtle texture change · `> 0.08` visible texture loss | Fine texture / detail degradation |
| Pixel (structural) | `ms_ssim` | higher (↑) | `> 0.95` very close · `0.88–0.95` solid · `< 0.80` noticeable layout/detail drift | Multi-scale composition & edge match |
| Pixel (structural) | `psnr` / `ssim` | higher (↑) | `psnr > 25 dB` / `ssim > 0.93` very close | Pixel-level L2 & local luminance/contrast |
| Pixel (tail) | `lpips_max` / `dists_max` / `ms_min` | ↓ / ↓ / ↑ | Watch for big spikes vs the mean (e.g. `lpips_max > 2× lpips`) | Single-prompt visual breakdown |
| Latent (headline) | `snr_db` | higher (↑) | `> 15 dB` strong · `10–15 dB` usable (check pixels) · `< 8 dB` divergent | Overall final-latent signal-to-noise |
| Latent (tail) | `snr_p10` / `snr_min` | higher (↑) | Keep `snr_p10 > 10 dB`, `snr_min > 8 dB` where possible | Worst 10% / worst single-prompt collapse |
| Latent (shape) | `cos` / `var_ratio` | ↑ (→1) / →1.00 | `cos > 0.97`, `var_ratio ∈ [0.99, 1.01]` | Directional alignment & contrast preservation |
| Head-to-head | `wins/n` (`pairwise`) | higher (↑) | `≥ 12/16` clear win · `7–9/16` statistical tie | Whether gains hold across prompts or just outliers |
| Build-time | `mean_w_err` / `max_w_err` | lower (↓) | `< 0.5%` strong at int8; compare only across builds using the same Hessian | Layer output error on calibration activations |
| Build-time | `mean_sqnr` / `min_cos` | higher (↑) | Use for format/RTN sanity or FP32 vs BF16 check (`auto` vs `bf16`) | Broken scales, NaNs, precision truncation |

## Common pitfalls

- **Small-sample noise**: per-prompt paired SNR spread is roughly `3 dB`. On 16
  samples, differences smaller than ~`1.5–2 dB` in mean SNR alone can flip across
  runs unless backed by paired win-rates and perceptual metrics (`LPIPS`/`DISTS`).
  Use 16–32 held-out prompts (never overlapping with the calibration prompts —
  pass `--calib-prompts` to check for leaks).
- **Calibration domain mismatch**: if a model is calibrated on a narrow prompt
  style (for example, 8 natural-language prompts on a wide `K=16384` model like
  `krea2-turbo`), in-domain natural-language prompts improve sharply (+1.35 dB,
  7/8 LPIPS wins) while out-of-domain tag prompts can regress (-1.51 dB).
  Inspect per-sample rows in the JSON when your eval set mixes prompt styles, and
  calibrate with 16–32 diverse prompts matching your target usage.
- **Trajectory mean vs final step**: always compare models on the `final step`
  table. Trajectory means average early denoising steps where all models agree at
  60+ dB and compress real differences.

See [spec_docs/benchmarks.md](../spec_docs/benchmarks.md) (`2026-12-22` section)
for real-model examples across `anima-turbo-v1.2b`, `flux-2-klein-4b`, and
`krea2-turbo`.
