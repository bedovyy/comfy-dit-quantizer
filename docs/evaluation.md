# Reading quality metrics

Mean latent SNR alone is a noisy way to judge a quantized diffusion checkpoint:
one high-SNR prompt (e.g. 27 dB vs 16 dB, both visually near-identical) or one
chaotic trajectory flip can swing a 16-sample arithmetic mean by a full dB.
`main.py compare --pixels final` and `main.py quantize --metrics summary`
report several complementary metrics so you can separate real visual gains from
single-prompt noise.

## Running an evaluation

Always pass **RTN as the first quantized checkpoint** right after the reference
model: `compare_latents.py` uses that first quantized entry as the baseline for
its `paired head-to-head` table.

```bash
python main.py compare \
    orig.safetensors rtn.safetensors ldlq.safetensors gptq.safetensors \
    --comfyui "$COMFYUI_PATH" \
    --input samples/dit-natural-64.json \
    --clip qwen_3_4b.safetensors --clip-type flux2 --vae flux2-vae.safetensors \
    --max-samples 12 --sample-order sequential \
    --pixels final \
    --cache-dir output/compare_cache \
    --images cache \
    --json output/results/eval_res.json
```

Sample presets under `samples/` are model-agnostic (they omit `clip` and `vae`). Pass
`--clip` / `--clip-type` / `--vae` at run time — or omit them when comparing quantized
checkpoints built by this tool, whose embedded `ditquant` metadata supplies the encoder
and VAE automatically. The JSON output also records per-model file size (`size_bytes`)
and GPU-synchronized per-sample timing (`timing`, including steady-state mean/median
`s/img` and `it/s` excluding the first warmup sample).

Use `--pixels final` (not `none`) whenever a VAE is available: latent numbers
alone can disagree with decoded image quality, and the final denoising step is
what decides the image (the trajectory mean mixes in early 60+ dB steps and is
only kept for comparison with older logs).

### Shared Compare Cache (`--cache-dir`)

Passing `--cache-dir output/compare_cache` (enabled automatically by the WebUI,
configurable via `--compare-cache-dir`) caches each model's final-step `fp32`
latents (`~1 MiB` per 1024 px sample), decoded PNGs, and per-sample timings
under `<cache_dir>/<model_sha16>/`:

- **Content-addressed keys**: checkpoints are keyed by their 16-hex SHA-256
  (`file_sha16`), samples by a canonical hash of prompt + sampling parameters +
  CLIP identity, and PNGs additionally by VAE ID — overwriting a checkpoint or
  changing a prompt never serves stale data, while swapping only the VAE still
  reuses cached latents.
- **Fast re-runs**: models that already have all requested samples cached skip
  diffusion sampling completely (and restore their recorded steady-state
  speed). When all required PNGs are also cached, the VAE is never loaded.
- **No duplicate `.images/` folders**: pass `--images cache` with `--cache-dir`
  to store shared PNGs directly inside `<cache_dir>/<model_sha16>/images/` and
  reference them from the result JSON (`images_storage: "cache"`, `cache_refs`).
- **Fresh re-measurement**: pass `--no-cache` to bypass reading cached latents
  and PNGs when you want a fresh timing run (fresh results still update the
  cache).
- **Safe cleanup**: the WebUI tracks logical reference counts across
  `output/results/*.json` — deleting a run defaults to **Keep Cache** (with an
  optional remembered checkbox to also remove newly unreferenced files), and
  the top-bar **Compare Cache** manager lets you inspect or prune unused files
  at any time without breaking remaining saved runs.

When `--images DIR` is given an explicit directory instead of `cache`,
`--images-steps` defaults to `auto` (final step only unless `--pixels all` is
requested; pass `--images-steps all` for intermediate steps). PNGs are converted
to `uint8` on GPU and compressed asynchronously on background threads.

## Reading order (what to check first)

1. **Perceptual pixel metrics (`lpips`, `dists`, `patch_lp`, `ms_ssim`)** — closest
   to human visual judgment.
   - `lpips` (↓) measures global perceptual distance (AlexNet features).
   - `dists` (↓) is sensitive to texture and fine-structure drift (blurring,
     painterly softening, ringing).
   - `patch_lp` (`px_lpips_patch`, ↓) takes the worst `1/4 × 1/4` local patch
     (`256×256` on a 1024 px image) from the same AlexNet feature map at
     `< 0.1 ms` overhead. It catches localized face, eye, hand, or text collapse
     that global mean `lpips` averages away.
   - `ms_ssim` (↑) measures multi-scale structural fidelity.
   - Redundant columns (`px_ssim`, `px_cos`) remain in `--json` output for
     compatibility but are omitted from stdout to keep the table readable.
2. **Tail / worst-case stability (`snr_p10`, `snr_min`, `lpips_max`, `dists_max`, `ms_min`)**
   — catches prompts where a checkpoint collapses even though its mean looks fine.
   - Example (`flux-2-klein-4b`, 16 samples): `flux2_rtn` averaged `12.52 dB` SNR,
     but its worst sample dropped to `snr_min = 3.26 dB` (`lpips_max = 0.1784`,
     `ms_min = 0.7703`). Sequential GPTQ rescued that tail to `snr_min = 11.23 dB`
     (`lpips_max = 0.0595`, `ms_min = 0.9500`).
3. **Paired head-to-head vs RTN (`wins/n`, mean delta)** — counts how many
   identical prompts a candidate beat RTN on (`snr`, `lpips`, `patch`, `dists`, `ms_ssim`).
   - If a candidate wins only 8/16 prompts despite a higher mean SNR, the mean is
     being carried by one or two outliers rather than a consistent improvement.
   - Conversely, a consistent 12–14/16 win rate across `lpips`, `dists`, and
     `ms_ssim` is strong evidence even when mean SNR moves modestly.
4. **Latent fidelity & variance preservation (`snr_db`, `cos`, `var_ratio`)** —
   secondary check in latent space.
   - `var_ratio` (`var(quant) / var(orig)`) should stay close to **1.00**
     (`0.99–1.01`). Drift below `0.98` indicates contrast/saturation loss; drift
     above `1.02` indicates oversharpening or noise amplification.
5. **Build-time weight metrics (`main.py quantize --metrics summary`)** — fast sanity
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
| Pixel (local) | `patch_lp` | lower (↓) | Watch spikes relative to `lpips` (`> 0.35` indicates visible local region shift) | Localized face / hand / text collapse |
| Pixel (structural) | `ms_ssim` | higher (↑) | `> 0.95` very close · `0.88–0.95` solid · `< 0.80` noticeable layout/detail drift | Multi-scale composition & edge match |
| Pixel (structural) | `psnr` | higher (↑) | `psnr > 25 dB` very close (`ssim`/`cos` also saved in JSON) | Pixel-level L2 fidelity |
| Pixel (tail) | `lpips_max` / `dists_max` / `ms_min` | ↓ / ↓ / ↑ | Watch for big spikes vs the mean (e.g. `lpips_max > 2× lpips`) | Single-prompt visual breakdown |
| Latent (headline) | `snr_db` | higher (↑) | `> 15 dB` strong · `10–15 dB` usable (check pixels) · `< 8 dB` divergent | Overall final-latent signal-to-noise |
| Latent (tail) | `snr_p10` / `snr_min` | higher (↑) | Keep `snr_p10 > 10 dB`, `snr_min > 8 dB` where possible | Worst 10% / worst single-prompt collapse |
| Latent (shape) | `cos` / `var_ratio` | ↑ (→1) / →1.00 | `cos > 0.97`, `var_ratio ∈ [0.99, 1.01]` | Directional alignment & contrast preservation |
| Head-to-head | `wins/n` (`pairwise`) | higher (↑) | `≥ 12/16` clear win · `7–9/16` statistical tie | Whether gains hold across prompts or just outliers |
| Build-time | `mean_w_err` / `max_w_err` | lower (↓) | `< 0.5%` strong at int8; compare only across builds using the same Hessian | Layer output error on calibration activations |
| Build-time | `mean_sqnr` / `min_cos` | higher (↑) | Use for format/RTN sanity or FP32 vs BF16 check (`auto` vs `bf16`) | Broken scales, NaNs, precision truncation |

## Visual triage & offline tools

Instead of opening every saved PNG by hand, use `tools/contact_sheet.py` to
triage only the worst samples side-by-side with the reference and an amplified
`5× |orig − quant|` residual heatmap:

```bash
# Auto-pick the 4 worst prompts by worst-patch LPIPS, with reference + 5x diff heatmap
python tools/contact_sheet.py \
    --json eval16_res.json --images eval16_images/ \
    --worst 4 --sort-by patch_lpips --diff \
    --out eval16_worst4.png
```

- `--sort-by` accepts `auto` (`lpips`, falling back to `snr`), `lpips`,
  `patch_lpips`, `dists`, `ms_ssim`, or `snr`.
- Each tile header stamps `SNR | LP | P (patch) | DI`, and `--worst` includes
  the reference column automatically (pass `--no-reference` to hide it).
- `contact_sheet.py` works with JSON from either `compare_latents.py` or
  `compare_images.py`.

For offline scoring without re-running diffusion sampling:

```bash
# Re-score an existing --images directory on GPU (PSNR, MS-SSIM, LPIPS, patch_lp, DISTS + paired win-rates)
python tools/compare_images.py eval16_images/ --at final --json img_res.json

# T1 weight/Hessian-space comparison across multiple checkpoints (reuses canonical H on GPU, supports AWQ pre_quant_scale)
python tools/compare_weights.py orig.safetensors hessians/<bundle>.safetensors ckpt1.safetensors ckpt2.safetensors --worst 5 --json weights_res.json
```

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
