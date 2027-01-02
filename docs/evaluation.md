# Reading quality metrics

Mean latent SNR alone is noisy: one high-SNR prompt or one chaotic trajectory flip can swing a 16-sample average by a full dB. `python main.py compare --pixels final` combines perceptual pixel metrics, tail stability, and paired head-to-head win-rates so you can judge checkpoints reliably.

## Running an evaluation

Pass **RTN as the first quantized checkpoint** right after the reference model — the paired head-to-head table compares every later model against that first quantized entry.

```bash
python main.py compare \
    orig.safetensors rtn.safetensors ldlq.safetensors gptq.safetensors \
    --comfyui "$COMFYUI_PATH" \
    --input samples/default-64.json \
    --clip qwen_3_4b.safetensors --clip-type flux2 --vae flux2-vae.safetensors \
    --max-samples 16 --sample-order sequential \
    --pixels final \
    --cache-dir output/compare_cache \
    --images cache \
    --json output/results/eval_res.json
```

Sample presets under `samples/` are model-agnostic (no `clip`/`vae`). Repeat `--input FILE` to evaluate across multiple sample specs in one run (`--max-samples` distributes evenly across specs and outputs per-domain subtotals); checkpoints with identical basenames in different directories are automatically disambiguated as `<parent>/<filename>`. Pass `--clip`, `--clip-type`, and `--vae` (plus `--audio-vae` for joint audio-video models such as MiniMax H3) on the command line — or omit them when comparing checkpoints built by this tool, whose metadata provides them automatically. Use `--steps`, `--cfg`, `--width`, `--height` (or `--size`), or multi-bucket `--resolution 1024,1536 --aspect-ratios 1:1,2:3,3:2 --resolution-multiple 32` (`16`, `32`, or `64` depending on model VAE×patch alignment; assigned by each sample's original spec index so extending `--max-samples` keeps existing cache hits), plus `--frames`, `--sampler`, and `--scheduler` to retune sampling parameters for any model or resolution without editing or duplicating `samples/*.json` (cache keys hash the resolved settings automatically). JSON output also records file sizes (`size_bytes`) and GPU-synchronized steady-state timings (`s/img`, `it/s`).

Always prefer `--pixels final` over `--pixels none`: final-step decoded images (or video frames + audio waveforms) are what actually matter, whereas trajectory means mix in early 60+ dB steps. Full pixel/perceptual metrics (`ms_ssim`, `lpips`, `patch_lp`, `dists`) use optional `torchmetrics` + `torchvision` (automatically degrading to PSNR / cosine if absent). For **video & audio-video models**, `compare` automatically extracts an adaptive set of evenly spaced lossless PNG frames skipping frame 0 (`8` for `≤32f`, `16` for `33–160f`, `24` for `>160f`; override with `--video-frames N`), scores pixel metrics with VRAM-bounded micro-batching, writes synchronized H.264/AAC MP4 previews for the WebUI A/B player, and reports temporal (`t_psnr`, `t_err`) and audio (`aud_snr`, `aud_stft`, `aud_cos`) metrics.

## Shared compare cache

With `--cache-dir output/compare_cache` (enabled automatically in the WebUI), final-step `fp32` latents, decoded images (PNG by default; lossless WebP with `DITQUANT_COMPARE_WEBP=1`), and timings are cached under `<cache_dir>/<model_sha16>/`:

- Content-addressed by checkpoint SHA-256 (plus normalized `--loader` ID when a custom loader is active, keeping native cache keys unchanged), canonical prompt/sampling/CLIP hash, and VAE ID.
- Cached models skip diffusion sampling; when all images are also cached, the VAE is never loaded.
- Pass `--images cache` with `--cache-dir` to avoid duplicating `.images/` folders.
- Pass `--no-cache` to bypass reads for a fresh timing run (fresh outputs still refresh the cache).
- **Multi-GPU (`--gpus`)**: pass `--gpus all` or `--gpus 0,1` to shard uncached models (when active models ≥ GPUs) or samples across isolated GPU workers, running diffusion sampling and VAE decoding concurrently into the shared cache with exact latent parity (`1.86×` / `2.90×` on 2/4 GPUs for 4 models × 16 samples on 4× R9700; see [spec_docs/gpu-benchmarks.md](../spec_docs/gpu-benchmarks.md)).

## Comparing third-party custom-node formats

To include checkpoints built by external ComfyUI custom nodes (FITQ, GGUF, custom ops, or a `user/loaders/<name>.py` script) in the same comparison run, pass `--loader auto` (zero-torch header detection) or explicit `--loader [PATTERN=]SPEC` flags (see [cli.md](cli.md#custom-loaders-compare-check-load-time-inference)):

```bash
python main.py compare orig.safetensors native-int8.safetensors anima-fitq.safetensors anima-Q4_K_M.gguf \
    --comfyui "$COMFYUI_PATH" --input samples/default-64.json --max-samples 16 --pixels final \
    --loader auto
```

When `--loader` and `DITQUANT_LOADERS` are not set, no `custom_nodes` are imported. Native checkpoints under `--loader auto` also import zero custom nodes and reuse existing `compare_cache` entries.

## Reading order

1. **Perceptual pixel metrics (`lpips`, `dists`, `patch_lp`, `ms_ssim`)** — closest to visual quality.
   - `lpips` (↓): global perceptual distance.
   - `dists` (↓): texture and fine-detail drift.
   - `patch_lp` (↓): worst local `1/4 × 1/4` patch from AlexNet features — catches face, hand, eye, and text collapse hidden by global averages.
   - `ms_ssim` (↑): multi-scale structural fidelity.
2. **Tail / worst-case metrics (`snr_p10`, `snr_min`, `lpips_max`, `dists_max`, `ms_min`)** — catches single-prompt collapses even when means look healthy.
3. **Paired win-rates (`wins/n` + `mean Δ ± SE`, `* |t|≥2` vs RTN)** — verifies whether gains hold consistently across prompts rather than one or two outliers (`≥ 12/16` or `* |t|≥2` is a clear win).
4. **Latent metrics (`snr_db`, `cos`, `var_ratio`)** — secondary check in latent space. Keep `var_ratio` near `1.00` (`0.99–1.01`).
5. **Build-time weight metrics (`main.py quantize --metrics summary`)** — fast sanity check only. Use `mean_w_err` / `max_w_err` (Hessian-weighted output error) rather than unweighted `mean_sqnr` when comparing calibrated runs against RTN.

## Metric reference

| Stage | Metric | Better | Practical guide (int8 vs FP ref, 1024 px) |
|---|---|---|---|
| Pixel (perceptual) | `lpips` | ↓ | `< 0.05` near-identical · `0.05–0.12` minor · `> 0.20` clearly different |
| Pixel (perceptual) | `dists` | ↓ | `< 0.02` near-identical · `0.02–0.05` subtle · `> 0.08` visible texture loss |
| Pixel (local) | `patch_lp` | ↓ | Watch spikes vs `lpips` (`> 0.35` indicates visible local shift) |
| Pixel (structural) | `ms_ssim` | ↑ | `> 0.95` very close · `0.88–0.95` solid · `< 0.80` noticeable drift |
| Pixel (structural) | `psnr` | ↑ | `> 25 dB` very close |
| Pixel (tail) | `lpips_max` / `dists_max` / `ms_min` | ↓ / ↓ / ↑ | Watch for big spikes vs mean |
| Video (temporal) | `t_psnr` / `t_err` | ↑ / ↓ | Frame-to-frame temporal difference PSNR / L1 error across all consecutive decoded frames (excluding frame 0 when `T ≥ 3`; detects flicker & motion drift) |
| Audio (AV models) | `aud_snr` / `aud_stft` | ↑ / ↓ | Decoded audio waveform SNR (dB) and multi-resolution STFT log-magnitude L1 distance (e.g. MiniMax H3) |
| Latent (headline) | `snr_db` | ↑ | `> 15 dB` strong · `10–15 dB` usable · `< 8 dB` divergent |
| Latent (tail) | `snr_p10` / `snr_min` | ↑ | Aim for `snr_p10 > 10 dB`, `snr_min > 8 dB` |
| Latent (shape) | `cos` / `var_ratio` | ↑ / → `1.00` | `cos > 0.97`, `var_ratio ∈ [0.99, 1.01]` |
| Head-to-head | `wins/n` | ↑ | `≥ 12/16` clear win · `7–9/16` tie |
| Build-time | `mean_w_err` / `max_w_err` | ↓ | `< 0.5%` strong at INT8 (compare only with same Hessian) |
| Build-time | `mean_sqnr` / `min_cos` | ↑ | Sanity check for broken scales, NaNs, FP32 truncation |

## Visual triage & offline scoring

```bash
# Contact sheet of the 4 worst prompts by patch_lpips, with reference + 5x residual heatmap
python main.py contact-sheet \
    --json eval_res.json --images eval_images/ \
    --worst 4 --sort-by patch_lpips --diff --out worst4.png

# Re-score an existing image directory (PNG/WebP) on GPU without resampling
python main.py compare-images eval_images/ --at final --json img_res.json

# Weight/Hessian-space comparison across checkpoints
python main.py compare-weights orig.safetensors output/hessians/<bundle>.safetensors \
    ckpt1.safetensors ckpt2.safetensors --worst 5 --json weights_res.json
```

For interactive side-by-side / split / 5× diff inspection, open the saved run in the WebUI (**Results & Visual** — see [webui.md](webui.md)).

## Common pitfalls

- **Small-sample noise**: paired SNR spread across prompts is ~3 dB. Use 16–32 held-out prompts (never overlapping with calibration prompts — pass `--calib-prompts` to check).
- **Domain mismatch**: calibrating on narrow prompt styles can improve in-domain prompts while regressing out-of-domain ones. Match prompt style to real usage.
- **Trajectory mean vs final step**: always rank models on the `final step` table.
