# 05 — Verification procedure

## Local (no torch)

```bash
python3 -m compileall -q ditquant main.py webui tools
```

## Unit tests (no model needed)

```bash
pytest -q                      # the whole suite (needs torch; GPU tests skip)
pytest -q -m "not gpu"         # CPU only: deselects the comfy_kitchen/CUDA tests
```

`tests/` does not read model files; `tools/` requires a model or GPU.
`tests/conftest.py` puts the repo root on `sys.path` and holds the shared
synthetic problem (`make_case`) and checkpoint writer (`write_checkpoint`).
GPU tests carry the `gpu` marker (`pyproject.toml`); `tools/check_matrix.py`
runs the format x algorithm x scale matrix with the pipeline's own defaults
(`--no-carry`, `--actorder`, `--refit-channel`, `--alpha` for the variants).

## Remote (ComfyUI venv)

Test artifacts are written to the volume with the largest free space (`/ai/ditquant`). `out/` inside the repo is not used.

```bash
P=~/Servers/ComfyUI/venv/bin/python
M=/ai/data/sd/models/diffusion_models/anima-turbo-v1.2b.safetensors
O=/ai/ditquant

# 1. format smoke (synthetic tensors, no GPU needed)
$P main.py quantize configs/<any>.yaml --test

# 2. config validation
$P main.py quantize configs/<any>.yaml --validate-only

# 3. full-model quantization
$P main.py quantize --policy nvfp4 $M $O/a-nvfp4.safetensors

# 4. real ComfyUI load (key contract validation)
$P main.py check-load $O/a-nvfp4.safetensors --comfyui ~/Servers/ComfyUI

# 5. calibration → GPTQ
$P main.py quantize cfg.yaml $M --calibrate-only --hessian-dir $O/hessians
$P main.py quantize cfg.yaml $M $O/x.safetensors --hessian-dir $O/hessians

# 6. requantization
$P main.py quantize --policy nvfp4 $O/a-fp8.safetensors $O/a-nvfp4.safetensors --requantize

# 7. weight-space comparison
$P main.py compare-weights $M $O/hessians/<sha16>-<key>.safetensors \
    $O/a-rtn.safetensors $O/a-gptq.safetensors

# 8. latent + pixel comparison
$P main.py compare $M $O/a-gptq.safetensors --input samples/anima-danbooru-64.json \
    --clip qwen_3_06b_base.safetensors --clip-type qwen_image --vae qwen_image_vae.safetensors \
    --comfyui ~/Servers/ComfyUI --max-samples 16 --pixels final \
    --json $O/compare/results.json --images $O/compare/images
```

## Latent & pixel evaluation harness

Sample the original and the quantized model with the same prompt, seed, and steps,
**comparing the latents at every step**. The first model is the reference.

Sample inputs are model-agnostic presets under `samples/*.json` (e.g. `samples/dit-natural-64.json`, `samples/anima-danbooru-64.json`), with CLIP/VAE passed on the CLI (`--clip`, `--clip-type`, `--vae`) or inherited from quantized checkpoint metadata:

```json
{
  "defaults": {"negative": "", "steps": 8, "cfg": 1.0, "width": 1024, "height": 1024, "sampler": "euler", "scheduler": "simple"},
  "samples": [
    {"name": "fox", "prompt": "a red fox in a snowy forest", "seed": 0}
  ]
}
```

**Anima Turbo recommended settings**: CFG 1, 8–12 steps, euler/simple, `qwen_image_vae` (per the model card).
Running at 4 steps collapses the latent into pointillist-like noise (measured). The default step count is 8.

Per-step latents are captured via a sampler callback, but the last callback value is taken
**just before the final denoise**, so it is still noisy. The last step must be overwritten with the
`sample()` return value. Missing this doubles the high-frequency energy at 1024² (0.11 → 0.21) and everything looks like pointillism.

- `--json FILE` — sample × model × step metrics table (`mse`, `mae`, `max`, `rel_rmse`, `snr_db`, `cos`, `var_ratio`, `outlier_pct`), final & trajectory summaries with tail stability (`snr_p10`, `snr_min`, `var_ratio`), optional pixel metrics (`px_psnr`, `px_ssim`, `px_ms_ssim`/`px_ms_ssim_min`, `px_lpips`/`px_lpips_max`, `px_dists`/`px_dists_max`), and paired head-to-head prompt win-rates (`pairwise`) against the first quantized model (typically RTN). Steps with noise exactly identical to the reference model's (pre-denoise noise) are counted as `identical_steps`.
- `--pixels {none,final,all}` — decode latents through the VAE on GPU (with OOM tiled fallback latch) and compute pixel + perceptual metrics (`psnr`, `ssim`, `ms_ssim`, `lpips`, `dists`, `cos`).
- `--images DIR` — PNGs decoded through the VAE, `{model}__{sample}__s{step:03d}.png`. Requires a `vae` entry.
- On a terminal sampling draws two tqdm lines (sample runs, sampler steps) and the pixel
  and image passes one each; ComfyUI's own per-call bar is off. Piped output (the WebUI)
  gets the same progress as one-line `PROGRESS {...}` / `PIXELS {...}` JSON instead.

The Compare / Results & Visual tabs in the WebUI run this tool as a subprocess and show the result table and images
(`/api/compare`, `/api/compare/runs`, `/api/compare/result`, `/api/compare/image`). No separate HTML report is produced.

Measured (anima-turbo original vs int8 rowwise GPTQ, 8 steps 512², 2 samples): snr 24.07dB,
cos 0.9823, rel_rmse 1.33e-01.

## 2026-12-12 measured results *(historical pre-optimization snapshot `≤ 13063fc`)*

> Superseded for speed, memory and end-to-end quality by the 2026-12-22 Phase 1–3
> A/B benchmarks in `spec_docs/benchmarks.md`. Kept here as the initial smoke record.

| item | result |
|---|---|
| 12 formats, synthetic tensors | all pass. w6(33.7) > w5(27.9) > w4(22.8) > w3(16.5) dB |
| convrot effect | rel_max 0.0220 → 0.0082 (vs rowwise) |
| full-model nvfp4 | 2.4s, 1.17GB, 516 layers |
| ComfyUI load | fp8 / int8_tensorwise (rowwise) / int8_tensorwise (rowwise+convrot) / nvfp4 / mxfp8 / asym_w4a8_int8 **6/6 OK** |
| metadata container | OK (32 modules recognized) |
| requantize fp8→nvfp4 | OK, SQNR 21.30 (direct 21.38) |
| GPTQ | NMSE −11%, load OK |

## What to check on a regression

1. Does `--test`'s SQNR follow the format order (w6 > w5 > w4 > w3, fp8 e4m3 > e5m2)
2. Does `check_comfy_load.py` report `quantized modules > 0` for every output
3. Are embedding layers saved with their original shape and no `comfy_quant`
4. Does `--validate-only` exit 2 on dead rules/unknown policies/impossible combinations
5. GPTQ/LDLQ output `mean_w_err` < RTN (same H)
6. FP32 checkpoint (`--compute-dtype auto`) preserves FP32 precision cleanly and `--compute-dtype bf16` emits an explicit stderr warning

## Known pitfalls

- `-a rtn` changes only the **global default**. If a rule has `algorithm: gptq`, it stays GPTQ.
- `latent_image` in `comfy.sample.sample` is a tensor (in this version). Passing a dict gives an `is_nested` error.
- The dtype for `load_diffusion_model` is passed via `model_options={"dtype": ...}`.
- Hook layer names differ from checkpoint keys (the `model.diffusion_model.` prefix). Use suffix matching.
- `ck.quantize_int8_rowwise` returns scales as [N,1] and does not accept external
  scales; only `quantize_int8_tensorwise` takes a `scale` argument.
