## comfy-dit-quantizer

Quantize ComfyUI diffusion transformers for comfy_kitchen kernels.
The input is the original ComfyUI checkpoint; the output is a single safetensors that ComfyUI loads as-is.

### Quick start

```bash
# In the ComfyUI venv (`python -m ditquant` and installed `ditquant` work identically)
python main.py quantize configs/all-int8-convrot.yaml model.safetensors out.safetensors

# Validate the config only / smoke-test the format
python main.py quantize configs/all-int8-convrot.yaml --validate-only
python main.py quantize configs/all-int8-convrot.yaml --test
```

`configs/all-int8-convrot.yaml` names no architecture. Its only rule is
`match: [""]`, a catch-all, so the layers come from the structural rules below and the
config only picks the format. It runs at round-to-nearest: no ComfyUI, no prompts, no
Hessian, six seconds for a 1.2B model. On anima-turbo-v1.2b it quantizes 280 weights
and copies the rest through.

```bash
# The same selection with LDLQ, which needs a calibration pass (~45 s for 16p×4s on 1.2B)
python main.py quantize configs/all-int8-convrot-ldlq.yaml model.safetensors out.safetensors

# A preset that knows the model, for a tighter selection
python main.py quantize configs/anima-base.yaml model.safetensors out.safetensors

# One format over everything, no config file at all
python main.py quantize --policy int8_tensorwise model.safetensors out.safetensors
```

### Which layers are quantized

Selection is structural, so the same config works on any architecture:

- only 2D linear weights are quantized — embeddings, 3D tensors and anything else
  are copied unchanged;
- a name matching `adaln`, `modulation` or `norm` stays in its original dtype;
- a rule that spells one of those words out overrides the denylist, and the build
  warns on stderr when it does.

The config is YAML and the first matching rule wins:

```yaml
scope: [""]
default: keep
rules:
  - {match: ["adaln_modulation"], policy: keep}
  - {match: ["v_proj", ".mlp"], policy: float8_e4m3fn, scale: mse}
  - {match: [""], policy: int8_tensorwise}                     # everything the rules allow
```

`match: []` is a validation error (a rule that can never fire); `match: [""]` matches
every layer. A rule placed above a narrower one silently shadows it, so the
catch-all goes last.

### Supported formats

`asym_w4a8_int8` `convrot_w4a4` `float8_e4m3fn` `float8_e5m2` `int8_tensorwise`
`mxfp8` `nvfp4` `w3a8_int8` `w5a8_int8` `w6a8_int8`

`awq_w4a16` `mxfp4` `svdquant_w4a4` are unimplemented formats registered by name only (using one in a config
raises a validation error with the reason). Per-format scales, algorithms, and ComfyUI loadability are
in `docs/formats.md`. Adding a format takes a single file, `ditquant/quant_type/<name>.py`
(auto-registered), plus its name in `ditquant/catalog.py` for the CLI help.

### Hessian calibration

`gptq`, `ldlq` and `gptaq` fit each layer against the second moment of its real
input instead of the weights alone. That needs a ComfyUI checkout, a text encoder
and a calibration pass:

```bash
export COMFYUI_PATH=/opt/ComfyUI        # Windows: set COMFYUI_PATH=C:\ComfyUI

python main.py quantize configs/all-int8-convrot-ldlq.yaml model.safetensors out.safetensors
```

The calibration block in a config is small — the text encoder and, if you want
to change them, the mode and the prompts:

```yaml
algorithm: ldlq
calibration:
  clip: {path: qwen_3_06b_base.safetensors, type: qwen_image}
  mode: global            # default; one pass over the clean model
```

After Phases 1–3 optimizations (packed Triton SYRK, shared-input dedup, fused
Triton GPTQ/LDLQ/GPTAQ kernels, flip-Cholesky, DynamicVRAM and streaming cold
I/O), a 1.2B model (`anima-turbo-v1.2b`, 16 prompts × 4 steps) takes **~28 s to
calibrate + ~14 s to quantize** (~4.9 GiB VRAM, ~2.0–4.6 GiB RAM); a 24.8 GiB
model (`krea2-turbo`, `max_K=16384`) runs RTN in **34 s** (1.7 GiB RAM, 0 MiB
page cache) and 4-step global LDLQ in **183 s calibrate + 91 s quantize**
(6.9–9.1 GiB VRAM, ≤25.1 GiB RAM) — fitting 16 GB VRAM / 32 GB RAM machines.
On `flux-2-klein-4b`, sequential GPTQ (`per_block: 1`, 4 steps, 63 s, 3.9 GiB VRAM)
raises 16-sample SNR from 12.52 to 15.25 dB and eliminates worst-prompt collapse
(min SNR 3.26 → 11.23 dB), while NVFP4 (`4/6 + sweep` + `options.input_scale: true`)
reaches **2.20×** speed over BF16 and beats the official NVFP4 checkpoint by
**+1.04 dB SNR / -0.0259 LPIPS**.
`gptaq` runs only in sequential — a global pass has no delta.
[docs/calibration.md](docs/calibration.md) and
[spec_docs/benchmarks.md](spec_docs/benchmarks.md) have the full A/B speed,
memory and multi-metric quality tables.

A calibration bundle is format-independent, so a sweep should measure once.
`--hessian-dir` is a cache: a run reuses the bundle its settings name and
measures one when it is missing.

```bash
python main.py quantize cfg.yaml model.safetensors --calibrate-only --hessian-dir output/hessians/
python main.py quantize w4a4.yaml model.safetensors out.safetensors --hessian-dir output/hessians/
python main.py quantize w4a8.yaml model.safetensors out.safetensors --hessian-dir output/hessians/
```

The ComfyUI source is not modified (`sys.path` insertion + `comfy.sample.sample`).
Model names in the config are resolved through ComfyUI's folders, including
`extra_model_paths.yaml`, so a bare file name is enough; `--dump-paths` prints
what resolves to what.

### WebUI

```bash
python main.py webui --port 8765 --comfyui /opt/ComfyUI
# COMFYUI_PATH is also picked up automatically; --work-dir sets output/{results,hessians}
```

Thin stdlib Studio UI over the unified CLI (`webui/bridge.py` is the single adapter to
`main.py quantize` and `main.py compare`; `webui/static/{api.js,app.js,style.css}` holds the
frontend). Features Dark/Light/System themes, resizable split panels, unified GUI + Raw YAML/JSON
Config Editor, Calibration Prompts preset editor (`prompts/`), overwrite & run-delete confirmation,
GUI Sample Spec Editor (`samples/` with `12/24/48/64` sequential/random slicing), live phase/ETA
telemetry, and a 2-stage Results & Visual tab (Overview preview grid → true-pixel 1:1 A/B
Split-Slider / Side-by-Side / 5× Diff heatmap with sticky Fit, discrete 25%–200% zoom stops,
`Ctrl+Wheel` zoom, and `Space+Drag` pan).

### Documentation

| file | contents |
|---|---|
| `docs/cli.md` | all options, exit codes, examples |
| `docs/config.md` | quick start, YAML schema, rules, per-format options, matching order, provenance |
| `docs/calibration.md` | `global` vs `sequential` modes, full `calibration:` sub-block schema, bundles, costs |
| `docs/evaluation.md` | how to read quality metrics (LPIPS/DISTS/MS-SSIM, tails, paired win-rates, `w_err`) |
| `docs/formats.md` | the ten formats, the three reserved names, scale & algorithm |
| `docs/presets.md` | presets in `configs/` |
| `spec_docs/01-decisions.md` | confirmed decisions + v2 TODO |
| `spec_docs/02-architecture.md` | module structure, QuantType contract |
| `spec_docs/04-ptq.md` | Hessian bundle, GPTQ, CLIP type, VRAM |
| `spec_docs/05-testing.md` | validation procedure, measured results, pitfalls |
| `spec_docs/README.md` | index: which docs are the current spec and which are studies |
| `spec_docs/10`~`14` | calibration sensitivity, 3-way comparison, keep-list, speed gate |

`spec_docs/` holds why things were built this way and the measurements that justify them.
The configs used for the measurements are in `spec_docs/benchmarks/configs/`.

### Tools

Manual tools that need a model or GPU. Tests that run without a model are in `tests/`.

| file | purpose |
|---|---|
| `tools/compare_weights.py` | T1: GPU Hessian-weighted NMSE/w_err comparison (reuses canonical H, supports AWQ) |
| `tools/compare_latents.py` | T2: latent & GPU pixel fidelity (SNR/p10/min, var_ratio, LPIPS/patch_lp/DISTS/MS-SSIM, paired win-rates) |
| `tools/compare_images.py` | offline GPU image-space comparison on `--images` PNGs (same engine + paired win-rates) |
| `tools/time_inference.py` | median-of-N inference time after warmup |
| `tools/check_comfy_load.py` | actually load the output checkpoint with ComfyUI |
| `tools/check_safetensors.py` | inspect safetensors metadata/keys |
| `tools/contact_sheet.py` | visual review sheet (`--worst N`, metric overlays, `--diff` 5x residual heatmap) |
| `tools/fetch_captions.py` | collect captions for calibration |
| `tools/inspect_bundle.py` | inspect Hessian bundle contents |
| `tools/profile_quantize.py` | time per build segment |
| `tools/quant_fixtures.py` | generate fixed tensors per format |
| `tools/check_matrix.py` | run every format × algorithm × scale on a small tensor |

```bash
pytest -q        # no model needed (torch is required)
```

### Credits

The rotation in `int8_tensorwise` uses comfy_kitchen `rotate_int8_convrot_weight` as-is.
ConvRot (2025) Theorem 3.3, original: https://github.com/newgrit1004/ComfyUI-ZImage-Triton (MIT)
