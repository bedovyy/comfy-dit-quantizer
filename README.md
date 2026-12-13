## comfy-dit-quantizer

Quantize ComfyUI diffusion transformers for comfy_kitchen kernels.
The input is the original ComfyUI checkpoint; the output is a single safetensors that ComfyUI loads as-is.

### Quick start

```bash
# In the ComfyUI venv
python quantize.py configs/anima-base.yaml model.safetensors out.safetensors

# Whole model in one format, no config
python quantize.py --policy int8_convrot model.safetensors out.safetensors

# Validate config only / format smoke test
python quantize.py configs/anima-turbo.yaml --validate-only
python quantize.py configs/anima-turbo.yaml --test
```

The config is YAML. For rules, the first match from the top wins.

```yaml
scope: ["model.diffusion_model.blocks."]
default: keep
rules:
  - {match: ["adaln_modulation"], policy: keep}
  - {match: ["v_proj", ".mlp"], policy: float8_e4m3fn, scale: mse}
```

### Supported formats

`convrot_w4a4` `float8_e4m3fn` `float8_e5m2` `int8_convrot` `int8_rowwise`
`int8_tensorwise` `mxfp8` `nvfp4` `w3a8` `w4a8` `w5a8` `w6a8`

`awq_w4a16` `mxfp4` `svdquant_w4a4` are unimplemented formats registered by name only (using one in a config
raises a validation error with the reason). Per-format scales, algorithms, and ComfyUI loadability are
in `docs/formats.md`. Adding a format takes a single file, `ditquant/quant_type/<name>.py`
(auto-registered).

### GPTQ (Hessian calibration)

```yaml
calibration:
  comfyui_path: /opt/ComfyUI
  clip: {path: t5xxl_fp16.safetensors, type: flux}
  steps: 8
  resolution: 512
  save: hessians/my-model
rules:
  - {match: ["q_proj", "k_proj", "v_proj"], policy: int8_convrot, algorithm: gptq}
```

If `calibration.comfyui_path` is set, `--sequential` is the default (calibrating block by block,
on top of the already-quantized earlier blocks). To run it in splits:

```bash
python quantize.py cfg.yaml model.safetensors --calibrate-only
python quantize.py cfg.yaml model.safetensors out.safetensors --hessian-load hessians/my-model
```

The calibration bundle is format-independent, so one bundle can be reused across formats.
The ComfyUI source is not modified (`sys.path` insertion + `comfy.sample.sample`).

### WebUI

```bash
python webui/server.py --port 8765 --comfyui /opt/ComfyUI --models-dir /ai/data/sd/models
```

Only calls the CLI as a subprocess. Form → validation → run-log streaming.

### Documentation

| file | contents |
|---|---|
| `docs/cli.md` | all options, exit codes, examples |
| `docs/config.md` | config schema, rule matching order, calibration block |
| `docs/formats.md` | the 15 formats with their scale & algorithm |
| `docs/presets.md` | presets in `configs/` |
| `spec_docs/01-decisions.md` | confirmed decisions + v2 TODO |
| `spec_docs/02-architecture.md` | module structure, QuantType contract |
| `spec_docs/04-ptq.md` | Hessian bundle, GPTQ, CLIP type, VRAM |
| `spec_docs/05-testing.md` | validation procedure, measured results, pitfalls |
| `spec_docs/10`~`14` | calibration sensitivity, 3-way comparison, keep-list, speed gate |

`spec_docs/` holds why things were built this way and the measurements that justify them.
The configs used for the measurements are in `configs/experiments/`.

### Tools

Manual tools that need a model or GPU. Tests that run without a model are in `tests/`.

| file | purpose |
|---|---|
| `tools/compare_weights.py` | T1: comparison against the original in weight/Hessian space |
| `tools/compare_latents.py` | T2: latent agreement between two checkpoints with the same prompt |
| `tools/compare_images.py` | image-space comparison (VAE required) |
| `tools/time_inference.py` | median-of-N inference time after warmup |
| `tools/check_comfy_load.py` | actually load the output checkpoint with ComfyUI |
| `tools/check_safetensors.py` | inspect safetensors metadata/keys |
| `tools/contact_sheet.py` | comparison results as an image grid |
| `tools/fetch_captions.py` | collect captions for calibration |
| `tools/inspect_bundle.py` | inspect Hessian bundle contents |
| `tools/profile_quantize.py` | time per build segment |
| `tools/quant_fixtures.py` | generate fixed tensors per format |

```bash
pytest -q        # no model needed (torch is required)
```

### Credits

The rotation in `int8_convrot` uses comfy_kitchen `rotate_int8_convrot_weight` as-is.
ConvRot (2025) Theorem 3.3, original: https://github.com/newgrit1004/ComfyUI-ZImage-Triton (MIT)
