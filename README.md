## comfy-dit-quantizer

Quantize ComfyUI diffusion transformers for comfy_kitchen kernels.
The input is the original ComfyUI checkpoint; the output is a single safetensors that ComfyUI loads as-is.

### Quick start

```bash
# In the ComfyUI venv
python quantize.py configs/all-int8-convrot-ldlq.yaml model.safetensors out.safetensors

# Validate the config only / smoke-test the format
python quantize.py configs/all-int8-convrot-ldlq.yaml --validate-only
python quantize.py configs/all-int8-convrot-ldlq.yaml --test
```

`configs/all-int8-convrot-ldlq.yaml` names no architecture. Its only rule is
`match: [""]`, a catch-all, so the layers come from the structural rules below and the
config only picks the format, the scale and the algorithm. On anima-turbo-v1.2b it
quantizes 280 weights and copies the rest through.

```bash
# A preset that knows the model, for a tighter selection
python quantize.py configs/anima-base.yaml model.safetensors out.safetensors

# One format over everything, no config file at all
python quantize.py --policy int8_convrot model.safetensors out.safetensors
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
  - {match: [""], policy: int8_convrot}                     # everything the rules allow
  - {match: ["v_proj", ".mlp"], policy: float8_e4m3fn, scale: mse}
  - {match: ["adaln_modulation"], policy: keep}
```

`match: []` is a validation error (a rule that can never fire); `match: [""]` matches
every layer. A rule placed above a narrower one silently shadows it.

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
  - {match: ["q_proj", "k_proj", "v_proj"], policy: int8_convrot, algorithm: ldlq}
```

If `calibration.comfyui_path` is set, `--sequential` is the default (calibrating block by block,
on top of the already-quantized earlier blocks). To run it in splits:

```bash
python quantize.py cfg.yaml model.safetensors --calibrate-only
python quantize.py cfg.yaml model.safetensors out.safetensors --hessian-load hessians/my-model
```

The calibration bundle is format-independent, so one bundle can be reused across formats.
The ComfyUI source is not modified (`sys.path` insertion + `comfy.sample.sample`).
Model names in the config are resolved through ComfyUI's own `folder_paths`, so
`extra_model_paths.yaml` is honoured and a bare file name is enough.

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
