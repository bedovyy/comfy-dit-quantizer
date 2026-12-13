## comfy-dit-quantizer

Quantizes ComfyUI diffusion transformers for comfy-kitchen kernels.
The input is an original ComfyUI checkpoint; the output is a single safetensors that ComfyUI loads as-is.

### Quick start

```bash
# In the ComfyUI venv
python quantize.py configs/anima-fp8.yaml model.safetensors out.safetensors

# Whole model in one format, no config
python quantize.py --policy nvfp4 model.safetensors out.safetensors

# Validate config only / format smoke test
python quantize.py configs/anima-nvfp4mixed.yaml --validate-only
python quantize.py configs/anima-nvfp4mixed.yaml --test
```

The config is YAML. Rules use the first match from the top.

```yaml
scope: ["model.diffusion_model.blocks."]
default: nvfp4
rules:
  - {match: ["blocks.0.", "blocks.1.", "adaln_modulation"], policy: keep}
  - {match: ["v_proj", ".mlp"], policy: float8_e4m3fn, scale: mse}
```

### Supported formats

`float8_e4m3fn` `float8_e5m2` `int8_tensorwise` `int8_rowwise` `int8_convrot`
`nvfp4` `mxfp8` `convrot_w4a4` `w3a8` `w4a8` `w5a8` `w6a8`

Adding a format takes a single file, `ditquant/quant_type/<name>.py` (auto-registered).

### GPTQ (Hessian calibration)

```yaml
calibration:
  comfyui_path: /opt/ComfyUI
  clip: {path: models/text_encoders/t5xxl_fp16.safetensors, type: flux}
  steps: 8
  resolution: 512
  save: hessians/my-model
rules:
  - {match: ["q_proj", "k_proj", "v_proj"], policy: int8_convrot, algorithm: gptq}
```

```bash
python quantize.py cfg.yaml model.safetensors out.safetensors --calibrate-only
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
| `spec_docs/01-decisions.md` | confirmed decisions + v2 TODO |
| `spec_docs/02-architecture.md` | module structure, QuantType contract, format matrix |
| `spec_docs/03-config.md` | config schema, CLI, error policy |
| `spec_docs/04-ptq.md` | Hessian bundle, GPTQ, CLIP type, VRAM |
| `spec_docs/05-testing.md` | validation procedure, measured results, pitfalls |

### Tools

Manual tools that need a model or GPU. Tests that run without a model are in `tests/`.

| file | purpose |
|---|---|
| `tools/compare_weights.py` | T1: comparison against the original in weight/Hessian space |
| `tools/check_comfy_load.py` | actually load the output checkpoint with ComfyUI |
| `tools/check_safetensors.py` | inspect safetensors metadata/keys |

```bash
python -m unittest discover -s tests -t .     # no model needed
```

### Credits

The rotation in `int8_convrot` uses comfy-kitchen `rotate_int8_convrot_weight` as-is.
ConvRot (2025) Theorem 3.3, original: https://github.com/newgrit1004/ComfyUI-ZImage-Triton (MIT)
