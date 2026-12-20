## comfy-dit-quantizer

Quantize ComfyUI diffusion transformers for comfy_kitchen kernels.
The input is the original ComfyUI checkpoint; the output is a single safetensors that ComfyUI loads as-is.

### Quick start

```bash
# In the ComfyUI venv
python quantize.py configs/all-int8-convrot.yaml model.safetensors out.safetensors

# Validate the config only / smoke-test the format
python quantize.py configs/all-int8-convrot.yaml --validate-only
python quantize.py configs/all-int8-convrot.yaml --test
```

`configs/all-int8-convrot.yaml` names no architecture. Its only rule is
`match: [""]`, a catch-all, so the layers come from the structural rules below and the
config only picks the format. It runs at round-to-nearest: no ComfyUI, no prompts, no
Hessian, six seconds for a 1.2B model. On anima-turbo-v1.2b it quantizes 280 weights
and copies the rest through.

```bash
# The same selection with LDLQ, which needs a calibration pass (~4 min for 1.2B)
python quantize.py configs/all-int8-convrot-ldlq.yaml model.safetensors out.safetensors

# A preset that knows the model, for a tighter selection
python quantize.py configs/anima-base.yaml model.safetensors out.safetensors

# One format over everything, no config file at all
python quantize.py --policy int8_tensorwise model.safetensors out.safetensors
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

python quantize.py configs/all-int8-convrot-ldlq.yaml model.safetensors out.safetensors
```

The calibration block in a config is small — the text encoder and, if you want
to change them, the mode and the prompts:

```yaml
algorithm: ldlq
calibration:
  clip: {path: qwen_3_06b_base.safetensors, type: qwen_image}
  mode: global            # default; one pass over the clean model
```

`mode: global` takes about five minutes for a 1.2B model and measured 16.17 dB
with `gptq` (15.89 dB with `ldlq`) on v1.2b; `mode: sequential` quantizes block
by block on top of the already quantized prefix, takes about 26 minutes at
`per_block: 1`, and measured 15.46 dB with `gptq` (14.88 dB with `ldlq`). RTN on
the same model is 14.96 dB and takes six seconds, which is why the quick start
above does not calibrate.

On this model `mode: global` is the better mode for both `gptq` and `ldlq`
(16.17 vs 15.46 dB, 15.89 vs 14.88 dB); sequential LDLQ measures about the same
as RTN. `gptaq` runs only in sequential — a global pass has no delta.
[docs/calibration.md](docs/calibration.md) has the numbers, the option table and
the cost of a bundle.

A calibration bundle is format-independent, so a sweep should measure once.
`--hessian-dir` is a cache: a run reuses the bundle its settings name and
measures one when it is missing.

```bash
python quantize.py cfg.yaml model.safetensors --calibrate-only --hessian-dir hessians/
python quantize.py w4a4.yaml model.safetensors out.safetensors --hessian-dir hessians/
python quantize.py w4a8.yaml model.safetensors out.safetensors --hessian-dir hessians/
```

The ComfyUI source is not modified (`sys.path` insertion + `comfy.sample.sample`).
Model names in the config are resolved through ComfyUI's folders, including
`extra_model_paths.yaml`, so a bare file name is enough; `--dump-paths` prints
what resolves to what.

### WebUI

```bash
python webui/server.py --port 8765 --comfyui /opt/ComfyUI --models-dir /ai/data/sd/models
```

Only calls the CLI as a subprocess. Form → validation → run-log streaming.

### Documentation

| file | contents |
|---|---|
| `docs/cli.md` | all options, exit codes, examples |
| `docs/config.md` | config schema, rule matching order, calibration keys |
| `docs/calibration.md` | the two calibration modes, what they cost, what they measure |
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
| `tools/check_matrix.py` | run every format × algorithm × scale on a small tensor |

```bash
pytest -q        # no model needed (torch is required)
```

### Credits

The rotation in `int8_tensorwise` uses comfy_kitchen `rotate_int8_convrot_weight` as-is.
ConvRot (2025) Theorem 3.3, original: https://github.com/newgrit1004/ComfyUI-ZImage-Triton (MIT)
