# comfy-dit-quantizer

Quantizes diffusion-model checkpoints for ComfyUI's `comfy_kitchen` kernels. A
YAML config decides the format per layer; formats that want second-order
information calibrate on real activations; the result is a checkpoint ComfyUI
loads with no plugin.

The tool only touches **weights**. The activation width comes from the format,
because that is what the kernel at inference time will do with them.

## Install

Run it with ComfyUI's own Python environment: the quantizer writes
`comfy_kitchen` layouts, and `comfy_kitchen` ships inside ComfyUI's venv rather
than from an index, so a fresh venv with only `pip install -e .` has no
formats. The other dependencies are Python 3.12, torch with CUDA, `safetensors`
and `pyyaml`.

```bash
# with ComfyUI's interpreter active
pip install -e .
```

`--help` and `--version` work on an interpreter without torch; a build needs
`comfy_kitchen`. What else it needs depends on the algorithm:

- **RTN** (a config with no `algorithm`, or `--policy`): no ComfyUI checkout and
  no text encoder — only the source checkpoint.
- **Calibration** (`gptq`, `ldlq`, `gptaq`): a ComfyUI checkout (`COMFYUI_PATH`
  or `--comfyui`), a text encoder and a CLIP type in the config; see
  [calibration.md](calibration.md).

## Run

```bash
# one format, no config file
python quantize.py --policy int8_tensorwise --scale amax \
    model.safetensors model-int8.safetensors

# a preset, calibrated on real activations
export COMFYUI_PATH=/opt/ComfyUI
python quantize.py configs/all-int8-convrot-ldlq.yaml model.safetensors out.safetensors

# check a config without loading a checkpoint
python quantize.py configs/all-int8-convrot-ldlq.yaml --validate-only

# which models ComfyUI resolves, with absolute paths
python quantize.py --dump-paths
```

`--help` and `--version` work on an interpreter without torch: they are what you
read before installing anything.

## Documentation

| file | contents |
|---|---|
| [cli.md](cli.md) | every option, exit codes, examples |
| [config.md](config.md) | the YAML schema, rule matching, calibration keys |
| [calibration.md](calibration.md) | the two modes, their cost, and what they measure |
| [formats.md](formats.md) | the ten policies, the three reserved names, and what ComfyUI loads |
| [presets.md](presets.md) | the configs that ship, and how to pick one |
| `spec_docs/` | why it is built this way, with the measurements behind each choice |
| `spec_docs/benchmarks/configs/` | the configs that produced those measurements |

## Tests

```bash
pytest -q
```

The suite needs torch; `test_catalog.py` additionally spawns an interpreter to
prove that importing the CLI does not.
